"""Per-layer slip budgets for decode and draft verification."""
import math

import numpy as np
import torch

from .haste import LayerFeedback


def rank_weight(rank, k):
    if rank < 1 or rank > k:
        return 0.
    return math.log1p(k + 1 - rank) / math.log1p(k)


class SlipBudget:
    def __init__(self, haste, layers, rows, k):
        self.haste = haste
        self.credit_limit = rows
        self.weights = np.empty(k)
        for i in range(k):
            self.weights[i] = rank_weight(i + 1, k)
        self.previous = np.zeros((layers, 2, k), dtype=np.int64)
        self.debt = np.zeros(layers)
        self.required = [haste == 0] * layers

    def update(self, totals):
        delta = totals - self.previous
        self.previous[:] = totals
        weighted = delta @ self.weights
        self.debt += weighted[:, 1] - self.haste * weighted[:, 0]
        np.maximum(self.debt, -self.credit_limit, out=self.debt)
        if 0 < self.haste < 1:
            self.required = (self.debt > 1e-10).tolist()
        return weighted


class WaitFeedback:
    """One asynchronous copy per pass, shared by all layers of this width."""

    def __init__(self, haste, layers, rows, k, device):
        self.budget = SlipBudget(haste, layers, rows, k)
        self.counts = torch.zeros((layers, 2, k), dtype=torch.int32, device=device)
        self.host = torch.empty_like(self.counts, device="cpu", pin_memory=True)
        self.totals = self.host.numpy()
        self.ready = torch.cuda.Event()
        self.pending = False
        self.first = None
        self.controllers = {}

    def controller(self, index):
        control = LayerFeedback()
        self.controllers[index] = control
        return control

    def update(self):
        budget = self.budget
        weighted = budget.update(self.totals)
        if self.controllers:
            changes = weighted.tolist()
            debts = budget.debt.tolist()
            for index, control in self.controllers.items():
                requested, missed = changes[index]
                budget.required[index] = control.update(requested, missed, debts[index])

    def bind(self, index):
        if self.first is None:
            self.first = index
        return self.counts[index]

    def decide(self, index):
        if index == self.first:
            self.advance()
        return self.budget.required[index]

    def advance(self):
        if self.pending:
            if not self.ready.query():
                return
            self.update()
        stream = torch.cuda.current_stream(self.counts.device)
        self.host.copy_(self.counts, non_blocking=True)
        self.ready.record(stream)
        self.pending = True

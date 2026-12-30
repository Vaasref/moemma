"""Standard gated softmax routing on the shared worker and cache interfaces."""
import torch

from . import softmax_kernels as kernels
from .opportunistic import LayerRuntime
from .partitions import Batch
from .prefill import prefill_choices
from .streams import _bind


class SoftmaxRuntime(LayerRuntime):
    def route(self, bsz, cfg, y, params):
        self.report_prefill = False
        self.local_prefill_ids = None
        if cfg is not self.layer.routing_cfg or params.get("activate_all_experts"):
            return self.native_route(bsz, cfg, y, params)
        if "recurrent_history" not in params:
            return self.prompt(bsz, cfg, y, params)
        if bsz == 1:
            return self.batch.route(y, cfg, params)
        if self.verification is None or bsz != self.verification.rows:
            return self.prompt(bsz, cfg, y, params)
        if self.letterboxes:
            self.streams.drain_slots()
        self.streams.verify_rows += bsz
        return self.verification.route(y, cfg, params)

    def prompt(self, bsz, cfg, y, params):
        if self.letterboxes:
            self.streams.drain_slots()
        self.streams.prefill_rows += bsz
        self.report_prefill = bool(self.cache and self.cache.pool.pp_enabled and bsz >= 8)
        if self.report_prefill:
            self.cache.begin(pp=True)
        ids, weights = self.native_route(bsz, cfg, y, params)
        if self.report_prefill:
            self.report_prompt(ids, weights)
        if self.exact:
            if self.rank_stats:
                self.batch.record_prompt(ids, ids, weights)
            return ids, weights
        inputs = y.view(bsz, -1)
        logits = torch.mm(inputs.float(), self.gate_float)
        raw = torch.softmax(logits, dim=-1)
        mapping = self.cache.prefill_map() if self.cache else self.layer._split_map
        local = mapping < self.split
        original = ids
        ids, weights = prefill_choices(raw, ids, self.primary, self.haste, self.precision,
                                      self.layer.interm_div, local)
        if self.rank_stats:
            self.batch.record_prompt(original, ids, weights)
        if self.haste == 1:
            ids = mapping[ids]
            self.local_prefill_ids = ids
        return ids, weights

    def report_prompt(self, ids, weights):
        selected = ids[-8:]
        scores = weights[-8:].float()
        cache = self.cache
        cached = cache.plan[64+selected] >= 0
        heavy = scores >= cache.pool.threshold * self.layer.interm_div
        code = torch.where(cached, 512, torch.where(heavy, 2048, 0))
        values = torch.where(selected < cache.first, -1, selected+code)
        report = cache.report[1]
        report.fill_(-1)
        report[20:20+values.numel()].copy_(values.flatten())


class SoftmaxBatch(Batch):
    def bind_kernels(self):
        r = self.runtime
        self.sum_on_join = False
        self.select = self.pack = None
        self.scale = float(r.layer.interm_div)
        cached = self.cache is not None
        mapping = self.cache.plan if cached else self.plans
        report = self.cache.pool.bind_reports(self.cache, self.rows, self.main_width) if cached else self.plans
        if self.layout:
            self.bounds = torch.tensor(self.layout, device=self.device, dtype=torch.int32)
        self.native_weights = self.empty(self.k, torch.half)
        if self.order:
            self.scores = self.channels
            r.gate_float = r.layer.routing_cfg.gate_tensor.float()
            self.required = self.selector(mapping, report, False)
            def select(wait, level=0):
                return self.selector(mapping, report, not wait, level)

            self.optional = self.optional_routes(select)
            self.order.bind_merge(self, mapping, report)
            self.joined = self.immediate = self.order.finish
            self.rank = self.finish = None
            return
        if r.exact:
            self.required = _bind(kernels.distribute, self.top, self.native_weights, self.bounds,
                                  mapping, report, self.plans, self.packet, self.coeff, self.mass,
                                  self.k, self.n, self.rows, cached, grid=self.rows)
        else:
            if not hasattr(r, "gate_float"):
                r.gate_float = r.layer.routing_cfg.gate_tensor.float()
            if r.haste < 1:
                self.required = self.selector(mapping, report, False)
            if r.haste > 0:
                self.optional = self.selector(mapping, report, True)
            if r.precision and r.haste < 1:
                self.pack = _bind(kernels.match, self.plans, self.scores, self.coeff, self.shares,
                                  self.k, self.n, self.rows, self.width, float(r.precision), grid=self.rows)
        if r.haste < 1:
            p = 0. if r.exact else float(r.precision)
            self.joined = self.bind_merge(mapping, report, self.scale, p, False, False)
        if r.haste > 0:
            self.immediate = self.bind_merge(mapping, report, self.scale, 0., False, True)
        self.rank = self.finish = None

    def selector(self, mapping, report, optional, level=0):
        return _bind(kernels.choose, self.logits, self.top, self.bounds, mapping, report, self.plans,
                     self.packet, self.coeff, self.mass, self.scores, self.timing(not optional, level), self.experts,
                     self.k, self.n, self.rows, self.cache is not None, self.width,
                     float(self.runtime.precision), optional, self.main_request(level), self.main_width,
                     grid=self.rows*self.n)

    def route(self, y, cfg, params):
        r = self.runtime
        if self.first:
            self.ledger.zero_()
        if self.cache:
            self.cache.begin()
        if r.exact and not self.order:
            ids, weights = r.native_route(self.rows, cfg, y, params)
            self.top.copy_(ids)
            self.native_weights.copy_(weights)
        else:
            inputs = y.view(self.rows, -1)
            torch.mm(inputs.float(), r.gate_float, out=self.logits)
        if self.should_wait():
            self.required()
            if self.pack:
                self.pack()
            self.finish = self.joined
        else:
            self.optional()
            self.finish = self.immediate
        return self.ids, self.weights

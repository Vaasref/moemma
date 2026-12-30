import numpy as np
import pytest
import torch

from moemma.runtime.wait_policy import SlipBudget, WaitFeedback, rank_weight


def test_log_curve():
    assert rank_weight(1, 10) == 1
    assert rank_weight(5, 10) == pytest.approx(.8115, abs=.001)
    assert rank_weight(10, 10) == pytest.approx(.289, abs=.001)
    assert rank_weight(11, 10) == rank_weight(512, 10) == 0
    assert rank_weight(5, 5) > rank_weight(6, 5) == 0


def test_same_number_of_misses_different_ranks():
    budget = SlipBudget(.5, 3, 1, 10)
    totals = np.zeros_like(budget.previous)
    totals[:, 0, 0] = totals[:, 0, 9] = 1
    totals[0, 1, 0] = totals[1, 1, 9] = 1
    budget.update(totals)
    assert budget.required == [True, False, False]
    budget.update(totals)
    assert budget.required == [True, False, False]
    totals[0, 0, 0] += 1
    budget.update(totals)
    assert budget.required == [False, False, False]


@pytest.mark.parametrize("haste", [0., .05, .5, 1.])
def test_always_late_worker(haste):
    budget = SlipBudget(haste, 1, 1, 10)
    totals = np.zeros_like(budget.previous)
    for _ in range(100):
        totals[0, 0, 0] += 1
        if not budget.required[0]:
            totals[0, 1, 0] += 1
        budget.update(totals)
    assert totals[0, 1, 0] == round(100 * haste)


def test_no_unlimited_credit():
    budget = SlipBudget(.1, 1, 1, 10)
    totals = np.zeros_like(budget.previous)
    totals[0, 0, 0] = 100
    budget.update(totals)
    assert budget.debt[0] == -1
    totals[0, 0, 0] += 2
    totals[0, 1, 0] += 2
    budget.update(totals)
    assert budget.required[0]


def test_snapshot_is_shared_and_keeps_widths_separate(device):
    tg = WaitFeedback(.5, 2, 1, 10, device)
    mtp = WaitFeedback(.5, 2, 4, 10, device)
    tg.bind(1)[:, 0] = 1
    tg.bind(0)
    mtp.bind(1)
    assert not tg.decide(1)
    torch.cuda.synchronize(device)
    assert not tg.decide(0)
    assert tg.decide(1)
    assert not mtp.decide(1)

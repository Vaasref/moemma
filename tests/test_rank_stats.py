"""Global expert ranks remain aligned with each provider's order and completion."""
import csv
from types import SimpleNamespace

import pytest
import torch

from moemma.runtime import partition_kernels as kernels
from moemma.runtime import softmax_kernels as softmax
from moemma.runtime.letter_kernels import advance, publish
from moemma.runtime.mass_matching import PLAN_WIDTH
from moemma.runtime.rank_stats import RankStats
from moemma.runtime.streams import _bind


@pytest.mark.parametrize("optional", [False, True])
def test_global_ranks_include_alternatives(device, optional):
    rows = 2
    logits = torch.zeros(rows, 512, device=device)
    bias = torch.arange(512, device=device, dtype=torch.float) / 1024
    sequence = torch.arange(511, 501, -1, device=device)
    top = sequence.repeat(rows, 1)
    bounds = torch.tensor([[0, 400, 10, 0], [400, 408, 4, -400]], device=device, dtype=torch.int)
    cache = torch.full((PLAN_WIDTH,), -1., device=device)
    cache[64+406] = 1
    plan = torch.zeros(rows, PLAN_WIDTH, device=device)
    ledger = torch.zeros(rows, 11, dtype=torch.double, device=device)
    report = torch.empty(30*rows, device=device, dtype=torch.int16)
    ids = torch.empty(40*rows, dtype=torch.long, device=device)
    weights = torch.empty_like(ids, dtype=torch.half)
    ranks = torch.full((rows, 10), -1, device=device, dtype=torch.int16)
    scores = torch.empty(rows, 32, device=device)
    mass = torch.empty(rows, 2, device=device)
    policy = (10, 0.) if optional else ()
    route = _bind(kernels.select, logits, bias, top, ledger, (), bounds, cache, report, plan,
                  (ids, ranks), weights, scores, mass, 2, rows, 32, True, 0., 0, policy, 20, grid=rows*2)
    route()
    assert ids[48:52].tolist() == [7, 5, 4, 3]
    assert ranks.tolist() == [[105, 107, 108, 109, 0, 0, 0, 0, 0, 0]] * rows


def test_compact_rank_positions(device):
    x = torch.linspace(4., -4., 512, device=device)
    top = torch.empty(10, device=device, dtype=torch.long)
    bounds = torch.tensor([[0, 4, 10, 0], [4, 512, 4, -4]], device=device, dtype=torch.int)
    cache = torch.full((PLAN_WIDTH,), -1., device=device)
    cache[64+6] = 0
    ids = torch.empty(40, device=device, dtype=torch.long)
    weights = torch.empty_like(ids, dtype=torch.half)
    mass = torch.empty(2, device=device)
    ranks = torch.full((10,), -1, device=device, dtype=torch.int16)
    route = _bind(kernels.exact_route, x, torch.zeros_like(x), top, bounds, cache, (ids, ranks),
                  weights, mass, 2, 1, True, 1.)
    route()
    assert ranks.tolist() == [5, 6, 8, 9, 10, 0, 0, 0, 0, 0]


def test_softmax_rank_ties_and_padding(device):
    x = torch.zeros(96, device=device)
    top = torch.empty(5, device=device, dtype=torch.long)
    bounds = torch.tensor([[0, 93, 5, 0], [93, 96, 5, -93]], device=device, dtype=torch.int)
    plan = torch.full((PLAN_WIDTH,), -1., device=device)
    ids = torch.empty(40, device=device, dtype=torch.long)
    ranks = torch.empty(5, device=device, dtype=torch.int16)
    weights = torch.empty_like(ids, dtype=torch.half)
    mass = torch.empty(2, device=device)
    softmax.choose[(2,)](x, top, bounds, plan, plan, plan, (ids, ranks), weights, mass, plan, plan,
                          96, 5, 2, 1, False, 32, 0., True, 5)
    assert ranks.tolist() == [94, 95, 96, 0, 0]
    bounds[1, 0] = 2
    softmax.distribute[(1,)](top, weights.clone(), bounds, plan, plan, plan,
                             (ids, ranks), weights, mass, 5, 2, 1, False)
    assert ranks.tolist() == [0, 0, 3, 4, 5]


@pytest.mark.parametrize("letterbox", [False, True])
@pytest.mark.parametrize("tracking", ["export", "feedback", "both"])
def test_completion_echo_and_histogram(device, tmp_path, letterbox, tracking):
    layer = SimpleNamespace(key="layer")
    owner = SimpleNamespace(layer=layer)
    batch = SimpleNamespace(k=10, rows=1, runtime=owner, device=device)
    spec = SimpleNamespace(device=SimpleNamespace(name="worker"))
    stats = RankStats(tmp_path / "ranks.csv")
    order, reply, counts = stats.allocate(batch, [(spec, None)])
    order[0, 0, :3] = torch.tensor([1, 21, 512], device=device)
    weights = torch.zeros(40, device=device, dtype=torch.half)
    weights[24] = weights[26] = 1.
    x = torch.zeros(512, device=device)
    top = torch.arange(10, device=device)
    ledger = torch.zeros(11, device=device)
    mass = torch.ones(2, device=device)
    remote = torch.ones(768, device=device)
    out = torch.ones_like(remote)
    flag = torch.zeros(1, device=device, dtype=torch.long)
    if letterbox:
        flag = torch.zeros(3, device=device, dtype=torch.uint64)
    budget = torch.zeros((2, 10), dtype=torch.int32, device=device)
    metadata = (order, reply, counts, weights)
    if tracking == "feedback":
        metadata = (order, weights, budget)
    if tracking == "both":
        metadata += (budget,)
    run = _bind(kernels.merge_rows, x, top, x, x, x, ledger, mass, mass, x, (remote,), (flag,),
                top, out, out, None, 1., 2, 2, 32, 0., False, False, False, 1, True, 768, 10, False,
                metadata)
    serial = (1 << 33)+3
    if letterbox:
        advance[(1,)](flag, serial)
        publish[(1,)](remote, mass, remote, flag, serial, .125, TRACK=True)
    else:
        flag.fill_(1)
    run(1)
    if tracking != "feedback":
        assert reply[0, 0, :3].tolist() == [1, 0, 512]
    order[0, 0, 0] = 4
    if letterbox:
        publish[(1,)](remote, mass, remote, flag, serial, .125, TRACK=True)
        advance[(1,)](flag, serial+1)
    run(2)
    if tracking != "export":
        assert budget[0].tolist() == [1, 0, 0, 1, 0, 0, 0, 0, 0, 0]
        assert budget[1].tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    if tracking == "feedback":
        return
    assert not reply.any()
    stats.write()
    with stats.path.open() as file:
        rows = list(csv.reader(file))
    assert rows[1:] == [
        ["TG", "layer", "worker", "1", "1", "1", "1", "1", "0", "0", "0"],
        ["TG", "layer", "worker", "1", "4", "1", "1", "0", "0", "1", "1"],
        ["TG", "layer", "worker", "1", "21", "2", "0", "0", "0", "0", "0"],
        ["TG", "layer", "worker", "1", "512", "2", "2", "1", "0", "1", "1"],
    ]


def test_prefill_skips_ignore_replicas_and_do_not_touch_decode(device):
    from moemma.runtime.rank_stats import prompt_counts

    original = torch.tensor([[2, 1, 3], [3, 0, 2]], device=device)
    selected = torch.tensor([[1, 2, 0], [1, 2, 0]], device=device)
    weights = torch.ones_like(original, dtype=torch.half)
    owners = torch.tensor([0, 1, 1, 1], device=device)
    cache = torch.full((68,), -1., device=device)
    cache[66] = 0
    counts = torch.zeros((4, 512), device=device, dtype=torch.long)
    prompt_counts[(2,)](original, selected, weights, owners, cache, counts, 3)
    assert counts[:, :3].tolist() == [[0, 1, 0], [0, 1, 0], [0, 1, 0], [1, 0, 1]]
    assert counts.sum() == 5


def test_mtp_and_prompt_have_independent_counters(tmp_path):
    stats = RankStats(tmp_path / "ranks.csv")
    runtime = SimpleNamespace(layer=SimpleNamespace(key="layer"))
    worker = SimpleNamespace(device=SimpleNamespace(name="gpu"))
    decode = SimpleNamespace(k=4, rows=1, runtime=runtime, device="cpu")
    verify = SimpleNamespace(k=4, rows=8, runtime=runtime, device="cpu")
    stats.allocate(decode, [(worker, None)])
    _, _, mtp = stats.allocate(verify, [(worker, None)])
    mtp[0, :3, 0] = torch.tensor([6, 5, 3])
    decode.prompt_counts[0, 3, 0] = 4
    stats.write()
    with stats.path.open() as file:
        pp, verify = csv.DictReader(file)
    assert (pp["phase"], pp["skipped"], pp["late"]) == ("PP", "4", "0")
    assert (verify["phase"], verify["skipped"], verify["late"]) == ("MTP", "0", "2")
    stats.reset()
    assert not mtp.any()
    assert not decode.prompt_counts.any()


@pytest.mark.parametrize("exact", [True, False])
def test_verification_counts_only_active_rows_at_their_own_ranks(device, exact):
    x = torch.zeros(2, 512, device=device)
    top = torch.arange(20, device=device)
    ledger = torch.zeros(22, device=device)
    mass = torch.tensor([[1., 1.], [1., 0.]], device=device)
    remote = torch.ones(2, 768, device=device)
    out = torch.ones_like(remote)
    flag = torch.ones(1, device=device, dtype=torch.long)
    ranks = torch.zeros(2, 10, device=device, dtype=torch.int16)
    ranks[:, 0] = 4
    ranks[0, 1] = 12
    weights = torch.ones(80, device=device, dtype=torch.half)
    reply = torch.full_like(ranks, -1)
    counts = torch.zeros(4, 512, device=device, dtype=torch.long)
    shares = torch.zeros_like(mass)
    budget = torch.zeros((2, 10), dtype=torch.int32, device=device)
    run = _bind(kernels.merge_rows, x, top, x, x, x, ledger, mass, shares, x, (remote,), (flag,),
                top, out, out, None, 1., 2, 2, 32, float(exact), False, exact, False, 2, not exact, 768, 10, False,
                (ranks, reply, counts, weights, budget), grid=2)
    run(1)
    total = budget.sum()
    assert total.item() == budget[0, 3].item() == 1
    assert counts[:, 3].tolist() == [2, 1, 1, 0]
    assert counts[:, 11].tolist() == [1, 1, 1, 0]
    assert not reply[1].any()
    assert reply[0, :2].tolist() == [4, 12]

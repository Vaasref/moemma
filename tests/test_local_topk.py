import pytest
import torch

pytest.importorskip("triton")
from moemma.runtime.local_topk import _merge, _select, extra_experts
from moemma.runtime.opportunistic import _bind


@pytest.mark.parametrize("haste,extra", [(1., 0), (.5, 5), (0., 10)])
@pytest.mark.parametrize("primary,peer,cpu", [(192, 128, 10), (42, 4, 0), (252, 256, 10)])
def test_full_primary_hit(device, haste, extra, primary, peer, cpu):
    assert extra_experts(haste) == extra
    logits = torch.linspace(2., -2., 512, device=device)
    bias = torch.full_like(logits, -2.)
    bias[primary-1] = 0.
    ledger = torch.zeros(11, device=device, dtype=torch.double)
    ids = torch.empty(44, device=device, dtype=torch.long)
    weights = torch.empty_like(ids, dtype=torch.half)
    plan = torch.empty(38, device=device)
    score = logits.sigmoid() + bias
    top = score.topk(10).indices
    assert (top < primary).all()
    select = _bind(_select, logits, bias, ledger, ids, weights, plan, primary, peer, cpu, extra, 10, 10, top, 0., False, grid=3)
    for debt in (0, 3):
        ledger[10] = debt
        select()
        for d, (start, end, offset, width, limit) in enumerate([
            (0, primary, 0, 20, min(20, 10+extra)),
            (primary, primary+peer, 24, 10, 10),
            (primary+peer, 512, 34, 10, cpu),
        ]):
            n = min(end-start, limit)
            picks = score[start:end].topk(n).indices + start
            assert torch.equal(ids[offset:offset+n], picks+(4 if d == 2 else 0))
            assert (ids[offset+n:offset+width] == -1).all()
            assert (weights[offset+n:offset+width] == 0).all()
            raw = logits[picks].sigmoid()
            torch.testing.assert_close(plan[d], raw.sum())
            torch.testing.assert_close(weights[offset:offset+n], (raw/raw.sum()).half())


def test_merge_epochs_and_deficit(device):
    def buf(size, dtype=torch.float):
        return torch.zeros(size, device=device, dtype=dtype)

    logits, bias = buf(512)-4, buf(512)
    logits[192:197] = 1.
    logits[320:325] = 2.
    top = logits.topk(10).indices
    plan, ledger, stats = buf(38), buf(11, torch.double), buf((2, 16))
    ids, weights = buf(44, torch.long), buf(44, torch.half)
    out, peer, cpu = buf(768)+1, buf(768)+2, buf(768)+3
    pf, cf = buf(1, torch.long)+1, buf(1, torch.int)+1
    select = _bind(_select, logits, bias, ledger, ids, weights, plan, 192, 128, 10, 0, 10, 10, top, 0., False, grid=3)
    merge = _bind(_merge, logits, top, plan, ledger, out, peer, cpu, pf, cf,
                  None, 2., 192, 128, stats, 0)
    select()
    merge(1)
    expected = 2*(plan[0]+2*plan[1]+3*plan[2])/plan[:3].sum()
    torch.testing.assert_close(out, expected.expand_as(out))
    assert stats[0, :5].tolist() == [10, 10, 10, 0, 0]
    assert ledger[10] == 0
    peer.fill_(float("nan"))
    cpu.fill_(float("nan"))
    out.fill_(1)
    merge(2)
    torch.testing.assert_close(out, torch.full_like(out, 2.))
    assert stats[1, :4].tolist() == [10, 0, 0, 1]
    assert stats[1, 4] > .05
    assert ledger[10] == 0
    select()
    assert plan[3] == 10


def test_mapped_cpu_sequence(device):
    # The worker sequence is shared across layers. The peer epoch is local.
    from moemma.runtime.local_topk import _merge_live

    def buf(size, dtype=torch.float):
        return torch.zeros(size, device=device, dtype=dtype)

    logits, top = buf(512), torch.arange(10, device=device)
    plan, ledger, stats = buf(38), buf(11, torch.double), buf((4, 16))
    plan[:6] = 10
    out, peer, cpu = buf(768), buf(768)+2, buf(768)+3
    pf, done = buf(1, torch.long)+7, buf(1, torch.long)+2**33+91
    args = (logits, top, plan, ledger, out, peer, cpu, pf, done, None, 1., 192, 128)
    merge = _bind(_merge, *args, stats, None)
    live = _bind(_merge_live, *args, None)
    for kernel in (merge, live):
        out.fill_(1)
        kernel(7, seq=2**33+91)
        torch.testing.assert_close(out, torch.full_like(out, 2.))
        out.fill_(1)
        kernel(8, seq=91)
        torch.testing.assert_close(out, torch.ones_like(out))
        out.fill_(1)
        kernel(8, seq=2**33+91)
        torch.testing.assert_close(out, torch.full_like(out, 2.))
    assert stats[:3, 1:3].tolist() == [[10, 10], [0, 0], [0, 10]]


def test_bind_requires_complete_signature():
    with pytest.raises(ValueError, match="Incomplete"):
        _bind(_merge, None)


def test_local_minimum_expands_to_cover_originals(device):
    logits = torch.full((512,), -8., device=device)
    top = torch.tensor([0, 192, 320, 1, 193, 321, 2, 194, 322, 3], device=device)
    logits[top] = torch.linspace(2., 1., 10, device=device)
    ledger = torch.zeros(11, device=device, dtype=torch.double)
    routes = torch.empty(44, device=device, dtype=torch.long)
    weights = torch.empty_like(routes, dtype=torch.half)
    plan = torch.empty(38, device=device)
    stats = torch.zeros((1, 16), device=device)
    select = _bind(_select, logits, torch.zeros_like(logits), ledger, routes, weights,
                   plan, 192, 128, 1, 0, 3, 2, top, 0., False, grid=3)
    select()
    for start, n, first, width in [(0, 4, 0, 20), (24, 3, 192, 10), (34, 3, 324, 10)]:
        assert routes[start:start+n].tolist() == list(range(first, first+n))
        assert (routes[start+n:start+width] == -1).all()
        assert (weights[start+n:start+width] == 0).all()
        floats = weights[start:start + n].float()
        floats_total = floats.sum()
        assert abs(floats_total.item()-1) < .001
    out = torch.ones(768, device=device)
    flag = torch.ones(1, device=device, dtype=torch.int)
    merge = _bind(_merge, logits, top, plan, ledger, out, out.clone(), out.clone(),
                  flag, flag, None, 1., 192, 128, stats, 0)
    merge(1)
    assert stats[0, :5].tolist() == [4, 3, 3, 0, 0]
    assert ledger[10] == 0


@pytest.mark.parametrize("precision", [.5, 1.])
def test_projection_and_late_results(device, precision):
    from moemma.runtime.local_topk import _project, _merge_projected_live

    logits = torch.linspace(-1., 1., 512, device=device)
    top = torch.tensor([1, 2, 3, 4, 201, 202, 321, 322, 323, 324], device=device)
    routes = torch.full((44,), -1, device=device, dtype=torch.long)
    weights = torch.zeros_like(routes, dtype=torch.half)
    plan = torch.zeros(64, device=device)
    selected = torch.tensor([1, 2, 5, 201, 204, 322], device=device)
    routes[:3] = selected[:3]
    routes[24:26] = selected[3:5]
    routes[34] = selected[5]+4
    project = _bind(_project, logits, top, routes, weights, plan, precision, 0)
    project()
    p = torch.zeros_like(logits)
    p[top] = logits[top].sigmoid()
    p /= p.sum()
    closest = p[selected]
    substitutes = torch.tensor([2,4], device=device)
    alt = logits[selected[substitutes]].sigmoid()
    closest[substitutes] = (1-closest.sum())*alt/alt.sum()
    raw = logits[selected].sigmoid()
    expected = torch.lerp(raw/raw.sum(), closest, precision)
    actual = torch.cat((weights[:3]*plan[38], weights[24:26]*plan[39], weights[34:35]*plan[40]))
    torch.testing.assert_close(actual.float(), expected, atol=.0005, rtol=0)
    # No native primary hits and both helpers late. The local raw mixture
    # must survive a zero projected share, without touching stale buffers.
    if precision == 1:
        top.copy_(torch.arange(200, 210, device=device))
        routes[24:34] = top
        routes[34] = -1
        weights[:3] = 1/3
        project()
        assert plan[38] == 0
        assert (weights[:3] > 0).all()
        out = torch.ones(768, device=device)
        stale = torch.full_like(out, float("nan"))
        flag = torch.zeros(1, device=device, dtype=torch.int)
        ledger = torch.zeros(11, device=device, dtype=torch.double)
        merge = _bind(_merge_projected_live, logits, top, plan, ledger, out, stale, stale,
                      flag, flag, None, 2., 192, 128, 0, 1)
        # With only remote planned hits, model the all-remote full coverage case.
        plan[38] = 0
        merge(1)
        torch.testing.assert_close(out, torch.full_like(out, 2.))

@pytest.mark.parametrize("start", [0, 192, 320])
def test_exact_weights_and_resident_burst(device, start):
    from moemma.runtime.local_topk import _global_top
    from exllamav3.ext import exllamav3_ext as ext
    logits = torch.zeros((1, 512), device=device)
    bias = torch.zeros(512, device=device)
    bias[start:start+12] = 2.
    logits[0, start:start+5] = torch.arange(5, device=device)
    ref = torch.empty((1, 10), device=device, dtype=torch.long)
    w = torch.empty_like(ref, dtype=torch.half)
    ext.routing_ds3_group(logits, bias, ref, w, 3.16, 0, 1, 1)
    ids, weights = torch.empty_like(ref), torch.empty_like(w)
    _global_top[(1,)](logits, bias, ids, weights, 3.16, num_warps=1)
    assert torch.equal(ids, ref)
    assert torch.equal(weights, w)
    ledger = torch.zeros(11, device=device, dtype=torch.double)
    routes = torch.empty(44, device=device, dtype=torch.long)
    coeff = torch.empty_like(routes, dtype=torch.half)
    plan = torch.empty(41, device=device)
    select_kernel = _bind(_select, logits, bias, ledger, routes, coeff, plan, 192, 128, 1, 10,
          10, 6, ids, 3.16, False, grid=3)
    select_kernel()
    offset = {0:0, 192:24, 320:34}[start]
    assert torch.equal(routes[offset:offset+10], ref[0]+(4 if start == 320 else 0))
    assert torch.equal(coeff[offset:offset+10], w[0])
    combined = torch.cat((coeff[:20], coeff[24:]))
    assert combined.count_nonzero() == 10


@pytest.mark.parametrize("cpu", [0, 1])
def test_mixed_global_and_local_weights(device, cpu):
    from moemma.runtime.local_topk import _global_top

    logits = torch.linspace(-3., 1., 512, device=device)
    bias = torch.zeros_like(logits)
    expected = torch.tensor([2, 67, 192, 302, 319, 320, 410, 430, 460, 511], device=device)
    bias[expected] = 2.
    top = torch.empty(10, device=device, dtype=torch.long)
    weights = torch.empty_like(top, dtype=torch.half)
    _global_top[(1,)](logits, bias, top, weights, 3.16, num_warps=1)
    assert torch.equal(top, expected.flip(0))
    ledger = torch.zeros(11, device=device, dtype=torch.double)
    routes = torch.empty(44, device=device, dtype=torch.long)
    coeff = torch.empty_like(routes, dtype=torch.half)
    plan = torch.empty(41, device=device)
    select_kernel = _bind(_select, logits, bias, ledger, routes, coeff, plan, 192, 128, cpu, 10,
          10, 6, top, 3.16 if cpu else 0., False, grid=3)
    select_kernel()
    assert plan[3:6].tolist() == [20, 6, 5 if cpu else 0]
    if not cpu:
        assert (routes[34:] == -1).all() and (coeff[34:] == 0).all()
        return
    actual = torch.zeros_like(logits, dtype=torch.half)
    actual[routes[:20]] = coeff[:20]
    actual[routes[24:30]] = coeff[24:30]
    actual[routes[34:39]-4] = coeff[34:39]
    target = torch.zeros_like(actual)
    target[top] = weights
    assert torch.equal(actual, target)


@pytest.mark.nogpu
@pytest.mark.parametrize("haste", [0., .1, .5, .9, 1.])
def test_wait_fraction_rotates(haste):
    from moemma.runtime.opportunistic import should_join

    totals = [0]*28
    for epoch in range(1, 101):
        count = 0
        for layer in range(28):
            if should_join(haste, layer, epoch):
                totals[layer] += 1
                count += 1
        assert abs(count - (1-haste)*28) < 1.
    for total in totals:
        assert abs(total - (1-haste)*100) <= 2.01


@pytest.mark.parametrize("p", [.5, 1.])
def test_reproject_missing_mass(device, p):
    from moemma.runtime.local_topk import _projection, _combine_live

    top = torch.tensor([0,1,2,3,200,201,202,203,320,321], device=device)
    logits = torch.zeros(512, device=device)
    from moemma.runtime.mass_matching import PLAN_WIDTH
    plan = torch.zeros(PLAN_WIDTH, device=device)
    ledger = torch.zeros(11, device=device, dtype=torch.double)
    routes = torch.full((44,), -1, device=device, dtype=torch.long)
    routes[:8] = torch.arange(8, device=device)
    routes[24:28] = top[4:8]
    routes[34:36] = top[8:]+4
    weights = torch.zeros_like(routes, dtype=torch.half)
    plan[:6] = torch.tensor([4.,2.,1.,8.,4.,2.], device=device)
    plan[14:38] = .25
    projection_kernel = _bind(_projection, logits, top, routes, weights, plan, p, 0, True)
    projection_kernel()
    assert (weights[:8] == 1).all()
    assert (plan[14:38] == .25).all()
    partials = torch.eye(20, 768, device=device)
    partials[8:] = float("nan")
    out = torch.empty(768, device=device)
    peer = torch.zeros_like(out)
    cpu = torch.zeros_like(out)
    pf = torch.zeros(1, device=device, dtype=torch.long)
    cf = torch.zeros(1, device=device, dtype=torch.int)
    merge = _bind(_combine_live, logits, top, plan, ledger, out, peer, cpu,
                  pf, cf, None, 1., 192, 128, 0, False, partials, p)
    for peer_ready, cpu_ready in [(False, False), (True, False), (False, True), (True, True)]:
        pf.fill_(int(peer_ready))
        cf.fill_(int(cpu_ready))
        peer.fill_(0. if peer_ready else float("nan"))
        cpu.fill_(0. if cpu_ready else float("nan"))
        peer[8] = cpu[9] = 1.
        out.zero_()
        out[:8] = 1.
        merge(1)
        expected = torch.zeros_like(out)
        helpers = 4*peer_ready + 2*cpu_ready
        share = (1-p)/(8+helpers) + p/10
        expected[:4] = share
        expected[4:8] = (1-p)/(8+helpers)
        if helpers == 0:
            expected[4:8] += p*.15
        else:
            expected[4:10-helpers] += p/10
        expected[8] = 4*share*peer_ready
        expected[9] = 2*share*cpu_ready
        torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("precision", [.5, 1.])
def test_deferred_mass_match(device, precision):
    from moemma.runtime.local_topk import _projection
    from moemma.runtime.mass_matching import PLAN_WIDTH

    top = torch.arange(10, device=device)
    logits = torch.full((512,), -80., device=device)
    primary = torch.tensor([.40, .30, .20, .10], device=device)
    logits[:4] = primary.logit()
    remote = torch.tensor([.05, .08, .03, .12], device=device)
    logits[10:14] = remote.logit()
    routes = torch.full((44,), -1, device=device, dtype=torch.long)
    routes[:7] = torch.tensor([0, 1, 3, 10, 11, 12, 13], device=device)
    routes[24] = 2
    weights = torch.zeros_like(routes, dtype=torch.half)
    plan = torch.zeros(PLAN_WIDTH, device=device)
    projection_kernel = _bind(_projection, logits, top, routes, weights, plan, precision, 0, True)
    projection_kernel()
    raw = torch.tensor([.40, .30, .10, .05, .08, .03, .12], device=device)
    late = torch.tensor([.40, .30, .10, 0., .08, 0., .12], device=device)
    ready = torch.tensor([.40, .30, .10, 0., 0., 0., 0.], device=device)
    torch.testing.assert_close(plan[43:50], torch.lerp(raw/1.08, late, precision))
    torch.testing.assert_close(plan[6:13], torch.lerp(raw/1.28, ready, precision))

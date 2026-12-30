from types import SimpleNamespace

import pytest

from moemma.runtime.prefill import limit_prefill, stream_threshold

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("budget,expected", [(0, 1), (2, 2), (5, 4), (9, 8), (20, 8)])
def test_stream_whole_experts(budget, expected):
    counts = [2, 8, 0, 4, 2, 1]
    threshold = stream_threshold(counts, 8, budget)
    assert threshold == expected
    terms = []
    for n in counts:
        if n < threshold:
            terms.append(n)
    assert sum(terms) <= budget


def test_restore_native_streaming_after_exception():
    state = {"stream_t": 8}

    def native(*args, **kwargs):
        assert state["stream_t"] == 2
        raise RuntimeError("interrupted")

    host = SimpleNamespace(begin_prefill=native, _ensure_stream_state=lambda dev: state)
    restore = limit_prefill(host, 1)
    with pytest.raises(RuntimeError, match="interrupted"):
        host.begin_prefill(0, SimpleNamespace(device=0, shape=(32, 768)), None, None,
                           precomputed_counts=(0, [2]*17))
    assert state["stream_t"] == 8
    restore()
    assert host.begin_prefill is native


def test_mass_and_replacement():
    import torch
    from moemma.runtime.prefill import prefill_choices

    raw = torch.tensor([[.8, .2, .4, .1, .9, .7, .3, .1]])
    top = torch.tensor([[0, 4, 5]])
    for p in (0., .5, 1.):
        ids, w = prefill_choices(raw, top, 4, 1., p, 2.)
        assert set(ids[0].tolist()) == {0, 1, 2}
        mass = raw[0, :3]/1.4
        closest = torch.tensor([1/3, 2/9, 4/9])
        expected = 2*torch.lerp(mass, closest, p)
        torch.testing.assert_close(w[0], expected[ids[0]].half(), atol=.001, rtol=0)
        ids, w = prefill_choices(raw, top, 4, .5, p, 2.)
        assert (ids >= 4).sum() == 1
        w_total = w.sum()
        assert w_total.item() == pytest.approx(2, abs=.002)
    ids, w = prefill_choices(raw, top, 4, 0., 1., 2.)
    assert set(ids[0].tolist()) == {0, 4, 5}
    torch.testing.assert_close(w, (raw.gather(1, ids)/2.4*2).half())


def test_primary_mass_fast_path_matches_general_router():
    import torch
    from moemma.runtime.prefill import prefill_choices, route_prefill

    g = torch.Generator()
    g.manual_seed(7)
    noise = torch.randn(32, 512, generator=g)
    cfg = SimpleNamespace(gate_tensor=noise.half(),
                          gate_tensor_f32=None, num_experts_per_tok=10, routed_scaling_factor=3.16)
    y_noise = torch.randn(64, 32, generator=g)
    y = y_noise.half()
    raw = (y.float() @ cfg.gate_tensor.float()).sigmoid()
    original = raw.topk(10).indices
    expected = prefill_choices(raw, original, 192, 1., 0., cfg.routed_scaling_factor)

    for _ in range(2):
        actual = route_prefill(len(y), cfg, y, None, 192, 1., 0.)
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], expected[1])


def test_prefill_uses_dynamic_residency():
    import torch
    from moemma.runtime.prefill import prefill_choices
    raw = torch.tensor([[.7,.3,.2,.9,.8,.6]])
    top = torch.tensor([[3,4]])
    mask = torch.tensor([True,True,False,False,True,False])
    for precision in (0., .5, 1.):
        ids, _ = prefill_choices(raw,top,2,1.,precision,1.,mask)
        assert ids.tolist() == [[4,0]]
        ids, _ = prefill_choices(raw,top,2,.5,precision,1.,mask)
        assert set(ids[0].tolist()) == {3,4}


@pytest.mark.parametrize("precision", [0., .25, .5, .75, 1.])
def test_precision_blends_completed_mixtures(precision):
    import torch
    from moemma.runtime.mass_matching import matched_weights

    scores = torch.tensor([[.40, .30, .10, .12, .08, .05, .03]])
    kept = torch.tensor([[True, True, True, False, False, False, False]])
    matched = torch.tensor([[.40, .30, .10, .12, .08, 0., 0.]])
    expected = torch.lerp(scores/1.08, matched, precision)
    actual = matched_weights(scores, kept, torch.ones(1,1), precision)
    torch.testing.assert_close(actual, expected)


def test_matching_caps_the_last_weight_and_preserves_survivors():
    import torch
    from moemma.runtime.mass_matching import matched_weights

    scores = torch.tensor([[.3,.5,.13,.14],[.3,.5,.0,.0],[.4,.6,.2,.1]])
    kept = torch.tensor([[True, True, False, False]]*3)
    expected = torch.tensor([[.3,.5,.06,.14],[.375,.625,0.,0.],[.4,.6,0.,0.]])
    actual = matched_weights(scores, kept, torch.ones(3,1), 1.)
    torch.testing.assert_close(actual, expected)

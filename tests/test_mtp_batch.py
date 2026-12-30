from types import SimpleNamespace

import pytest
import torch

from moemma.runtime.mtp import Verification
from moemma.runtime.streams import _bind
from moemma.runtime import local_topk
from moemma.runtime.preloading import _predict_batch


def make_batch(device, n, precision, cached=False, local=True):
    cfg = SimpleNamespace(routed_scaling_factor=1., e_score_correction_bias=None)
    out = torch.empty((2*n, 768), device=device)
    layer = SimpleNamespace(device=device, _split_spares=4, routing_cfg=cfg,
                            experts_cfg=SimpleNamespace(out_bszn=out))
    layer.bc = SimpleNamespace(bind_verification=lambda ids, rows: None)
    layer._split_map = torch.arange(512, device=device)
    layer._split_map[192:] += 4
    peer = SimpleNamespace(verify_rows=n, flag=torch.zeros(1, device=device, dtype=torch.long),
                           verify_out=torch.empty((n, 768), device=device))
    runtime = SimpleNamespace(layer=layer, peer=peer, streams=SimpleNamespace(verification_ledger=None),
                              cache=cached, replica=None, bias=torch.zeros(512, device=device),
                              local_topk=local, haste=.5, cpu_n=2, primary=192, peer_count=128,
                              precision=precision, split=196)
    batch = Verification(runtime, (10, 6))
    batch.ledger.zero_()
    batch.logits.normal_()
    batch.plans.fill_(-1)
    batch.plans[:, 41] = .15
    batch.plans[:, 64+350] = 2
    batch.rank()
    expected = torch.empty_like(batch.top)
    weights = torch.empty_like(batch.defaults)
    local_topk._rank_top[(n,)](batch.logits, batch.bias, expected, weights, 1., None, 0, num_warps=1)
    assert torch.equal(batch.top, expected)
    if not local:
        assert torch.equal(batch.defaults, weights)
    return batch


@pytest.mark.parametrize("n,p,cached", [(2,0.,False), (4,.5,True), (8,1.,False)])
def test_batched_policy_matches_single_rows(device, n, p, cached):
    b = make_batch(device, n, p, cached)
    b.ledger[:, 10] = torch.arange(n, device=device)
    b.select()
    b.pack()
    b.out.fill_(1)
    b.runtime.peer.verify_out.fill_(1e5)
    b.cpu_out.fill_(1e5)
    b.cpu_flag.fill_(9)
    b.runtime.peer.flag.fill_(9)
    for i in range(n):
        ids = torch.empty(44, device=device, dtype=torch.long)
        weights = torch.empty_like(ids, dtype=torch.half)
        plan = b.plans[i].clone()
        select_kernel = _bind(local_topk._select, b.logits[i], b.bias, b.ledger[i], ids, weights, plan, 192, 128,
              2, 5, 10, 6, b.top[i], 0., b.spares, grid=3)
        select_kernel()
        if p:
            project_kernel = _bind(local_topk._project, b.logits[i], b.top[i], ids, weights, plan, p, b.spares)
            project_kernel()
        assert torch.equal(ids[:20], b.ids[i])
        assert torch.equal(ids[24:34], b.peer_ids[i])
        assert torch.equal(ids[34:], b.cpu_ids[i])
        torch.testing.assert_close(weights[:20], b.weights[i])
        torch.testing.assert_close(weights[24:34], b.peer_weights[i])
        torch.testing.assert_close(weights[34:], b.cpu_weights[i])
    b.merge(10)
    torch.testing.assert_close(b.out[:n], torch.ones_like(b.out[:n]))
    b.out.fill_(1)
    b.merge(9)
    assert (b.out[:n] > 1).all()


def test_batched_global_merge(device):
    b = make_batch(device, 8, None, local=False)
    b.select()
    b.out.fill_(1)
    b.cpu_out.zero_()
    b.runtime.peer.verify_out.zero_()
    b.merge(1)
    assert (b.out[::2] >= 1).all()
    assert (b.ledger[:, 9] == 1).all()


def test_prediction_uses_consensus_within_each_row(device):
    source = torch.arange(80, device=device)
    votes = torch.full((2,512), -1, device=device, dtype=torch.int32)
    votes[0, ::10] = 200
    votes[0, 71:74] = 202
    plan = torch.full((606,), -1., device=device)
    request = torch.zeros(9, device=device, dtype=torch.int32)
    predict_batch_kernel = _bind(_predict_batch, source, source, votes, plan, request, 192, 3, 8)
    predict_batch_kernel()
    assert request[0].item() == 10


def test_post_load_collects_each_draft_once(device):
    from moemma.runtime.layer_cache import LayerCache, CachePool, Timeouts
    from unittest.mock import Mock
    layer = object.__new__(LayerCache)
    layer.pool = CachePool()
    layer.policy = Timeouts(144,48)
    layer.policy.visit = Mock(return_value=[])
    layer.free = ([], [])
    layer.staging, layer.filling = [48], {}
    layer.batch_report = torch.empty(120, device=device)
    plans = torch.full((4,608), -1., device=device)
    plans[:, 576] = torch.arange(144,148, device=device)
    plans[:, 596] = torch.arange(220,224, device=device)+1024
    layer.finish_batch(plans)
    torch.cuda.synchronize(device)
    layer.pool.poll()
    used, demand = layer.policy.visit.call_args.args[:2]
    assert used == {144,145,146,147}
    assert demand == [220,221,222,223]
    assert layer.pool.counters["visits"] == 1


def test_mtp_projects_each_row_after_peer_deadline(device):
    fixture = make_batch(device, 8, 1.)
    r = fixture.runtime
    r.cpu_n = 0
    r.peer_count = 320
    r.partials = torch.empty((8, 20, 768), device=device)
    batch = Verification(r, (10, 6))
    batch.ledger.zero_()
    batch.logits.zero_()
    batch.top[:, :5] = torch.arange(5, device=device)
    batch.top[:, 5:] = torch.arange(200, 205, device=device)
    batch.logits.scatter_(1, batch.top, 2.)
    batch.select()
    batch.pack()
    assert (batch.weights[:, :15] == 1.).all()
    assert (batch.weights[:, 15:] == 0.).all()
    values = torch.arange(1, 9, device=device, dtype=torch.float)
    r.partials[:, :5].zero_()
    r.partials[:, 5:15] = values[:, None, None]
    r.partials[:, 15:] = float("nan")
    batch.out[:8] = 10*values[:, None]
    r.peer.verify_out.fill_(float("nan"))
    batch.merge(1)
    expected = values[:, None].expand(8, 768)/2
    torch.testing.assert_close(batch.out[:8], expected)
    r.peer.verify_out.fill_(2.)
    r.peer.flag.fill_(2)
    batch.out[:8] = 10*values[:, None]
    batch.merge(2)
    torch.testing.assert_close(batch.out[:8], torch.ones_like(expected))

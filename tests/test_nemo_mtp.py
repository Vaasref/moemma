"""Batched H0P1 ranking and disjoint expert ownership for NemoChonk."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from moemma.runtime.worker_packet import _send_verify
from moemma.runtime.prefill import route_prefill


@pytest.mark.parametrize("rows", [2, 4, 8])
def test_mtp_dispatch(device, rows):
    from exllamav3.ext import exllamav3_ext as ext
    g = torch.Generator()
    g.manual_seed(7)
    noise = torch.randn(32, 512, generator=g)
    noise_halves = noise.half()
    cfg = SimpleNamespace(gate_tensor=noise_halves.to(device),
                          gate_tensor_f32=None, routed_scaling_factor=1.)
    y_noise = torch.randn(rows, 32, generator=g)
    y_noise_halves = y_noise.half()
    y = y_noise_halves.to(device)
    bias_noise = torch.randn(512, generator=g)
    bias = bias_noise.to(device)
    ids, weights = route_prefill(rows, cfg, y, bias, 192, 0., 1.)
    ref, w = torch.empty_like(ids), torch.empty_like(weights)
    ext.routing_ds3_group(y.float() @ cfg.gate_tensor_f32, bias, ref, w, 1., 0, 1, 1)
    assert torch.equal(ids, ref)
    torch.testing.assert_close(weights, w, atol=1e-4, rtol=0)
    # Force boundary IDs and an empty peer row after a full one.
    ids[0] = torch.arange(192, 202, device=device)
    ids[1] = torch.arange(320, 330, device=device)
    if rows > 2:
        ids[2, :4] = torch.tensor([191, 192, 319, 320], device=device)
    ref = ids.clone()
    x_noise = torch.randn(rows, 768, generator=g)
    x_noise_halves = x_noise.half()
    x = x_noise_halves.to(device)
    dst = []
    for t in (x, ids, weights):
        dst.append(torch.empty_like(t))
    _send_verify[(rows,)](x, ids, weights, *dst, 192, 320, num_warps=4)
    assert torch.equal(x, dst[0]) and torch.equal(ref, dst[1]) and torch.equal(weights, dst[2])
    main = (ids >= 0) & (ids < 196)
    peer = (dst[1] >= 192) & (dst[1] < 320)
    cpu = ids >= 196
    assert (main.int()+peer.int()+cpu.int() == 1).all()
    assert torch.equal(ids[main], ref[main])
    assert torch.equal(ids[cpu]-196, ref[cpu]-192)
    assert (ids[peer] == -1).all()


@pytest.mark.parametrize("rows", [2, 4, 8])
def test_mtp_post_load_dispatch(device, rows):
    from moemma.runtime.local_topk import _rank_top
    logits = torch.full((rows,512), -10., device=device)
    top = [320,144,272,511,319,143,145,192,273,0]
    logits[:,top] = torch.tensor([4.,3.,1.,0.,-.5,-1.,-1.5,-2.,-3.,-4.], device=device)
    plan = torch.full((596+10*rows,), -1., device=device)
    plan[41] = .15
    # Active copies spanning the two peer intervals and CPU tail.
    plan[64+144], plan[64+272], plan[64+511] = 51,0,9
    bias = torch.zeros(512, device=device)
    ids = torch.empty((rows,10),device=device,dtype=torch.long)
    weights = torch.empty_like(ids,dtype=torch.half)
    _rank_top[(rows,)](logits,bias,ids,weights,1.,plan,144,num_warps=1)
    report = plan[596:].view(rows,10)
    assert report.tolist() == [[2048+320,512+144,512+272,512+511,319,-1,145,192,273,-1]]*rows
    x = torch.zeros((rows,768),device=device,dtype=torch.half)
    dst = []
    for t in (x, ids, weights):
        dst.append(torch.empty_like(t))
    _send_verify[(rows,)](x,ids,weights,*dst,144,320,52,num_warps=4)
    assert ids.tolist() == [[372,195,144,153,-1,143,-1,-1,-1,0]]*rows
    assert dst[1].tolist() == [[320,-197,-146,-155,319,143,145,192,273,0]]*rows
    raw = logits[:,top].sigmoid()
    torch.testing.assert_close(weights,(raw/raw.sum(1,keepdim=True)).half(),atol=1.e-4,rtol=0.)
    assert torch.equal(weights,dst[2])


def test_prefill_reports_only_tail_without_remapping(device):
    from moemma.runtime.local_topk import _rank_top
    logits = torch.full((32,512), -10., device=device)
    logits[:,144] = 4.
    logits[-8:,320] = 3.
    bias = torch.zeros(512, device=device)
    plan = torch.full((676,), -1., device=device)
    plan[41], plan[64+144] = .15, 51
    ids = torch.empty((32,10),device=device,dtype=torch.long)
    weights = torch.empty_like(ids,dtype=torch.half)
    ref, w = torch.empty_like(ids),torch.empty_like(weights)
    _rank_top[(32,)](logits,bias,ref,w,1.,None,0,num_warps=1)
    _rank_top[(32,)](logits,bias,ids,weights,1.,plan,144,True,num_warps=1)
    assert torch.equal(ids,ref) and torch.equal(weights,w)
    grid = plan[596:].view(8, 10)
    assert grid[:,:2].tolist()==[[512+144,2048+320]]*8


def test_full_gpu_prefill_ownership(device):
    rows = 17
    ids = torch.tensor([[0, 255, 256, 279, 280, 281, 282, 283, 284, 511]]*rows, device=device)
    x = torch.zeros((rows, 768), device=device, dtype=torch.half)
    weights = torch.ones_like(ids, dtype=torch.half)
    peer = torch.empty_like(ids)
    original = ids.clone()
    _send_verify[(rows,)](x, ids, weights, torch.empty_like(x), peer, torch.empty_like(weights),
                           280, 512, num_warps=4)
    assert torch.equal(peer, original)
    assert torch.equal(ids >= 0, peer < 280)
    assert torch.equal(ids[:, :4], original[:, :4])


@pytest.mark.parametrize("width,k", [(768, 10), (2048, 8)])
def test_resident_prefill_packet(device, width, k):
    from moemma.runtime.worker_packet import send_prefill

    rows = 17
    x = torch.randn((rows, width), device=device, dtype=torch.half)
    weights = torch.randn((rows, k), device=device, dtype=torch.half)
    original = torch.arange(k, device=device)
    ids = original.repeat(rows, 1)
    mapping = torch.full((k,), -1, device=device, dtype=torch.long)
    mapping[:2] = original[:2]
    mapping[4] = 3
    packet = torch.empty_like(x)
    picks = torch.empty_like(ids)
    coeff = torch.empty_like(weights)
    send_prefill[(rows,)](x, ids, weights, packet, picks, coeff, width, k, mapping, 2, 6)
    expected = torch.full_like(ids, -1)
    expected[:, 2:4] = ids[:, 2:4]
    expected[:, 5] = 5
    assert torch.equal(picks, expected)
    assert torch.equal(ids, original.repeat(rows, 1))
    assert torch.equal(packet, x)
    assert torch.equal(coeff, weights)


def test_cpu_prompt_uses_arena_offsets_and_skips_replicas(device):
    from unittest.mock import Mock
    from moemma.workers.cpu.executor import Bank

    spec = SimpleNamespace(count=4, pp_cpu_budget=None)
    layer = SimpleNamespace(cpu_layer_idx=7, _split_spares=6)
    streams = SimpleNamespace(worker=torch.cuda.Stream(device=device))
    host = Mock()
    runtime = SimpleNamespace(layer=layer, split=10, streams=streams, host=host)
    bank = Bank(spec)
    submit = bank.bind_prefill(runtime, 6, 4)
    sequence = torch.arange(12, device=device)
    ids = sequence.reshape(2, 6)
    weights = torch.ones_like(ids, dtype=torch.half)
    y = torch.zeros(2, 8, device=device, dtype=torch.half)
    mapping = torch.full((12,), -1, device=device, dtype=torch.long)
    mapping[7] = 5
    host.submit.return_value = y.float()
    pending = submit(y, ids, weights, mapping)
    pending.collect()
    index, _, picks, _ = host.submit.call_args.args
    assert index == 7
    assert picks.tolist() == [[-1]*6, [2, -1, 4, 5, -1, -1]]
    spec.pp_cpu_budget = 1
    assert bank.bind_prefill(runtime, 6, 4) is None

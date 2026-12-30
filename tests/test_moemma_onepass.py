import pytest
import torch

pytest.importorskip("triton")
from moemma.runtime.onepass import _batch, _merge
from moemma.runtime.opportunistic import _bind


def test_peer_packet(device):
    from moemma.runtime.worker_packet import _packet, _send

    packet = _packet(device)
    for offset in (0, 13):
        src = []
        for t in packet:
            indices = torch.arange(t.numel(), device=device)
            shaped_indices = indices.reshape_as(t)
            src.append(shaped_indices.to(t.dtype) + offset)
        _send[(1,)](*src, *packet, num_warps=4)
        for actual, expected in zip(packet, src):
            assert torch.equal(actual, expected)


@pytest.mark.parametrize("split,peer,budget", [(256,192,1),(256,192,0),(256,0,1),(128,0,2),(196,128,2),(132,96,3),(100,64,4)])
@pytest.mark.parametrize("flag_type", [torch.int, torch.long])
def test_onepass(device, split, peer, budget, flag_type):
    def buf(n, dtype=torch.float):
        return torch.zeros(n, device=device, dtype=dtype)

    mapping = torch.arange(512, device=device)
    mapping[split-4:] += 4
    start = split - 4
    if peer:
        end = start + peer
        top = torch.tensor([start-1,start,end,7,end-1,end+1,4,end+2,20,end+3], device=device)
    else:
        top = torch.tensor([1,252,444,7,443,445,4,9,20,33], device=device)
    logits = torch.linspace(-1.,1.,512,device=device)
    scores = logits[top].sigmoid()
    defaults = (scores / scores.sum() * 3.16).half()
    plan, ledger, stats = buf(65), buf(11,torch.double), buf((4,16))
    ids, w = buf((2,20),torch.long), buf((2,20),torch.half)
    out, po, co = buf((2,768)), buf(768)+2, buf(768)+3
    pf, cf = buf(1,flag_type), buf(1,torch.int)
    batch = _bind(_batch,logits,top,defaults,mapping,ledger,ids,w,plan,split,peer,budget)
    merge = _bind(_merge,logits,top,defaults,plan,ledger,stats,out,po,co,pf,cf,None)
    expected = 1
    for step in range(4):
        epoch = step + 1
        batch()
        local = top < split-4
        helper = ~local & (top < split-4+peer)
        worker = ~local & ~helper
        worker_integers = worker.int()
        worker &= worker_integers.cumsum(0) <= budget
        assert torch.equal(plan[32:42] == 1, helper)
        assert torch.equal(plan[32:42] == 2, worker)
        assert torch.equal(ids[0,:10],torch.where(local|worker,mapping[top],-1))
        n = min(expected,20-int((local|helper|worker).sum()))
        matches = []
        for i in reversed(range(split - 4)):
            if i not in top.tolist():
                matches.append(i)
        assert ids[1,:n].tolist() == matches[:n]
        assert (ids[1,n:] == -1).all()
        assert torch.equal(w[0,:10],defaults)
        floats = w[1].float()
        assert abs(float(floats.sum())-1.) < .001
        if peer and step == 1:
            pf.fill_(epoch)
        if budget and step == 2:
            cf.fill_(epoch)
        missing = ~(local | (helper & (step == 1)) | (worker & (step == 2)))
        out[0].fill_(1.)
        out[1].fill_(5.)
        merge(epoch)
        reference = 1 + 2*(step == 1 and bool(peer)) + 3*(step == 2 and bool(budget))
        floats_values = defaults[missing].float()
        reference += 5*float(floats_values.sum())
        torch.testing.assert_close(out[0],torch.full_like(out[0],reference))
        assert stats[step,10] == expected and stats[step,3] == n
        expected = int(stats[step,11])
        assert 1 <= expected <= 20
    assert stats[0,11] > 1


@pytest.mark.parametrize("interactive", [False, True])
def test_one_batch_per_layer(device, interactive):
    from types import SimpleNamespace
    from moemma.runtime.opportunistic import attach, Streams

    indices = torch.arange(10, device=device)
    cfg = SimpleNamespace(n_group=1,
        selected_experts_bsz1=indices.view(1,10),
        routing_weights_bsz1=torch.full((1,10),.316,device=device,dtype=torch.half),
        router_logits_f32_bsz1=torch.zeros(1,512,device=device))
    scratch = torch.empty(2,768,device=device)
    calls = []

    def expert_batch(x, ids, w, *_):
        calls.append(ids.shape)
        assert x.shape == (2,768) and torch.equal(x[0],x[1])
        scratch[0].fill_(3)
        scratch[1].fill_(9)

    mapping = torch.arange(512,device=device)
    mapping[252:] += 4
    m = SimpleNamespace(cpu_split_first=256,device=device,router_type="ds3",routing_cfg=cfg,
        num_experts=512,num_experts_per_tok=10,_split_spares=4,expert_size=768,
        bc=SimpleNamespace(run_bszN=expert_batch),bc_sh_exp=False,routing_fn=lambda *args:None,
        cpu_split_submit=None,cpu_split_combine=None,cpu_host=None,_split_map=mapping,
        experts_cfg=SimpleNamespace(out_bszn=scratch))
    ledger = torch.zeros(11,device=device,dtype=torch.double)
    stats = None if interactive else torch.zeros(2,16,device=device)
    if interactive:
        cfg.router_logits_f32_bsz1 = None
    attach(m,ledger,stats,Streams(device),0,onepass=True)
    if interactive:
        cfg.router_logits_f32_bsz1.zero_()
        ledger[9] = 1000000
    y = torch.zeros((1,768),device=device,dtype=torch.half)
    for _ in range(2):
        ids,w = m.routing_fn(1,cfg,y,{"recurrent_history":False})
        partial,pending = m.cpu_split_submit(y,1,ids,w)
        m.bc.run_bszN(y,ids,w,False)
        out = m.cpu_split_combine(scratch[:1],partial,pending,(1,768))
        assert (out == 3).all()
    assert calls == [(2,20),(2,20)]
    if interactive:
        assert ledger[9] == 1000002
    else:
        assert ledger[9] == 2 and stats[1,10] == stats[0,11] == 1


def test_completed_empty_worker_ignores_stale_vector(device):
    # The handoff leaves the slot's old contents in place on an empty job.
    # A current completion alone must never expose those bytes.
    mapping = torch.arange(512, device=device)
    mapping[252:] += 4
    top = torch.arange(10, device=device)
    scores = torch.zeros(512, device=device)
    defaults = torch.full((10,), .316, device=device, dtype=torch.half)
    ledger = torch.zeros(11, device=device, dtype=torch.double)
    stats = torch.zeros(16, device=device)
    plan = torch.empty(65, device=device)
    ids = torch.empty((2,20), device=device, dtype=torch.long)
    weights = torch.empty_like(ids, dtype=torch.half)
    _batch[(1,)](scores,top,defaults,mapping,ledger,ids,weights,plan,256,0,1,num_warps=1)
    assert (ids[0] < 256).all()
    pf = torch.zeros(1, device=device, dtype=torch.int)
    cf = torch.full_like(pf, 93)
    out = torch.ones((2,768), device=device)
    stale = torch.full_like(out[0], float("nan"))
    _merge[(1,)](scores,top,defaults,plan,ledger,stats,out,stale,stale,pf,cf,93,num_warps=1)
    assert (out[0] == 1).all()
    assert stats[1] == stats[6] == 0

import pytest
import torch

pytest.importorskip("triton")
from moemma.runtime.opportunistic import _dispatch, _prepare, _choose, _finish, _publish


@pytest.mark.parametrize("p,c", [(0,0), (1,1), (2,1), (1,2), (2,2)])
def test_opportunistic(device, p, c):
    def buf(n, dtype=torch.float):
        return torch.zeros(n, device=device, dtype=dtype)
    top = torch.tensor([1, 252, 444, 7, 443, 445, 4, 9, 20, 33], device=device)
    mapping = torch.arange(512, device=device)
    mapping[252:] += 4
    early = torch.empty_like(top)
    _dispatch[(1,)](top,mapping,early,256,448,2,num_warps=1)
    assert early.tolist() == [1,-1,448,7,-1,449,4,9,20,33]
    logits, plan, cand = buf(512), buf(125), buf(32,torch.long)
    _prepare[(1,)](logits,top,mapping,early,cand,plan,256,192,num_warps=1)
    assert cand[:5].tolist() == [0,2,3,5,6]
    ledger, stats = buf(10,torch.double), buf(16)
    pf, cf = buf(1,torch.int), buf(1,torch.int)
    ids, w = buf(20,torch.long), buf(20,torch.half)
    for flag, when in [(pf,p),(cf,c)]:
        _publish[(1,)](flag, 4 if when == 1 else 3, num_warps=1)
    _choose[(1,)](plan,cand,ledger,pf,cf,4,ids,w,num_warps=1)
    for flag, when in [(pf,p),(cf,c)]:
        if when == 2:
            _publish[(1,)](flag,4,num_warps=1)
    out = buf(768)+5
    _finish[(1,)](plan,ledger,stats,out,buf(768)+1,buf(768)+2,buf(768)+3,pf,cf,4,
                  buf(10,torch.half)+.1,num_warps=1)
    expected = 1+2*bool(p)+3*bool(c)+5*(.2*(not p)+.2*(not c))
    torch.testing.assert_close(out,torch.full_like(out,expected),atol=.001,rtol=0)
    assert stats[1] == 2*bool(c) and stats[2] == 2*bool(p)
    assert stats[10] == 2*(p == 1) and stats[11] == 2*(c == 1)
    assert stats[4] < .05


@pytest.mark.parametrize("reserve", [False, True])
def test_saturated_late_helper(device, reserve):
    # All originals live on the helper. By the time it completes, 20
    # low-scoring alternatives would use the entire cap without reservations.
    from moemma.runtime.opportunistic import _bind

    top = torch.arange(252,262,device=device)
    mapping = torch.arange(512, device=device)
    mapping[252:] += 4
    early = torch.full_like(top,-1)
    logits = torch.full((512,),-10., device=device)
    logits[top] = 5.
    plan = torch.empty(125,device=device)
    cand = torch.empty(32,device=device,dtype=torch.long)
    _prepare[(1,)](logits,top,mapping,early,cand,plan,256,192,num_warps=1)
    pf, cf = torch.zeros((2,1),device=device,dtype=torch.int)
    ledger = torch.zeros(10,device=device,dtype=torch.double)
    stats = torch.zeros(16,device=device)
    ids = torch.empty(20,device=device,dtype=torch.long)
    w = torch.empty_like(ids,dtype=torch.half)
    choose = _bind(_choose,plan,cand,ledger,pf,cf,None,ids,w,reserve)
    choose(17)
    count = 10 if reserve else 20
    assert len(set(ids[ids >= 0].tolist())) == count and (ids < 252).all()
    _publish[(1,)](pf,17,num_warps=1)
    out = torch.ones(768,device=device)
    zeros = torch.zeros_like(out)
    poison = torch.full_like(out,float("nan"))
    defaults = torch.full((10,),.316,device=device,dtype=torch.half)
    helper = torch.full_like(out,7.) if reserve else poison
    _finish[(1,)](plan,ledger,stats,out,zeros,helper,poison,pf,cf,17,defaults,num_warps=1)
    if reserve:
        torch.testing.assert_close(out, helper)
        assert stats[2] == 10 and stats[3] == 10 and stats[4] == 0
        return
    defaults_floats = defaults.float()
    defaults_floats_total = defaults_floats.sum()
    torch.testing.assert_close(out, torch.full_like(out,defaults_floats_total.item()))
    assert stats[2] == 0 and stats[3] == 20 and stats[4] > .99


def test_mass_bank_changes_next_layer(device):
    top = torch.arange(10,device=device)
    mapping = torch.arange(512,device=device)
    mapping[0] = 300
    logits = torch.zeros(512,device=device)
    early = mapping[:10].clone()
    early[0] = -1
    plan = torch.empty(125,device=device)
    cand = torch.empty(32,device=device,dtype=torch.long)
    _prepare[(1,)](logits,top,mapping,early,cand,plan,256,0,num_warps=1)
    flag = torch.zeros(1,device=device,dtype=torch.int)
    ledger = torch.zeros(10,device=device,dtype=torch.double)
    ids = torch.empty(20,device=device,dtype=torch.long)
    w = torch.empty_like(ids,dtype=torch.half)
    for debt, n in [(0.,1),(.15,3)]:
        ledger[8] = debt*plan[120]
        _choose[(1,)](plan,cand,ledger,flag,flag,2,ids,w,num_warps=1)
        assert int((ids >= 0).sum()) == n

"""Check the same routing and arrival logic for different provider counts."""
import pytest
import torch
import triton

from moemma.runtime import partition_kernels as kernels
from moemma.runtime.local_topk import _global_top
from moemma.runtime.streams import _bind
from moemma.runtime.mass_matching import PLAN_WIDTH


@pytest.mark.parametrize("workers,rows", [(1,1),(3,1),(5,4)])
@pytest.mark.parametrize("p,exact,defer", [(0.,False,False),(1.,True,False),(.5,False,True),(1.,False,True),(.5,False,False)])
def test_partitions(device, workers, rows, p, exact, defer):
    n = workers+1
    width = triton.next_power_of_2((n+1)*10)
    logits = torch.zeros(rows,512,device=device)
    picks = torch.tensor([0,1,2,3,200,201,320,321,504,505],device=device)
    top = picks.repeat(rows,1)
    bias = torch.zeros(512,device=device)
    bias[top[0]] = 1.
    ledger = torch.zeros(rows,11,device=device,dtype=torch.double)
    routes = torch.full((rows*(24+workers*16),),-1,device=device,dtype=torch.long)
    weights = torch.zeros_like(routes,dtype=torch.half)
    plan = torch.full((rows,PLAN_WIDTH),-1.,device=device)
    scores = torch.zeros(rows,width,device=device)
    mass = torch.zeros(rows,n,device=device)
    shares = torch.zeros_like(mass)
    layout = []
    owners = torch.empty(512,device=device,dtype=torch.int)
    for i in range(n):
        start, end = 512*i//n, 512*(i+1)//n
        owners[start:end] = i
        layout.append((start,end,10 if i == 0 else 1,-start))
    spec = tuple(layout) if rows == 1 else ()
    bounds = torch.tensor(layout, device=device, dtype=torch.int32)
    report = torch.full((30*rows,), -9, device=device, dtype=torch.int16)
    mapping = torch.full((576,), -1., device=device)
    mapping[41] = .15
    select_kernel = _bind(kernels.select,logits,bias,top,ledger,spec,bounds,mapping,report,plan,routes,weights,scores,mass,
          n,rows,width,True,1. if exact else 0.,bool(p and not exact),(),20,grid=n*rows)
    select_kernel()
    if p and not exact:
        project_kernel = _bind(kernels.project,logits,top,weights,scores,shares,n,rows,width,p,defer,grid=rows)
        project_kernel()
        if p == 1 and defer:
            reference = weights.clone()
            fused = _bind(kernels.select,logits,bias,top,ledger,spec,bounds,mapping,report,plan,
                          routes,weights,scores,mass,n,rows,width,True,0.,2,(),20,grid=n*rows)
            fused()
            torch.testing.assert_close(weights, reference)
    results = torch.ones(n,rows,768,device=device)
    flags = torch.ones(n,dtype=torch.long,device=device)
    outputs = []
    words = []
    for i in range(n):
        outputs.append(results[i])
        words.append(flags[i:])
        start,end,_,shift = layout[i]
        expert_ids = top[0].tolist()
        for expert in expert_ids:
            if start <= expert < end:
                base = 0 if i == 0 else (24+(i-1)*16)*rows
                assert expert+shift in routes[base:base+10]
        if exact:
            results[i].fill_(int(((top[0]>=start)&(top[0]<end)).sum())/10)
    out = torch.empty(rows,768,device=device)
    partials = torch.ones(rows,20,768,device=device)
    finish = _bind(kernels.merge,logits,top,plan,mapping,report,ledger,mass,shares,scores,
                   tuple(outputs[1:]),tuple(words[1:]),
                   owners,out,partials,None,1.,n,triton.next_power_of_2(n),width,p,defer,exact,True,rows,False,grid=rows,warps=4 if defer else 1)
    for state in range(1<<workers):
        if exact and state != (1<<workers)-1:
            continue
        for i in range(workers):
            flags[i+1] = (state>>i)&1
        out.copy_(results[0])
        finish(1)
        torch.testing.assert_close(out,torch.ones_like(out))
    picks = report[:20*rows].view(rows, 20)
    torch.testing.assert_close(picks.long(), routes[:20*rows].view(rows, 20))
    requests = report[20*rows:].view(rows, 10)
    torch.testing.assert_close(requests.long(), torch.where(owners[top] == 0, -1, top))
    mapping[64+505] = 0
    finish(1)
    assert (requests[:, -1] == 512+505).all()
    if not p:
        for i in range(n):
            results[i].fill_(i+1)
        for state in range(1<<workers):
            live = [1]
            for i in range(workers):
                bit = (state>>i)&1
                flags[i+1] = bit
                live.append(bit)
            out.copy_(results[0])
            finish(1)
            active = mass*torch.tensor(live,device=device)
            expected = (active*torch.arange(1,n+1,device=device)).sum(1)/active.sum(1)
            torch.testing.assert_close(out,expected[:,None].expand_as(out))


@pytest.mark.parametrize("rows,cached", [(1,False), (1,True), (4,True)])
def test_exact_partition_compacts_hits_and_clears_previous_row(device, rows, cached):
    layout = [(0,200,20,0), (200,400,4,-200), (400,512,1,73)]
    bounds = torch.tensor(layout, device=device, dtype=torch.int32)
    mapping = torch.full((576,), -1., device=device)
    mapping[64+420] = 3
    mapping[64+250] = 9
    top = torch.empty((rows,10),device=device,dtype=torch.long)
    logits = torch.randn((rows,512),device=device)
    mass = torch.empty((rows,3),device=device)
    ids = torch.full((56*rows,), 99, device=device, dtype=torch.long)
    weights = torch.full_like(ids, 1., dtype=torch.half)
    bias = torch.zeros(512, device=device)
    run = _bind(kernels.exact_route, logits, bias, top, bounds, mapping, ids, weights, mass,
                3, rows, cached, 1.5, grid=rows)
    picks = [420, 201, 0, 2, 400, 250, 300, 455, 511, 127]
    for first in (picks, list(range(10)), list(range(490,500))):
        logits.fill_(-5.)
        for row in range(rows):
            logits[row, first[row:] + first[:row]] = torch.linspace(2., -2., 10, device=device)
        run()
        torch.testing.assert_close(top, logits.topk(10).indices)
        for row in range(rows):
            raw = logits[row,top[row]].sigmoid()
            scaled = raw * 1.5 / raw.sum()
            for node, (start,end,_,shift) in enumerate(layout):
                width = 10 if node else 20
                offset = (24+16*(node-1))*rows if node else 0
                offset += row*width
                expected = []
                indices = []
                for i, expert in enumerate(top[row].tolist()):
                    if cached and expert in (420,250):
                        if node:
                            continue
                        expected.append(203 if expert == 420 else 209)
                    elif start <= expert < end:
                        expected.append(expert+shift)
                    else:
                        continue
                    indices.append(i)
                expected.extend([-1]*(width-len(expected)))
                assert ids[offset:offset+width].tolist() == expected
                values = torch.zeros(width, device=device, dtype=torch.half)
                values[:len(indices)] = scaled[indices].half()
                torch.testing.assert_close(weights[offset:offset+width], values)
                torch.testing.assert_close(mass[row,node], raw[indices].sum())


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("precision,minimum", [(0., 10), (.5, 10), (1., 10), (0., 16), (0., 17)])
def test_bounded_selection_matches_local_top_k(device, rows, precision, minimum):
    layout = [(0, 200, minimum, 0), (200, 400, 6, -200), (400, 512, 1, 73)]
    bounds = torch.tensor(layout, device=device, dtype=torch.int32)
    logits = torch.randn(rows, 512, device=device)
    logits[0, :20] = 12.
    bias = torch.zeros(512, device=device)
    mapping = torch.full((576,), -1., device=device)
    mapping[64+420] = 3
    mapping[64+250] = 9
    top = torch.full((rows, 10), -1, device=device, dtype=torch.long)
    ledger = torch.zeros(rows, 11, device=device, dtype=torch.double)
    plan = torch.full((rows, PLAN_WIDTH), -1., device=device)

    def select(bounded):
        report = torch.full((30*rows,), 99, device=device, dtype=torch.int16)
        routes = torch.full((56*rows,), 99, device=device, dtype=torch.long)
        weights = torch.full_like(routes, 99., dtype=torch.half)
        scores = torch.full((rows, 64), 99., device=device)
        mass = torch.empty(rows, 3, device=device)
        run = _bind(kernels.select, logits, bias, top, ledger, (), bounds, mapping,
                    report, plan, routes, weights, scores, mass, 3, rows, 64,
                    True, 0., 0, (minimum, precision) if bounded else (), 20, grid=3*rows, warps=4 if bounded else 1)
        run()
        return report, routes, weights, mass

    ledger[:, 10] = 10
    actual = select(True)
    assert (plan[:, 3] == minimum).all()
    expected = torch.empty_like(top)
    rank = _bind(_global_top, logits, bias, expected, expected, 0., grid=rows)
    rank()
    torch.testing.assert_close(top, expected)
    ledger.zero_()
    reference = select(False)
    torch.testing.assert_close(actual[:2], reference[:2])
    if precision == 0:
        torch.testing.assert_close(actual, reference)
    # First row has ten main hits. Both workers still compute their minima.
    report, routes, weights, mass = actual
    for node, (start, end, count, shift) in enumerate(layout):
        offset = (24+16*(node-1))*rows if node else 0
        worker = routes[offset:offset+count]
        assert (worker >= 0).all()
        raw = logits[0, worker-shift].sigmoid()
        expected_mass = raw.sum()
        if node:
            expected_mass *= 1.-precision
        torch.testing.assert_close(mass[0, node], expected_mass)
        total = weights[offset:offset+count].sum(dtype=torch.float)
        torch.testing.assert_close(total, torch.ones_like(total), atol=.001, rtol=0.)


@pytest.mark.parametrize("precision", [0., .5, 1.])
def test_optional_merge_uses_only_current_mass(device, precision):
    # Row zero has two native picks on main. Row one has none.
    rows = 2
    layout = [(0, 256, 4, 0), (256, 512, 1, -256)]
    bounds = torch.tensor(layout, device=device, dtype=torch.int32)
    logits = torch.zeros(rows, 512, device=device)
    bias = torch.zeros(512, device=device)
    logits[0, :2] = 2.
    logits[:, 256:266] = 1.
    top = torch.empty(rows, 10, device=device, dtype=torch.long)
    ledger = torch.ones(rows, 11, device=device, dtype=torch.double)
    routes = torch.empty(40*rows, device=device, dtype=torch.long)
    weights = torch.empty_like(routes, dtype=torch.half)
    plan = torch.empty(rows, PLAN_WIDTH, device=device)
    scores = torch.empty(rows, 32, device=device)
    mass = torch.empty(rows, 2, device=device)
    owners = torch.arange(512, device=device) // 256
    select = _bind(kernels.select, logits, bias, top, ledger, (), bounds, plan, plan, plan,
                   routes, weights, scores, mass, 2, rows, 32, False, 0., 0, (4, precision), 20,
                   grid=2*rows, warps=4)
    select()
    primary = weights[:40].view(rows, 20)
    total = primary.sum(1, dtype=torch.float)
    torch.testing.assert_close(total, torch.ones_like(total), atol=.001, rtol=0.)
    raw = logits[0, :2].sigmoid()
    native = raw.sum()
    expected = torch.tensor([1., 2.], device=device)*(1.-precision)
    expected[0] += native
    torch.testing.assert_close(mass[:, 0], expected)
    out = torch.ones(rows, 768, device=device)
    remote = torch.full_like(out, 3.)
    flag = torch.tensor([7], device=device, dtype=torch.long)
    merge = _bind(kernels.merge, logits, top, plan, plan, plan, ledger, mass, mass, scores,
                  (remote,), (flag,), owners, out, out, None, 1., 2, 2, 32, 0., False,
                  False, False, rows, True, grid=rows)
    merge(7)
    combined = (expected+3.*mass[:, 1])/(expected+mass[:, 1])
    torch.testing.assert_close(out, combined[:, None].expand_as(out))
    out.fill_(1.)
    merge(8)
    torch.testing.assert_close(out, torch.ones_like(out))
    assert (ledger[:, 10] == 1).all()

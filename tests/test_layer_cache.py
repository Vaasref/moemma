import pytest
import torch
from moemma.runtime.layer_cache import Timeouts
from moemma.runtime.local_topk import _select, _project, _merge_impl
from moemma.runtime.opportunistic import _bind


def test_layer_timeouts():
    a,b = Timeouts(200,4),Timeouts(200,4)
    a.visit({201,202,203},[])
    a.visit({200},[])
    assert a.idle == [0,1,1,1]
    assert b.idle == [0]*4
    assert a.visit({201},[204,205,205],busy={2}) == [(3,203,205),(0,200,204)]
    assert a.idle == [1,0,2,2]
    assert a.ids == [200,201,202,203]
    assert not a.visit(set(a.ids), [213])


@pytest.mark.parametrize("slots", [8,52])
def test_cache_routing_and_late_result(device, slots):
    def buf(size, dtype=torch.float):
        return torch.zeros(size, device=device, dtype=dtype)
    top = torch.tensor([193,321,0,1,2,3,194,195,322,323],device=device)
    logits = buf(512)-6
    logits[top] = torch.linspace(2.,1.,10,device=device)
    plan = buf(606)-1
    plan[41] = 0.
    plan[64+193], plan[64+321] = 0,slots-1
    ledger = buf(11,torch.double)
    routes, coeff = buf(44,torch.long),buf(44,torch.half)
    select_kernel = _bind(_select,logits,buf(512),ledger,routes,coeff,plan,192,128,1,0,1,1,top,0.,slots,grid=3)
    select_kernel()
    assert routes[:6].tolist()==[192,191+slots,0,1,2,3]
    assert routes[24:26].tolist()==[194,195]
    assert routes[34:36].tolist()==[322+slots,323+slots]
    project_kernel = _bind(_project,logits,top,routes,coeff,plan,1.,slots)
    project_kernel()
    p = logits[top].sigmoid()
    p /= p.sum()
    torch.testing.assert_close(coeff[:6].float()*plan[38],p[:6],atol=.0002,rtol=0.)
    out,stats=buf(768),buf((2,16))
    flag=buf(1,torch.int)
    merge_impl_kernel = _bind(_merge_impl,logits,top,plan,ledger,out,out,out,flag,flag,None,1.,192,128,stats,0,1,True)
    merge_impl_kernel(1)
    assert plan[596:].tolist()==[705,833,-1,-1,-1,-1,1218,1219,1346,1347]
    torch.testing.assert_close(stats[0,3],p[6:].sum())


    # High-mass peer pick is on time, high-mass CPU pick is missing.
    logits[top] = -3.
    logits[194] = logits[322] = 3.
    plan[41] = .15
    ready = buf(1,torch.int)+1
    merge_impl_kernel = _bind(_merge_impl,logits,top,plan,ledger,out,out,out,ready,flag,None,1.,192,128,stats,0,1,True)
    merge_impl_kernel(1)
    assert plan[596:].tolist()==[705,833,-1,-1,-1,-1,2048+194,195,1024+322,1536+323]


def test_miss_requests():
    from moemma.runtime.layer_cache import CachePool, LayerCache
    layer = object.__new__(LayerCache)
    layer.pool, layer.policy = CachePool(), Timeouts(192,4)
    layer.filling, layer.staging = {}, [4,5,6,7]
    layer.policy.ids = [192,193,194,195]
    layer.policy.idle = [7,7,7,7]
    layer.visit([193]+[-1]*19+[512+192, 220, 1024+221, 1536+222], postload=False)
    assert layer.policy.idle == [0,0,8,8]
    assert layer.pool.counters["requests"] == 1
    assert layer.pool.counters["missing"] == 2
    assert layer.pool.counters["hits"] == 1


def test_transition_counts_exclude_prompt_boundaries():
    from moemma.runtime.routing_data import pair_counts
    picks = torch.tensor([[[0,1],[1,2]], [[2,3],[2,1]]])
    values = picks.numpy()
    pairs, opportunities = pair_counts(values[:, :-1], values[:, 1:], 4)
    assert pairs.sum() == 8
    assert opportunities.tolist() == [1,1,1,1]
    repeat_counts = pairs.diagonal()
    assert repeat_counts.tolist() == [0,1,1,0]
    assert pairs[1,3] == 0
    assert pairs[3,1] == 1


def test_full_capacity_during_transfer(monkeypatch):
    from types import SimpleNamespace
    from moemma.runtime.layer_cache import LayerCache, CachePool
    from exllamav3.modules import block_sparse_mlp_cpu
    monkeypatch.setattr(block_sparse_mlp_cpu, "_split_slot_linears", lambda m, i: i)
    host = SimpleNamespace(promo_stream=lambda device: None, promote_ready=lambda *args: True)
    ids = torch.arange(512)
    layer = SimpleNamespace(_split_spares=52, _split_seeded=True, cpu_split_first=196, cpu_host=host,
                            cpu_layer_idx=0, device="cpu", _split_map=torch.where(ids < 144, ids, ids+52))
    cache = LayerCache(CachePool(),layer)
    before = cache.prefill_map()
    assert torch.equal(before[:192],ids[:192])
    assert (before < 196).sum() == 192
    event = SimpleNamespace(query=lambda: False)
    cache.filling[0] = (event,144,511,cache.staging.pop(),cache.pool.counters)
    cache.begin()
    assert torch.equal(cache.prefill_map(),before)
    event.query = lambda: True
    cache.begin()
    after = cache.prefill_map()
    assert (after < 196).sum() == 192
    assert after[144] == 196 and after[511] == 195
    assert cache.policy.ids[0] == 511 and cache.staging[-1] == 0


@pytest.mark.parametrize("nonlocal_pick", [False, True])
def test_admission_keeps_missing_accounting(nonlocal_pick):
    from moemma.runtime.layer_cache import CachePool, LayerCache
    layer = object.__new__(LayerCache)
    layer.pool = CachePool(admit_nonlocal=nonlocal_pick)
    layer.policy = Timeouts(144,48)
    layer.staging,layer.filling = [48],{}
    # Cache hit, on-time light, on-time heavy, late light, late heavy.
    report = [-1]*20 + [512+144,210,2048+211,1536+212,1024+213]
    from unittest.mock import Mock
    layer.policy.visit = Mock(return_value=[])
    layer.visit(report)
    assert layer.policy.visit.call_args.args[1] == ([211,213] if nonlocal_pick else [213])
    assert layer.pool.counters["hits"] == 1
    assert layer.pool.counters["missing"] == 2
    assert layer.pool.counters["heavy_on_time"] == 1


def test_disabled_pool_skips_feedback_and_publication():
    from moemma.runtime.layer_cache import LayerCache, CachePool
    cache = object.__new__(LayerCache)
    cache.pool = CachePool()
    cache.pool.enabled = False
    cache.begin()
    cache.finish()
    assert not cache.pool.queue


def test_grouped_feedback_keeps_layers_and_widths_separate(device):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from moemma.runtime.layer_cache import LayerCache, CachePool, ReportGroup

    pool = CachePool()
    layers = []
    for i in range(ReportGroup.capacity + 1):
        cache = object.__new__(LayerCache)
        cache.pool = pool
        cache.layer = SimpleNamespace(device=device)
        cache.reports = {}
        cache.visit = Mock()
        layers.append(cache)
        for rows in (1, 4):
            buffer = pool.bind_reports(cache, rows)
            buffer.fill_(i + 100*rows)

    for cache in layers:
        cache.finish()
    for cache in layers:
        cache.finish_batch(range(4))
    assert len(pool.queue) == 4
    pool.drain()
    for i, cache in enumerate(layers):
        decode, verify = cache.visit.call_args_list
        assert decode.args == ([100+i]*30, False, False, 20)
        assert verify.args == ([400+i]*120, False, False, 80)

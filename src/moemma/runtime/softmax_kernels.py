"""Standard softmax routers. Preserve the native selection for exact execution."""
import triton
import triton.language as tl
from .partition_kernels import _placement, _discount, _project, _offset, timed_floor
from .mass_matching import PLAN_STRIDE
from .rank_stats import store_picks, rank_picks


@triton.jit
def distribute(top, native_weights, bounds, cache, report, plans, ids, weights, mass,
               K: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr, CACHED: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 16)
    loaded_expert = tl.load(top+row*K+lane, lane < K, -1)
    expert = loaded_expert.to(tl.int32)
    loaded_raw = tl.load(native_weights+row*K+lane, lane < K, 0.)
    raw = loaded_raw.to(tl.float32)
    plan = plans+row*PLAN_STRIDE
    tl.store(plan+4, tl.sum(raw, 0))
    if CACHED:
        tl.store(plan+42+lane, raw)
    for node in tl.static_range(N):
        start = tl.load(bounds+4*node)
        end = tl.load(bounds+4*node+1)
        shift = tl.load(bounds+4*node+3)
        owned, physical = _placement(cache, expert, node, start, end, shift, CACHED)
        w = tl.where(owned, raw, 0.)
        offset = _offset(node, row, ROWS, K)+lane
        store_picks(ids, offset, tl.where(owned, physical, -1), lane < K)
        if tl.constexpr(isinstance(ids, tl.tuple)):
            if node > 0:
                position = ((node-1)*ROWS+row)*K+lane
                tl.store(ids[1]+position, tl.where(owned, lane+1, 0), lane < K)
        tl.store(weights+offset, w, lane < K)
        tl.store(mass+row*N+node, tl.sum(w, 0))
        if node == 0:
            store_picks(ids, offset+K, -1, lane < K)
            tl.store(weights+offset+K, 0., lane < K)
            if CACHED:
                tl.store(report+20*row+lane, tl.where(owned, expert, -1), lane < 10)
                tl.store(report+20*row+10+lane, -1, lane < 10)


@triton.jit
def choose(logits, top, bounds, cache, report, plans, ids, weights, mass, scores, ledger,
           E: tl.constexpr, K: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr,
           CACHED: tl.constexpr, WIDTH: tl.constexpr, P: tl.constexpr, OPTIONAL: tl.constexpr,
           MINIMUM: tl.constexpr, MAIN: tl.constexpr = 0):
    row = tl.program_id(0)//N
    node = tl.program_id(0)%N
    e = tl.arange(0, triton.next_power_of_2(E))
    x = tl.load(logits+row*E+e, e < E, -float("inf"))
    # Sort signed logits before exponentiation to retain small differences.
    bits = x.to(tl.int32, bitcast=True)
    order = bits ^ tl.where(bits < 0, 0x7fffffff, 0)
    keys = (order.to(tl.int64) << 10) + (511-e)
    best = tl.topk(keys, 16)
    lane = tl.arange(0, 16)
    canonical = (511-(best & 1023)).to(tl.int32)
    boundary = tl.min(tl.where(lane < K, best, 9223372036854775807), 0)
    plan = plans+row*PLAN_STRIDE
    peak = tl.max(x, 0)
    if node == 0:
        tl.store(top+row*K+lane, canonical, lane < K)
        original = tl.gather(x, canonical, axis=0)
        raw = tl.where(lane < K, tl.exp(original-peak), 0.)
        tl.store(plan+4, tl.sum(raw, 0))
        if CACHED:
            tl.store(plan+42+lane, raw)
    start = tl.load(bounds+4*node)
    end = tl.load(bounds+4*node+1)
    floor = tl.load(bounds+4*node+2)
    shift = tl.load(bounds+4*node+3)
    valid, _ = _placement(cache, tl.where(e < E, e, -1), node, start, end, shift, CACHED)
    hits = tl.sum((valid & (keys >= boundary)).to(tl.int32), 0)
    if OPTIONAL:
        floor = tl.where(node == 0, MINIMUM, floor)
    if tl.constexpr(not isinstance(scores, tl.tensor)):
        if not OPTIONAL:
            floor = tl.minimum(floor, K)
        floor = timed_floor(ledger, node, floor, hits)
        if P == 1. and not OPTIONAL:
            floor = 0
    SLOTS: tl.constexpr = max(2*K, MAIN)
    LANES: tl.constexpr = triton.next_power_of_2(max(32, SLOTS))
    width = tl.where(node == 0, SLOTS, K)
    n = tl.minimum(tl.minimum(width, tl.sum(valid.to(tl.int32), 0)), tl.maximum(floor, hits))
    ranked = tl.topk(tl.where(valid, keys, -1125899906842624), LANES)
    expert = (511-(ranked & 1023)).to(tl.int32)
    j = tl.arange(0, LANES)
    expert = tl.where(j < n, expert, 0)
    _, physical = _placement(cache, expert, node, start, end, shift, CACHED)
    local = tl.gather(x, expert, axis=0)
    selected = tl.where(j < n, tl.exp(tl.maximum(local-peak, -80.)), 0.)
    total = tl.sum(selected, 0)
    if node == 0:
        tl.store(plan+3, n)
        if CACHED:
            REPORT: tl.constexpr = max(20, SLOTS)
            tl.store(report+REPORT*row+j, tl.where(j < n, expert, -1), j < REPORT)
    offset = _offset(node, row, ROWS, K)+j
    if SLOTS > 24:
        offset += tl.where(node == 0, 0, SLOTS-24)
    if tl.constexpr(not isinstance(scores, tl.tensor)):
        tl.store(scores[0] + offset, tl.where(j < hits, selected, 0.), j < width)
        tl.store(scores[1] + offset, tl.where(j >= hits, selected, 0.), j < width)
        w, total = _discount(selected, hits, j, total, P)
        w = tl.where(node == 0, w, (j < n).to(tl.float32))
    elif OPTIONAL:
        w, total = _discount(selected, hits, j, total, P)
    else:
        w = selected/tl.maximum(total, 1.e-38)
        if P > 0:
            slot = tl.where(node == 0, 0, 10+10*node)+j
            tl.store(scores+row*WIDTH+slot, tl.where(j < hits, selected, -selected),
                     j < tl.where(node == 0, 20, 10))
    store_picks(ids, offset, tl.where(j < n, physical, -1), j < width)
    rank_picks(ids, keys, ranked, node, row, n, ROWS, K)
    tl.store(weights+offset, w, j < width)
    tl.store(mass+row*N+node, total)


@triton.jit
def match(plans, scores, weights, shares, K: tl.constexpr, N: tl.constexpr,
          ROWS: tl.constexpr, WIDTH: tl.constexpr, P: tl.constexpr):
    row = tl.program_id(0)
    target = tl.load(plans+row*PLAN_STRIDE+4)
    i = tl.arange(0, WIDTH)
    slot, q = _project(scores+row*WIDTH, target, i < 10*(N+1), WIDTH, P)
    for node in tl.static_range(N):
        start = tl.where(node == 0, 0, 10+10*node)
        count = tl.where(node == 0, 2*K, K)
        keep = (slot >= start) & (slot < start+count)
        share = tl.sum(tl.where(keep, q, 0.), 0)
        tl.store(shares+row*N+node, share)
        value = q/tl.maximum(share, 1.e-20)
        tl.store(weights+_offset(node, row, ROWS, K)+slot-start, value, keep & (share > 0.))

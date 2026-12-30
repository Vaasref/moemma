"""Independent NemoChonk routes for the primary, peer and CPU partitions."""
import math

import triton
import triton.language as tl

from .opportunistic_kernels import _ready
from .mass_matching import _blend, PEER_ONLY, CPU_ONLY


def extra_experts(haste):
    if not 0 <= haste <= 1:
        raise ValueError("haste must be in [0, 1]")
    return math.floor((1 - haste) * 10 + .5)


@triton.jit
def _keys(logits, bias, e):
    score = tl.sigmoid(tl.load(logits+e)) + tl.load(bias+e)
    # ROCm's DS3 shuffle reduction breaks ties in bit-reversed lane
    # order, then by ascending expert ID within the winning lane.
    lane = ((e & 1) << 4) | ((e & 2) << 2) | (e & 4) | ((e & 8) >> 2) | ((e & 16) >> 4)
    bits = score.to(tl.int32, bitcast=True)
    order = bits ^ tl.where(bits < 0, 0x7fffffff, 0)
    return (order.to(tl.int64) << 14) + ((31-lane) << 9) + (511-e)


@triton.jit
def _rank_top(logits, bias, top, weights, SCALE: tl.constexpr, plan, PRIMARY: tl.constexpr, PP: tl.constexpr=False):
    row = tl.program_id(0)
    x = logits + row*512
    best = tl.topk(_keys(x, bias, tl.arange(0, 512)), 16)
    expert = (511-(best & 511)).to(tl.int32)
    j = tl.arange(0, 16)
    if SCALE > 0 or plan is not None:
        raw = tl.sigmoid(tl.load(x+expert))
        total = tl.sum(tl.where(j < 10, raw, 0.), 0)
        if SCALE > 0:
            tl.store(weights+row*10+j, raw*SCALE/(total+1.e-20), j < 10)
        if plan is not None:
            # Only the last eight prompt rows predict the next chunk.
            first = tl.num_programs(0)-8 if PP else 0
            if row >= first:
                raw_slot = tl.load(plan + 64 + expert)
                slot = raw_slot.to(tl.int32)
                heavy = raw >= tl.load(plan+41)*total
                code = expert+tl.where(slot >= 0, 512, tl.where(heavy, 2048, 0))
                tl.store(plan+596+(row-first)*10+j, tl.where(expert < PRIMARY, -1, code), j < 10)
                if not PP:
                    # Negative IDs mask peers until dispatch restores the main index.
                    expert = tl.where(slot >= 0, -2-PRIMARY-slot, expert)
    tl.store(top+row*10+j, expert, j < 10)


@triton.jit
def _global_top(logits, bias, top, weights, SCALE: tl.constexpr):
    _rank_top(logits, bias, top, weights, SCALE, None, 0)


@triton.jit
def _select(logits, bias, ledger, ids, weights, plan, PRIMARY: tl.constexpr,
            PEER: tl.constexpr, CPU: tl.constexpr, EXTRA: tl.constexpr,
            MAIN_K: tl.constexpr, PEER_K: tl.constexpr, top, EXACT_SCALE: tl.constexpr, SLOTS: tl.constexpr):
    node = tl.program_id(0) % 3
    start = tl.where(node == 0, 0, tl.where(node == 1, PRIMARY, PRIMARY+PEER))
    end = tl.where(node == 0, PRIMARY, tl.where(node == 1, PRIMARY+PEER, 512))
    e = tl.arange(0, 512)
    valid = (e >= start) & (e < end)
    if SLOTS:
        valid = tl.where(tl.load(plan+64+e) >= 0, node == 0, valid)
    key = _keys(logits, bias, e)
    best = tl.topk(tl.where(valid, key, -1125899906842624), 32)
    expert = (511-(best & 511)).to(tl.int32)
    j = tl.arange(0, 32)
    raw = tl.sigmoid(tl.load(logits+expert))
    primary_n = tl.minimum(20, MAIN_K+EXTRA)
    width = tl.where(node == 0, 20, 10)
    # Identical keys make each partition's global hits a local prefix.
    raw_original = tl.load(top + j, j < 10, -1)
    original = raw_original.to(tl.int32)
    owned = (original >= start) & (original < end)
    size = end-start
    if SLOTS:
        size = tl.sum(valid.to(tl.int32), 0)
        cached = tl.load(plan+64+original, j < 10, -1.) >= 0
        owned = tl.where(cached, node == 0, owned)
    hits = tl.sum(owned.to(tl.int32), 0)
    floor = tl.where(node == 0, primary_n, tl.where(node == 1, PEER_K, CPU))
    n = tl.minimum(size, tl.maximum(floor, hits))
    if CPU == 0:
        n = tl.where(node == 2, 0, n)
    mass = tl.sum(tl.where(j < n, raw, 0.), 0)
    offset = tl.where(node == 0, 0, 14+node*10)
    # Worker physical IDs skip the entire dynamic range.
    if SLOTS:
        physical = tl.where(node == 2, expert+SLOTS, expert)
        if node == 0:
            raw_slot = tl.load(plan + 64 + expert)
            slot = raw_slot.to(tl.int32)
            physical = tl.where(slot >= 0, PRIMARY+slot, expert)
            # Keep logical IDs for projection and timeout refreshes.
            tl.store(plan+576+j, tl.where(j < n, expert, -1), j < 20)
    else:
        physical = tl.where(node == 2, expert+4, expert)
    tl.store(ids+offset+j, tl.where(j < n, physical, -1), j < width)
    if EXACT_SCALE > 0:
        target = tl.sum(tl.sigmoid(tl.load(logits+original, j < 10, 0.)) * (j < 10), 0)
        w = tl.where(j < hits, raw*EXACT_SCALE/(target+1.e-20), 0.)
        tl.store(plan+38+node, tl.sum(w, 0)/EXACT_SCALE)
    else:
        w = raw/tl.maximum(mass, 1.e-20)
    tl.store(weights+offset+j, tl.where(j < n, w, 0.), j < width)
    tl.store(plan+node, mass)
    tl.store(plan+3+node, n)


@triton.jit
def _project(logits, top, routes, weights, plan, PRECISION: tl.constexpr, SLOTS: tl.constexpr):
    _projection(logits, top, routes, weights, plan, PRECISION, SLOTS, False)


@triton.jit
def _partial_plan(plan, slot, score, hit, target, PRECISION: tl.constexpr,
                  START: tl.constexpr, BASE: tl.constexpr):
    helper = (slot >= START) & (slot < START+10)
    available = tl.where((slot < 20) | helper, score, 0.)
    q = _blend(available, hit, target, PRECISION)
    tl.store(plan+BASE+slot, q, slot < 20)
    tl.store(plan+BASE+20, tl.sum(tl.where(helper, q, 0.), 0))


@triton.jit
def _projection(logits, top, routes, weights, plan, PRECISION: tl.constexpr,
                SLOTS: tl.constexpr, DEFER: tl.constexpr):
    # Three disjoint local lists, padded to the dispatch packet layout.
    i = tl.arange(0, 64)
    active = (i < 20) | ((i >= 24) & (i < 44))
    raw_physical = tl.load(routes + i, active, -1)
    physical = raw_physical.to(tl.int32)
    valid = active & (physical >= 0)
    if SLOTS:
        raw_logical = tl.load(plan + 576 + i, i < 20, 0)
        logical = raw_logical.to(tl.int32)
        expert = tl.where(i < 20, logical, physical-tl.where(i >= 34, SLOTS, 0))
        expert = tl.where(valid, expert, 0)
    else:
        expert = tl.where(valid, physical-tl.where(i >= 34, 4, 0), 0)
    raw = tl.where(valid, tl.sigmoid(tl.load(logits+expert)), 0.)
    match = tl.full((64,), False, tl.int1)
    for j in tl.static_range(10):
        match = match | (expert == tl.load(top+j))
    k = tl.arange(0, 16)
    raw_orig = tl.load(top + k, k < 10, 0)
    orig = raw_orig.to(tl.int32)
    target = tl.sum(tl.where(k < 10, tl.sigmoid(tl.load(logits+orig)), 0.), 0)
    # Sort once for both the complete packet and the primary-only fallback.
    bits = raw.to(tl.int32, bitcast=True)
    key = (bits.to(tl.int64) << 6) | (63-i)
    order = tl.sort(key, descending=True)
    slot = (63-(order & 63)).to(tl.int32)
    score = tl.gather(raw, slot, axis=0)
    hit = tl.gather(match.to(tl.int32), slot, axis=0) != 0
    q = _blend(score, hit, target, PRECISION)
    if DEFER:
        local = tl.where(slot < 20, score, 0.)
        fallback = _blend(local, hit, target, PRECISION)
        tl.store(plan+43+slot, fallback, slot < 20)
        if tl.load(plan+5) > 0:
            _partial_plan(plan, slot, score, hit, target, PRECISION, 24, PEER_ONLY)
            _partial_plan(plan, slot, score, hit, target, PRECISION, 34, CPU_ONLY)

    for node in tl.static_range(3):
        start = 0 if node == 0 else 14+node*10
        end = 20 if node == 0 else start+10
        mask = (slot >= start) & (slot < end)
        share = tl.sum(tl.where(mask, q, 0.), 0)
        tl.store(plan+38+node, share)
        if DEFER and node == 0:
            active_slot = tl.gather(valid.to(tl.int32), slot, axis=0)
            tl.store(plan+6+slot, q, mask & (active_slot != 0))
            tl.store(weights+slot, active_slot.to(tl.float32), mask)
        else:
            tl.store(weights+slot, q/tl.maximum(share, 1.e-20), mask & (share > 0.))


@triton.jit
def _merge_impl(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
           SCALE: tl.constexpr, PRIMARY: tl.constexpr, PEER: tl.constexpr, stats, seq, PROJECT: tl.constexpr, CACHED: tl.constexpr=False):
    _combine(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
             SCALE, PRIMARY, PEER, stats, seq, PROJECT, CACHED, None, 0.)


@triton.jit
def _combine(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
             SCALE: tl.constexpr, PRIMARY: tl.constexpr, PEER: tl.constexpr, stats, seq,
             PROJECT: tl.constexpr, CACHED: tl.constexpr, partials, PRECISION: tl.constexpr):
    if cf.dtype.element_ty == tl.int64:
        # Sample the registered HIP completion word once. Broadcast the
        # decision before the peer's system acquire and any payload loads.
        lane = tl.arange(0, 32)
        done = tl.load(cf+lane, lane == 0, 0, volatile=True)
        cpu = tl.sum(done, 0) == seq
    else:
        cpu = _ready(cf, epoch)
    if pf.dtype.element_ty == tl.int64:
        peer = tl.atomic_add(pf, 0, sem="acquire", scope="sys") == epoch
    else:
        peer = _ready(pf, epoch)
    cpu = cpu & (tl.load(plan+2) > 0)
    a = tl.load(plan)
    b = tl.where(peer, tl.load(plan+1), 0.)
    c = tl.where(cpu, tl.load(plan+2), 0.)
    captured = a+b+c
    if PROJECT:
        a = tl.load(plan+38)
        b = tl.where(peer, tl.load(plan+39), 0.)
        c = tl.where(cpu, tl.load(plan+40), 0.)
        if partials is not None:
            base = tl.where(peer | cpu, 6, 43)
            if tl.load(plan+5) > 0:
                peer_only = peer & ~cpu
                cpu_only = cpu & ~peer
                base = tl.where(peer_only, PEER_ONLY, tl.where(cpu_only, CPU_ONLY, base))
                b = tl.where(peer_only, tl.load(plan+PEER_ONLY+20), b)
                c = tl.where(cpu_only, tl.load(plan+CPU_ONLY+20), c)
            a = 1.-b-c
        else:
            a = tl.where(a+b+c > 0., a, 1.)
    mass = a+b+c
    peer_share, cpu_share = b/mass, c/mass
    i = tl.arange(0, 1024)
    raw_result = tl.load(out + i, i < 768, 0.0)
    result = raw_result.to(tl.float32)
    # Fully covered, synchronous rows already carry scaled global weights.
    if PROJECT == 2:
        a = 1.
        b = tl.where(b > 0., 1., 0.)
        c = tl.where(c > 0., 1., 0.)
    elif partials is not None:
        count = tl.load(plan+3)
        count = count.to(tl.int32)
        result = tl.full((1024,), 0., tl.float32)
        for slot in tl.range(0, count):
            weight = tl.load(plan+base+slot)
            result += weight*tl.load(partials+slot*768+i, i < 768, 0.)
    else:
        result *= a
    if b > 0.:
        result += b*tl.load(peer_out+i, i < 768, 0.)
    if c > 0.:
        result += c*tl.load(cpu_out+i, i < 768, 0.)
    if PROJECT != 2:
        result *= SCALE/tl.maximum(mass, 1.e-20)
    tl.store(out+i, result, i < 768)

    j = tl.arange(0, 32)
    raw_original = tl.load(top + j, j < 10, 0)
    original = raw_original.to(tl.int32)
    raw = tl.where(j < 10, tl.sigmoid(tl.load(logits+original)), 0.)
    target = tl.sum(raw, 0)
    deficit = tl.maximum(target-captured, 0.)
    raw_n = tl.load(plan + 3)
    n = raw_n.to(tl.int32)
    if CACHED:
        local_hit = tl.load(plan+64+original) >= 0
        on_time = tl.where(original < PRIMARY+PEER, peer, cpu)
        # Report heavy, on-time remote picks separately so the benchmark
        # can broaden admission without changing merge or loss accounting.
        heavy = raw >= tl.load(plan+41)*target
        late_code = tl.where(heavy, 1024, 1536)
        ready_code = tl.where(heavy, 2048, 0)
        code = original + tl.where(local_hit, 512, tl.where(on_time, ready_code, late_code))
        tl.store(plan+596+j, tl.where(original < PRIMARY, -1, code), j < 10)
    if stats is not None:
        raw_step = tl.load(ledger + 9)
        step = raw_step.to(tl.int32)
        row = stats+step*16
        tl.store(ledger+9, step+1)
        # Native top-k is a prefix of each partition's ranking.
        primary = (original < PRIMARY) & (j < 10)
        helper = (original >= PRIMARY) & (original < PRIMARY+PEER) & (j < 10)
        worker = (original >= PRIMARY+PEER) & (j < 10)
        kept = ((primary & (tl.cumsum(primary.to(tl.int32), 0) <= n))
                | (helper & peer & (tl.cumsum(helper.to(tl.int32), 0) <= tl.load(plan+4)))
                | (worker & cpu & (tl.cumsum(worker.to(tl.int32), 0) <= tl.load(plan+5))))
        if CACHED:
            kept = primary | local_hit | (helper & peer) | (worker & cpu)
            arrived = tl.load(plan+42)
            tl.store(row+8, tl.sum(((j < 10) & (original == arrived)).to(tl.int32), 0))
            tl.store(row+7, tl.sum(((j < 10) & local_hit).to(tl.int32), 0))
        tl.store(row, n)
        tl.store(row+1, tl.where(peer, tl.load(plan+4), 0.))
        tl.store(row+2, tl.where(cpu, tl.load(plan+5), 0.))
        tl.store(row+3, tl.sum(tl.where(kept, 0., raw), 0)/target)
        tl.store(row+4, deficit/target)
        tl.store(row+5, peer_share)
        tl.store(row+6, cpu_share)


@triton.jit
def _merge(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
           SCALE: tl.constexpr, PRIMARY: tl.constexpr, PEER: tl.constexpr, stats, seq):
    _merge_impl(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
                SCALE, PRIMARY, PEER, stats, seq, False)


@triton.jit
def _merge_projected_live(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
                          SCALE: tl.constexpr, PRIMARY: tl.constexpr, PEER: tl.constexpr, seq, PROJECT: tl.constexpr):
    _merge_impl(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
                SCALE, PRIMARY, PEER, None, seq, PROJECT)


@triton.jit
def _merge_live(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
                SCALE: tl.constexpr, PRIMARY: tl.constexpr, PEER: tl.constexpr, seq):
    _merge(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
           SCALE, PRIMARY, PEER, None, seq)

@triton.jit
def _merge_cached_live(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
                       SCALE: tl.constexpr, PRIMARY: tl.constexpr, PEER: tl.constexpr, seq, PROJECT: tl.constexpr):
    _merge_impl(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
                SCALE, PRIMARY, PEER, None, seq, PROJECT, True)


@triton.jit
def _combine_live(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
                  SCALE: tl.constexpr, PRIMARY: tl.constexpr, PEER: tl.constexpr, seq,
                  CACHED: tl.constexpr, partials, PRECISION: tl.constexpr):
    _combine(logits, top, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch,
             SCALE, PRIMARY, PEER, None, seq, 1, CACHED, partials, PRECISION)

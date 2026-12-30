"""One routing program per (row, partition), one arrival snapshot per row."""
import triton
import triton.language as tl
from .local_topk import _keys
from .rank_stats import store_picks, rank_picks, record_reply
from .letter_kernels import receive, release
from .mass_matching import _blend, PLAN_STRIDE

MIN_EXTRA_SHARE = tl.constexpr(1.e-6)


@triton.jit
def _target(logits, top):
    k = tl.arange(0, 16)
    ids = tl.load(top+k, k < 10, 0)
    return tl.sum(tl.where(k < 10, tl.sigmoid(tl.load(logits+ids)), 0.), 0)


@triton.jit
def _offset(node, row, rows, K: tl.constexpr=10):
    # Main owns up to 2K picks. Keep each auxiliary plane aligned for vector loads.
    return tl.where(node == 0, row*2*K, (24+16*(node-1))*rows+row*K)


@triton.jit
def exact_route(logits, bias, top, bounds, cache, ids, weights, mass,
                N: tl.constexpr, ROWS: tl.constexpr, CACHED: tl.constexpr, SCALE: tl.constexpr):
    """Rank once and dispatch all owners without a global-memory round trip."""
    row = tl.program_id(0)
    x = logits+row*512
    ranked = tl.topk(_keys(x, bias, tl.arange(0, 512)), 16)
    expert = (511-(ranked & 511)).to(tl.int32)
    lane = tl.arange(0, 16)
    tl.store(top+row*10+lane, expert, lane < 10)
    for node in tl.static_range(N):
        _compact(x, expert, row, node, bounds, cache, ids, weights, mass, N, ROWS, CACHED, SCALE)


@triton.jit
def _placement(cache, expert, node, start, end, shift, CACHED: tl.constexpr):
    owned = (expert >= start) & (expert < end)
    physical = expert + shift
    if CACHED:
        loaded_slot = tl.load(cache+64+expert, expert >= 0, -1.)
        slot = loaded_slot.to(tl.int32)
        owned = tl.where(slot >= 0, node == 0, owned)
        physical = tl.where(slot >= 0, end+slot, physical)
    return owned, physical


@triton.jit
def _local_picks(keys, valid, j, OPTIONAL: tl.constexpr):
    candidates = tl.where(valid, keys, -1125899906842624)
    if tl.constexpr(len(OPTIONAL) > 0):
        if tl.constexpr(OPTIONAL[0] <= 16):
            # Preserve the packet width. Unused lanes are cleared when writing the packet.
            best = tl.topk(candidates, 16)
            return tl.gather(best, j & 15, axis=0)
    return tl.topk(candidates, j.shape[0])


@triton.jit
def _compact(x, expert, row, node, bounds, cache, ids, weights, mass,
             N: tl.constexpr, ROWS: tl.constexpr, CACHED: tl.constexpr, SCALE: tl.constexpr):
    start = tl.load(bounds + node*4)
    end = tl.load(bounds + node*4 + 1)
    shift = tl.load(bounds + node*4 + 3)
    lane = tl.arange(0, 16)
    owned, physical = _placement(cache, expert, node, start, end, shift, CACHED)
    owned = owned & (lane < 10)
    raw = tl.sigmoid(tl.load(x+expert))
    target = tl.sum(tl.where(lane < 10, raw, 0.), 0)
    tl.store(mass+row*N+node, tl.sum(tl.where(owned, raw, 0.), 0))
    # Compact hits from the left and clear every unused lane from the right.
    count = tl.cumsum(owned.to(tl.int32), 0)
    index = tl.where(owned, count-1, 9-lane+count)
    base = _offset(node, row, ROWS)
    store_picks(ids, base+index, tl.where(owned, physical, -1), lane < 10)
    if tl.constexpr(isinstance(ids, tl.tuple)):
        if node > 0:
            offset = ((node-1)*ROWS+row)*10+index
            tl.store(ids[1]+offset, tl.where(owned, lane+1, 0), lane < 10)
    w = raw*SCALE/tl.maximum(target, 1.e-20)
    tl.store(weights+base+index, tl.where(owned, w, 0.), lane < 10)
    if node == 0:
        store_picks(ids, base+10+lane, -1, lane < 10)
        tl.store(weights+base+10+lane, 0., lane < 10)


@triton.jit
def _rank_and_count(keys, valid, native, node):
    """Reuse the local sort keys to count canonical hits without a separate launch."""
    best = tl.topk(keys, 16)
    original = (511-(best & 511)).to(tl.int32)
    lane = tl.arange(0, 16)
    if node == 0:
        tl.store(native+lane, original, lane < 10)
    boundary = tl.min(tl.where(lane < 10, best, 9223372036854775807), 0)
    canonical = keys >= boundary
    hits = tl.sum((valid & canonical).to(tl.int32), 0)
    return hits, canonical, original


@triton.jit
def _replacement_candidates(x, e, valid, canonical, original, cache, primary,
                            CACHED: tl.constexpr, THRESHOLD: tl.constexpr):
    lane = tl.arange(0, 16)
    local, _ = _placement(cache, original, 0, 0, primary, 0, CACHED)
    target = tl.sum(tl.where(lane < 10, tl.sigmoid(tl.load(x + original)), 0.), 0)
    at_risk = tl.sum(((lane < 10) & ~local).to(tl.int32), 0)
    useful = tl.sigmoid(tl.load(x + e)) > THRESHOLD * target
    return valid & (canonical | ((at_risk > 0) & useful))


@triton.jit
def _discount(selected, hits, j, total, P: tl.constexpr):
    effective = tl.where(j < hits, selected, (1.-P)*selected)
    mass = tl.sum(effective, 0)
    # If all canonical picks are late, merge falls back to the main local average.
    fallback = selected/tl.maximum(total, 1.e-20)
    weights = tl.where(mass > 0., effective/tl.maximum(mass, 1.e-20), fallback)
    return weights, mass


@triton.jit
def timed_floor(ledger, node, floor, hits):
    if tl.constexpr(isinstance(ledger, tl.tuple)):
        limit = tl.load(ledger[1] + hits)
        floor = tl.where(node == 0, tl.minimum(floor, limit), floor)
    return floor


@triton.jit
def select(logits, bias, top, ledger, layout: tl.constexpr, bounds, cache, report, plans, ids, weights, scores, mass,
           N: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr,
           CACHED: tl.constexpr, EXACT: tl.constexpr, PROJECT: tl.constexpr, OPTIONAL: tl.constexpr,
           MAIN: tl.constexpr = 20):
    BOUNDED: tl.constexpr = len(OPTIONAL) > 0
    row = tl.program_id(0)//N
    node = tl.program_id(0)%N
    x = logits+row*512
    native = top+row*10
    plan = plans+row*PLAN_STRIDE
    if tl.constexpr(len(layout) > 0):
        start = tl.full((), 0, tl.int32)
        end = tl.full((), layout[0][1], tl.int32)
        floor = tl.full((), layout[0][2], tl.int32)
        shift = tl.full((), 0, tl.int32)
        for k in tl.static_range(1, N):
            start = tl.where(node == k, layout[k][0], start)
            end = tl.where(node == k, layout[k][1], end)
            floor = tl.where(node == k, layout[k][2], floor)
            shift = tl.where(node == k, layout[k][3], shift)
    else:
        start = tl.load(bounds + node*4)
        end = tl.load(bounds + node*4 + 1)
        floor = tl.load(bounds + node*4 + 2)
        shift = tl.load(bounds + node*4 + 3)
    e = tl.arange(0, 512)
    valid, _ = _placement(cache, e, node, start, end, shift, CACHED)
    j = tl.arange(0, triton.next_power_of_2(tl.constexpr(max(32, MAIN))))
    keys = _keys(x, bias, e)
    width = tl.where(node == 0, MAIN, 10)
    if BOUNDED:
        floor = tl.where(node == 0, OPTIONAL[0], floor)
        hits, canonical, original = _rank_and_count(keys, valid, native, node)
        floor = timed_floor(ledger, node, floor, hits)
        if tl.constexpr(len(OPTIONAL) == 3):
            if tl.constexpr(OPTIONAL[2]):
                floor = 0
            else:
                if tl.constexpr(len(layout) > 0):
                    primary = layout[0][1]
                else:
                    primary = tl.load(bounds + 1)
                valid = _replacement_candidates(x, e, valid, canonical, original, cache,
                                                primary, CACHED, OPTIONAL[1])
                floor = tl.minimum(floor, tl.sum(valid.to(tl.int32), 0))
    else:
        original = tl.load(native+j, j < 10, -1)
        original = original.to(tl.int32)
        owned, _ = _placement(cache, original, node, start, end, shift, CACHED)
        hits = tl.sum(owned.to(tl.int32), 0)
    size = end-start
    if CACHED:
        size = tl.sum(valid.to(tl.int32), 0)
    n = tl.minimum(tl.minimum(width, size), tl.maximum(floor, hits))
    ranked = _local_picks(keys, valid, j, OPTIONAL)
    expert = (511-(ranked & 511)).to(tl.int32)
    _, physical = _placement(cache, expert, node, start, end, shift, CACHED)
    raw = tl.sigmoid(tl.load(x+expert))
    if node == 0:
        tl.store(plan+3, n)
        if CACHED:
            tl.store(report+row*MAIN+j, tl.where(j < n, expert, -1), j < MAIN)
    selected = tl.where(j < n, raw, 0.)
    total = tl.sum(selected, 0)
    offset = _offset(node, row, ROWS)+j
    if MAIN > 24:
        offset += tl.where(node == 0, 0, MAIN-24)
    store_picks(ids, offset, tl.where(j < n, physical, -1), j < width)
    rank_picks(ids, keys, ranked, node, row, n, ROWS, 10)
    if tl.constexpr(not isinstance(scores, tl.tensor)):
        tl.store(scores[0]+offset, tl.where(j < hits, selected, 0.), j < width)
        tl.store(scores[1]+offset, tl.where(j >= hits, selected, 0.), j < width)
        w = (j < n).to(tl.float32)
        if tl.constexpr(len(scores) > 2):
            local, _ = _discount(selected, hits, j, total, scores[2])
            w = tl.where(node == 0, local, w)
    elif BOUNDED:
        w, total = _discount(selected, hits, j, total, OPTIONAL[1])
    elif EXACT > 0:
        w = tl.where(j < hits, raw*EXACT/tl.maximum(_target(x, native), 1.e-20), 0.)
    elif PROJECT == 2:
        # With complete coverage the proposed top ten need no substitutes.
        # Deferred merging still recomputes their shares using actual arrivals.
        kept = tl.where(j < hits, raw, 0.)
        local = kept/tl.maximum(tl.sum(kept, 0), 1.e-20)
        fallback = selected/tl.maximum(total, 1.e-20)
        w = tl.where(hits > 0, tl.where(node == 0, 1., local), fallback)
    else:
        w = selected/tl.maximum(total, 1.e-20)
    tl.store(weights+offset, w, j < width)
    if PROJECT:
        tl.store(scores+row*WIDTH+tl.where(node == 0, 0, 10+10*node)+j,
                 tl.where(j < hits, selected, -selected), j < width)
    tl.store(mass+row*N+node, total)


@triton.jit
def _project(scores, target, active, WIDTH: tl.constexpr, P: tl.constexpr):
    i = tl.arange(0, WIDTH)
    raw = tl.where(active, tl.load(scores+i), 0.)
    bits = tl.abs(raw)
    bits = bits.to(tl.int32, bitcast=True)
    order = tl.sort((bits.to(tl.int64) << 16) | (65535-i), descending=True)
    slot = (65535-(order & 65535)).to(tl.int32)
    ranked = tl.gather(raw, slot, axis=0)
    return slot, _blend(tl.abs(ranked), ranked > 0., target, P)


@triton.jit
def project(logits, top, weights, scores, shares, N: tl.constexpr, ROWS: tl.constexpr,
            WIDTH: tl.constexpr, P: tl.constexpr, DEFER: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, WIDTH)
    target = _target(logits+row*512, top+row*10)
    slot, q = _project(scores+row*WIDTH, target, i < 10*(N+1), WIDTH, P)
    for node in tl.range(0, N):
        start = tl.where(node == 0, 0, 10+node*10)
        keep = (slot >= start) & (slot < 20+node*10)
        share = tl.sum(tl.where(keep, q, 0.), 0)
        tl.store(shares+row*N+node, share)
        value = q/tl.maximum(share, 1.e-20)
        if DEFER:
            value = tl.where(node == 0, 1., value)
        # Keep the original local normalization as a fallback for a zero share.
        tl.store(weights+_offset(node, row, ROWS)+slot-start, value,
                 keep & ((share > 0.) | ((node == 0) & DEFER)))


@triton.jit
def _arrived(flag, epoch):
    if tl.constexpr(isinstance(flag, tl.tuple)):
        address, _, seq = flag
        word = address.to(tl.pointer_type(tl.int64))
        lane = tl.arange(0, 32)
        seen = tl.load(word+lane, lane == 0, 0, volatile=True)
        return tl.sum(seen, 0) == seq
    else:
        return tl.atomic_add(flag, 0, sem="acquire", scope="sys") == epoch


@triton.jit
def _contribution(output, flag, offset, active, share):
    if tl.constexpr(isinstance(flag, tl.tuple)):
        src = flag[1].to(tl.pointer_type(tl.float32))
        # An empty gated job leaves the previous payload in the slot.
        return share*tl.load(src+offset, active & (share != 0.), 0., volatile=True)
    else:
        return share*tl.load(output+offset, active, 0.)


@triton.jit
def _cache_report(x, native, target, owners, cache, report, row, ROWS: tl.constexpr, live=None,
                  K: tl.constexpr=10, SOFTMAX: tl.constexpr=False):
    lane = tl.arange(0, 16)
    orig = tl.load(native+lane, lane < K, 0)
    orig = orig.to(tl.int32)
    who = tl.load(owners+orig)
    if SOFTMAX:
        raw = tl.load(x+lane)
    else:
        raw = tl.sigmoid(tl.load(x+orig))
    heavy = raw >= tl.load(cache+41)*target
    code = tl.where(heavy, 2048, 0)
    if tl.constexpr(live is not None):
        ready = tl.gather(live.to(tl.int32), tl.maximum(who, 0), axis=0) != 0
        late = tl.where(heavy, 1024, 1536)
        code = tl.where(ready & (who >= 0), code, late)
    cached = tl.load(cache+64+orig) >= 0
    value = tl.where(who == 0, -1, orig+tl.where(cached, 512, code))
    tl.store(report+20*ROWS+10*row+lane, tl.where(lane < K, value, -1), lane < 10)


@triton.jit
def merge(logits, top, plans, cache, report, ledger, mass, shares, scores, outputs, flags, owners,
          out, partials, epoch, SCALE: tl.constexpr, N: tl.constexpr, PAD: tl.constexpr,
          WIDTH: tl.constexpr, P: tl.constexpr, DEFER: tl.constexpr, EXACT: tl.constexpr,
          CACHED: tl.constexpr, ROWS: tl.constexpr, BOUNDED: tl.constexpr):
    merge_rows(logits, top, plans, cache, report, ledger, mass, shares, scores, outputs, flags, owners,
               out, partials, epoch, SCALE, N, PAD, WIDTH, P, DEFER, EXACT, CACHED, ROWS, BOUNDED, 768, 10, False)


@triton.jit
def merge_rows(logits, top, plans, cache, report, ledger, mass, shares, scores, outputs, flags, owners,
          out, partials, epoch, SCALE: tl.constexpr, N: tl.constexpr, PAD: tl.constexpr,
          WIDTH: tl.constexpr, P: tl.constexpr, DEFER: tl.constexpr, EXACT: tl.constexpr,
          CACHED: tl.constexpr, ROWS: tl.constexpr, BOUNDED: tl.constexpr,
               H: tl.constexpr, K: tl.constexpr, SOFTMAX: tl.constexpr, rank_io=()):
    row = tl.program_id(0)
    plan = plans+row*PLAN_STRIDE
    native = top+row*K
    if SOFTMAX:
        target = tl.load(plan+4)
    else:
        x = logits+row*512
        target = _target(x, native)
    j = tl.arange(0, PAD)
    live = j == 0
    raw = tl.load(mass+row*N+j, j < N, 0.)
    received = tl.full((PAD,), 0., tl.float32)
    timely = j == 0
    for node in tl.static_range(1, N):
        flag = flags[node-1]
        current = True
        if tl.constexpr(isinstance(flag, tl.tuple)):
            done = _arrived(flag, epoch)
        elif tl.constexpr(flag.dtype.element_ty == tl.uint64):
            if tl.constexpr(len(rank_io) > 0):
                expected = tl.load(flag+1, volatile=True)
            weight = receive(flag, BOUNDED)
            if tl.constexpr(len(rank_io) > 0):
                if weight > 0.:
                    current = tl.load(flag+2, volatile=True) == expected
                else:
                    current = False
            received = tl.where(j == node, weight, received)
            done = weight > 0.
            if BOUNDED:
                raw = tl.where(j == node, tl.maximum(0., weight), raw)
        else:
            done = _arrived(flag, epoch)
        live = live | ((j == node) & done)
        if tl.constexpr(len(rank_io) > 0):
            timely = timely | ((j == node) & done & current)
    i = tl.arange(0, triton.next_power_of_2(H))
    dst = out+row*H+i
    result = tl.load(dst, i < H, 0.)
    result = result.to(tl.float32)
    if DEFER:
        k = tl.arange(0, WIDTH)
        owner = tl.maximum(0, k//10-1)
        active = tl.gather(live.to(tl.int32), tl.minimum(owner, N-1), axis=0)
        slot, q = _project(scores+row*WIDTH, target, (active != 0) & (owner < N), WIDTH, P)
        result = tl.full((1024,), 0., tl.float32)
        count = tl.load(plan+3)
        count = count.to(tl.int32)
        for t in tl.range(0, count):
            weight = tl.sum(tl.where(slot == t, q, 0.), 0)
            result += weight*tl.load(partials+(row*20+t)*H+i, i < H, 0.)
        scale = SCALE
    elif EXACT:
        scale = 1.
    else:
        if P > 0:
            raw = tl.load(shares+row*N+j, j < N, 0.)
        total = tl.sum(tl.where(live, raw, 0.), 0)
        local = tl.sum(tl.where(j == 0, raw, 0.), 0)
        result *= tl.where(total > 0., local, 1.)
        scale = SCALE/tl.where(total > 0., total, 1.)
    for node in tl.static_range(1, N):
        arrived = tl.sum(tl.where((j == node) & live, 1, 0), 0)
        if tl.constexpr(len(rank_io) > 0):
            accepted = tl.sum(tl.where((j == node) & timely, 1, 0), 0)
            # A worker with no canonical hits can have fallback coefficients
            # even when the router assigns the whole row zero mass.
            enabled = tl.load(mass+row*N+node) > 0.
            if P > 0 and not DEFER and not EXACT:
                enabled = tl.load(shares+row*N+node) > 0.
            record_reply(rank_io, node, row, enabled, accepted != 0, ROWS, K)
        if arrived != 0:
            if DEFER:
                share = tl.sum(tl.where((slot >= 10+node*10) & (slot < 20+node*10), q, 0.), 0)
            elif EXACT:
                share = 1.
            else:
                share = tl.sum(tl.where(j == node, raw, 0.), 0)
            result += _contribution(outputs[node-1], flags[node-1], row*H+i, i < H, share)
        flag = flags[node-1]
        if tl.constexpr(not isinstance(flag, tl.tuple)):
            if tl.constexpr(flag.dtype.element_ty == tl.uint64):
                if tl.sum(tl.where(j == node, received, 0.), 0) != 0.:
                    release(flag)
    tl.store(dst, result*scale, i < H)
    if CACHED:
        if SOFTMAX:
            _cache_report(plan+42, native, target, owners, cache, report, row, ROWS, live, K, True)
        else:
            _cache_report(x, native, target, owners, cache, report, row, ROWS, live)

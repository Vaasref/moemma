"""One bitmap per activation. The worker publishes each completed slot independently."""
import triton
import triton.language as tl

from .partition_kernels import _cache_report, _target
from .expert_returns import _additional_scale, _weighted_rows
from .mass_matching import PLAN_STRIDE
from .rank_stats import record_reply


@triton.jit
def packet(inputs, activation, bitmap, bank, priority, weights, available, row, rank_ids,
           valid, required, additional, FIRST, H: tl.constexpr, E: tl.constexpr,
           C: tl.constexpr, ROWS, STRIDE: tl.constexpr):
    col = tl.arange(0, triton.next_power_of_2(H))
    values = tl.load(inputs + row * H + col, col < H, 0.)
    tl.store(activation + row * (STRIDE // 2) + col, values, col < H)
    tl.store(bank + row * (STRIDE // 8), row * C * H * 4)
    rank = tl.load(priority + rank_ids, valid, E)
    slot = tl.sum((rank[None, :] < rank[:, None]).to(tl.int32), 1)
    target = row * C + slot
    tl.store(weights + target, required, valid)
    tl.store(weights + ROWS * C + target, additional, valid)
    lane = tl.arange(0, triton.next_power_of_2(C))
    tl.store(available + row * C + lane, 0., lane < C)
    words = tl.arange(0, triton.next_power_of_2((E + 62) // 32))
    word = FIRST // 32 + words
    bits = tl.where(valid, 1 << ((rank + FIRST) % 32), 0)
    matches = (rank[:, None] + FIRST) // 32 == word[None, :]
    packed = tl.sum(tl.where(matches, bits[:, None], 0), 0)
    tl.store(bitmap + row * (STRIDE // 4) + word, packed, word < (FIRST + E + 31) // 32)
    return tl.where(valid, slot, -1)


@triton.jit
def publish(inputs, activation, bitmap, bank, routes, required, additional, priority, shifts,
            weights, available, slots, expected, H: tl.constexpr, E: tl.constexpr, K: tl.constexpr,
            N: tl.constexpr, ROWS: tl.constexpr, STRIDE: tl.constexpr, FIRST):
    row = tl.program_id(0)
    lane = tl.arange(0, triton.next_power_of_2(N * K))
    active = lane < N * K
    node = lane // K
    pos = (24 + node * 16) * ROWS + row * K + lane % K
    loaded_physical = tl.load(routes + pos, active, -1)
    physical = loaded_physical.to(tl.int32)
    logical = physical - tl.load(shifts + node, active, 0)
    valid = active & (physical >= 0)
    tl.store(expected + row, tl.sum(valid.to(tl.int32), 0))
    a = tl.load(required + pos, valid, 0.)
    b = tl.load(additional + pos, valid, 0.)
    slot = packet(inputs, activation, bitmap, bank, priority, weights, available, row,
                  logical, valid, a, b, FIRST, H, E, N * K, ROWS, STRIDE)
    tl.store(slots + row * N * K + lane, slot, active)


@triton.jit
def missing_slots(available, expected, pending, rows, C: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(expected + offset // C, offset < rows * C, 0)
    selected = offset % C < count
    ready = tl.load(available + offset, selected, 1., volatile=True)
    tl.store(pending + tl.program_id(0), tl.max((ready == 0.).to(tl.int32), 0))


@triton.jit
def acquire(bitmap, bank, lookup, ids, units, slots, E: tl.constexpr, K: tl.constexpr,
            STRIDE: tl.constexpr, FIRST, VECTOR_BYTES: tl.constexpr):
    select_slots(bitmap, bank, lookup, ids, units, slots, E, K, STRIDE, FIRST, VECTOR_BYTES)


@triton.jit
def select_slots(bitmap, bank, lookup, ids, units, slots, E: tl.constexpr, K: tl.constexpr,
                 STRIDE: tl.constexpr, FIRST, VECTOR_BYTES: tl.constexpr):
    row = tl.program_id(0)
    e = tl.arange(0, triton.next_power_of_2(E))
    word = tl.load(bitmap + row * (STRIDE // 4) + (FIRST + e) // 32, e < E, 0)
    requested = (word >> ((FIRST + e) % 32)) & 1
    physical = tl.load(lookup + e, e < E, -1)
    local = requested & (physical >= 0).to(tl.int32)
    slot = tl.cumsum(requested, 0) - 1
    pick = tl.cumsum(local, 0) - 1
    offset = tl.load(bank + row * (STRIDE // 8)) // VECTOR_BYTES
    selected = local != 0
    tl.store(ids + row * K + pick, physical, selected)
    tl.store(units + row * K + pick, 1., selected)
    tl.store(slots + row * K + pick, offset + slot, selected)
    j = tl.arange(0, triton.next_power_of_2(K))
    count = tl.sum(local, 0)
    unused = (j >= count) & (j < K)
    tl.store(ids + row * K + j, -1, unused)
    tl.store(units + row * K + j, 0., unused)
    tl.store(slots + row * K + j, -1, unused)
    return count


@triton.jit
def unpack(inputs, masks, bank, table, x, ids, units, slots, active,
           H: tl.constexpr, E: tl.constexpr, K: tl.constexpr, STRIDE: tl.constexpr, first,
           COPIES: tl.constexpr = 1):
    row = tl.program_id(0)
    if row < active:
        col = tl.arange(0, triton.next_power_of_2(H))
        values = tl.load(inputs + row * (STRIDE // 2) + col, col < H, 0.)
        for copy in tl.static_range(COPIES):
            tl.store(x + (row * COPIES + copy) * H + col, values, col < H)
        acquire(masks, bank, table, ids, units, slots, E, K, STRIDE, first, H * 4)
    else:
        j = tl.arange(0, triton.next_power_of_2(K))
        tl.store(ids + row * K + j, -1, j < K)
        tl.store(units + row * K + j, 0., j < K)
        tl.store(slots + row * K + j, -1, j < K)


@triton.jit
def publish_flag(available, slot):
    bits = available.to(tl.pointer_type(tl.int32))
    tl.atomic_xchg(bits + slot, 0x3f800000, sem="release", scope="gpu")


@triton.jit
def probe_flags(available, observed):
    publish_flag(available, 0)
    bits = available.to(tl.pointer_type(tl.int32))
    value = tl.atomic_xchg(bits, 0, sem="acquire", scope="gpu")
    tl.store(observed, value)
    publish_flag(available, 1)


@triton.jit
def deliver(source, slots, vectors, available, H: tl.constexpr):
    pick = tl.program_id(0)
    slot = tl.load(slots + pick)
    if slot >= 0:
        col = tl.arange(0, triton.next_power_of_2(H))
        if tl.constexpr(isinstance(source, tl.tuple)):
            src = source[0].to(tl.pointer_type(tl.float32))
        else:
            src = source
        x = tl.load(src + pick * H + col, col < H, 0., volatile=True)
        tl.store(vectors + slot * H + col, x, col < H)
        tl.debug_barrier()
        publish_flag(available, slot)


@triton.jit
def consume(weights, available, row, C: tl.constexpr, ROWS: tl.constexpr):
    lane = tl.arange(0, triton.next_power_of_2(C + 3))
    pos = row * C + lane
    bits = available.to(tl.pointer_type(tl.int32))
    seen = tl.atomic_xchg(bits + pos, 0,
                          mask=lane < C, sem="acquire", scope="gpu")
    ready = (lane < C) & (seen != 0.)
    a = tl.load(weights + pos, ready, 0.)
    b = tl.load(weights + ROWS * C + pos, ready, 0.)
    return a, b, ready


@triton.jit
def weighted(vectors, weights, row, C: tl.constexpr, H: tl.constexpr):
    col = tl.arange(0, triton.next_power_of_2(H))
    total = tl.full((triton.next_power_of_2(H),), 0., tl.float32)
    for start in tl.range(0, C, 4):
        lane = start + tl.arange(0, 4)
        w = tl.gather(weights, lane, axis=0)
        valid = (w[:, None] != 0.) & (col[None, :] < H)
        offset = (row * C + lane[:, None]) * H + col[None, :]
        total += tl.sum(tl.load(vectors + offset, valid, 0.) * w[:, None], 0)
    return total


@triton.jit
def merge(logits, top, base, extra, local, weights, available, vectors, slots,
          previous, recovered, out, owners, cache, report, rank_io,
          SCALE: tl.constexpr, P: tl.constexpr, LATE: tl.constexpr, N: tl.constexpr,
          H: tl.constexpr, ROWS: tl.constexpr, MAIN: tl.constexpr, CACHED: tl.constexpr,
          K: tl.constexpr, GATED: tl.constexpr, AGGREGATE: tl.constexpr,
          COUNT: tl.constexpr = False):
    row = tl.program_id(0)
    main = tl.arange(0, triton.next_power_of_2(MAIN))
    pos = row * 2 * K + main
    a = tl.load(base + pos, main < MAIN, 0.)
    b = tl.load(extra + pos, main < MAIN, 0.)
    current_a, current_b, published = consume(weights, available, row, N * K, ROWS)
    total_a = tl.sum(a, 0) + tl.sum(current_a, 0)
    total_b = tl.sum(b, 0) + tl.sum(current_b, 0)
    if tl.constexpr(len(previous) > 0):
        old_a, old_b, _ = consume(previous[0], previous[1], 0, LATE[2], 1)
        tl.atomic_add(recovered, tl.sum((old_a > 0.).to(tl.int32), 0), sem="relaxed")
        tl.atomic_add(recovered + 1, tl.sum((old_b > 0.).to(tl.int32), 0), sem="relaxed")
        total_a += tl.sum(old_a, 0) * LATE[0]
        total_b += tl.sum(old_b, 0) * LATE[1]
    native = top + row * K
    if GATED:
        plan = logits + row * PLAN_STRIDE
        target = tl.load(plan + 4)
        x = plan + 42
    else:
        x = logits + row * 512
        target = _target(x, native)
    alpha = _additional_scale(target, total_a, total_b, P)
    if AGGREGATE:
        col = tl.arange(0, triton.next_power_of_2(H))
        loaded_value = tl.load(local + row * H + col, col < H, 0.)
        value = loaded_value.to(tl.float32)
        result = value * tl.sum(a + alpha * b, 0)
    else:
        result = _weighted_rows(local, None, a + alpha * b, row, MAIN, H)
    result += weighted(vectors, current_a + alpha * current_b, row, N * K, H)
    if tl.constexpr(len(previous) > 0):
        coeff = old_a * LATE[0] + old_b * (alpha * LATE[1])
        result += weighted(previous[2], coeff, 0, LATE[2], H)
    col = tl.arange(0, triton.next_power_of_2(H))
    denom = tl.maximum(total_a + alpha * total_b, 1.e-20)
    tl.store(out + row * H + col, result * (SCALE / denom), col < H)
    nodes = tl.arange(0, triton.next_power_of_2(N + 1))
    lane = tl.arange(0, 16)
    live = nodes == 0
    for node in tl.static_range(N):
        index = (row * N + node) * K + lane
        slot = tl.load(slots + index, lane < K, -1)
        received = tl.gather(published.to(tl.int32), tl.maximum(slot, 0), axis=0) != 0
        ready = tl.sum(((slot >= 0) & ~received).to(tl.int32), 0) == 0
        live = live | ((nodes == node + 1) & ready)
        if tl.constexpr(len(rank_io) > 0):
            record_reply(rank_io, node + 1, row, True, received & (slot >= 0), ROWS, K)
    if CACHED:
        _cache_report(x, native, target, owners, cache, report, row, ROWS, live, K, GATED)
    if COUNT:
        canonical = tl.sum((a > 0.).to(tl.int32), 0) + tl.sum((current_a > 0.).to(tl.int32), 0)
        additional = tl.sum((alpha * b > 0.).to(tl.int32), 0) + tl.sum((alpha * current_b > 0.).to(tl.int32), 0)
        if tl.constexpr(len(previous) > 0):
            late_a = tl.sum((old_a * LATE[0] > 0.).to(tl.int32), 0)
            late_b = tl.sum((old_b * alpha * LATE[1] > 0.).to(tl.int32), 0)
            canonical += late_a
            additional += late_b
            tl.atomic_add(recovered + 6, late_a + late_b, sem="relaxed")
        active = tl.arange(0, triton.next_power_of_2(N * K))
        ordered = tl.load(slots + row * N * K + active, active < N * K, -1)
        tl.atomic_add(recovered + 2, 1, sem="relaxed")
        tl.atomic_add(recovered + 3, tl.sum(((a + b) > 0.).to(tl.int32), 0), sem="relaxed")
        tl.atomic_add(recovered + 4, canonical, sem="relaxed")
        tl.atomic_add(recovered + 5, additional, sem="relaxed")
        tl.atomic_add(recovered + 7, tl.sum((ordered >= 0).to(tl.int32), 0), sem="relaxed")
        tl.atomic_add(recovered + 8, tl.sum(published.to(tl.int32), 0), sem="relaxed")

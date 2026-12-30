"""One writer per result. The high word identifies the current publication epoch."""
import triton
import triton.language as tl


@triton.jit
def advance(state, serial):
    scope = serial >> 32
    word = state.to(tl.pointer_type(tl.int64))
    previous = tl.atomic_add(word, 0, sem="acquire", scope="gpu")
    if previous >> 32 != scope:
        tl.atomic_xchg(word, scope << 32, sem="release", scope="gpu")
    tl.atomic_xchg(word+1, serial, sem="release", scope="gpu")


@triton.jit
def stamp(coeff, mass, saved, state, serial, K: tl.constexpr):
    advance(state, serial)
    j = tl.arange(0, triton.next_power_of_2(K))
    values = tl.load(coeff+j, j < K, 0.)
    active = tl.max((values != 0.).to(tl.int32), 0) != 0
    tl.store(saved, tl.where(active, tl.load(mass), 0.))


@triton.jit
def snapshot(x, ids, coeff, mass, dst, picks, weights, saved, state, serial,
             WIDTH: tl.constexpr = 768, K: tl.constexpr = 10, FIRST: tl.constexpr = -1):
    advance(state, serial)
    i = tl.arange(0, triton.next_power_of_2(WIDTH))
    j = tl.arange(0, triton.next_power_of_2(K))
    tl.store(dst+i, tl.load(x+i, i < WIDTH, 0.), i < WIDTH)
    selected = tl.load(ids+j, j < K, -1)
    tl.store(picks+j, selected, j < K)
    values = tl.load(coeff+j, j < K, 0.)
    if FIRST >= 0:
        values = tl.where(selected >= FIRST, values, 0.)
    tl.store(weights+j, values, j < K)
    active = tl.max((values != 0.).to(tl.int32), 0) != 0
    tl.store(saved, tl.where(active, tl.load(mass), 0.))


@triton.jit
def active_rows(activity, ROWS: tl.constexpr, K: tl.constexpr):
    if ROWS == 1:
        return tl.load(activity)
    # EXL3 reports activity per slot. The snapshot masks non-CPU weights per pick.
    pick = tl.arange(0, triton.next_power_of_2(ROWS * K))
    weight = tl.load(activity + pick, pick < ROWS * K, 0.)
    bits = tl.where(weight != 0., 1 << (pick // K), 0)
    return tl.reduce_or(bits, 0)


@triton.jit
def publish(src, saved, dst, state, serial, DISCOUNT: tl.constexpr, WIDTH: tl.constexpr = 768,
            activity=None, ROWS: tl.constexpr = 1, TRACK: tl.constexpr = False, K: tl.constexpr = 10):
    word = state.to(tl.pointer_type(tl.int64))
    empty = (serial >> 32) << 32
    if tl.atomic_add(word, 0, sem="acquire", scope="gpu") == empty:
        mass = tl.load(saved)
        if activity is not None:
            mask = active_rows(activity, ROWS, K)
            mass = tl.where(mask != 0, mass, 0.)
        if mass > 0.:
            i = tl.arange(0, triton.next_power_of_2(WIDTH))
            if activity is not None:
                active = (mask & (1 << (i // (WIDTH // ROWS)))) != 0
                values = tl.load(src+i, active & (i < WIDTH), 0., volatile=True)
            else:
                values = tl.load(src+i, i < WIDTH, 0.)
            tl.store(dst+i, values, i < WIDTH)
        if TRACK:
            tl.store(word+2, serial)
        tl.debug_barrier()
        current = tl.atomic_add(word+1, 0, sem="acquire", scope="gpu")
        weight = tl.where(current == serial, mass, mass*DISCOUNT)
        weight = tl.where(weight > 0., weight, -1.)
        weight_bits = weight.to(tl.int32, bitcast=True)
        bits = weight_bits.to(tl.int64) & 0xffffffff
        # Publish only if the destination epoch still matches.
        tl.atomic_cas(word, empty, empty | bits, sem="release", scope="gpu")


@triton.jit
def receive(state, OPTIONAL: tl.constexpr):
    word = state.to(tl.pointer_type(tl.int64))
    if OPTIONAL:
        tl.atomic_xchg(word+1, 0, sem="release", scope="gpu")
    sample = tl.atomic_add(word, 0, sem="acquire", scope="gpu")
    if not OPTIONAL:
        while sample.to(tl.int32) == 0:
            sample = tl.atomic_add(word, 0, sem="acquire", scope="gpu")
    bits = sample.to(tl.int32)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def release(state):
    word = state.to(tl.pointer_type(tl.int64))
    tl.debug_barrier()
    tl.atomic_and(word, -4294967296, sem="release", scope="gpu")

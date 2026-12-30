"""Fixed-placement NemoChonk decode. Helpers never own the decode stream."""
# Per-layer scratch layout shared by the three single-workgroup kernels.
# 0:32 candidate masses, 32:64 prefixes, 64:80 native mass fractions,
# 80:96 bins, 96:112 owners (local/peer/worker/unassigned), 112:120 credits,
# 120 native mass, 121:123 reconstruction count and mass, 123:125 first snapshot.
import triton
import triton.language as tl


@triton.jit
def _publish(flag, epoch):
    tl.atomic_xchg(flag, epoch, sem="release", scope="gpu")


@triton.jit
def _ready(flag, epoch):
    return tl.atomic_add(flag, 0, sem="acquire", scope="gpu") == epoch


@triton.jit
def _dispatch(top, mapping, early, SPLIT: tl.constexpr, CPU: tl.constexpr, N: tl.constexpr):
    j = tl.arange(0, 16)
    slot = tl.load(mapping + tl.load(top+j, j < 10, 0))
    worker = slot >= CPU
    take = worker & (tl.cumsum(worker.to(tl.int32), 0) <= N)
    tl.store(early+j, tl.where(take | (slot < SPLIT), slot, -1), j < 10)


@triton.jit
def _prepare(logits, top, mapping, early, candidates, plan,
             SPLIT: tl.constexpr, PEER: tl.constexpr):
    # The original router has already handled correction bias and ties.
    e = tl.arange(0, 512)
    j = tl.arange(0, 16)
    raw_score = tl.load(logits + e)
    score = tl.sigmoid(raw_score.to(tl.float32))
    raw_slots = tl.load(mapping + e)
    slots = raw_slots.to(tl.int32)
    raw_logical = tl.load(top + j, j < 10, 0)
    logical = raw_logical.to(tl.int32)
    raw = tl.where(j < 10, tl.gather(score, logical, axis=0), 0.)
    total = tl.sum(raw, 0)
    denom = tl.sum(score, 0)
    rel = score / tl.max(score, 0)
    bins = ((rel >= .03).to(tl.int32) + (rel >= .08).to(tl.int32)
            + (rel >= .15).to(tl.int32) + (rel >= .23).to(tl.int32)
            + (rel >= .32).to(tl.int32) + (rel >= .45).to(tl.int32)
            + (rel >= .65).to(tl.int32))
    b = tl.arange(0, 8)
    credit = tl.sum(tl.where(b[:,None] == bins[None,:], score[None,:], 0.), 1)/denom
    place = tl.gather(slots, logical, axis=0)
    issued = tl.load(early+j, j < 10, -1)
    owner = tl.where(place < SPLIT, 0, tl.where(place < SPLIT+PEER, 1,
                     tl.where(issued >= SPLIT+PEER, 2, 3)))
    tl.store(plan+64+j, raw/total)
    tl.store(plan+80+j, tl.gather(bins, logical, axis=0))
    tl.store(plan+96+j, owner)
    tl.store(plan+112+b, credit)
    tl.store(plan+120, total/denom)

    available = slots < SPLIT
    for i in tl.static_range(10):
        available = available & (e != tl.load(top+i))
    # Order positive floats by exact bits with physical ID as tie-breaker.
    score_converted = score.to(tl.int32, bitcast=True)
    key = (score_converted.to(tl.int64) << 9) + (511-slots)
    ranked = tl.sort(tl.where(available, key, -1), descending=True)
    k = tl.arange(0, 32)
    keys = tl.gather(ranked, k, axis=0)
    converted = (keys >> 9).to(tl.int32)
    mass = converted.to(tl.float32, bitcast=True)/total
    tl.store(candidates+k, 511-(keys & 511))
    tl.store(plan+k, mass)
    tl.store(plan+32+k, tl.cumsum(mass, 0))


@triton.jit
def _choose(plan, candidates, ledger, peer_flag, cpu_flag, epoch, ids, w, RESERVE: tl.constexpr = False):
    j = tl.arange(0, 16)
    k = tl.arange(0, 32)
    p = tl.load(plan+64+j)
    raw_owner = tl.load(plan + 96 + j)
    owner = raw_owner.to(tl.int32)
    peer = _ready(peer_flag, epoch)
    cpu = _ready(cpu_flag, epoch)
    hit = (j < 10) & ((owner == 0) | ((owner == 1) & peer) | ((owner == 2) & cpu))
    missing = (j < 10) & ~hit
    deficit = tl.sum(tl.where(missing, p, 0.), 0)
    # Reserving every eligible helper pick keeps space for a whole
    # late vector even when the local prefix would otherwise saturate.
    booked = ((owner != 3) & (j < 10)) if RESERVE else hit
    room = 20-tl.sum(booked.to(tl.int32), 0)
    raw_code = tl.load(plan + 80 + j)
    code = raw_code.to(tl.int32)
    b = tl.arange(0, 8)
    raw_balance = tl.load(ledger + b)
    balance = raw_balance.to(tl.float32) + tl.load(plan+112+b)
    costs = tl.sum(((code[None,:] == b[:,None]) & missing[None,:]).to(tl.int32), 1)
    closed = tl.max(((costs > 0) & (balance <= costs-1)).to(tl.int32), 0)
    raw_bank = tl.load(ledger + 8)
    bank = raw_bank.to(tl.float32)/tl.load(plan+120)
    target = tl.maximum(deficit + bank, deficit - tl.where(closed > 0, 0., .05))
    prefix = tl.load(plan+32+k)
    n = tl.minimum(room, tl.sum((prefix < target).to(tl.int32), 0)+1)
    n = tl.where(deficit > 0., n, 0)
    mass = tl.load(plan+k)
    rebuilt = tl.sum(tl.where(k < n, mass, 0.), 0)
    tl.store(ids+k, tl.where(k < n, tl.load(candidates+k), -1), k < 20)
    tl.store(w+k, tl.where(k < n, mass/tl.maximum(rebuilt, 1.e-20), 0.), k < 20)
    tl.store(plan+121, n)
    tl.store(plan+122, rebuilt)
    tl.store(plan+123, peer.to(tl.int32))
    tl.store(plan+124, cpu.to(tl.int32))


@triton.jit
def _finish(plan, ledger, stats, extra, original, peer_out, cpu_out, peer_flag, cpu_flag,
            epoch, defaults):
    # A single workgroup takes one consistent second snapshot for the whole vector.
    j = tl.arange(0, 16)
    raw_owner = tl.load(plan + 96 + j)
    owner = raw_owner.to(tl.int32)
    p = tl.load(plan+64+j)
    local = (owner == 0) & (j < 10)
    helper = (owner == 1) & (j < 10)
    worker = (owner == 2) & (j < 10)
    np = tl.sum(helper.to(tl.int32), 0)
    nc = tl.sum(worker.to(tl.int32), 0)
    raw_n = tl.load(plan + 121)
    n = raw_n.to(tl.int32)
    rebuilt = tl.load(plan+122)
    raw_first_p = tl.load(plan + 123)
    first_p = raw_first_p.to(tl.int32)
    raw_first_c = tl.load(plan + 124)
    first_c = raw_first_c.to(tl.int32)
    room = 20-n-tl.sum(local.to(tl.int32), 0)
    peer = _ready(peer_flag, epoch) & (np+first_c*nc <= room)
    cpu = _ready(cpu_flag, epoch) & (nc+peer.to(tl.int32)*np <= room)
    hit = local | (helper & peer) | (worker & cpu)
    missing = (j < 10) & ~hit
    deficit = tl.sum(tl.where(missing, p, 0.), 0)
    raw_scale = tl.load(defaults + j, j < 10, 0.0)
    scale = tl.sum(tl.where(missing, raw_scale.to(tl.float32), 0.), 0)
    c = tl.arange(0, 1024)
    result = tl.load(original+c, c < 768, 0.)
    if peer:
        result += tl.load(peer_out+c, c < 768, 0.)
    if cpu:
        result += tl.load(cpu_out+c, c < 768, 0.)
    result += scale*tl.load(extra+c, c < 768, 0.)
    tl.store(extra+c, result, c < 768)

    b = tl.arange(0, 8)
    raw_codes = tl.load(plan + 80 + j)
    codes = raw_codes.to(tl.int32)
    costs = tl.sum(((codes[None,:] == b[:,None]) & missing[None,:]).to(tl.int32), 1)
    if deficit > 0.:
        tl.store(ledger+b, tl.load(ledger+b)+tl.load(plan+112+b)-costs)
    total = tl.load(plan+120)
    rebuilt = tl.where(deficit > 0., rebuilt, 0.)
    # Unsatisfied mass is logged as a loss. Never grow unpayable debt indefinitely.
    raw_bank = tl.load(ledger + 8)
    bank = raw_bank.to(tl.float32) + (deficit-rebuilt)*total
    tl.store(ledger+8, tl.minimum(bank, total))
    raw_step = tl.load(ledger + 9)
    step = raw_step.to(tl.int32)
    tl.store(ledger+9, step+1)
    row = stats+step*16
    tl.store(row, 10-tl.sum(local.to(tl.int32), 0))
    tl.store(row+1, cpu.to(tl.int32)*nc)
    tl.store(row+2, peer.to(tl.int32)*np)
    tl.store(row+3, n)
    tl.store(row+4, tl.maximum(0., deficit-rebuilt))
    tl.store(row+5, np)
    tl.store(row+6, nc)
    tl.store(row+7, total)
    tl.store(row+8, deficit*total)
    tl.store(row+9, rebuilt*total)
    tl.store(row+10, first_p*np)
    tl.store(row+11, first_c*nc)
    tl.store(row+12, tl.sum(tl.where(helper & peer, p, 0.), 0))
    tl.store(row+13, tl.sum(tl.where(worker & cpu, p, 0.), 0))
    tl.store(row+14, tl.sum(tl.where(local, p, 0.), 0))
    tl.store(row+15, scale)

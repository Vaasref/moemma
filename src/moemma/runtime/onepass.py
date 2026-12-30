"""One expert batch per layer. Only the preceding layer chooses its extra count."""
import triton
import triton.language as tl
import torch

from .opportunistic_kernels import _ready


@triton.jit
def _batch(logits, top, defaults, mapping, ledger, ids, weights, plan,
           SPLIT: tl.constexpr, PEER: tl.constexpr, CPU_N: tl.constexpr):
    # The static placement starts with SPLIT-4 logical experts on the primary.
    # Row zero uses unmodified native weights. CPU slots are masked by the GPU.
    j = tl.arange(0, 32)
    raw_logical = tl.load(top + j, j < 10, 0)
    logical = raw_logical.to(tl.int32)
    raw_slot = tl.load(mapping + logical)
    slot = raw_slot.to(tl.int32)
    worker = (slot >= SPLIT+PEER) & (j < 10)
    take = worker & (tl.cumsum(worker.to(tl.int32), 0) <= CPU_N)
    owner = tl.where(slot < SPLIT, 0, tl.where(slot < SPLIT+PEER, 1, tl.where(take, 2, 3)))
    booked = tl.sum(((j < 10) & (owner != 3)).to(tl.int32), 0)
    raw_requested = tl.load(ledger + 10)
    requested = tl.maximum(1, raw_requested.to(tl.int32))
    n = tl.minimum(requested, 20-booked)
    tl.store(ids+j, tl.where((j < 10) & ((owner == 0) | take), slot, -1), j < 20)
    tl.store(weights+j, tl.load(defaults+j, j < 10, 0.), j < 20)
    tl.store(plan+32+j, owner)
    tl.store(plan+64, n)

    # Rank only resident substitutes. Positive float bits preserve score order.
    e = tl.arange(0, 512)
    eligible = e < SPLIT-4
    for i in tl.static_range(10):
        eligible = eligible & (e != tl.load(top+i))
    raw_score = tl.load(logits + e)
    score = tl.sigmoid(raw_score.to(tl.float32))
    score_converted = score.to(tl.int32, bitcast=True)
    key = (score_converted.to(tl.int64) << 9) + (511-e)
    best = tl.topk(tl.where(eligible, key, -1), 32)
    converted = (best >> 9).to(tl.int32)
    raw = converted.to(tl.float32, bitcast=True)
    total = tl.sum(tl.where(j < n, raw, 0.), 0)
    tl.store(plan+j, raw)
    tl.store(ids+20+j, tl.where(j < n, 511-(best & 511), -1), j < 20)
    tl.store(weights+20+j, tl.where(j < n, raw/tl.maximum(total, 1.e-20), 0.), j < 20)


@triton.jit
def _merge(logits, top, defaults, plan, ledger, stats, out, peer_out, cpu_out, pf, cf, epoch):
    # Compute all distribution statistics after dispatch, then read each helper
    # once. The helper sums and the local originals use the same native scale.
    e = tl.arange(0, 512)
    raw_score = tl.load(logits + e)
    score = tl.sigmoid(raw_score.to(tl.float32))
    denom = tl.sum(score, 0)
    rel = score/tl.max(score, 0)
    bins = ((rel >= .03).to(tl.int32) + (rel >= .08).to(tl.int32)
            + (rel >= .15).to(tl.int32) + (rel >= .23).to(tl.int32)
            + (rel >= .32).to(tl.int32) + (rel >= .45).to(tl.int32)
            + (rel >= .65).to(tl.int32))
    b = tl.arange(0, 8)
    credit = tl.sum(tl.where(b[:,None] == bins[None,:], score[None,:], 0.), 1)/denom
    j = tl.arange(0, 32)
    raw_logical = tl.load(top + j, j < 10, 0)
    logical = raw_logical.to(tl.int32)
    raw = tl.where(j < 10, tl.gather(score, logical, axis=0), 0.)
    native = tl.sum(raw, 0)
    p = raw/native
    total = native/denom
    alt = tl.load(plan+j)/denom
    prefix = tl.cumsum(alt, 0)
    raw_n = tl.load(plan + 64)
    n = raw_n.to(tl.int32)
    raw_owner = tl.load(plan + 32 + j)
    owner = raw_owner.to(tl.int32)
    local = (owner == 0) & (j < 10)
    helper = (owner == 1) & (j < 10)
    worker = (owner == 2) & (j < 10)
    # The helper publishes a 64-bit system release directly to primary VRAM.
    if pf.dtype.element_ty == tl.int64:
        peer = tl.atomic_add(pf, 0, sem="acquire", scope="sys") == epoch
    else:
        peer = _ready(pf, epoch)
    cpu = _ready(cf, epoch)
    missing = (j < 10) & ~(local | (helper & peer) | (worker & cpu))
    missed = tl.sum(tl.where(missing, raw, 0.), 0)/denom
    raw_scale = tl.load(defaults + j, j < 10, 0.0)
    scale = tl.sum(tl.where(missing, raw_scale.to(tl.float32), 0.), 0)
    c = tl.arange(0, 1024)
    result = tl.load(out+c, c < 768, 0.) + scale*tl.load(out+768+c, c < 768, 0.)
    if peer:
        result += tl.load(peer_out+c, c < 768, 0.)
    # Empty worker jobs leave the pinned row untouched. A completed
    # empty job must not contribute the prior owner's vector.
    if cpu & (tl.sum(worker.to(tl.int32), 0) > 0):
        result += tl.load(cpu_out+c, c < 768, 0.)
    tl.store(out+c, result, c < 768)

    # The last observed miss and substitute distribution predict the next
    # layer. Carry signed debt in router units, bounded to one native batch.
    codes = tl.gather(bins, logical, axis=0)
    costs = tl.sum(((codes[None,:] == b[:,None]) & missing[None,:]).to(tl.int32), 1)
    balance = tl.load(ledger+b) + credit
    closed = tl.max(((costs > 0) & (balance <= costs-1)).to(tl.int32), 0)
    if missed > 0.:
        tl.store(ledger+b, balance-costs)
    rebuilt = tl.where(missed > 0., tl.sum(tl.where(j < n, alt, 0.), 0), 0.)
    raw_bank = tl.load(ledger + 8)
    bank = raw_bank.to(tl.float32)+missed-rebuilt
    bank = tl.minimum(total, tl.maximum(-total, bank))
    target = tl.maximum(missed+bank, missed-tl.where(closed > 0, 0., .05)*total)
    next_n = tl.minimum(20, 1+tl.sum((prefix < target).to(tl.int32), 0))
    raw_requested = tl.load(ledger + 10)
    requested = tl.maximum(1, raw_requested.to(tl.int32))
    raw_step = tl.load(ledger + 9)
    step = raw_step.to(tl.int32)
    tl.store(ledger+8, bank)
    tl.store(ledger+9, step+1)
    tl.store(ledger+10, next_n)
    if stats is not None:
        row = stats+step*16
        np = tl.sum(helper.to(tl.int32), 0)
        nc = tl.sum(worker.to(tl.int32), 0)
        tl.store(row, 10-tl.sum(local.to(tl.int32), 0))
        tl.store(row+1, cpu.to(tl.int32)*nc)
        tl.store(row+2, peer.to(tl.int32)*np)
        tl.store(row+3, n)
        tl.store(row+4, tl.maximum(0., (missed-rebuilt)/total))
        tl.store(row+5, np)
        tl.store(row+6, nc)
        tl.store(row+7, total)
        tl.store(row+8, missed)
        tl.store(row+9, rebuilt)
        tl.store(row+10, requested)
        tl.store(row+11, next_n)
        tl.store(row+12, tl.sum(tl.where(helper & peer, p, 0.), 0))
        tl.store(row+13, tl.sum(tl.where(worker & cpu, p, 0.), 0))
        tl.store(row+14, tl.sum(tl.where(local, p, 0.), 0))
        tl.store(row+15, scale)


@triton.jit
def _merge_live(logits, top, defaults, plan, ledger, out, peer_out, cpu_out, pf, cf, epoch):
    # Interactive replies have no trace length limit. Keep only the ledger.
    _merge(logits, top, defaults, plan, ledger, None, out, peer_out, cpu_out, pf, cf, epoch)


class PairedRows:
    """Give the existing fused decoder two rows of the same latent in one call."""

    def __init__(self, m, ids):
        self.base = m.bc
        self.output = m.experts_cfg.out_bszn
        self.verification_ids = None
        self.ids = ids
        self.x = torch.empty((2,768), dtype=torch.half, device=m.device)

    def bind_verification(self, ids, rows):
        self.verification_ids = ids
        self.verification_x = torch.empty((rows, 2, 768), device=ids.device, dtype=torch.half)

    def __getattr__(self, key):
        return getattr(self.base, key)

    def run_bszN(self, x, ids, weights, *args):
        if ids is self.ids:
            self.x.copy_(x)
            x = self.x
        elif ids is self.verification_ids:
            self.verification_x.copy_(x[:, None, :])
            x = self.verification_x.view(-1, 768)
            if len(x) > 8:
                # The primary scratch holds 250 expert slots. Preserve the tail before reusing it.
                self.base.run_bszN(x[8:], ids[8:], weights[8:], *args)
                self.output[8:len(x)].copy_(self.output[:len(x)-8])
                return self.base.run_bszN(x[:8], ids[:8], weights[:8], *args)
        return self.base.run_bszN(x, ids, weights, *args)

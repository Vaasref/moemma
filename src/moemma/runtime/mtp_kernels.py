"""One independently routed proposal per verification row."""
import triton
import triton.language as tl

from .mass_matching import PLAN_STRIDE
from . import local_topk as local
from . import onepass as global_route


@triton.jit
def select(logits, bias, ledger, routes, coeff, plans, top,
           PRIMARY: tl.constexpr, PEER: tl.constexpr, CPU: tl.constexpr,
           EXTRA: tl.constexpr, MAIN_K: tl.constexpr, PEER_K: tl.constexpr, SLOTS: tl.constexpr):
    row = tl.program_id(0)//3
    local._select(logits+row*512, bias, ledger+row*11, routes+row*44, coeff+row*44,
                  plans+row*PLAN_STRIDE, PRIMARY, PEER, CPU, EXTRA, MAIN_K, PEER_K, top+row*10, 0., SLOTS)


@triton.jit
def pack(logits, top, routes, coeff, plans, ids, weights, PRECISION: tl.constexpr, SLOTS: tl.constexpr, DEFER: tl.constexpr):
    row = tl.program_id(0)
    if PRECISION > 0:
        local._projection(logits+row*512, top+row*10, routes+row*44, coeff+row*44,
                       plans+row*PLAN_STRIDE, PRECISION, SLOTS, DEFER)
        tl.debug_barrier()
    # Contiguous per-device planes for the fused expert kernels and CPU slot.
    rows = tl.num_programs(0)
    j = tl.arange(0, 64)
    src = row*44 + tl.where(j < 20, j, j+4)
    dst = tl.where(j < 20, row*20+j, 20*rows+row*10+j-20+tl.where(j >= 30, (rows-1)*10, 0))
    tl.store(ids+dst, tl.load(routes+src, j < 40, -1), j < 40)
    tl.store(weights+dst, tl.load(coeff+src, j < 40, 0.), j < 40)


@triton.jit
def merge(logits, top, plans, ledger, out, peer_out, cpu_out, pf, cf, epoch,
          SCALE: tl.constexpr, PRIMARY: tl.constexpr, PEER: tl.constexpr,
          PROJECT: tl.constexpr, CACHED: tl.constexpr, partials, PRECISION: tl.constexpr):
    row = tl.program_id(0)
    if PRECISION > 0:
        local_rows = partials+row*20*768
    else:
        local_rows = None
    local._combine(logits+row*512, top+row*10, plans+row*PLAN_STRIDE, ledger+row*11,
                      out+row*768, peer_out+row*768, cpu_out+row*768, pf, cf, epoch,
                      SCALE, PRIMARY, PEER, None, 0, PROJECT, CACHED, local_rows, PRECISION)


@triton.jit
def global_select(logits, top, defaults, mapping, ledger, ids, weights, plans,
                  SPLIT: tl.constexpr, PEER: tl.constexpr, CPU: tl.constexpr):
    row = tl.program_id(0)
    global_route._batch(logits+row*512, top+row*10, defaults+row*10, mapping, ledger+row*11,
                        ids+row*40, weights+row*40, plans+row*PLAN_STRIDE, SPLIT, PEER, CPU)


@triton.jit
def global_merge(logits, top, defaults, plans, ledger, out, peer_out, cpu_out, pf, cf, epoch):
    row = tl.program_id(0)
    global_route._merge(logits+row*512, top+row*10, defaults+row*10, plans+row*PLAN_STRIDE,
                        ledger+row*11, None, out+row*1536, peer_out+row*768, cpu_out+row*768,
                        pf, cf, epoch)

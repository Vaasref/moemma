"""Expand only selected activations directly into the mapped CPU slot."""
import triton
import triton.language as tl

from ...runtime.bitmap_kernels import select_slots


@triton.jit
def stage(inputs, masks, bank, table, x, ids, units, slots, active,
          H: tl.constexpr, E: tl.constexpr, K: tl.constexpr, STRIDE: tl.constexpr, first):
    row = tl.program_id(0)
    if row < active:
        count = select_slots(masks, bank, table, ids, units, slots, E, K, STRIDE, first, H * 4)
        if count > 0:
            col = tl.arange(0, triton.next_power_of_2(H))
            values = tl.load(inputs + row * (STRIDE // 2) + col, col < H, 0.)
            for copy in range(count):
                tl.store(x + (row * K + copy) * H + col, values, col < H)

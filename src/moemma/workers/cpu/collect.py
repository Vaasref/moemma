"""Publish a single CPU decode row from the registered slot."""
import torch
import triton
import triton.language as tl


@triton.jit
def _collect(src, counts, slot, output, flag, epoch, width: tl.constexpr, block: tl.constexpr):
    col = tl.arange(0, block)
    # The CPU leaves the old payload in place on an empty job.
    active = tl.load(counts + slot) != 0
    values = tl.load(src + col, active & (col < width), 0., volatile=True)
    tl.store(output + col, values, col < width)
    tl.debug_barrier()
    tl.atomic_xchg(flag, epoch, sem="release", scope="gpu")


class DecodeCollector:
    def __init__(self, runtime, output, flag):
        self.ext = runtime.ext
        self.host = runtime.host
        self.output = output
        self.flag = flag
        self.width = output.numel()
        self.block = triton.next_power_of_2(self.width)
        counts = torch.empty(1, device=output.device, dtype=torch.int32)
        kernel = _collect.warmup(output, counts, 3, output, flag, 3, self.width, self.block,
                                 grid=(1,), num_warps=4)
        self.launch = kernel[(1, 1, 1)]

    def __call__(self, handle, epoch, stream):
        seq, slot, _, _, _, _, counts = handle
        src = self.host.slots[slot]
        self.ext.exl3_moe_flag_wait(src["done"], seq, self.host.gpu_base_ptr + 128)
        self.launch(src["out_dev"], counts.data_ptr(), slot, self.output.data_ptr(),
                    self.flag.data_ptr(), epoch, self.width, self.block, stream=stream)
        self.ext.exl3_moe_flag_write(src["consumed"], seq)


class PushCollector:
    """One CPU lane owns the native issue and the return DMA until publication."""

    def __init__(self, runtime, output):
        self.ext = runtime.ext
        self.host = runtime.host
        self.output = output

    def __call__(self, handle, epoch, stream):
        from ...providers.transfer import push_row

        seq, slot = handle[:2]
        src = self.host.slots[slot]
        self.ext.exl3_moe_flag_wait(src["done"], seq, self.host.gpu_base_ptr + 128)
        push_row(self.output, src["out"])
        self.ext.exl3_moe_flag_write(src["consumed"], seq)

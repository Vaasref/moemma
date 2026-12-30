"""Publish an entire layer's prompt, then join at the residual addition."""
import torch
import triton
import triton.language as tl

from ..providers.session import PendingRows
from .bitmap import Frame
from .bitmap_kernels import consume, packet, weighted
from .worker_engine import Engine
from .publication import Channel


@triton.jit
def prepare(inputs, activation, bitmap, bank, ids, coeff, mapping, owners, priority,
            weights, available, rows, first, H: tl.constexpr, E: tl.constexpr,
            K: tl.constexpr, STRIDE: tl.constexpr, expected=None):
    row = tl.program_id(0)
    j = tl.arange(0, triton.next_power_of_2(K))
    source = row * K + j
    loaded_expert = tl.load(ids + source, j < K, -1)
    expert = loaded_expert.to(tl.int32)
    loaded_value = tl.load(coeff + source, j < K, 0.)
    value = loaded_value.to(tl.float32)
    owner = tl.load(owners + expert, expert >= 0, -1)
    local = tl.load(mapping + expert, expert >= 0, -1)
    valid = (owner > 0) & (local < 0) & (value != 0.)
    if expected is not None:
        tl.store(expected + row, tl.sum(valid.to(tl.int32), 0))
    packet(inputs, activation, bitmap, bank, priority, weights, available, row, expert,
           valid, value, 0., first, H, E, K, rows, STRIDE)
    tl.store(ids + source, local, j < K)


@triton.jit
def reduce_prompt(weights, available, outputs, result, C: tl.constexpr, H: tl.constexpr):
    row = tl.program_id(0)
    a, _, _ = consume(weights, available, row, C, tl.num_programs(0))
    values = weighted(outputs, a, row, C, H)
    col = tl.arange(0, triton.next_power_of_2(H))
    tl.store(result + row * H + col, values, col < H)


class PromptResult(PendingRows):
    def __init__(self, item):
        self.item = item

    def collect(self):
        frame = self.item.frame
        device = frame.span.device
        frame.wait_for_slots(self.item.channel.exchange)
        rows, _, width = frame.outputs.shape
        result = torch.empty((rows, width), device=device, dtype=torch.float)
        reduce_prompt[(rows,)](*frame.arrays(), result, frame.capacity, width, num_warps=4)
        return result


class Prompt:
    complete = True

    def __init__(self, batch):
        self.batch = batch
        self.order = batch.order
        runtime = batch.runtime
        self.base = runtime.layer._split_map.clone()
        self.base[runtime.primary:] = -1
        self.channel = Channel(runtime.streams.exchange)
        for spec, backend in self.order.assignments:
            tile = getattr(backend, "prompt_rows", None)
            rows = tile(runtime) if tile else spec.rows
            Engine(spec, backend, runtime, self.order.layout, rows, self.channel)

    def issue(self, runtime, y, ids, weights):
        mapping = runtime.cache.prefill_map(self.base) if runtime.cache else self.base
        order = self.order
        rows = len(ids)
        frame = Frame(order.layout, rows, order.k, y.device)
        if self.channel.exchange.native:
            frame.map_flags()
        prepare[(rows,)](y, *frame.destinations(), ids, weights, mapping, self.batch.owners,
                         order.priority, frame.weights, frame.available, rows, order.first,
                         order.width, self.batch.experts, order.k, order.layout.size, frame.expected, num_warps=4)
        item = self.channel.publish(frame, torch.cuda.current_stream(y.device))
        return None, ("peer_prefill", [PromptResult(item)], None)

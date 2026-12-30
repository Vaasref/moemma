"""Recover a canonical EXL3 expert when its host slot is unavailable."""
from concurrent.futures import ThreadPoolExecutor

import torch


def read_field(layer, prefix, name, target):
    key = prefix + "." + name
    tensor = layer.config.stc.get_tensor(key, "cpu", float2half=name != "trellis",
                                         no_defer=True, arena=False)
    if tensor.shape != target.shape or tensor.dtype != target.dtype:
        raise ValueError(f"Incompatible checkpoint tensor for expert slot: {key}")
    return tensor


def read_projection(layer, index, first, count, example):
    linears = layer._split_saved_lists_ref()[index]
    tensors = []
    for field in ("trellis", "suh", "svh"):
        target = getattr(example, field)
        values = []
        for expert in range(first, first + count):
            values.append(read_field(layer, linears[expert].key, field, target))
        tensors.append(torch.stack(values))
    return tuple(tensors)


@torch.inference_mode()
def refill(layer, projections, expert, destination, stream):
    copies = []
    for linears, slot in zip(projections, destination, strict=True):
        if slot is None:
            continue
        key = linears[expert].key
        for field in ("trellis", "suh", "svh", "bias"):
            target = getattr(slot, field, None)
            if target is not None:
                source = read_field(layer, key, field, target)
                copies.append((target, source))
    with torch.cuda.stream(stream):
        for target, source in copies:
            target.copy_(source, non_blocking=True)
        return stream.record_event()


class Pending:
    def __init__(self, future, pending):
        self.pending = pending
        self.future = future

    def query(self):
        if not self.future.done():
            return False
        event = self.future.result()
        if not event.query():
            return False
        self.pending.discard(self)
        return True


class CheckpointQueue:
    """One reader per cache pool. Writes only to reserved staging slots."""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = set()

    def submit(self, cache, expert, slot):
        future = self.executor.submit(refill, cache.layer, cache.checkpoint, expert,
                                      cache.slots[slot], cache.stream)
        job = Pending(future, self.pending)
        self.pending.add(job)
        return job

    def drain(self):
        self.executor.shutdown(wait=True)
        for job in self.pending:
            event = job.future.result()
            event.synchronize()
        self.pending.clear()

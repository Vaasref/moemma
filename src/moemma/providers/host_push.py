"""Aggregate transport for explicit submissions and IPC timing."""
from threading import Lock

import torch

from .protocol.completion import OrderBinding, HostCompletion, POSTED


class Packet:
    def __init__(self, rows, width, k):
        self.row = torch.empty((rows, width), dtype=torch.float16, pin_memory=True)
        self.ids = torch.empty((rows, k), dtype=torch.long, pin_memory=True)
        self.weights = torch.empty((rows, k), dtype=torch.float16, pin_memory=True)
        self.ready = torch.cuda.Event()

    def stage(self, inputs, ids, weights, stream):
        with torch.cuda.stream(stream):
            self.row.copy_(inputs.view_as(self.row), non_blocking=True)
            self.ids.copy_(ids, non_blocking=True)
            self.weights.copy_(weights, non_blocking=True)
            self.ready.record(stream)
        return self.row, self.ids, self.weights, self.ready


class Lane:
    """Only one width can be in flight on this lane at a time."""

    def __init__(self):
        self.busy = Lock()
        self.packets = {}

    def bind(self, rows, width, k):
        if rows not in self.packets:
            self.packets[rows] = Packet(rows, width, k)


class Channel:
    """One optional packet in flight and one reserved for a scheduled join."""

    def __init__(self, bank, device):
        self.bank = bank
        self.stream = torch.cuda.Stream(device=device)
        self.optional = Lane()
        self.required = Lane()
        self.error = None
        self.dropped = 0

    def submit(self, worker, inputs, stream, epoch, required):
        if self.error is not None:
            raise self.error
        lane = self.required if required else self.optional
        if not lane.busy.acquire(blocking=False):
            if required:
                raise RuntimeError("Previous required submission has not joined")
            return None
        try:
            slot = lane.packets[worker.rows]
            packet = slot.stage(inputs, worker.ids, worker.weights, stream)
            future = self.bank.executor.submit(self.run, worker, epoch, packet, lane)
        except BaseException:
            lane.busy.release()
            raise
        self.bank.pending = future
        return HostCompletion(future) if required else POSTED

    def run(self, worker, epoch, packet, lane):
        try:
            if self.error is not None:
                raise self.error
            try:
                result = self.bank.evaluate(worker.index, epoch, *packet, per_expert=worker.per_expert)
            except (ConnectionError, EOFError, TimeoutError):
                if lane is self.required:
                    raise
                self.dropped += 1
                return
            if result is not None:
                worker.push(*result)
                self.bank.published += 1
        except BaseException as error:
            self.error = error
            raise
        finally:
            lane.busy.release()


class PushWorker(OrderBinding):
    def __init__(self, channel, index, ids, weights, output, flag, per_expert=False):
        self.per_expert = per_expert
        from ..runtime.opportunistic_kernels import _publish
        from ..runtime.streams import _bind

        self.channel = channel
        self.index = index
        self.ids = ids
        self.weights = weights
        self.rows = len(ids)
        channel.optional.bind(self.rows, output.size(-1), ids.size(-1))
        channel.required.bind(self.rows, output.size(-1), ids.size(-1))
        self.output = output.view(-1)
        self.staging = torch.empty(output.numel(), dtype=torch.float32, pin_memory=True)
        self.publish = _bind(_publish, flag, None)

    def submit(self, inputs, stream, epoch, required):
        return self.channel.submit(self, inputs, stream, epoch, required)

    @torch.inference_mode()
    def push(self, epoch, values):
        stream = self.channel.stream
        with torch.cuda.stream(stream):
            self.staging.copy_(torch.from_numpy(values))
            from .transfer import push_row
            push_row(self.output, self.staging)
            self.publish(epoch, stream=stream.cuda_stream)
        # Only the transport thread waits for its staging buffer to be reusable.
        stream.synchronize()

"""Main-side scheduling. No tensor, device or ExLlama imports are needed."""
from ..providers.protocol.completion import (
    HostCompletion, POSTED, StreamJoin, Worker,
)


def should_join(haste, layer, epoch):
    """Spread waits across layers and rotate them each generation round."""
    if haste == 0 or haste == 1:
        return haste == 0
    phase = (epoch * 0.6180339887498949) % 1
    return int(layer * haste + phase) == int((layer + 1) * haste + phase)


class Auxiliary:
    """One reusable set of buffers shared by decode and verification."""

    def __init__(self, decode: Worker, verify: Worker | None = None, *, best_effort=False):
        self.decode = decode
        self.verify = verify
        self.best_effort = best_effort
        self.busy = None
        self.wait = False

    def issue(self, inputs, stream, epoch, required, verifying):
        ordered = self.wait and required
        self.wait = False
        worker = self.verify if verifying else self.decode
        required = required and not self.best_effort
        # A queued wait orders required reuse, but an optional round must
        # skip an occupied worker even when the previous round waited.
        if not ordered and self.busy is not None and not self.busy.query():
            if not required:
                return
            self.wait_for_completion(stream)
        if worker is None:
            if required:
                raise RuntimeError("Required worker has no verification binding")
            return
        self.busy = worker.submit(inputs, stream, epoch, required)
        if self.busy is POSTED:
            self.busy = None
            if required:
                raise RuntimeError("Required work needs a completion")
            return
        if not required and isinstance(self.busy, StreamJoin):
            raise RuntimeError("Optional work must publish independently")
        if required and self.busy is None:
            raise RuntimeError("Required worker declined its work")
        self.wait = required

    def wait_for_completion(self, stream):
        if isinstance(self.busy, HostCompletion):
            self.busy.wait()
        else:
            stream.wait_event(self.busy)

    def join(self, stream):
        if isinstance(self.busy, StreamJoin):
            self.busy.enqueue(stream)
            self.busy = None
        elif self.wait:
            self.wait_for_completion(stream)
            if isinstance(self.busy, HostCompletion):
                self.busy = None


class MainNode:
    """Choose whether to observe the current layer's selected slots before merging."""

    def __init__(self, layer, haste, auxiliaries, *, adaptive=False):
        self.layer = layer
        self.haste = haste
        self.auxiliaries = tuple(auxiliaries)
        self.decode_order = self.verify_order = self.active_order = None
        self.epoch = 0
        self.adaptive = adaptive
        self.next_required = False if adaptive else should_join(haste, layer, 1)
        self.required = False
        if haste == 0:
            for node in self.auxiliaries:
                if node.best_effort:
                    raise ValueError("Haste zero needs every active worker to support waits")

    def issue(self, inputs, stream, verifying=False):
        self.epoch += 1
        self.required = self.next_required
        if not self.adaptive:
            self.next_required = should_join(self.haste, self.layer, self.epoch + 1)
        order = self.verify_order if verifying else self.decode_order
        self.active_order = order
        if order:
            order.issue(inputs, stream)
            return self.epoch
        for node in self.auxiliaries:
            node.issue(inputs, stream, self.epoch, self.required, verifying)
        return self.epoch

    def join(self, stream):
        if self.active_order:
            self.active_order.wait_for_slots()
            return
        for node in self.auxiliaries:
            node.join(stream)

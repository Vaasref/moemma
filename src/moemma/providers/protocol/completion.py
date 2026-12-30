"""Completion values for device workers and asynchronous host adapters."""
from typing import Protocol


class Completion(Protocol):
    def query(self) -> bool:
        """True when the worker has released its input and published its output."""
        ...


class Posted:
    """Optional work with independent input storage and worker-owned publication."""


POSTED = Posted()


class StreamJoin:
    """Queue a required result on the issuing stream after local compute."""

    def enqueue(self, stream):
        raise NotImplementedError


class HostCompletion:
    """A host future must finish before its result or staging buffers are used."""

    def __init__(self, future):
        self.future = future

    def query(self):
        return self.future.done()

    def wait(self):
        self.future.result(timeout=30)


class OrderBinding:
    """Optional GPU views shared by the work order and its completion ticket."""

    order = None

    def bind_order(self, order):
        self.order = order


class Worker(Protocol):
    def submit(self, inputs, stream, epoch: int, required: bool) -> Completion | StreamJoin | Posted | None:
        """Enqueue a bound layer's work. Only optional submissions may decline."""
        ...

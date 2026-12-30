"""Adapter for accelerator transports with a stream-visible completion word."""
from copy import copy

import torch

from .protocol.completion import OrderBinding
from .protocol import Port


def check_host_plane(dest, shape):
    if (dest.device.type != "cpu" or dest.dtype != torch.float32 or
            dest.shape != shape or not dest.is_contiguous()):
        raise ValueError("Expected a contiguous host FP32 result matching the worker")


class Direct:
    def __init__(self, peer):
        self.peer = peer
        self.bind_experts = getattr(peer, "bind_experts", None)
        self.native_route = getattr(peer, "native_route", None)
        self.prefill = getattr(peer, "prefill", None)
        self.expert_sources = getattr(peer, "expert_sources", None)

    def bind(self, spec, runtime, ids, weights):
        peer = self.peer
        rows = len(ids)
        worker = Submit(peer, ids, weights)
        output = peer.returned if rows == 1 else peer.verify_out
        return Port(worker, output, peer.flag, 0, access=getattr(peer, "access", None))


class Submit(OrderBinding):
    def __init__(self, peer, ids, weights):
        self.peer = peer
        self.ids = ids
        self.weights = weights

    def bind_host(self, output):
        redirect = getattr(self.peer, "redirect_host", None)
        if redirect is None:
            raise ValueError("Worker does not support mapped host returns")
        peer = copy(self.peer)
        peer.redirect_host(output)
        return Submit(peer, self.ids, self.weights)

    def submit(self, inputs, stream, epoch, required):
        if len(self.ids) == 1:
            return self.peer.start(inputs, self.ids, stream, self.weights, epoch)
        self.peer.verify(inputs, self.ids, self.weights, epoch)
        return self.peer.done

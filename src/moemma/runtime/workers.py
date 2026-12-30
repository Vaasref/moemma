"""Bind the main node's static routes to local asynchronous transports."""
import torch

from .nodes import Auxiliary, MainNode


class PeerWorker:
    def __init__(self, runtime, batch):
        self.peer = runtime.peer
        self.ids = batch.peer_ids
        self.weights = batch.peer_weights
        self.verify = batch is not runtime
        self.issued = None if self.verify else runtime.issued
        self.publish = runtime.publish_peer
        if not self.verify and not self.peer.packed:
            self.input = torch.empty((1, 768), device=runtime.device, dtype=torch.half)
            self.indices = torch.empty_like(self.ids)
            self.coefficients = torch.empty_like(self.weights)

    def submit(self, inputs, stream, epoch, required):
        peer = self.peer
        if self.verify:
            peer.verify(inputs, self.ids, self.weights, epoch)
            return peer.done
        if self.issued is not None:
            self.issued[1] += 1
        ids, weights = self.ids, self.weights
        if not peer.packed:
            self.input.copy_(inputs)
            self.indices.copy_(ids)
            self.coefficients.copy_(weights)
            inputs, ids, weights = self.input, self.indices, self.coefficients
        event = peer.start(inputs, ids, stream, weights, epoch)
        if peer.signal:
            return event
        self.publish(epoch, peer.transport.cuda_stream)
        return peer.transport.record_event()


def bind_peer(runtime, batch):
    factory = getattr(runtime.peer, "bind_worker", None)
    if factory is None:
        return PeerWorker(runtime, batch)
    return factory(batch.peer_ids, batch.peer_weights, verifying=batch is not runtime)


def bind_nodes(runtime):
    nodes = []
    batch = runtime.verification
    # Let the peer transfer overlap CPU slot reuse and its possible wait.
    if runtime.peer:
        verify = bind_peer(runtime, batch) if batch else None
        optional = getattr(runtime.peer, "best_effort", False)
        nodes.append(Auxiliary(bind_peer(runtime, runtime), verify, best_effort=optional))
    if runtime.cpu_n:
        from ..workers.cpu.executor import bind
        nodes.append(bind(runtime, batch))
    layer = runtime.layer.cpu_layer_idx if nodes else 0
    return MainNode(layer, runtime.haste, nodes)

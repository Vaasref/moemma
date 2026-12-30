"""One ordered, asynchronous host channel for a portable decode worker."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .protocol.completion import HostCompletion
from .protocol.evaluation import evaluate


class HostBank:
    """Keep the transport alive across all layer bindings."""
    def __init__(self, count, transport, label="Worker"):
        self.count = count
        self.label = label
        self.transport = transport
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.channel = None
        self.published = 0
        self.requests = self.picks = self.merged = 0

    def layer(self, index, module):
        if hasattr(self.transport, "bind_layer"):
            self.transport.bind_layer(index, module)
        return HostLayer(self, index)

    def bind_worker(self, layer, ids, weights):
        """Compatibility adapter for standalone callers with caller-supplied output."""
        return Layer(self, layer, ids, weights)

    def evaluate(self, layer, epoch, row, ids, weights, ready, per_expert=False):
        if ready is not None:
            ready.synchronize()
        inputs = np.asarray(row, dtype=np.float16)
        inputs = inputs.reshape(-1, inputs.shape[-1] if inputs.ndim == 2 else 768)
        indices = np.asarray(ids)
        indices = indices.reshape(len(inputs), -1)
        values = np.asarray(weights, dtype=np.float32)
        values = values.reshape(indices.shape)
        active = values != 0
        if not active.any():
            return None
        picks = indices[active]
        if picks.min() < 0 or picks.max() >= self.count:
            raise ValueError("Nonzero pick outside the assigned expert range")
        self.requests += 1
        self.picks += len(picks)
        result = evaluate(self.transport, layer, epoch, inputs, indices, values, per_expert)
        output = np.array(result, dtype=np.float32, copy=True)
        expected = (*indices.shape, inputs.shape[1]) if per_expert else inputs.shape
        if output.shape != expected or not np.all(np.isfinite(output)):
            raise ValueError("Invalid worker result")
        return epoch, output.reshape(-1)

    def close(self):
        try:
            if self.pending is not None:
                self.pending.result(timeout=30)
        finally:
            try:
                self.transport.close()
            finally:
                self.executor.shutdown()
        print(f"{self.label} | {self.requests} requests | {self.picks} picks | "
              f"{self.published} published | {self.merged} standalone merges")


class Layer:
    def __init__(self, bank, layer, ids, weights):
        self.bank = bank
        self.layer = layer
        self.ids = ids
        self.weights = weights
        self.pending = None
        self.staging = None
        self.rows = 1
        if ids is not None and ids.ndim == 2:
            self.rows = len(ids)

    def stage(self, inputs, stream):
        if stream is None:
            return np.array(inputs, copy=True), np.array(self.ids), np.array(self.weights), None
        import torch
        with torch.cuda.stream(stream):
            if self.staging is None:
                self.staging = (torch.empty(self.rows*768, dtype=torch.float16, pin_memory=True),
                                torch.empty(self.rows*10, dtype=torch.long, pin_memory=True),
                                torch.empty(self.rows*10, dtype=torch.float16, pin_memory=True))
                self.ready = torch.cuda.Event()
            row, ids, weights = self.staging
            row.copy_(inputs.reshape(-1), non_blocking=True)
            ids.copy_(self.ids.reshape(-1), non_blocking=True)
            weights.copy_(self.weights.reshape(-1), non_blocking=True)
            self.ready.record(stream)
            return row, ids, weights, self.ready

    def submit(self, inputs, stream, epoch, required):
        previous = self.bank.pending
        if previous is not None:
            if not required and not previous.done():
                return None
            previous.result(timeout=30)
        packet = self.stage(inputs, stream)
        self.pending = self.bank.executor.submit(self.bank.evaluate, self.layer, epoch, *packet)
        self.bank.pending = self.pending
        return HostCompletion(self.pending)

    def publish(self, epoch, output, flag=None):
        if flag is None:
            flag = output[768:]
            output = output[:768]
            flag.zero_()
            value = 1
        else:
            value = epoch
        if self.pending is None or not self.pending.done():
            return
        result = self.pending.result()
        self.pending = None
        if result is None or result[0] != epoch:
            return
        import torch
        destination = output.view(-1)
        destination.copy_(torch.from_numpy(result[1]), non_blocking=True)
        flag.fill_(value)
        self.bank.merged += 1


class HostLayer:
    def __init__(self, bank, index):
        self.bank = bank
        self.index = index

    def bind_experts(self, spec, runtime, ids, weights):
        from .host_bitmap import HostReader
        from .protocol import BitmapPort
        worker = HostReader(self.bank, self.index, ids, weights, runtime.layer.expert_size)
        return BitmapPort(worker, shift=-spec.start)

    def bind(self, spec, runtime, ids, weights, per_expert=False):
        import torch
        from .host_push import Channel, PushWorker
        from .protocol import Port

        if self.bank.channel is None:
            self.bank.channel = Channel(self.bank, runtime.device)
        layer = getattr(runtime, "layer", None)
        width = getattr(layer, "expert_size", 768)
        rows = ids.numel() if per_expert else len(ids)
        output = torch.empty((rows, width), device=runtime.device, dtype=torch.float32)
        flag = torch.zeros(1, device=runtime.device, dtype=torch.long)
        worker = PushWorker(self.bank.channel, self.index, ids, weights, output, flag, per_expert)
        return Port(worker, output, flag, -spec.start)

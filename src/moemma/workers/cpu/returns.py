"""The CPU queue owns one mapped native slot until its vectors are published."""
import torch

from .slots import RequiredSlot
from ...providers.protocol import BitmapPort


class ExpertWorker:
    def native_bitmap(self, builder, engine):
        packet = self.inputs, self.job.ids, self.job.weights
        return builder.cpu(engine, packet, self.job)

    def native_probe(self, builder, engine, width):
        x = self.inputs.new_empty((width, self.width))
        ids = self.job.ids.new_empty((width, 1))
        weights = self.job.weights.new_empty((width, 1))
        return builder.cpu(engine, (x, ids, weights), self.job)

    def __init__(self, channel, runtime, ids, weights, inputs):
        self.rows, self.k = ids.shape
        self.probe_capacity = runtime.host.cap_rows
        self.width = runtime.layer.expert_size
        self.inputs = inputs
        self.expanded = self.inputs.view(self.rows, self.k, self.width)
        self.job = channel.bind(runtime.ext, runtime.layer.cpu_layer_idx, runtime.split,
                                ids.view(-1, 1), weights.view(-1, 1))
        self.job.k = 1
        spec = runtime.host.specs[self.job.layer]
        if (ids.numel() > runtime.host.cap_rows or self.job.width != self.width
                or spec["ho"] != self.width):
            raise ValueError("CPU expert returns need a slot with space for rows times K vectors")
        self.mapped_output = (channel.slot["out_dev"],)

    def run_tile(self, inputs, stream):
        self.expanded.copy_(inputs.view(self.rows, 1, self.width))
        self.job.issue_inputs(self.inputs)
        self.job.enqueue(stream)


def bind(bank, runtime, ids, weights):
    if bank.expert_slots is None:
        bank.expert_slots = RequiredSlot(runtime.host, ids.device)
    # One reader stream serializes use of the mapped slot and its fallback buffers.
    shape = ids.numel(), runtime.layer.expert_size
    key = ids.device, shape
    if key not in bank.expert_buffers:
        bank.expert_buffers[key] = torch.empty(shape, dtype=torch.half, device=ids.device)
    inputs = bank.expert_buffers[key]
    worker = ExpertWorker(bank.expert_slots, runtime, ids, weights, inputs)
    return BitmapPort(worker, shift=runtime.layer._split_spares)

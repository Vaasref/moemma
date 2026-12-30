"""CPU handoff shared by optional mailboxes and ordered mapped returns."""
import ctypes

import torch

from ...providers.protocol.completion import StreamJoin


def issue_slot(job, host, index, counts, inputs, rows):
    slot = host.slots[index]
    seq = host.seq + 1
    accepted = job.issue(
        host.base_ptr, seq, job.layer, rows, job.k, index, 0,
        job.ids, None, None, inputs, job.weights,
        slot["sel_dev"], slot["x_dev"], slot["w_dev"], counts,
        job.width, job.split, slot["data_ready"], slot["consumed"], host.gpu_base_ptr + 128
    )
    if not accepted:
        return None
    host.seq = seq
    return seq


class SlotJob:
    def __init__(self, host, ext, layer, split, ids, weights):
        self.issue = ext.exl3_moe_split_issue_fused
        self.layer = layer
        self.split = split
        self.ids = ids
        self.weights = weights
        spec = host.specs[layer]
        self.width = spec["hi"]
        self.k = spec["topk"]


class RequiredSlot:
    """One spare slot reused only after the previous merge on the same stream."""

    def __init__(self, host, device):
        if host.base_ptr != host.gpu_base_ptr:
            raise ValueError("Mapped returns need identical HIP host and device addresses")
        index = host.num_slots
        if index >= len(host.slots):
            raise ValueError("Reserve a spare CPU slot before binding mapped returns")
        self.host = host
        self.index = index
        self.slot = host.slots[index]
        self.ready = self.slot["done"]
        completed = ctypes.c_uint64.from_address(self.ready)
        host.seq = max(host.seq, completed.value)
        self.counts = torch.zeros(len(host.slots), device=device, dtype=torch.int32)
        self.issued = 0
        self.check = None

    def bind(self, ext, layer, split, ids, weights):
        return RequiredCPU(self, ext, layer, split, ids, weights)


class RequiredCPU(SlotJob, StreamJoin):
    def __init__(self, channel, ext, layer, split, ids, weights):
        parent = super()
        parent.__init__(channel.host, ext, layer, split, ids, weights)
        self.channel = channel
        self.wait = ext.exl3_moe_flag_wait
        self.rows = ids.size(0)
        self.abort = channel.host.gpu_base_ptr + 128

    def submit(self, inputs, stream, epoch, required):
        if not required:
            raise RuntimeError("Mapped slot reuse requires an ordered merge")
        self.issue_inputs(inputs)
        return self

    def issue_inputs(self, inputs):
        channel = self.channel
        self.seq = issue_slot(self, channel.host, channel.index, channel.counts, inputs, self.rows)
        if self.seq is None:
            raise RuntimeError("CPU ring full")
        channel.issued += 1

    def enqueue(self, stream):
        channel = self.channel
        self.wait(channel.ready, self.seq, self.abort)
        if channel.check:
            channel.check(stream)

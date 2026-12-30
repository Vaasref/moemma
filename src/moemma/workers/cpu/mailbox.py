"""Lossy decode submissions to dedicated slots of the persistent CPU worker."""
from contextlib import contextmanager
import ctypes

import torch

from ...providers.protocol.completion import POSTED
from .slots import SlotJob, issue_slot

PROMPT_ROWS = 256 if torch.version.hip else 32


@contextmanager
def reserve_slots(args):
    from exllamav3.model.moe_cpu_host import MOE_MAX_SLOTS, TUNING

    previous = getattr(TUNING, "extra_slots", None)
    native = TUNING.num_slots
    extra = 0
    previous_rows = TUNING.cap_rows
    if getattr(args, "expert_returns", False):
        spare = MOE_MAX_SLOTS - TUNING.num_slots
        if spare < 1:
            raise ValueError("Expert returns need spare CPU slots. Reduce EXL3_MOE_CPU_SLOTS.")
        rows = args.num_draft_tokens + 1 if args.mtp else 1
        if getattr(args, "pp_cpu_budget", None) is None:
            rows = max(rows, PROMPT_ROWS)
        model = getattr(args, "expert_spec", None)
        k = model.k if model else 10
        TUNING.cap_rows = max(previous_rows, rows * k)
        extra = 1
    elif torch.version.hip and args.cpu_budget and args.routing == "local":
        if getattr(args, "letterboxes", False) or args.haste:
            extra = min(4, MOE_MAX_SLOTS - native)

    def partition(config):
        if not extra or previous is not None:
            return
        hosts = getattr(config, "moe_cpu_hosts", {})
        host = hosts.get("text")
        if host is None:
            return
        if host.num_slots != native + extra:
            raise RuntimeError("CPU host did not allocate the requested worker slots")
        # Leave the full shared layout registered. Only native rotation shrinks.
        host.num_slots = native
        host.next_slot %= native
        host.extra_slots = extra

    try:
        if previous is None:
            TUNING.num_slots = native + extra
        else:
            TUNING.extra_slots = extra
        yield partition
    finally:
        TUNING.num_slots = native
        TUNING.cap_rows = previous_rows
        if previous is not None:
            TUNING.extra_slots = previous


class Ring:
    """One producer stream. Native prefill and required work have their own slots."""

    def __init__(self, host, device, reserved=0):
        self.host = host
        self.stream = torch.cuda.current_stream(device).cuda_stream
        self.first = self.next = host.num_slots + reserved
        self.end = len(host.slots)
        self.counts = torch.zeros(self.end, device=device, dtype=torch.int32)
        self.pending = [0] * self.end
        self.posted = self.dropped = 0
        self.done = []
        for slot in host.slots:
            address = host.base_ptr + slot["done"] - host.gpu_base_ptr
            self.done.append(ctypes.c_uint64.from_address(address))

    def post(self, worker, inputs, stream, rows=1):
        index = self.next
        # The producer never waits for space. The native consumer processes jobs in order.
        if stream.cuda_stream != self.stream or self.done[index].value != self.pending[index]:
            self.dropped += 1
            return None
        host = self.host
        slot = host.slots[index]
        seq = issue_slot(worker, host, index, self.counts, inputs, rows)
        if seq is None:
            self.dropped += 1
            return None
        self.posted += 1
        self.pending[index] = seq
        self.next = self.first if index+1 == self.end else index+1
        return slot["done"], slot["out_dev"], seq


class Mailbox(SlotJob):
    def __init__(self, ring, runtime, worker, flag):
        parent = super()
        parent.__init__(runtime.host, runtime.ext, worker.layer, worker.split, worker.ids, worker.weights)
        self.ring = ring
        self.empty = (flag.data_ptr(), worker.out.data_ptr(), -1)
        self.ticket = self.empty

    def take(self):
        ticket = self.ticket
        self.ticket = self.empty
        return ticket

    def post(self, inputs, stream):
        self.ticket = self.ring.post(self, inputs, stream) or self.empty
        return POSTED

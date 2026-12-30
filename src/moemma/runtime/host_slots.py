"""CPU transports whose output remains in a registered host slot through merge."""
import torch

from .nodes import Auxiliary


class HostSlots:
    best_effort = False

    def __init__(self, runtime, verify):
        self.runtime = runtime
        self.host = runtime.host
        self.streams = runtime.streams
        self.batch = Auxiliary(verify, verify) if verify else None
        self.verifying = False
        self.ticket = None
        self.busy = None

    def issue(self, inputs, stream, epoch, required, verifying):
        self.verifying = verifying
        self.ticket = None
        if verifying:
            self.batch.issue(inputs, stream, epoch, required, True)
        elif self.runtime.direct:
            self.ticket = self.issue_mapped(inputs, stream, required)
        else:
            self.ticket = self.issue_pull(inputs, stream, epoch)

    def submit_cpu(self, inputs):
        r = self.runtime
        handle = self.host.submit_issue_fused(
            r.layer.cpu_layer_idx, inputs, r.early_ids, r.cpu_weights, None, None, r.split
        )
        if handle is None:
            raise RuntimeError("Expected one contiguous CPU row")
        if r.issued is not None:
            r.issued[2] += 1
        return handle[0]

    def issue_mapped(self, inputs, stream, required):
        if stream.cuda_stream != self.streams.decode_stream:
            raise RuntimeError("Mapped slots require one decode stream")
        slot = self.host.next_slot
        last = self.streams.pending.get(slot)
        if last is not None:
            if self.streams.done[slot][0] != last:
                if not required:
                    return None
                self.wait_slot(slot, last)
            # One decode stream orders the previous read before reuse.
            self.host.slot_last_seq[slot] = 0
        seq = self.submit_cpu(inputs)
        self.streams.pending[slot] = seq
        return slot, seq

    def wait_slot(self, slot, seq):
        self.runtime.ext.exl3_moe_flag_wait(
            self.host.slots[slot]["done"], seq, self.host.gpu_base_ptr + 128
        )

    def issue_pull(self, inputs, stream, epoch):
        if self.busy is not None and not self.busy.query():
            return None
        slot = self.host.next_slot
        last = self.streams.slots.get(slot)
        if last is not None and not last.query():
            return None
        seq = self.submit_cpu(inputs)
        worker = self.streams.worker
        worker.wait_stream(stream)
        with torch.cuda.stream(worker):
            self.wait_slot(slot, seq)
            self.runtime.publish_cpu(epoch)
        return slot, seq

    def join(self, stream):
        if self.verifying:
            self.batch.join(stream)
        elif self.ticket is not None:
            self.wait_slot(*self.ticket)

    def merge(self, epoch):
        slot, seq = self.ticket
        r = self.runtime
        if r.direct:
            r.pulls[slot](epoch, seq=seq)
            return
        r.pulls[slot](epoch)
        # Both the producer and the speculative read must release the slot.
        worker = self.streams.worker
        worker.wait_stream(torch.cuda.current_stream(r.device))
        with torch.cuda.stream(worker):
            r.ext.exl3_moe_flag_write(self.host.slots[slot]["consumed"], seq)
            self.busy = self.streams.slots[slot] = worker.record_event()

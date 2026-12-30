import torch

from ...runtime.nodes import Auxiliary
from ...providers.protocol.completion import OrderBinding, StreamJoin


class CollectOnJoin(StreamJoin):
    def __init__(self, collect, handle, epoch):
        self.collect = collect
        self.handle = handle
        self.epoch = epoch

    def enqueue(self, stream):
        self.collect(self.handle, self.epoch, stream.cuda_stream)


class CpuWorker(OrderBinding):
    def __init__(self, runtime, batch):
        self.mailbox = None
        self.collect = None
        self.published = None
        self.host = runtime.host
        self.layer = runtime.layer.cpu_layer_idx
        self.split = runtime.split
        self.streams = runtime.streams
        self.weights = batch.cpu_weights
        self.out = batch.cpu_out
        if batch is runtime:
            self.ids = runtime.early_ids
            self.publish = runtime.publish_cpu
            self.issued = runtime.issued
            self.push = runtime.cpu_transfer == "push"
            if self.push:
                self.ext = runtime.ext
        else:
            self.ids = batch.cpu_ids
            self.publish = batch.publish
            self.issued = None
            self.push = False

    def bind_slot(self, slot, ext):
        if self.host is not slot.host:
            raise ValueError("CPU slot belongs to a different worker")
        return slot.bind(ext, self.layer, self.split, self.ids, self.weights)

    def bind_sum(self, out, pool):
        publish = self.collect

        def finish(handle, epoch, stream):
            if pool is not None and pool.enabled:
                publish(handle, epoch, stream)
            else:
                self.host.submit_collect_fused(handle, out)

        self.collect = finish

    def submit(self, inputs, stream, epoch, required):
        if not required and self.mailbox is not None:
            return self.mailbox.post(inputs, stream)
        slot = self.host.next_slot
        last = self.streams.slots.get(slot)
        if last is not None and not last.query():
            if not required:
                return None
            stream.wait_event(last)
        handle = self.host.submit_issue_fused(
            self.layer, inputs, self.ids, self.weights, None, None, self.split
        )
        if handle is None:
            raise RuntimeError("CPU worker slot cannot hold this batch")
        if self.issued is not None:
            self.issued[2] += 1
        if required and self.collect is not None:
            # The next issue already waits for the slot's consumed signal.
            self.streams.slots.pop(slot, None)
            return CollectOnJoin(self.collect, handle, epoch)
        worker = self.streams.worker
        if self.collect is not None:
            # CPU completion already orders publication after the input copy.
            # No additional main-to-worker event is needed for decode.
            torch.cuda.set_stream(worker)
            try:
                self.collect(handle, epoch, worker.cuda_stream)
                event = self.published[slot]
                event.record(worker)
            finally:
                torch.cuda.set_stream(stream)
            self.streams.slots[slot] = event
            return event
        worker.wait_stream(stream)
        with torch.cuda.stream(worker):
            self.collect_result(handle, epoch, worker.cuda_stream)
            event = worker.record_event()
            self.streams.slots[slot] = event
            return event

    def collect_result(self, handle, epoch, stream):
        if self.push:
            seq, slot = handle[:2]
            self.push_result(slot, seq)
        else:
            self.out.zero_()
            self.host.submit_collect_fused(handle, self.out)
        self.publish(epoch, stream)

    def push_result(self, slot, seq):
        from ...providers.transfer import push_row

        src = self.host.slots[slot]
        self.ext.exl3_moe_flag_wait(src["done"], seq, self.host.gpu_base_ptr + 128)
        push_row(self.out, src["out"])
        self.ext.exl3_moe_flag_write(src["consumed"], seq)


def bind(runtime, batch):
    verify = CpuWorker(runtime, batch) if batch else None
    if runtime.cpu_transfer in ("mapped", "pull"):
        from ...runtime.host_slots import HostSlots
        runtime.borrowed = HostSlots(runtime, verify)
        return runtime.borrowed
    return Auxiliary(CpuWorker(runtime, runtime), verify)


class Bank:
    def __init__(self, spec):
        self.spec = spec
        self.count = spec.count
        self.ring = None
        self.expert_slots = None
        self.expert_buffers = {}

    def close(self):
        pass

    def layer(self, index, module):
        return self

    def bind_prefill(self, runtime, first, count):
        if self.spec.pp_cpu_budget is not None:
            return None
        return ResidentPrompt(runtime, first, count)

    def native_route(self, lane, runtime, ids, weights, mass, snapshot):
        from ...runtime.native.binding import cpu_route
        host = runtime.host
        if len(host.slots) <= host.num_slots:
            raise RuntimeError("No reserved CPU dispatch slot")
        spec = host.specs[runtime.layer.cpu_layer_idx]
        if spec["topk"] != ids.numel() or spec["hi"] != lane.output.size(1) or spec["ho"] != lane.output.size(1):
            raise RuntimeError("Unsupported CPU packet shape")
        packet = ids, weights, mass, torch.empty_like(lane.output)
        route = cpu_route(lane, runtime, packet, snapshot)
        return route, runtime.layer._split_spares

    def bind_experts(self, spec, runtime, ids, weights):
        from .returns import bind
        return bind(self, runtime, ids, weights)

    def prompt_rows(self, runtime):
        from .mailbox import PROMPT_ROWS
        capacity = runtime.host.cap_rows // runtime.layer.num_experts_per_tok
        return min(PROMPT_ROWS, capacity)

    def bind(self, spec, runtime, ids, weights):
        from types import SimpleNamespace
        from ...providers.protocol import Port
        from ...runtime.streams import _bind
        from ...runtime.opportunistic_kernels import _publish

        flag = torch.zeros(1, device=runtime.device, dtype=torch.long)
        output = torch.zeros((len(ids), getattr(runtime.layer, "expert_size", 768)), device=runtime.device)
        publish = _bind(_publish, flag, None) if len(ids) > 1 else None
        batch = SimpleNamespace(cpu_ids=ids, cpu_weights=weights, cpu_out=output, publish=publish)
        worker = CpuWorker(runtime, batch)
        if len(ids) == 1 and getattr(runtime, "letterboxes", False):
            from .collect import PushCollector
            worker.collect = PushCollector(runtime, output)
            return Port(worker, output, flag, runtime.layer._split_spares)
        if len(ids) == 1:
            from .collect import DecodeCollector
            worker.collect = DecodeCollector(runtime, output, flag)
            worker.published = []
            if runtime.haste and getattr(runtime.host, "extra_slots", 0):
                from .mailbox import Mailbox, Ring
                if self.ring is None:
                    self.ring = Ring(runtime.host, runtime.device)
                worker.mailbox = Mailbox(self.ring, runtime, worker, flag)
            elif runtime.haste:
                for _ in range(runtime.host.num_slots):
                    worker.published.append(torch.cuda.Event())
        bind_sum = worker.bind_sum if len(ids) == 1 else None
        return Port(worker, output, flag, runtime.layer._split_spares, bind_sum=bind_sum, mailbox=worker.mailbox)


class ResidentPrompt:
    def __init__(self, runtime, first, count):
        self.first = first
        self.end = first + count
        self.stream = runtime.streams.worker
        self.host = runtime.host
        self.index = runtime.layer.cpu_layer_idx
        self.origin = runtime.split - runtime.layer._split_spares

    def __call__(self, y, ids, weights, mapping):
        from ...providers.session import PendingRows
        owned = (ids >= self.first) & (ids < self.end) & (mapping[ids] == -1)
        picks = torch.where(owned, ids-self.origin, -1)
        self.stream.wait_stream(torch.cuda.current_stream(y.device))
        with torch.cuda.stream(self.stream):
            out = self.host.submit(self.index, y, picks, weights)
        return PendingRows(self.stream, out, y, picks, weights)

"""Immutable order spans and single-consumer letterboxes."""
from functools import cache

import torch

from ..providers.protocol.bitmap import Layout
from . import bitmap_kernels as kernels
from .worker_engine import Engine
from .publication import Channel
from .streams import bind_buffers


@cache
def supports_mapped_flags(device):
    from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer
    with torch.cuda.device(device):
        flags = torch.zeros(2, dtype=torch.float, pin_memory=True)
        if cuda_host_get_device_pointer(flags.data_ptr()) != flags.data_ptr():
            return False
        observed = torch.empty(1, dtype=torch.int32, device=device)
        kernels.probe_flags[(1,)](flags, observed, num_warps=1)
        return observed.item() == 0x3f800000 and flags.tolist() == [0., 1.]


class WorkerView:
    """Only the packet and writable result storage cross into the reader."""
    def __init__(self, frame):
        self.span = frame.span
        self.input, self.bitmap, self.address = frame.destinations()
        self.outputs = frame.outputs
        self.available = frame.available


class Frame:
    def __init__(self, layout, rows, capacity, device):
        self.capacity = capacity
        self.span = torch.zeros((rows, layout.size), dtype=torch.uint8, device=device)
        self.input = self.span[:, :2 * layout.width].view(torch.half)
        start = layout.mask_offset
        self.bitmap = self.span[:, start:start + 4 * layout.words].view(torch.int32)
        self.address = self.span[:, layout.bank_offset:].view(torch.long)
        self.weights = torch.zeros((2, rows, capacity), device=device)
        self.available = torch.zeros((rows, capacity), device=device)
        self.expected = torch.empty(rows, device=device, dtype=torch.int32)
        self.pending = torch.empty((rows * capacity + 255) // 256, device=device, dtype=torch.int32)
        self.poll = None
        self.outputs = torch.empty((rows, capacity, layout.width), device=device)
        self.worker_view = WorkerView(self)
        self.ready = None

    def arrays(self):
        return self.weights, self.available, self.outputs

    def map_flags(self):
        from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer
        if not supports_mapped_flags(self.span.device):
            return
        flags = torch.zeros(self.available.shape, dtype=torch.float, pin_memory=True)
        counts = torch.empty(self.expected.shape, dtype=torch.int32, pin_memory=True)
        for tensor in (flags, counts):
            if cuda_host_get_device_pointer(tensor.data_ptr()) != tensor.data_ptr():
                return
        self.expected = counts
        self.available = flags
        self.worker_view.available = flags

    def wait_for_slots(self, exchange):
        if self.available.is_cpu and exchange.native:
            exchange.native.loop.observe(self.ready, self.expected)
            return
        # A finite read lets other streams run and propagates reader failures.
        blocks = self.pending.numel()
        if self.poll is None:
            self.poll = bind_buffers(kernels.missing_slots, self.available, self.expected,
                                     self.pending, len(self.expected), self.capacity, 256, grid=blocks)
        while True:
            self.poll()
            missing = self.pending if blocks == 1 else self.pending.max()
            if not missing.item():
                return
            exchange.check()
            if exchange.current and exchange.current.failure:
                raise RuntimeError("Missing worker result") from exchange.current.failure

    def destinations(self):
        return self.input, self.bitmap, self.address


class RollingBanks:
    def __init__(self, device):
        self.layers = {}
        self.recovered = torch.zeros(2, dtype=torch.long, device=device)

    def register(self, index, order):
        self.layers[index] = order
        previous = self.layers.get(index - 1)
        if previous is not None and previous.width == order.width:
            return previous
        return None


class Order:
    def __init__(self, batch, assignments):
        r = batch.runtime
        self.rows = batch.rows
        self.k = batch.k
        self.count = len(assignments)
        self.width = r.layer.expert_size
        self.can_wait = getattr(r, "haste", 0.) < 1.
        self.device = batch.device
        self.layout = Layout(self.width, r.depth * batch.experts)
        self.bank = self.allocate()
        self.item = None
        self.retired = []
        self.slots = torch.empty_like(self.bank.available, dtype=torch.int32)
        self.previous = None
        if batch.banks:
            self.previous = batch.banks.register(r.index, self)
        self.channel = None
        self.assignments = assignments
        self.priority = torch.tensor(r.priority, dtype=torch.int32, device=self.device)
        self.first = r.index * batch.experts

    def allocate(self):
        return Frame(self.layout, self.rows, self.count * self.k, self.device)

    def add(self, spec, backend, runtime):
        if self.channel is None:
            self.channel = Channel(runtime.streams.exchange)
        engine = Engine(spec, backend, runtime, self.layout, self.rows, self.channel)
        return engine.port

    def bind(self, batch):
        shifts = []
        for port in batch.ports:
            shifts.append(port.shift)
        self.shifts = torch.tensor(shifts, dtype=torch.int32, device=self.device)
        start = getattr(batch, "padding", 0)
        base, extra = batch.channels
        self.routing = batch.routes[start:], base[start:], extra[start:], self.priority, self.shifts
        self.shape = self.width, batch.experts, self.k, self.count, self.rows, self.layout.size, self.first

        self.launch = None
        self.combine = None

    def rotate(self):
        # Retain mapped flags for outstanding GPU reads as well as late writers.
        self.retired.append((self.item, self.launch))
        for index, (item, launch) in enumerate(self.retired[:-1]):
            if self.channel.exchange.retire(item):
                self.retired.pop(index)
                self.bank = item.frame
                self.launch = launch
                return
        self.bank = self.allocate()
        self.launch = None

    def publish(self, inputs):
        if self.item is not None and not self.channel.exchange.retire(self.item):
            self.rotate()
        bank = self.bank
        if self.launch is None:
            if self.can_wait and self.channel and self.channel.exchange.native:
                bank.map_flags()
            self.launch = bind_buffers(kernels.publish, inputs, *bank.destinations(), *self.routing,
                                       bank.weights, bank.available, self.slots, bank.expected, *self.shape,
                                       grid=self.rows, pointers=(0,))
        self.launch(inputs.data_ptr())

    def issue(self, inputs, stream):
        self.publish(inputs)
        self.item = self.channel.publish(self.bank, stream)

    def wait_for_slots(self):
        self.bank.wait_for_slots(self.channel.exchange)

    def bind_merge(self, batch, mapping, report):
        r = batch.runtime
        gated = getattr(r.layer, "gated", False)
        scores = batch.plans if gated else batch.logits
        partials = batch.partials
        aggregate = partials is None
        local = batch.out if aggregate else partials
        scale = r.layer.interm_div if gated else r.layer.routing_cfg.routed_scaling_factor
        self.sources = scores, batch.top, *batch.channels, local
        width = getattr(batch, "main_width", batch.ids.size(1))
        if batch.cache and width > 20:
            report = report[width-20:]
        self.targets = batch.out, batch.owners, mapping, report, batch.rank_io
        counters = getattr(batch.banks, "counters", None)
        self.recovered = batch.banks.recovered if self.previous else self.slots
        if counters is not None:
            self.recovered = counters
        self.late = ()
        if self.previous:
            self.late = r.late_required, r.late_additional, self.previous.bank.capacity
        if batch.rows == 1 and getattr(batch, "limits", None) is None:
            width = batch.ids.size(1)
        self.settings = (float(scale), float(r.precision), self.late, self.count, self.width,
                         batch.rows, width, batch.cache is not None, batch.k, gated, aggregate, counters is not None)

    def finish(self, epoch):
        previous = self.previous.bank if self.previous else None
        if self.combine is None or self.sources_in_use != (self.bank, previous):
            self.sources_in_use = self.bank, previous
            late = previous.arrays() if previous else ()
            self.combine = bind_buffers(kernels.merge, *self.sources, *self.bank.arrays(), self.slots,
                                        late, self.recovered, *self.targets, *self.settings, grid=self.rows)
        self.combine()

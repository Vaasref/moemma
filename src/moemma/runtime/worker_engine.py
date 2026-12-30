"""Worker-local adaptation of a published span to native expert kernels."""
import torch

from ..providers.protocol import validate_access, validate_output

from .bitmap_kernels import acquire, deliver
from .streams import _bind, bind_buffers


class Engine:
    """A fixed-width implementation drains a span at its own tile size."""

    def __init__(self, spec, backend, runtime, layout, rows, channel):
        priority = runtime.priority
        self.write = None
        self.rows = rows
        self.width = layout.width
        self.k = runtime.layer.num_experts_per_tok
        self.device = runtime.device
        self.ids = torch.empty((rows, self.k), dtype=torch.long, device=self.device)
        self.units = torch.empty_like(self.ids, dtype=torch.half)
        self.port = backend.bind_experts(spec, runtime, self.ids, self.units)
        validate_access(spec, self.port)
        self.worker = self.port.worker
        self.consume = getattr(self.worker, "consume_orders", None)
        self.run_tile = getattr(self.worker, "run_tile", None)
        if self.consume is not None and not callable(self.consume):
            raise TypeError(f"{spec.device.name} must provide a callable consume_orders")
        if self.consume is None:
            if not callable(self.run_tile):
                raise TypeError(f"{spec.device.name} must implement consume_orders or run_tile for bitmap orders")
            self.source = getattr(self.worker, "mapped_output", None)
            if self.source is None:
                self.source = self.port.output
                validate_output(spec, self.source, self.device, rows * self.k, self.width)
        self.layout = layout
        self.stream = channel.exchange.register(spec.device.name, channel, self)
        self.bind_lookup(spec, runtime.index, priority)

    def bind_lookup(self, spec, index, priority):
        layout = self.layout
        first = index * len(priority)
        lookup = [-1] * len(priority)
        global_ids = []
        for expert in range(spec.start, spec.start + spec.count):
            rank = priority[expert]
            lookup[rank] = expert + self.port.shift
            global_ids.append(first + rank)
        self.lookup = lookup
        self.first = first
        if hasattr(self.worker, "bind_engine"):
            self.worker.bind_engine(self, layout, lookup, first)
            return
        self.span = torch.empty((self.rows, layout.size), dtype=torch.uint8, device=self.device)
        self.slots = torch.empty_like(self.ids, dtype=torch.int32)
        bind = getattr(self.worker, "bind_bitmap", None)
        if bind:
            bind(layout, self.span, global_ids)
        start = layout.mask_offset
        end = start + 4 * layout.words
        masks = self.span[:, start:end].view(torch.int32)
        references = self.span[:, layout.bank_offset:].view(torch.long)
        self.input = self.span[:, :2 * layout.width].view(torch.half)
        table = torch.tensor(lookup, dtype=torch.int32, device=self.device)
        self.decode = _bind(acquire, masks, references, table, self.ids, self.units, self.slots,
                            len(priority), self.k, layout.size, first, layout.width * 4,
                            grid=self.rows, warps=4)

    def run(self, frame, sequence):
        stream = self.stream
        if self.consume is not None:
            return self.consume(frame, stream, sequence, self)
        for start in range(0, len(frame.span), self.rows):
            block = frame.span[start:start + self.rows]
            count = len(block)
            self.stage(block)
            self.run_tile(self.input, stream)
            self.publish(self.source, frame, count)

    def stage(self, block):
        count = len(block)
        self.span[:count].copy_(block)
        if count < self.rows:
            self.span[count:].zero_()
        self.decode(stream=self.stream.cuda_stream)

    def publish(self, source, frame, count):
        if count < self.rows:
            deliver[(count * self.k,)](source, self.slots, frame.outputs, frame.available,
                                       self.width, num_warps=4)
            return
        if self.write is None:
            self.write = bind_buffers(deliver, source, self.slots, frame.outputs, frame.available,
                                      self.width, grid=self.rows * self.k, pointers=(2, 3))
        self.write(frame.outputs.data_ptr(), frame.available.data_ptr())

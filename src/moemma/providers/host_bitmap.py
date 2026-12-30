"""Adapt process and host transports to the independent bitmap reader."""
import torch


class HostReader:
    def __init__(self, bank, index, ids, units, width):
        self.bank = bank
        self.index = index
        self.rows, self.k = ids.shape
        self.ids = ids
        self.units = units
        self.bitmap = getattr(bank.transport, "bitmap", None)
        if self.bitmap:
            self.vector = torch.empty(width, dtype=torch.float32, device=ids.device)
        else:
            from .host_push import Packet
            self.packet = Packet(self.rows, width, self.k)
            self.vectors = torch.empty(ids.numel() * width, dtype=torch.float32, device=ids.device)

    def bind_bitmap(self, layout, span, global_ids):
        if self.bitmap:
            self.bitmap.bind(self.index, layout, global_ids)
            self.host = torch.empty_like(span, device="cpu", pin_memory=True)

    def consume_orders(self, frame, stream, sequence, engine):
        for start in range(0, len(frame.span), self.rows):
            block = frame.span[start:start + self.rows]
            engine.stage(block)
            count = len(block)
            if self.bitmap:
                self.host.copy_(engine.span, non_blocking=True)
                stream.synchronize()
                self.forward_slots(engine, frame, self.host[:count])
            else:
                self.evaluate_tile(engine, frame, stream, sequence + start, count)

    def evaluate_tile(self, engine, frame, stream, sequence, count):
        packet = self.packet.stage(engine.input, self.ids, self.units, stream)
        result = self.bank.evaluate(self.index, sequence, *packet, per_expert=True)
        if result is None:
            return
        self.vectors.copy_(torch.from_numpy(result[1]))
        engine.publish(self.vectors, frame, count)
        self.bank.published += count

    def forward_slots(self, engine, frame, host):
        from ..runtime.bitmap_kernels import deliver
        slots = engine.slots.view(-1)

        def emit(row, pick, value):
            source = torch.from_numpy(value)
            finite = torch.isfinite(source)
            if not finite.all():
                raise ValueError("Non-finite worker vector")
            self.vector.copy_(source)
            index = row * self.k + pick
            deliver[(1,)](self.vector, slots[index:], frame.outputs, frame.available,
                          engine.width, num_warps=4)
            self.bank.picks += 1

        self.bitmap.evaluate(self.index, host.numpy(), emit)
        self.bank.requests += len(host)
        self.bank.published += len(host)

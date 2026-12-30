"""Consume the published packet over peer access and scatter only selected vectors."""
import torch
import triton
import triton.language as tl

from ...providers.protocol import BitmapPort
from ...runtime.bitmap_kernels import unpack
from ...runtime.streams import bind_buffers


@triton.jit
def scatter(source, slots, vectors, receipts, H: tl.constexpr):
    pick = tl.program_id(0)
    slot = tl.load(slots + pick)
    if slot >= 0:
        col = tl.arange(0, triton.next_power_of_2(H))
        value = tl.load(source + pick * H + col, col < H, 0.)
        tl.store(vectors + slot * H + col, value, col < H)
        tl.store(receipts + slot, 1)


@triton.jit
def release(receipts, available, count):
    slot = tl.program_id(0) * 128 + tl.arange(0, 128)
    ready = tl.load(receipts + slot, slot < count, 0) != 0
    tl.store(receipts + slot, 0, mask=ready)
    bits = available.to(tl.pointer_type(tl.int32))
    tl.atomic_xchg(bits + slot, 0x3f800000, mask=ready, sem="release", scope="gpu")


class PeerReader:
    def native_bitmap(self, builder, engine):
        return builder.peer(engine, self.peer, self.packet, scatter, release)

    def native_probe(self, builder, engine, width):
        peer = self.peer
        ids = peer.ids.new_empty((1, width))
        weights = peer.weights.new_empty((1, width))
        return builder.peer(engine, peer, (peer.x, ids, weights), scatter, release)

    def __init__(self, peer):
        self.peer = peer
        self.probe_capacity = peer.expert_rows.size(0)
        self.receipts = None

    def bind_engine(self, engine, layout, lookup, first):
        peer = self.peer
        rows = engine.rows
        self.rows = rows
        self.stride = layout.size
        self.packet = peer.verify_packet if rows > 1 else (peer.x, peer.ids, peer.weights)
        with torch.cuda.device(peer.dev):
            table = torch.tensor(lookup, dtype=torch.int32, device=peer.dev)
            slots = torch.empty_like(self.packet[1], dtype=torch.int32)
            sample = torch.empty((rows, layout.size), dtype=torch.uint8, device=peer.dev)
            x = sample.view(torch.half)
            mask = sample.view(torch.int32)
            bank = sample.view(torch.long)
            self.unpack = bind_buffers(unpack, x, mask, bank, table, *self.packet, slots, 3,
                                       peer.width, len(lookup), peer.k, layout.size, first, 1,
                                       grid=rows, pointers=(0, 1, 2, 8))
            self.scatter = bind_buffers(scatter, peer.expert_rows, slots, peer.expert_rows, slots,
                                        peer.width, grid=rows * peer.k, pointers=(2, 3))

    def consume_orders(self, frame, stream, sequence, engine):
        peer = self.peer
        total = frame.available.numel()
        if self.receipts is None or self.receipts.numel() < total:
            self.receipts = torch.zeros_like(frame.available, dtype=torch.int32)
        receipts = self.receipts
        peer.ready.record(stream)
        with torch.cuda.device(peer.dev):
            remote = torch.cuda.current_stream(peer.dev)
            remote.wait_event(peer.ready)
            for start in range(0, len(frame.span), self.rows):
                count = min(self.rows, len(frame.span) - start)
                offset = start * self.stride
                self.unpack(frame.input.data_ptr() + offset, frame.bitmap.data_ptr() + offset,
                            frame.address.data_ptr() + offset, count, stream=remote.cuda_stream)
                peer.local_bc.run_bszN(*self.packet, False)
                self.scatter(frame.outputs.data_ptr(), receipts.data_ptr(), stream=remote.cuda_stream)
            peer.done.record(remote)
        stream.wait_event(peer.done)
        release[(triton.cdiv(total, 128),)](receipts, frame.available, total, num_warps=1)


def bind(peer, spec):
    return BitmapPort(PeerReader(peer), access=spec.access)

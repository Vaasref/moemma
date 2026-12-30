"""Prepare fixed HIP launches before the independent readers start."""
import torch

from ..bitmap_kernels import deliver, unpack
from .binding import Programs
from .build import load


class NativeReaders(Programs):
    def __init__(self, exchange):
        self.module = load()
        self.kernels = []
        self.slots = {}
        self.fp32_sample = torch.empty(1, device=exchange.device, dtype=torch.float32)
        self.engines = []
        self.loop = self.module.Readers(torch.cuda.current_device())
        channels = {}
        for index, reader in enumerate(exchange.workers.values()):
            for channel, engine in reader.engines.items():
                channel.key = channels.setdefault(channel, len(channels))
                native = engine.worker.native_bitmap(self, engine)
                self.engines.append(native)
                self.loop.add(index, reader.stream.cuda_stream, channel.key, native)
                if hasattr(engine, "probe_widths"):
                    self.register_probes(index, reader.stream.cuda_stream, engine, native)

    def register_probes(self, index, stream, engine, native):
        engine.probes = {}
        for width in engine.probe_widths:
            if width == engine.k:
                probe = native
            else:
                probe = engine.worker.native_probe(self, engine, width)
                self.engines.append(probe)
            key = -len(self.engines)
            self.loop.add(index, stream, key, probe)
            engine.probes[width] = key

    def prepare(self, engine, packet, copies, cpu_split=None):
        x, ids, units = packet
        layout = engine.layout
        table = torch.tensor(engine.lookup, dtype=torch.int32, device=x.device)
        slots = torch.empty_like(ids, dtype=torch.int32)
        k = ids.numel() // engine.rows
        shape = engine.first, layout.mask_offset, layout.bank_offset, engine.rows, k
        sample = x.flatten()
        if layout.size * engine.rows % 16:
            sample = sample[4:]
        if cpu_split is None:
            decode = self.compile(unpack, sample, slots, ids, table, x, ids, units, slots, 3,
                                  engine.width, len(engine.lookup), k, layout.size, 3,
                                  copies, warps=4)
        else:
            from ...workers.cpu.stage import stage
            table -= cpu_split
            decode = self.compile(stage, sample, slots, ids, table, x, slots, units, slots, 3,
                                  engine.width, len(engine.lookup), k, layout.size, 3, warps=4)
        return (table, x, ids, units, slots), shape, decode

    def peer(self, engine, peer, packet, scatter, release):
        vectors = peer.expert_rows
        with torch.cuda.device(peer.dev):
            scratch, shape, decode = self.prepare(engine, packet, 1)
            slots = scratch[-1]
            write = self.compile(scatter, vectors, slots, vectors, slots, engine.width, warps=4)
        finish = self.compile(release, slots, self.fp32_sample, 3)
        return self.module.PeerBitmap(scratch, (decode, write), shape, peer.local_bc, vectors, finish)

    def prepare_returns(self, engine, packet, copies, cpu_split=None):
        scratch, shape, decode = self.prepare(engine, packet, copies, cpu_split)
        output = self.fp32_sample
        write = self.compile(deliver, output, scratch[-1], output, output, engine.width, warps=4)
        return scratch, (decode, write), shape

    def host(self, engine, orders, addresses):
        activation = engine.span.view(torch.half)
        packet = activation, engine.ids, engine.units
        prepared = self.prepare_returns(engine, packet, 0)
        return self.module.HostBitmap(*prepared, orders, addresses)

    def cpu(self, engine, packet, job):
        prepared = self.prepare_returns(engine, packet, 0, job.split)
        channel = job.channel
        host = channel.host
        if host not in self.slots:
            slot = channel.slot
            addresses = (host.base_ptr, host.gpu_base_ptr + 128, slot["data_ready"], slot["done"],
                         slot["consumed"], slot["x_dev"], slot["sel_dev"], slot["w_dev"], slot["out_dev"])
            self.slots[host] = self.module.CpuSlot(addresses, channel.index, host.seq, channel.counts)
        return self.module.CpuBitmap(*prepared, self.slots[host], job.layer)

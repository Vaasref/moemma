"""One contiguous host copy per publication. Decode on the Vulkan queue thread."""
import ctypes as c
import torch


class Job(c.Structure):
    _fields_ = [
        ("layer", c.c_void_p), ("output", c.c_void_p), ("orders", c.c_void_p),
        ("lookup", c.c_void_p), ("count", c.c_uint32), ("stride", c.c_uint32),
        ("mask_offset", c.c_uint32), ("rows", c.c_uint32)
    ]


class BitmapReader:
    def __init__(self, peer):
        self.peer = peer

    def native_bitmap(self, builder, engine):
        peer = self.peer
        worker = peer.worker
        source = engine.port.output.data_ptr()
        if peer.staging_ptr is not None:
            source = worker.mapped_address(peer.out_host)
            if not source:
                raise RuntimeError("Vulkan results need mapped host memory")
        execute = c.cast(worker.api.vkpeer_bitmap, c.c_void_p)
        status = c.cast(worker.api.vkpeer_status, c.c_void_p)
        addresses = execute.value, status.value, c.addressof(self.job), worker.handle, source
        return builder.host(engine, self.host, addresses)

    def bind_bitmap(self, layout, span, global_ids):
        peer = self.peer
        self.span = span
        self.host = torch.empty_like(span, device="cpu", pin_memory=True)
        lookup = []
        for local in sorted(range(len(global_ids)), key=global_ids.__getitem__):
            lookup.extend((global_ids[local], peer.first + local))
        self.lookup = (c.c_uint32 * len(lookup))(*lookup)
        self.job = Job(peer.handle, peer.staging_ptr, self.host.data_ptr(), c.addressof(self.lookup),
                       len(global_ids), layout.size, layout.mask_offset, len(span))

    def run_tile(self, inputs, stream):
        peer = self.peer
        worker = peer.worker
        worker.check()
        self.host.copy_(self.span, non_blocking=True)
        status = worker.enqueue(stream.cuda_stream, worker.api.vkpeer_bitmap, c.addressof(self.job))
        if status:
            raise RuntimeError(f"Vulkan bitmap callback failed ({status})")
        if peer.staging_ptr is not None:
            rows = len(self.span) * worker.vectors
            peer.returned[:rows].copy_(peer.out_host[:rows], non_blocking=True)

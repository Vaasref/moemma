"""Read-only import of a Vulkan layer's immutable projection tables on the main GPU."""
import ctypes as C
import os


class Handle(C.Structure):
    _fields_ = [("kind", C.c_int), ("handle", C.c_void_p*2), ("size", C.c_uint64),
                ("flags", C.c_uint), ("reserved", C.c_uint*16)]


class Region(C.Structure):
    _fields_ = [("offset", C.c_uint64), ("size", C.c_uint64), ("flags", C.c_uint),
                ("reserved", C.c_uint*16)]


class ImportedWeights:
    def __init__(self, peer):
        self.ptr = None
        self.driver = peer.worker.driver
        self.memory = C.c_void_p()
        for name in ("hipImportExternalMemory", "hipExternalMemoryGetMappedBuffer", "hipDestroyExternalMemory"):
            if not hasattr(self.driver, name):
                return
        size = C.c_size_t()
        fd = peer.worker.api.vkpeer_export(peer.handle, C.byref(size))
        if fd < 0:
            return
        desc = Handle(kind=1, size=size.value)
        desc.handle[0] = fd
        if self.driver.hipImportExternalMemory(C.byref(self.memory), C.byref(desc)):
            os.close(fd)
            return
        region = Region(size=size.value)
        pointer = C.c_void_p()
        if self.driver.hipExternalMemoryGetMappedBuffer(C.byref(pointer), self.memory, C.byref(region)):
            self.close()
            return
        self.ptr = pointer.value
        self.size = size.value

    def projections(self, layout, count):
        if not self.ptr:
            return None
        tables = {}
        for name, (offset, stride) in layout.items():
            if offset + count*stride > self.size:
                return None
            first = self.ptr + offset
            tables[name] = (stride, range(first, first+stride*count, stride))
        return tables

    def close(self):
        if self.memory:
            self.driver.hipDestroyExternalMemory(self.memory)
            self.memory = self.ptr = None

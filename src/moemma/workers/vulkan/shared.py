"""One dedicated HIP allocation exported to a Vulkan worker on Linux."""
import ctypes as C
import os

import torch


class ResultSlab:
    size = 2 << 20

    def __init__(self, driver):
        self.driver = driver
        self.ptr = C.c_void_p()
        if driver.hipMalloc(C.byref(self.ptr), C.c_size_t(self.size)):
            raise RuntimeError("Could not allocate Vulkan result slab")
        self.__cuda_array_interface__ = dict(
            data=(self.ptr.value, False), shape=(self.size//4,), typestr="<f4", version=3
        )

    def __del__(self):
        if self.ptr.value:
            self.driver.hipFree(self.ptr)


def share_results(worker):
    if not torch.version.hip or not worker.api.vkpeer_can_import(worker.handle):
        return None
    export = getattr(worker.driver, "hipMemGetHandleForAddressRange", None)
    if export is None:
        return None
    with torch.cuda.device(0):
        slab = ResultSlab(worker.driver)
        tensor = torch.as_tensor(slab, device="cuda:0")
        if tensor.data_ptr() != slab.ptr.value:
            return None
        fd = C.c_int(-1)
        if export(C.byref(fd), slab.ptr, C.c_size_t(slab.size), 1, C.c_ulonglong(0)):
            return None
        try:
            if worker.api.vkpeer_import(worker.handle, fd.value, slab.size):
                return tensor
        finally:
            os.close(fd.value)
    return None

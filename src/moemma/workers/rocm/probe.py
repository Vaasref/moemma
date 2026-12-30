"""Read physical HIP indices without creating GPU contexts on every device."""
import ctypes as c
import ctypes.util
import json
import os
from pathlib import Path


def devices():
    visible = os.environ.get("HIP_VISIBLE_DEVICES")
    indices = visible.split(",") if visible is not None else None
    hip = c.CDLL(c.util.find_library("amdhip64") or "libamdhip64.so")
    count = c.c_int()
    if hip.hipGetDeviceCount(c.byref(count)):
        return
    for i in range(count.value):
        pci = c.create_string_buffer(64)
        label = c.create_string_buffer(256)
        if hip.hipDeviceGetPCIBusId(pci, 64, i) or hip.hipDeviceGetName(label, 256, i):
            continue
        address = pci.value.decode()
        address = address.lower()
        path = Path("/sys/bus/pci/devices") / address
        total = int((path/"mem_info_vram_total").read_text())
        used = int((path/"mem_info_vram_used").read_text())
        selector = indices[i] if indices else str(i)
        number = selector if selector.isdigit() else str(i)
        yield "ROCm"+number, label.value.decode(), max(0, total-used), address, selector


if __name__ == "__main__":
    print(json.dumps(list(devices())))

"""Probe HIP outside the inference process before fixing its visible order."""
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import subprocess
import sys

from ...providers import WeightInput, Device, Provider, resolve, MIB


def library():
    soname = ctypes.util.find_library("amdhip64") or "libamdhip64.so"
    return ctypes.CDLL(soname)


def interpreter():
    return os.getenv("MOEMMA_ROCM_PYTHON") or os.getenv("MOEMMA_HOST_PYTHON", sys.executable)


class Backend(Provider):
    weight_input = WeightInput.EXL3
    runtime = "rocm"

    def supports(self, model, main):
        return True

    def model_storage(self, device, main, model):
        if model and not self.direct(main):
            return 6 * model.width * model.intermediate * len(model.layers)
        return self.storage(device, main)

    def variable_layers(self, main):
        return self.direct(main)

    def check(self, device):
        import torch
        if not torch.version.hip:
            raise RuntimeError("ROCm main requires HIP PyTorch and ExLlamaV3")
        props = torch.cuda.get_device_properties(0)
        pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
        if device.identity.rsplit(".", 1)[0] != pci:
            raise RuntimeError(f"Expected {device.identity} at HIP 0, got {pci}")

    def direct(self, node):
        return node.runtime == self.runtime

    def activate(self, names):
        order = []
        for name in names:
            order.append(resolve(name).device.selector)
        os.environ["HIP_VISIBLE_DEVICES"] = ",".join(order)

    def storage(self, device, main):
        return 0 if self.direct(main) else 28*12*MIB

    def prepare(self, spec):
        if self.direct(spec.main):
            from .executor import Bank
            return Bank(spec)
        from ..cuda import isolated
        return isolated(spec, interpreter(), "rocm")

    def discover(self):
        module = Path(__file__)
        script = module.with_name("probe.py")
        result = subprocess.run([interpreter(), str(script)], capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        for fields in json.loads(result.stdout):
            yield Device(*fields)

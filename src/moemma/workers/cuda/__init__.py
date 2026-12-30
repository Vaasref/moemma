"""Keep CUDA PyTorch and HIP PyTorch in different processes."""
import json
import sys
import ctypes.util
import os
from pathlib import Path
import subprocess

from ...providers import WeightInput, Device, MIB, Provider

MODULE = Path(__file__)
SCRIPT = MODULE.with_name("worker.py")


def command(mode):
    return [os.getenv("MOEMMA_CUDA_PYTHON", sys.executable), "-I", str(SCRIPT), mode]


def environment():
    env = os.environ.copy()
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    if env.pop("MOEMMA_CUDA_UNFILTERED", None):
        env.pop("CUDA_VISIBLE_DEVICES", None)
    if "MOEMMA_CUDA_VISIBLE_DEVICES" in env:
        env["CUDA_VISIBLE_DEVICES"] = env["MOEMMA_CUDA_VISIBLE_DEVICES"]
    return env


class Backend(Provider):
    weight_input = WeightInput.EXL3
    runtime = "cuda"

    def supports(self, model, main):
        return True

    def model_storage(self, device, main, model):
        if model and not self.direct(main):
            return 6 * model.width * model.intermediate * len(model.layers)
        return self.storage(device, main)

    def check(self, device):
        import torch
        if not torch.version.cuda or torch.version.hip:
            raise RuntimeError("CUDA main requires NVIDIA PyTorch and a CUDA ExLlamaV3 build")
        from .worker import pci_address
        if pci_address(0) != device.identity:
            raise RuntimeError("CUDA main device changed since discovery")

    def activate(self, names):
        from ...providers import resolve
        device = resolve(names[0]).device
        selectors = os.environ.get("MOEMMA_CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
        if selectors:
            os.environ.setdefault("MOEMMA_CUDA_VISIBLE_DEVICES", selectors)
            os.environ["CUDA_VISIBLE_DEVICES"] = selectors.split(",")[int(device.selector)]
        else:
            os.environ["MOEMMA_CUDA_UNFILTERED"] = "1"
            os.environ["CUDA_VISIBLE_DEVICES"] = device.selector

    def prepare(self, spec):
        return isolated(spec, command("cuda")[0], "cuda")

    def discover(self):
        if not os.environ.get("MOEMMA_CUDA_PYTHON") and not ctypes.util.find_library("cuda"):
            return
        result = subprocess.run(command("discover"), env=environment(), capture_output=True,
                                text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        for index, name, free, pci in json.loads(result.stdout):
            yield Device(f"CUDA{index}", name, free, pci, str(index),
                         slot_bytes=28*12*MIB, reserve=768*MIB)


def isolated(spec, python, runtime):
    from ...providers.host import HostBank
    from ...providers.weights import matrices
    from ...providers.protocol.transport import Process

    env = environment()
    if runtime == "rocm":
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env["HIP_VISIBLE_DEVICES"] = spec.device.selector
    args = [python, "-I", str(SCRIPT), runtime, spec.device.selector, spec.device.identity]
    weights = matrices(spec.model_dir, spec.assignments, spec.expert_spec)
    channel = Process(args, env, len(spec.assignments), spec.count, weights, spec.expert_spec)
    return HostBank(spec.count, channel, spec.device.name)

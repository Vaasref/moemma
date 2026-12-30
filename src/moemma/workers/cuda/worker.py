"""Standalone CUDA PyTorch process. The CPU reference uses the same wire format."""
import ctypes as c
import json
from pathlib import Path
import sys
import torch

if __package__:
    from ...providers.protocol.server import serve as serve_worker
else:
    sys.path.insert(0, str(Path(__file__).parents[2] / "providers"))
    from protocol.server import serve as serve_worker


def pci_address(index):
    driver = c.CDLL("libcuda.so.1")
    address = c.create_string_buffer(64)
    device = c.c_int()
    if driver.cuInit(0) or driver.cuDeviceGet(c.byref(device), index):
        raise RuntimeError("Cannot initialize CUDA driver")
    if driver.cuDeviceGetPCIBusId(address, 64, device):
        raise RuntimeError("Cannot obtain CUDA PCI address")
    pci = address.value.decode()
    return pci.lower()


def discover():
    if not torch.version.cuda:
        raise RuntimeError("MOEMMA_CUDA_PYTHON needs NVIDIA CUDA PyTorch")
    devices = []
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        free, _ = torch.cuda.mem_get_info(i)
        devices.append((i, name, free, pci_address(i)))
    print(json.dumps(devices))


def group_picks(count, ids, weights, k=10, per_expert=False):
    groups = {}
    for slot, (index, weight) in enumerate(zip(ids, weights, strict=True)):
        if not weight:
            continue
        if not 0 <= index < count:
            raise ValueError("Invalid local expert index")
        group = groups.setdefault(index, [])
        group.append((slot if per_expert else slot // k, weight))
    return groups


def nemochonk_expert(rows, up, down):
    hidden = torch.relu((rows @ up).float())
    clamped = 16 * torch.tanh(hidden / 16)
    squared = clamped.square()
    return squared.half() @ down


def evaluate(experts, inputs, ids, weights, per_expert=False):
    k = len(ids) // len(inputs)
    size = len(ids) if per_expert else len(inputs)
    output = torch.zeros((size, inputs.shape[1]), device=inputs.device, dtype=torch.float32)
    groups = group_picks(len(experts), ids, weights, k, per_expert)
    for index, picks in groups.items():
        matrices = experts[index]
        if len(picks) == 1:
            row = picks[0][0]
            start = row // k if per_expert else row
            rows = inputs[start:start + 1]
        else:
            selected = []
            for row, _ in picks:
                selected.append(inputs[row // k if per_expert else row])
            rows = torch.stack(selected)
        if len(matrices) == 3:
            gate, up, down = matrices
            hidden = torch.nn.functional.silu(rows @ gate) * (rows @ up)
            values = hidden @ down
        else:
            values = nemochonk_expert(rows, *matrices)
        for position, (row, weight) in enumerate(picks):
            if per_expert and weight == 1:
                output[row].copy_(values[position])
            else:
                output[row].add_(values[position], alpha=weight)
    return output


class TorchWorker:
    def __init__(self, device, config, matrices):
        self.device = device
        self.bank = []
        for _ in range(config.layers):
            experts = []
            for _ in range(config.count):
                projections = []
                for i in range(config.projections):
                    matrix = torch.from_numpy(next(matrices))
                    shape = (config.width, config.hidden)
                    if i == config.projections - 1:
                        shape = (config.hidden, config.width)
                    matrix = matrix.view(shape)
                    projections.append(matrix.to(device))
                experts.append(projections)
            self.bank.append(experts)

    def evaluate_batch(self, layer, epoch, inputs, ids, weights, separate=False):
        if not weights.any():
            shape = (*ids.shape, inputs.shape[1]) if separate else inputs.shape
            empty = torch.zeros(shape, dtype=torch.float32, device="cpu")
            return empty.numpy()
        rows = torch.from_numpy(inputs)
        picks = ids.reshape(-1)
        coeff = weights.reshape(-1)
        result = evaluate(self.bank[layer], rows.to(self.device), picks.tolist(), coeff.tolist(), separate)
        host = result.cpu()
        array = host.numpy()
        if separate:
            return array.reshape(*ids.shape, inputs.shape[1])
        return array

    def evaluate_experts(self, layer, epoch, inputs, ids, weights):
        return self.evaluate_batch(layer, epoch, inputs, ids, weights, True)

    def close(self):
        self.bank.clear()


@torch.inference_mode()
def serve(device):
    from functools import partial
    serve_worker(partial(TorchWorker, device))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "discover":
        discover()
    elif mode == "reference":
        serve("cpu")
    elif mode == "rocm":
        if not torch.version.hip:
            raise RuntimeError("The ROCm worker requires HIP PyTorch")
        props = torch.cuda.get_device_properties(0)
        pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
        if pci != sys.argv[3].rsplit(".", 1)[0]:
            raise RuntimeError("ROCm device changed since discovery")
        serve("cuda:0")
    elif mode == "cuda":
        index = int(sys.argv[2])
        if not torch.version.cuda or pci_address(index) != sys.argv[3]:
            raise RuntimeError("CUDA device changed since discovery")
        serve(f"cuda:{index}")
    else:
        raise ValueError(mode)

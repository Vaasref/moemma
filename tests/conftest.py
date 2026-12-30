"""Device selection for the independent MoEMMA test suite."""
import os

import pytest


@pytest.fixture(scope="session")
def device():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    return torch.device(os.environ.get("EXL3_TEST_DEVICE", "cuda:0"))


@pytest.fixture
def read_bitmap():
    import torch
    from types import SimpleNamespace
    from moemma.providers.protocol import Access
    from moemma.providers.protocol.bitmap import Layout
    from moemma.runtime.bitmap import Frame
    from moemma.runtime.publication import Channel, Exchange
    from moemma.runtime.worker_engine import Engine

    def run(backend, inputs, first, count, masks):
        rows, width = inputs.shape
        device = inputs.device
        layout = Layout(width, 512)
        layer = SimpleNamespace(expert_size=width, num_experts_per_tok=10)
        runtime = SimpleNamespace(device=device, layer=layer, priority=range(512), index=0)
        spec = SimpleNamespace(start=first, count=count, access=Access.HOST,
                               device=SimpleNamespace(name="reader"))
        channel = Channel(Exchange(device))
        engine = Engine(spec, backend, runtime, layout, rows, channel)
        frame = Frame(layout, rows, 10, device)
        frame.input.copy_(inputs)
        frame.bitmap[:, 0] = masks
        frame.address[:, 0] = torch.arange(rows, device=device) * width * 10 * 4
        engine.stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(engine.stream):
            engine.run(frame.worker_view, 1)
        engine.stream.synchronize()
        return frame

    return run


@pytest.fixture(autouse=True)
def simulated_inventory(request, monkeypatch):
    """Planner tests must run on hosts without any accelerator drivers."""
    if not request.node.get_closest_marker("nogpu"):
        return
    from moemma import providers
    from moemma.providers import Device, Registry
    from moemma.workers import cpu, rocm, vulkan

    inventory = Registry()
    for source, devices in (
        (rocm, [Device("ROCm0", "small", 16<<30, "b", "0"),
                Device("ROCm1", "large", 32<<30, "a", "1")]),
        (vulkan, [Device("Vulkan0", "small", 16<<30, "b", "b"),
                  Device("Vulkan1", "third", 8<<30, "c", "c")]),
        (cpu, [Device("CPU", "host", 64<<30, "host")]),
    ):
        backend = source.Backend()
        backend.discover = lambda devices=devices: devices
        inventory.add(source.__name__, lambda: backend)
    monkeypatch.setattr(providers, "registry", lambda: inventory)
    from moemma.runtime import node_inventory
    monkeypatch.setattr(node_inventory, "registry", lambda: inventory)
    return inventory

"""Portable provider contract checks. No HIP, CUDA or Vulkan devices required."""
from concurrent.futures import Future
from importlib.metadata import EntryPoint
from types import SimpleNamespace
import os
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from moemma import providers
from moemma.providers import Device, Provider
from moemma.workers import cuda
from moemma.providers.protocol.transport import Process
from moemma.providers.host import HostBank
from moemma.runtime.nodes import MainNode, Auxiliary
from moemma.runtime.worker_options import show_workers
from moemma.providers.session import WorkerSet

pytestmark = pytest.mark.nogpu


class Example(Provider):
    def discover(self):
        yield Device("Example0", "Emulator", 2**30, "virtual", slot_bytes=128*2**20)

    def open(self, device, model_dir, assignments):
        self.assignments = assignments
        return HostBank(len(next(iter(assignments.values()))), Mock())


def test_installed_provider(monkeypatch, capsys, simulated_inventory):
    from moemma.runtime import node_inventory, worker_memory
    from examples.chat import parse_args

    entry = EntryPoint(name="example", value=__name__+":Example", group="moemma.workers")
    simulated_inventory.add(entry.name, entry.load())
    node_inventory.list_nodes()
    assert "Example0" in capsys.readouterr().out
    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (64*2**20, 0))
    args = parse_args(["-m", "local", "--main", "ROCm1:192", "--workers",
                       "ROCm0:128,(CPU,example0:256MiB)", "--dynamic-ratio", "0"])
    assert args.worker_plan.counts == {"ROCm1":192, "ROCm0":128, "CPU":190, "Example0":2}
    show_workers(args)
    assert "0.25 GiB" in capsys.readouterr().out
    bank = WorkerSet()
    args.allocations = [("Example0", 2, 1)]
    bank.prepare(args, {"layer": list(range(192))+[15, 7]}, 1)
    try:
        assert providers.resolve("Example0").provider.assignments == {"layer": (15, 7)}
    finally:
        bank.close()


def test_duplicate_is_atomic_and_unavailable_provider_is_isolated(simulated_inventory):
    class Collision(Example):
        def discover(self):
            parent = super()
            yield from parent.discover()
            yield Device("cpu", "other", 0, "other")
    simulated_inventory.add("collision", Collision)
    simulated_inventory.add("broken", Mock(side_effect=ImportError("absent")))
    assert "example0" not in simulated_inventory.nodes
    assert simulated_inventory.resolve("CPU").device.name == "CPU"
    assert set(simulated_inventory.errors) == {"collision", "broken"}


def test_cuda_isolation(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,0")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,0")
    monkeypatch.setenv("MOEMMA_CUDA_PYTHON", "/cuda/python")
    monkeypatch.setenv("MOEMMA_CUDA_VISIBLE_DEVICES", "3")
    result = SimpleNamespace(returncode=0, stdout='[[0,"NVIDIA",4294967296,"0000:41:00.0"]]')
    run = Mock(return_value=result)
    monkeypatch.setattr(cuda.subprocess, "run", run)
    backend = cuda.Backend()
    device, = backend.discover()
    assert device.name == "CUDA0" and device.slot_bytes == 336*2**20
    assert run.call_args.args[0][:2] == ["/cuda/python", "-I"]
    env = run.call_args.kwargs["env"]
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert "HIP_VISIBLE_DEVICES" not in env and "ROCR_VISIBLE_DEVICES" not in env


@pytest.mark.parametrize("target", [
    "reference",
    pytest.param("cuda", marks=pytest.mark.skipif(
        os.getenv("MOEMMA_TEST_CUDA") != "1", reason="requires separate NVIDIA PyTorch environment")),
])
def test_cuda_protocol(target):
    up = np.zeros((768, 4096), dtype=np.float16)
    down = np.zeros((4096, 768), dtype=np.float16)
    up[0, 0] = 1
    down[0, 1] = 2
    env = cuda.environment()
    env["OMP_NUM_THREADS"] = "1"
    command = [sys.executable, "-I", str(cuda.SCRIPT), "reference"]
    if target == "cuda":
        backend = cuda.Backend()
        devices = list(backend.discover())
        assert devices, "No CUDA device found through MOEMMA_CUDA_PYTHON"
        device = devices[0]
        command = cuda.command("cuda") + [device.selector, device.identity]
    process = Process(command, env, 1, 2, (up, down, up, down*2))
    bank = HostBank(2, process)
    ids = np.full(10, -1)
    ids[:2] = 1, 0
    weights = np.zeros(10)
    weights[:2] = .25, .75
    layer = bank.bind_worker(0, ids, weights)
    main = MainNode(0, 0, [Auxiliary(layer)])
    output = torch.zeros(769)
    try:
        epoch = main.issue(np.ones(768), None)
        main.join(None)
        layer.publish(epoch, output)
        expected = 2.5 * (16 * np.tanh(1/16))**2
        assert output[1].item() == pytest.approx(expected, rel=.001)
        assert output[768] == 1 and output.count_nonzero() == 2
        inputs = np.ones((4,768), dtype=np.float16)
        inputs[:,0] = [1., -1., 2., 3.]
        packet_ids = np.tile(ids, (4,1))
        packet_weights = np.tile(weights, (4,1))
        packet_weights[2] = 0.
        batch = bank.bind_worker(0, packet_ids, packet_weights)
        completion = batch.submit(inputs, None, 2, True)
        completion.wait()
        vectors = torch.empty(4,768)
        flag = torch.zeros(1, dtype=torch.long)
        batch.publish(2, vectors, flag)
        assert flag.item() == 2
        assert vectors[0,1] == pytest.approx(expected, rel=.001)
        assert vectors[1:3].count_nonzero() == 0
        assert vectors[3,1] == pytest.approx(2.5 * (16 * np.tanh(3/16))**2, rel=.001)
        weights.fill(0)
        epoch = main.issue(np.ones(768), None)
        main.join(None)
        layer.publish(epoch, output)
        assert output[768] == 0
        assert (bank.requests, bank.picks, bank.merged) == (2, 8, 2)
    finally:
        bank.close()
    assert process.process.returncode == 0


def test_busy_and_late_external():
    bank = HostBank(1, Mock())
    layer = bank.bind_worker(0, None, None)
    layer.pending = bank.pending = Future()
    out = torch.ones(769)
    try:
        assert layer.submit(None, None, 2, False) is None
        layer.pending.set_result((1, np.zeros(768)))
        layer.publish(2, out)
        assert out[-1] == 0 and out[0] == 1 and not bank.merged
    finally:
        bank.close()


def test_multiple_plugins_interleaved_with_native(monkeypatch, simulated_inventory):
    from moemma.runtime import worker_memory
    from examples.chat import parse_args

    class Pair(Example):
        def discover(self):
            yield Device("Lab0", "Emulator", 2**30, "first")
            yield Device("Lab1", "Emulator", 2**30, "second")

    simulated_inventory.add("lab", Pair)
    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (2**20, 0))
    opts = parse_args(["-m", "local", "--main", "ROCm1:192", "--workers",
                       "Lab0:8,Vulkan1:32,ROCm0:128,Lab1:16,CPU", "--mtp"])
    assert opts.worker_plan.physical == ("ROCm1","Lab0","Vulkan1","ROCm0","Lab1","CPU")
    assert opts.indices["ROCm0"] == 1
    assert opts.allocations == [("Lab0",8,6), ("Vulkan1",32,6), ("ROCm0",128,6),
                                ("Lab1",16,6), ("CPU",184,1)]


def test_cuda_main_and_cross_runtime(monkeypatch, simulated_inventory):
    from moemma.runtime import node_inventory, worker_memory
    from examples.chat import parse_args

    backend = cuda.Backend()
    backend.discover = lambda: [Device("CUDA0","A",24<<30,"a0","0",336<<20),
                                Device("CUDA1","B",24<<30,"a1","1",336<<20)]
    simulated_inventory.add("cuda", lambda: backend)
    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (64<<20, 0))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","5,3")
    monkeypatch.delenv("MOEMMA_CUDA_PYTHON", raising=False)
    monkeypatch.delenv("MOEMMA_CUDA_VISIBLE_DEVICES", raising=False)
    argv = ["--main","CUDA1:192","--workers","ROCm0:2,CUDA0:1,CPU","--mtp"]
    node_inventory.bootstrap(argv)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    assert cuda.environment()["CUDA_VISIBLE_DEVICES"] == "5,3"
    opts = parse_args(["-m","local",*argv])
    assert opts.worker_plan.counts == {"CUDA1":144,"ROCm0":2,"CUDA0":1,"CPU":365}
    assert opts.worker_limits["CUDA1"] > 192
    assert opts.worker_limits["ROCm0"] < 64


def test_access_is_pair_specific_and_host_staging_is_automatic(simulated_inventory):
    class Staged(Example):
        def open(self, device, model_dir, assignments):
            return SimpleNamespace(evaluate=lambda *args: None, close=lambda: None)

    main = providers.resolve("ROCm1")
    other = providers.resolve("ROCm0")
    cpu = providers.resolve("CPU")
    assert other.provider.access(other.device, main) is providers.Access.DIRECT
    assert other.provider.access(other.device, cpu) is providers.Access.HOST
    assert cpu.provider.access(cpu.device, main) is providers.Access.HOST
    simulated_inventory.add("staged", Staged)
    args = SimpleNamespace(allocations=[("Example0", 1, 1)], main="ROCm1", model_dir="local",
                           residency=[1], post_load_active=False, indices={})
    workers = WorkerSet()
    try:
        workers.prepare(args, {"layer": [0, 1]}, 1)
        spec, bank = workers.banks[0]
        assert spec.access is providers.Access.HOST
        assert isinstance(bank, HostBank)
    finally:
        workers.close()


def test_isolated_gated_protocol():
    from moemma.runtime.expert_spec import ExpertSpec
    from types import SimpleNamespace

    spec = ExpertSpec(128, 4, 128, 256, ("layer",), "silu", "softmax", "", 0)
    gate = np.zeros((128,256), dtype=np.float16)
    up = np.zeros_like(gate)
    down = np.zeros((256,128), dtype=np.float16)
    gate[0,0], up[1,0], down[0,2] = 1, 2, 3
    command = [sys.executable, "-I", str(cuda.SCRIPT), "reference"]
    process = Process(command, cuda.environment(), 1, 1, (gate,up,down), spec)
    process.bind_layer(0, SimpleNamespace(interm_div=128.))
    inputs = np.ones((3,128), dtype=np.float16)
    ids = np.full((3,4), -1)
    weights = np.zeros((3,4), dtype=np.float32)
    ids[1,3] = 0
    weights[1,3] = 64.
    try:
        actual = process.evaluate_batch(0, 7, inputs, ids, weights)
        vectors = process.evaluate_experts(0, 8, inputs, ids, weights)
        assert vectors.shape == (3, 4, 128)
        np.testing.assert_array_equal(vectors.sum(axis=1), actual)
        expected = np.zeros((3,128))
        expected[1,2] = 3. / (1. + np.exp(-1.))
        np.testing.assert_allclose(actual, expected, rtol=.002)
    finally:
        process.close()


def test_batch_only_plugin_can_return_individual_picks(simulated_inventory):
    from moemma.providers import Access
    from moemma.runtime.worker_options import worker_minimum

    class BatchOnly:
        def evaluate_batch(self, layer, epoch, inputs, ids, weights):
            scale = np.sum((ids + 1) * weights, axis=1)
            return inputs * scale[:, None]

        def close(self):
            pass

    class Plugin(Example):
        def open(self, device, model_dir, assignments):
            return BatchOnly()

    simulated_inventory.add("batch", Plugin)
    node = simulated_inventory.resolve("Example0")
    assert worker_minimum("Example0", (10, 4, 1)) == 4
    spec = SimpleNamespace(device=node.device, model_dir="", assignments={},
                           count=2, access=Access.HOST)
    bank = node.provider.prepare(spec)
    try:
        rows = np.ones((2, 3), dtype=np.float16)
        ids = np.array([[0, 1], [1, -1]])
        weights = np.array([[1, 1], [1, 0]], dtype=np.float32)
        epoch, result = bank.evaluate(0, 5, rows, ids, weights, None, per_expert=True)
        assert epoch == 5
        vectors = result.reshape(4, 3)
        np.testing.assert_array_equal(vectors[:, 0], [1, 2, 2, 0])
    finally:
        bank.close()

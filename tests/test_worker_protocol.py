"""Cross-provider contract checks including a NumPy-only process."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from moemma.providers import Access, Provider, Registry, WeightInput
from moemma.providers.protocol import Port, VERSION, projection_addresses, validate_port
from moemma.providers.protocol.transport import Process
from moemma.providers.protocol.wire import CONFIG, REQUEST, slot_bytes
from moemma.providers.process import ProcessProvider


@pytest.mark.nogpu
def test_version_and_wire():
    class Future(Provider):
        protocol_version = VERSION + 1

    registry = Registry()
    registry.add("future", Future)
    assert "Unsupported worker protocol" in registry.errors["future"]
    assert CONFIG.size == 28 and REQUEST.size == 16
    assert slot_bytes(768, 10) == 245824
    header = REQUEST.pack(9, 3, 0x80000008)
    assert header.hex() == "09000000000000000300000008000080"


@pytest.mark.nogpu
@pytest.mark.parametrize("access", [Access.DIRECT, Access.HOST])
def test_result_access_independent_of_weight_export(access):
    spec = SimpleNamespace(access=access, device=SimpleNamespace(name="Example"))
    worker = SimpleNamespace(submit=lambda *args: None)
    output = torch.empty(3, 16)
    port = Port(worker, output, torch.zeros(1, dtype=torch.long), 0)
    validate_port(spec, port, output.device, 3, 16)
    assert port.access is access
    assert projection_addresses({}, "u", 32, 1) is None
    assert projection_addresses({"u": (32, [101])}, "u", 32, 1) is None
    assert projection_addresses({"u": (32, [100])}, "u", 32, 1) == [100]
    port.access = Access.HOST
    validate_port(spec, port, output.device, 3, 16)
    assert port.access is Access.HOST
    with pytest.raises(ValueError, match="contiguous"):
        validate_port(spec, port, output.device, 4, 16)


ENDPOINT = """
import sys
from moemma.providers.protocol.server import serve
from moemma.providers.protocol.bootstrap import EXL3
assert 'torch' not in sys.modules
assert 'exllamav3' not in sys.modules

class Example:
    def __init__(self, config, experts):
        assert config.model_id == 'test-revision'
        assert list(config.assignments) == ['empty', 'layer']
        self.ids = config.assignments['layer']
        if config.mode == EXL3:
            from safetensors.numpy import load
            for expert in self.ids:
                fields = load(next(experts))
                assert fields['u.trellis'].item() == expert
                assert fields['d.trellis'].item() == expert + 1
        else:
            assert list(experts) == []

    def evaluate(self, layer, epoch, row, ids, weights):
        assert layer == 1
        out = row.astype('float32') * 0
        for index, coefficient in zip(ids, weights):
            if coefficient:
                out += row * self.ids[index] * coefficient
        return out

    def close(self):
        pass

serve(Example)
"""


@pytest.mark.nogpu
@pytest.mark.parametrize("source", [WeightInput.OWN, WeightInput.EXL3])
def test_minimal_process(tmp_path, source):
    from safetensors.torch import save_file

    class Example(ProcessProvider):
        weight_input = source

        def command(self, spec):
            return [sys.executable, "-c", ENDPOINT]

        def model_id(self, spec):
            return "test-revision"

    if source is WeightInput.EXL3:
        tensors = {}
        for expert in (7, 3):
            prefix = f"layer.experts.{expert}"
            tensors[prefix+".w1.trellis"] = torch.tensor([expert], dtype=torch.int16)
            tensors[prefix+".w2.trellis"] = torch.tensor([expert+1], dtype=torch.int16)
        save_file(tensors, tmp_path / "model.safetensors")
    model = SimpleNamespace(width=16, k=2, intermediate=16, gated=False)
    spec = SimpleNamespace(device=SimpleNamespace(name="Example"), count=2,
                           model_dir=tmp_path, expert_spec=model, assignments={"layer": (7,3)},
                           layer_keys=("empty", "layer"))
    provider = Example()
    bank = provider.prepare(spec)
    try:
        x = np.ones((2,16), dtype=np.float16)
        ids = np.array([[0,1],[1,-1]])
        weights = np.array([[.25,.75],[1.,0.]], dtype=np.float32)
        _, rows = bank.evaluate(1, 1, x, ids, weights, None)
        _, slots = bank.evaluate(1, 2, x, ids, weights, None, per_expert=True)
        np.testing.assert_array_equal(rows.reshape(2,16)[:,0], [4,3])
        np.testing.assert_array_equal(slots.reshape(4,16)[:,0], [1.75,2.25,3,0])
    finally:
        bank.close()


@pytest.mark.nogpu
def test_reference_module():
    command = [sys.executable, "-m", "examples.reference_provider.process_worker"]
    model = SimpleNamespace(width=16, k=2, intermediate=16, gated=False)
    matrix = np.eye(16, dtype=np.float16)
    worker = Process(command, os.environ.copy(), 1, 1, (matrix, matrix), model)
    try:
        x = np.ones((1,16), dtype=np.float16)
        result = worker.evaluate_experts(0, 1, x, np.array([[0,-1]]), np.array([[1.,0.]]))
        assert result[0,0].min() > .99
        assert not result[0,1].any()
    finally:
        worker.close()


def test_checkpoint_only_slot(device, tmp_path, monkeypatch):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from exllamav3.modules import block_sparse_mlp_cpu
    from moemma.runtime.layer_cache import LayerCache, CachePool
    from moemma.runtime.worker_packet import host_projection

    path = tmp_path / "model.safetensors"
    fields = {}
    for key in ("up", "down"):
        fields[key+".trellis"] = torch.full((1,1,16), 17, dtype=torch.int16)
        fields[key+".suh"] = torch.full((16,), 3., dtype=torch.half)
        fields[key+".svh"] = torch.full((16,), 2., dtype=torch.half)
    save_file(fields, path)

    def read(key, target, **kwargs):
        with safe_open(path, framework="pt", device=target) as shard:
            return shard.get_tensor(key)

    def linear():
        return SimpleNamespace(trellis=torch.zeros((1,1,16), dtype=torch.int16, device=device),
                               suh=torch.zeros(16, device=device, dtype=torch.half),
                               svh=torch.zeros(16, device=device, dtype=torch.half))

    def make_slot(layer, i):
        return None, linear(), linear()

    monkeypatch.setattr(block_sparse_mlp_cpu, "_split_slot_linears", make_slot)
    stream = torch.cuda.Stream(device=device)
    host = SimpleNamespace(promo_stream=lambda dev: stream, promote_ready=lambda i, c: c != 5)
    keys = (None, [None]*6+[SimpleNamespace(key="up")], [None]*6+[SimpleNamespace(key="down")])
    layer = SimpleNamespace(cpu_split_first=6, _split_spares=5, cpu_layer_idx=0, device=device,
                            num_experts=7, cpu_host=host, _split_seeded=True,
                            config=SimpleNamespace(stc=SimpleNamespace(get_tensor=read)),
                            _split_saved_lists_ref=lambda: keys)
    pool = CachePool()
    cache = LayerCache(pool, layer)
    assert cache.unbacked == {6}
    packed, u, v = host_projection(layer, 1, "u", 1, linear(), start=5)
    assert torch.all(packed == 17) and torch.all(u == 3) and torch.all(v == 2)
    cache.visit([-1]*20 + [1024+6])
    assert cache.policy.ids == [1]
    pool.drain()
    cache.begin()
    assert cache.policy.ids == [6]
    assert pool.counters["checkpoint_reads"] == 1
    _, up, down = cache.slots[cache.physical[0]]
    for target in (up, down):
        assert torch.all(target.trellis == 17)
        assert torch.all(target.suh == 3) and torch.all(target.svh == 2)

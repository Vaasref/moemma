from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.chat import parse_args
from moemma.providers import resolve
from moemma.providers.session import WorkerSet
from moemma.runtime import worker_memory
from moemma.runtime.replica_sizing import load_workers


pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("extra", [0, 3])
def test_rechecks_full_workers_after_loading(monkeypatch, extra):
    slot = 64 << 20
    node = resolve("ROCm0")
    reserve = node.device.reserve
    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (slot, 0))
    monkeypatch.setattr(worker_memory, "available", lambda name: 32 << 30 if name == "ROCm1" else 232*slot + reserve)
    monkeypatch.setattr(node.provider, "remaining", lambda device: reserve + extra*slot)

    args = parse_args(["-m", "local", "--main", "ROCm1:280", "--workers", "ROCm0",
                       "--haste", "0"])
    assert args.replica_target == 70
    assert args.post_load_slots == 0
    workers = Mock()
    load_workers(workers, args, {}, 1, [])
    workers.materialize.assert_called_once()
    assert args.post_load_slots == extra
    assert args.post_load_active == bool(extra)
    assert args.worker_plan.counts == {"ROCm1": 280-extra, "ROCm0": 232+extra}


def test_static_bindings_use_one_copy_per_layer():
    workers = WorkerSet()
    layer = SimpleNamespace(key="layer")
    workers.indices = {layer.key: 0}
    spec = Mock()
    bank = Mock()
    workers.banks.append((spec, bank))
    first = workers.layer(layer)
    workers.materialize([layer])
    assert workers.layer(layer) is first
    bank.layer.assert_called_once_with(0, layer)
    workers.close()
    assert not workers.loaded

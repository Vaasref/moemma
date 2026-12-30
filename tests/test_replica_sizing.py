from unittest.mock import Mock

import pytest

from moemma.runtime import worker_memory
from examples.chat import parse_args
from moemma.providers import resolve
from moemma.runtime.replica_sizing import load_workers

pytestmark = pytest.mark.nogpu
SLOT = 64 << 20


@pytest.fixture
def options(monkeypatch):
    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (SLOT, 0))
    monkeypatch.setattr(worker_memory, "available", lambda name: 32 << 30)

    def parse(nodes, *extra):
        return parse_args(["-m", "local", "--main", "ROCm1:280", "--workers", nodes, *extra])
    return parse


@pytest.mark.parametrize("free,expected", [(0,0), (5,5), (103,70)])
def test_remaining_capacity_after_load(options, monkeypatch, free, expected):
    args = options("ROCm0")
    assert args.post_load_slots == 70
    workers = Mock()
    node = resolve("ROCm0")

    def remaining(device):
        workers.materialize.assert_called_once()
        return device.reserve + free*SLOT + SLOT//2

    monkeypatch.setattr(node.provider, "remaining", remaining)
    load_workers(workers, args, {}, 1, [])
    assert args.post_load_slots == expected
    assert args.post_load_active == bool(expected)
    assert args.worker_plan.counts == {"ROCm1":280-expected, "ROCm0":232+expected}
    assert args.allocations == [("ROCm0",232+expected,6)]
    assert workers.rebind.call_count == int(expected > 0)


def test_preview_can_grow(options, monkeypatch):
    node = resolve("ROCm0")
    monkeypatch.setattr(worker_memory, "available", lambda name: 32 << 30 if name == "ROCm1" else 232*SLOT+node.device.reserve)
    args = options("ROCm0:240", "--haste", "0")
    assert not args.post_load_slots
    monkeypatch.setattr(node.provider, "remaining", lambda device: 12*SLOT+device.reserve)
    load_workers(Mock(), args, {}, 1, [])
    assert args.post_load_slots == 8 and args.post_load_auto


def test_hard_size_fails_when_capacity_drops(options, monkeypatch):
    args = options("ROCm0", "--post-load-slots", "10")
    monkeypatch.setattr(resolve("ROCm0").provider, "remaining", lambda device: 0)
    with pytest.raises(ValueError, match="Only 0 of 10"):
        load_workers(Mock(), args, {}, 1, [])


def test_pinned_backing_needs_no_second_upload(options):
    args = options("ROCm0:192,CPU")
    workers = Mock()
    load_workers(workers, args, {}, 1, [])
    assert args.allocations == [("ROCm0",192,6),("CPU",110,1)]
    workers.rebind.assert_not_called()


def test_optional_upload_oom_falls_back_to_full_fixed_main(options):
    import torch

    args = options("ROCm0")
    workers = Mock()
    workers.rebind.side_effect = torch.OutOfMemoryError("extra slots")
    load_workers(workers, args, {}, 1, [])
    assert not args.post_load_active
    assert args.allocations == [("ROCm0",232,6)]
    assert args.worker_plan.counts["ROCm1"] == 280
    assert workers.prepare.call_count == 2


def test_preloaded_prefix_retains_host_offsets(monkeypatch):
    from types import SimpleNamespace
    from moemma.runtime.layer_cache import CachePool, LayerCache
    from exllamav3.modules import block_sparse_mlp_cpu

    host = Mock()
    layer = SimpleNamespace(cpu_split_first=284, _split_spares=74, _split_seeded=True,
                            cpu_host=host, cpu_layer_idx=0, device="cpu")
    monkeypatch.setattr(block_sparse_mlp_cpu, "_split_slot_linears", lambda m, i: i)
    cache = LayerCache(CachePool(), layer, fixed=268)
    assert cache.policy.ids == list(range(268,280))
    assert cache.slots == list(range(268,284))
    assert cache.host_first == 210


def test_ratio_is_a_target_with_hard_worker_limit(options):
    args = options("ROCm0:240", "--dynamic-ratio", "1/3")
    load_workers(Mock(), args, {}, 1, [])
    assert args.post_load_slots == 8
    assert args.worker_plan.counts == {"ROCm1":272,"ROCm0":240}

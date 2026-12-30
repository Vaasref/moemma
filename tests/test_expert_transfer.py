"""Both cache schedulers can combine peer-native and packed host projections."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from moemma.runtime import expert_transfer as transfer


@pytest.mark.nogpu
def test_per_worker_policy(monkeypatch):
    monkeypatch.delenv("MOEMMA_EXPERT_TRANSFER", raising=False)
    assert transfer.mode() == "auto"
    assert transfer.choose("auto", True, 100, 92)
    assert not transfer.choose("auto", True, 100, 99)
    assert not transfer.choose("auto", True, 100, 160)
    assert not transfer.choose("ram", True, 100, 10)
    assert not transfer.choose("p2p", False, 100, 10)
    assert transfer.choose("p2p", True, 100, 160)
    monkeypatch.setenv("MOEMMA_EXPERT_TRANSFER", "invalid")
    with pytest.raises(ValueError):
        transfer.mode()


@pytest.mark.nogpu
def test_ram_skips_import_and_invalid_tables_are_declined():
    source = Mock()
    pool = SimpleNamespace(transfer_mode="ram")
    promotion = SimpleNamespace(addresses=[0, 0], projections={"u": 0}, parts=[(0, 1, 16)])
    cache = SimpleNamespace(pool=pool, promotion=promotion, sources=[(None, source)])
    transfer.configure(cache)
    source.assert_not_called()
    for tables in (None, {}, {"u": (32, [0])}, {"u": (30, [100])}, {"u": (32, [100, 200])}):
        assert transfer.direct_table(promotion, tables, 0, 1) is None
    assert transfer.direct_table(promotion, {"u": (32, [100])}, 2, 1) is None


def test_native_and_packed_sources_share_a_batch(device):
    from exllamav3.model.moe_cpu_host import _copy_unpacked

    packed = torch.randint(-32768, 32767, (5, 6, 48), device=device, dtype=torch.int16)
    native = torch.empty_like(packed)
    _copy_unpacked(native, packed, 2, 1)
    result = torch.zeros_like(native)
    aux = torch.arange(64, device=device, dtype=torch.int16)
    side = torch.zeros_like(aux)
    parts = [(0, 3, packed.numel(), 5, 6, 48, 2, 1), (3, 4, 64, 1, 1, 1, 0, 0)]
    sources = torch.tensor([[packed.data_ptr(), aux.data_ptr()]]*3, device=device, dtype=torch.long)
    targets = torch.tensor([[result.data_ptr(), side.data_ptr()]], device=device, dtype=torch.long)
    promotion = SimpleNamespace(origins=sources, destinations=targets, blocks=4, parts=parts,
                                projections={"u": 0}, offsets={0: 0}, addresses=[0]*3)
    table = transfer.direct_table(promotion, {"u": (native.nbytes, [native.data_ptr()])}, 1, 1)
    launch = transfer.native_launcher(promotion, table)
    launch(0, seq=0)
    assert torch.equal(result, native)
    assert torch.equal(side, aux)
    transfer.tag_native(promotion, table)
    sources[1] = table[0]
    for index in (0, 1, 2):
        result.zero_()
        side.zero_()
        copy = transfer.batch_probe(promotion, sources, index, 0)
        copy()
        assert torch.equal(result, native)
        assert torch.equal(side, aux)


@pytest.mark.nogpu
def test_unavailable_worker_does_not_replace_backing():
    pool = SimpleNamespace(transfer_mode="p2p", transfers={})
    spec = SimpleNamespace(device=SimpleNamespace(name="external"), start=10, count=2)
    promotion = SimpleNamespace(parts=(), addresses=[0]*2)
    source = Mock(side_effect=OSError("unsupported topology"))
    cache = SimpleNamespace(pool=pool, promotion=promotion, host_first=10, sources=[(spec, source)])
    backing = torch.tensor([123, 456])
    transfer.configure(cache, backing)
    assert backing.tolist() == [123, 456]


@pytest.mark.nogpu
def test_vulkan_offsets_include_gate_last():
    from moemma.workers.vulkan.weights import ImportedWeights

    layout = {"u": (0, 100), "d": (250, 100), "g": (500, 100)}
    buffer = ImportedWeights.__new__(ImportedWeights)
    buffer.ptr = 4096
    buffer.size = 700
    table = buffer.projections(layout, 2)
    assert table["u"][1][0] == 4096
    assert table["d"][1][1] == 4446
    assert table["g"][1][1] == 4696
    assert buffer.projections(layout, 3) is None

"""Restoration must be bit-identical to CPU arena promotion."""
import pytest
import torch

from exllamav3.model.moe_cpu_host import _copy_unpacked
from moemma.runtime.cache_updates import _restore
from moemma.runtime.streams import _bind


@pytest.mark.parametrize("group,planar,width", [(0, 0, 48), (2, 0, 48), (2, 1, 24), (2, 1, 48), (2, 1, 40)])
def test_restore(device, group, planar, width):
    shape = (5, 6, width)
    packed = torch.randint(-32768, 32767, shape, dtype=torch.int16, device=device)
    expected = torch.empty_like(packed)
    _copy_unpacked(expected, packed, group, planar)
    result = torch.zeros_like(packed)
    aux = torch.arange(37, device=device, dtype=torch.int16)
    copy = torch.zeros_like(aux)
    src = torch.tensor([[packed.data_ptr(), aux.data_ptr()]], device=device)
    dst = torch.tensor([[result.data_ptr(), copy.data_ptr()]], device=device)
    blocks = (packed.numel()+511)//512
    parts = ((0, blocks, packed.numel(), *shape, group, planar),
             (blocks, blocks+1, 37, 1, 1, 1, 0, 0))
    launch = _bind(_restore, src, dst, None, None, parts, 512, grid=blocks+1, warps=4)
    launch(0, seq=0)
    assert torch.equal(result, expected)
    assert torch.equal(copy, aux)


def test_publication_retires_only_old_mapping(device):
    from moemma.runtime.cache_updates import Promotion, _publish

    plan = torch.full((576,), -1., device=device)
    plan[64+300] = 15
    plan[64+412] = 3
    cache = object.__new__(Promotion)
    cache.commit = _bind(_publish, plan, None, None)
    cache.publish(300, 511, 72)
    assert plan[64+300] == -1
    assert plan[64+412] == 3
    assert plan[64+511] == 72


def test_aux_conversion_uses_general_path(device):
    from types import SimpleNamespace
    from moemma.runtime.cache_updates import Promotion, UnsupportedLayout

    cache = object.__new__(Promotion)
    cache.device = device
    source = torch.ones(3, device=device)
    target = SimpleNamespace(suh=source.half())
    with pytest.raises(UnsupportedLayout):
        cache.add_aux([target], "suh", [source])


def test_unsupported_layout_keeps_host_path(monkeypatch):
    from types import SimpleNamespace
    from moemma.runtime import cache_updates

    def reject(cache):
        raise cache_updates.UnsupportedLayout

    cache = SimpleNamespace(plan=SimpleNamespace(is_cuda=True), stream=object(), host=SimpleNamespace(_promo_state=object()))
    monkeypatch.setattr(cache_updates, "Promotion", reject)
    assert cache_updates.bind_promotion(cache) is None

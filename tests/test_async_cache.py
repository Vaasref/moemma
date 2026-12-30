"""The copy stream owns spare slots until a complete batch can be published."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from exllamav3.model.moe_cpu_host import _copy_unpacked
from moemma.runtime.cache_async import DeviceCache, prepare
from moemma.runtime.layer_cache import CachePool


def fake_layer(pool, stream, device, width, group, planar, count, decode_width=20):
    size = 6 * 5 * width
    packed = torch.randint(-32768, 32767, (16, 5, 6, width), device=device, dtype=torch.int16)
    slots = torch.zeros((count+4, 5, 6, width), device=device, dtype=torch.int16)
    src, dst = [], []
    for tensor in packed:
        src.append([tensor.data_ptr()])
    for tensor in slots:
        dst.append([tensor.data_ptr()])
    targets = torch.tensor(dst, device=device, dtype=torch.long)
    promotion = SimpleNamespace(
        parts=[(0, (size+511)//512, size, 5, 6, width, group, planar)],
        addresses=src, destinations=targets,
        mapped_sources=lambda cache: torch.tensor(src, device=device, dtype=torch.long),
    )
    plan = torch.full((576,), -1., device=device)
    plan[64+200:64+200+count] = torch.arange(count, device=device)
    layer = SimpleNamespace(
        pool=pool, stream=stream, plan=plan, promotion=promotion, physical=list(range(count)),
        staging=list(range(count, count+4)), first=200, host_first=200, reports={},
        slots=slots, packed=packed, layer=SimpleNamespace(device=device),
    )
    for rows in (1, 4):
        pool.bind_reports(layer, rows, decode_width if rows == 1 else 20)
    return layer


@pytest.mark.parametrize("width,group,planar", [(48, 0, 0), (24, 2, 1), (48, 2, 1), (48, 2, 0)])
def test_resident_ownership_and_mtp_votes(device, width, group, planar):
    pool = CachePool()
    stream = torch.cuda.Stream(device=device)
    layers = []
    for count in (5, 7):
        layers.append(fake_layer(pool, stream, device, width, group, planar, count))
    with torch.inference_mode():
        prepare(pool, layers)
    worker, = pool.devices
    verify = layers[0].reports[4]
    verify.buffer.fill_(-1)
    verify.buffer[:, 0] = 200
    verify.buffer[:, 80] = 512+201
    verify.buffer[:, 81] = 1024+210
    verify.buffer[:, 82] = 1024+211
    verify.buffer[:, 93] = 1024+211
    verify.buffer[:, 94] = 2048+212
    verify.buffer[:, 95] = 1536+213
    verify.finish(layers[-1])
    stream.synchronize()
    for layer in layers:
        assert layer.plan[64+211].item() == -1
    worker.begin()
    for layer in layers:
        count = len(layer.physical)
        assert layer.plan[64+200:64+204].tolist() == [0, 1, -1, -1]
        assert layer.plan[64+210:64+214].tolist() == [count+2, count+3, -1, -1]
        expected = torch.empty_like(layer.packed[11])
        _copy_unpacked(expected, layer.packed[11], group, planar)
        assert torch.equal(layer.slots[count+3], expected)
    decode = layers[0].reports[1]
    decode.buffer.fill_(-1)
    decode.buffer[:, 20] = 1024+212
    decode.finish(layers[-1])
    pool.drain()
    for layer in layers:
        assert layer.plan[64+212].item() == 2
    assert pool.counters["landed"] == 6
    assert pool.counters["requests"] == 8
    assert pool.counters["missing"] == 10
    assert pool.counters["heavy_on_time"] == 2
    pool.drain()
    assert pool.counters["landed"] == 6


def test_wide_cache_report_tracks_last_pick(device):
    pool = CachePool()
    stream = torch.cuda.Stream(device=device)
    layer = fake_layer(pool, stream, device, 48, 0, 0, 5, 40)
    with torch.inference_mode():
        prepare(pool, [layer])
    decode = layer.reports[1]
    decode.buffer.fill_(-1)
    decode.buffer[0, 39] = 200
    decode.buffer[0, 40] = 1024 + 212
    decode.finish(layer)
    stream.synchronize()
    layer.background.begin()
    assert layer.plan[64 + 200].item() == 0
    assert layer.plan[64 + 201].item() == -1
    assert layer.plan[64 + 212].item() >= 0
    pool.drain()


@pytest.mark.nogpu
def test_busy_copy_skips_feedback_without_reusing_staging():
    worker = object.__new__(DeviceCache)
    worker.busy = True
    worker.depth = 7
    worker.pool = CachePool()
    worker.finished = Mock()
    worker.finished.query.return_value = False
    worker.publish = Mock()
    worker.begin()
    worker.submit(1)
    worker.finished.synchronize.assert_not_called()
    worker.publish.assert_not_called()
    assert worker.pool.counters["skipped_visits"] == 7
    worker.finished.query.return_value = True
    worker.begin()
    worker.begin()
    worker.publish.assert_called_once()

"""Decode completion must publish zero even if an empty slot contains stale data."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_cpu_decode_collect():
    from moemma.workers.cpu.collect import DecodeCollector

    order = []
    ext = SimpleNamespace(
        exl3_moe_flag_wait=lambda done, seq, abort: order.append((done, seq, abort)),
        exl3_moe_flag_write=lambda consumed, seq: order.append((consumed, seq)),
    )
    output = torch.full((1, 768), -1., device="cuda")
    source = torch.arange(768, device="cuda", dtype=torch.float)
    flag = torch.zeros(1, device="cuda", dtype=torch.long)
    counts = torch.zeros((2, 4), device="cuda", dtype=torch.int32)
    slot = dict(out_dev=source.data_ptr(), done=21, consumed=22)
    host = SimpleNamespace(slots=[slot]*4, gpu_base_ptr=128)
    runtime = SimpleNamespace(ext=ext, host=host)
    collect = DecodeCollector(runtime, output, flag)
    stream = torch.cuda.current_stream()
    for epoch, index in enumerate((0, 1, 2, 3, 0), 1):
        active = epoch % 2
        counts[0, index] = active
        handle = (epoch, index, 1, 768, 768, output.device, counts)
        collect(handle, epoch, stream.cuda_stream)
        assert flag.item() == epoch
        assert torch.equal(output[0], source * active)
        assert order[-2:] == [(21, epoch, 256), (22, epoch)]


@pytest.mark.nogpu
def test_direct_sum_tracks_postload_calibration():
    from unittest.mock import Mock
    from moemma.workers.cpu.executor import CpuWorker

    host = Mock()
    publish = Mock()
    worker = SimpleNamespace(collect=publish, host=host)
    pool = SimpleNamespace(enabled=False)
    CpuWorker.bind_sum(worker, "main", pool)
    worker.collect("first", 1, 123)
    host.submit_collect_fused.assert_called_once_with("first", "main")
    pool.enabled = True
    worker.collect("second", 2, 123)
    publish.assert_called_once_with("second", 2, 123)
    pool.enabled = False
    worker.collect("third", 3, 123)
    host.submit_collect_fused.assert_called_with("third", "main")
    assert host.submit_collect_fused.call_count == 2


@pytest.mark.nogpu
def test_optional_push_never_waits_for_main(monkeypatch):
    from unittest.mock import Mock
    from moemma.workers.cpu.executor import CpuWorker

    main = Mock()
    background = Mock()
    streams = SimpleNamespace(slots={}, worker=background)
    host = Mock(next_slot=0)
    host.submit_issue_fused.return_value = "job"
    runtime = SimpleNamespace(host=host, streams=streams, split=42,
                              layer=SimpleNamespace(cpu_layer_idx=0))
    batch = SimpleNamespace(cpu_ids=None, cpu_weights=None, cpu_out=None, publish=None)
    worker = CpuWorker(runtime, batch)
    worker.collect = Mock()
    event = Mock()
    worker.published = [event]
    switches = []
    monkeypatch.setattr(torch.cuda, "set_stream", switches.append)
    assert worker.submit("x", main, 7, False) is event
    worker.collect.assert_called_once_with("job", 7, background.cuda_stream)
    background.wait_stream.assert_not_called()
    event.record.assert_called_once_with(background)
    assert switches == [background, main]
    event.query.return_value = False
    assert worker.submit("y", main, 8, False) is None
    assert host.submit_issue_fused.call_count == 1

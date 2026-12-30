"""Worker ownership and callback restoration without device launches."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from moemma.runtime.opportunistic import LayerRuntime
from moemma.runtime.host_slots import HostSlots

pytestmark = pytest.mark.nogpu


@pytest.fixture
def runtime():
    layer = SimpleNamespace(
        routing_fn=Mock(),
        cpu_split_submit=Mock(),
        cpu_split_combine=Mock(),
        cpu_host=SimpleNamespace(next_slot=0, slot_last_seq=[7]),
        device="cuda:0",
        cpu_split_first=196,
        _split_spares=4,
        _split_map=object(),
        routing_cfg=object(),
    )
    streams = SimpleNamespace(decode_stream=11, pending={0: 7}, done=[[6]])
    return LayerRuntime(
        layer,
        streams,
        cpu_n=1,
        peer=None,
        onepass=True,
        cpu_transfer="copy",
        local_topk=False,
        haste=1,
        precision=None,
        issued=None,
    )


def test_late_slot_is_reused_only_after_completion(runtime):
    main = SimpleNamespace(cuda_stream=11)
    slots = HostSlots(runtime, None)
    slots.submit_cpu = Mock(return_value=8)
    assert slots.issue_mapped(None, main, False) is None
    slots.submit_cpu.assert_not_called()
    assert runtime.host.slot_last_seq == [7]
    runtime.streams.done[0][0] = 7
    assert slots.issue_mapped(None, main, False) == (0, 8)
    assert runtime.streams.pending == {0: 8}
    assert runtime.host.slot_last_seq == [0]
    assert slots.issue_mapped(None, main, False) is None
    slots.submit_cpu.assert_called_once()


def test_failed_prefill_restores_original_map(runtime):
    original = runtime.layer._split_map
    runtime.cache = Mock()
    runtime.native_submit.side_effect = RuntimeError("failed prefill")
    with pytest.raises(RuntimeError, match="failed prefill"):
        runtime.issue_batch(None, 4, object(), None)
    runtime.cache.prefill_map.assert_called_once()
    assert runtime.layer._split_map is original


def test_new_batch_discards_previous_route_metadata(runtime):
    runtime.local_prefill_ids = object()
    runtime.verify_ids = object()
    runtime.report_prefill = True
    result = runtime.route(2, runtime.layer.routing_cfg, None, {})
    assert result is runtime.native_route.return_value
    assert runtime.local_prefill_ids is None
    assert runtime.verify_ids is None
    assert not runtime.report_prefill


def test_mapped_slot_waits_for_late_writer_before_required_reuse(runtime):
    slots = HostSlots(runtime, None)
    slots.submit_cpu = Mock(return_value=8)
    slots.wait_slot = Mock()
    stream = SimpleNamespace(cuda_stream=11)
    assert slots.issue_mapped(None, stream, True) == (0, 8)
    slots.wait_slot.assert_called_once_with(0, 7)


def test_overlap_receives_the_dispatch_stream(runtime, monkeypatch):
    stream = object()
    monkeypatch.setattr("torch.cuda.current_stream", lambda device: stream)
    runtime.onepass = False
    runtime.main = Mock()
    runtime.ids = object()
    runtime.issue_overlap = Mock()
    runtime.issue("inputs", 1, runtime.ids, None)
    runtime.main.issue.assert_called_once_with("inputs", stream)
    runtime.issue_overlap.assert_called_once_with("inputs", stream)


@pytest.mark.parametrize("tail", [False, True])
def test_prefill_combines_ranges_and_reports_once(runtime, tail):
    import torch
    from moemma.runtime.layer_cache import LayerCache

    layer = runtime.layer
    runtime.streams.prefill_rows = 0
    layer.num_experts = 8
    layer._split_map = torch.tensor([0, 1, 6, 7, 8, 9, 10, 11])
    runtime.primary = 2
    runtime.split = 6
    cache = LayerCache.__new__(LayerCache)
    cache.layer = layer
    cache.first = 2
    cache.plan = torch.full((72,), -1.)
    cache.finish = Mock()
    runtime.cache = cache
    runtime.report_prefill = True
    left = Mock(best_effort=False)
    right = Mock(best_effort=False)
    left.prefill.return_value = torch.ones(1, 3)
    right.prefill.return_value = torch.full((1, 3), 2.)
    fallback = object() if tail else right
    runtime.bind_prefill([(2, 2, left), (4, 2, right), (6, 2, fallback)])
    assert runtime.full_peer == (not tail)
    original = layer._split_map

    def residual(y, rows, ids, weights):
        ids.copy_(layer._split_map[ids])
        return None, "tail"

    runtime.native_submit.side_effect = residual
    runtime.native_combine.side_effect = lambda out, *args: out + 4
    for hit in (3, 7):
        cache.plan[64:] = -1
        cache.plan[64+hit] = 3
        sequence = torch.arange(8)
        ids = sequence.reshape(1, 8)
        partial, pending = runtime.issue_batch(None, 1, ids, None)
        expected = [0, 1, -1, -1, -1, -1, -1, -1]
        if tail:
            expected[6:] = [10, 11]
        expected[hit] = 5
        assert ids.tolist() == [expected]
        assert layer._split_map is original
        out = runtime.collect(torch.zeros(1, 1, 3), partial, pending, None)
        assert out.tolist() == [[[7 if tail else 5] * 3]]
        cache.finish.assert_called_once_with(pp=True)
        cache.finish.reset_mock()
    assert runtime.native_submit.call_count == 2 * int(tail)
    assert runtime.native_combine.call_count == 2 * int(tail)

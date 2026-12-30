"""Simulate delayed transports without creating a GPU context."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from moemma.runtime.nodes import Auxiliary, MainNode
from moemma.runtime.workers import bind_nodes

pytestmark = pytest.mark.nogpu


def test_slow_worker_does_not_hold_up_another_worker():
    slow = Mock()
    fast = Mock()
    slow.submit.return_value.query.return_value = False
    fast.submit.return_value.query.return_value = True
    stream = Mock()
    main = MainNode(0, 1., [Auxiliary(slow), Auxiliary(fast)])
    for i in range(10):
        assert main.issue("x", stream) == i+1
        main.join(stream)
    slow.submit.assert_called_once_with("x", stream, 1, False)
    assert fast.submit.call_count == 10
    stream.wait_event.assert_not_called()
    slow.submit.return_value.query.return_value = True
    main.issue("y", stream)
    slow.submit.assert_called_with("y", stream, 11, False)


def test_verification_obeys_decode_buffer_ownership():
    stream = Mock()
    decode = Mock()
    verify = Mock()
    decode.submit.return_value.query.return_value = False
    main = MainNode(0, .5, [Auxiliary(decode, verify)])
    main.issue("x", stream)
    assert not main.required
    main.issue("batch", stream, verifying=True)
    stream.wait_event.assert_called_once_with(decode.submit.return_value)
    verify.submit.assert_called_once_with("batch", stream, 2, True)
    main.join(stream)
    stream.wait_event.assert_called_with(verify.submit.return_value)


def test_best_effort_port_never_waits_even_on_join_rounds():
    stream = Mock()
    peer = SimpleNamespace(best_effort=True, bind_worker=Mock())
    worker = peer.bind_worker.return_value
    worker.submit.return_value = None
    batch = SimpleNamespace(peer_ids="mtp_ids", peer_weights="mtp_weights")
    runtime = SimpleNamespace(peer=peer, verification=batch, cpu_n=0, haste=.5,
                              layer=SimpleNamespace(cpu_layer_idx=0),
                              peer_ids="ids", peer_weights="weights")
    main = bind_nodes(runtime)
    peer.bind_worker.assert_any_call("ids", "weights", verifying=False)
    peer.bind_worker.assert_any_call("mtp_ids", "mtp_weights", verifying=True)
    main.issue("x", stream)
    main.issue("batch", stream, verifying=True)
    assert main.required
    worker.submit.assert_called_with("batch", stream, 2, False)
    main.join(stream)
    stream.wait_event.assert_not_called()


def test_required_completion_cannot_be_silently_dropped():
    worker = Mock()
    worker.submit.return_value = None
    main = MainNode(0, 0., [Auxiliary(worker)])
    with pytest.raises(RuntimeError, match="declined"):
        main.issue("x", Mock())
    with pytest.raises(ValueError, match="Haste zero"):
        MainNode(0, 0., [Auxiliary(worker, best_effort=True)])


def test_waiting_for_local_worker_does_not_wait_for_best_effort_peer():
    local = Mock()
    remote = Mock()
    stream = Mock()
    remote.submit.return_value.query.return_value = False
    main = MainNode(0, .5, [Auxiliary(local), Auxiliary(remote, best_effort=True)])
    main.issue("x", stream)
    main.issue("y", stream)
    main.join(stream)
    local.submit.assert_called_with("y", stream, 2, True)
    stream.wait_event.assert_called_once_with(local.submit.return_value)
    remote.submit.assert_called_once_with("x", stream, 1, False)


def test_optional_round_skips_a_worker_with_a_queued_wait():
    worker = Mock()
    worker.submit.return_value.query.return_value = False
    stream = Mock()
    node = Auxiliary(worker, worker)
    node.issue("first", stream, 1, True, False)
    node.join(stream)
    node.issue("optional", stream, 2, False, True)
    node.join(stream)
    worker.submit.assert_called_once_with("first", stream, 1, True)
    stream.wait_event.assert_called_once_with(worker.submit.return_value)


def test_mapped_slot_wait_is_queued_after_peer_dispatch():
    events = []
    def submit(*args):
        events.append("peer")
        return Mock()

    worker = SimpleNamespace(submit=submit)
    runtime = SimpleNamespace(
        peer=SimpleNamespace(bind_worker=Mock(return_value=worker)),
        verification=None, cpu_n=1, haste=0., cpu_transfer="mapped", direct=True,
        host=None, streams=None, layer=SimpleNamespace(cpu_layer_idx=0),
        peer_ids="ids", peer_weights="weights",
    )
    main = bind_nodes(runtime)
    runtime.borrowed.issue_mapped = lambda *args: events.append("cpu")
    main.issue("x", Mock())
    assert events == ["peer", "cpu"]


def test_required_stream_join_precedes_optional_reuse():
    from moemma.runtime.nodes import StreamJoin

    stream = Mock()
    worker = Mock()
    join = Mock(spec=StreamJoin)
    worker.submit.return_value = join
    node = Auxiliary(worker)
    node.issue("first", stream, 1, True, False)
    join.enqueue.assert_not_called()
    node.join(stream)
    join.enqueue.assert_called_once_with(stream)
    event = Mock()
    worker.submit.return_value = event
    node.issue("second", stream, 2, False, False)
    assert node.busy is event
    stream.wait_event.assert_not_called()


def test_optional_work_needs_an_independent_completion():
    from moemma.runtime.nodes import StreamJoin

    worker = Mock()
    worker.submit.return_value = Mock(spec=StreamJoin)
    with pytest.raises(RuntimeError, match="independently"):
        node = Auxiliary(worker)
        node.issue("optional", Mock(), 1, False, False)


def test_posted_packet_does_not_hold_a_scheduler_buffer():
    from moemma.runtime.nodes import POSTED

    worker = Mock()
    worker.submit.return_value = POSTED
    stream = Mock()
    main = MainNode(0, 1., [Auxiliary(worker)])
    for _ in range(3):
        main.issue("optional", stream)
        main.join(stream)
    assert worker.submit.call_count == 3
    stream.wait_event.assert_not_called()
    with pytest.raises(RuntimeError, match="needs a completion"):
        node = MainNode(0, 0., [Auxiliary(worker)])
        node.issue("required", stream)


def test_routing_and_submission_share_the_wait_decision():
    from moemma.runtime.nodes import should_join

    worker = Mock()
    worker.submit.return_value.query.return_value = True
    main = MainNode(3, .7, [Auxiliary(worker)])
    stream = Mock()
    for epoch in range(1, 41):
        expected = should_join(.7, 3, epoch)
        assert main.next_required == expected
        main.issue("x", stream)
        worker.submit.assert_called_with("x", stream, epoch, expected)
        assert main.required == expected
        main.join(stream)

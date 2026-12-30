"""The isolated reference runs the same shared slot protocol as GPU workers."""
import os
import signal
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from moemma.workers import cuda
from moemma.providers.protocol.transport import Process

pytestmark = [pytest.mark.nogpu, pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux shared memory")]


@pytest.fixture
def worker():
    model = SimpleNamespace(width=16, k=2, intermediate=16)
    matrix = np.eye(16, dtype=np.float16)
    env = cuda.environment()
    env.pop("MOEMMA_IPC", None)
    env["OMP_NUM_THREADS"] = "1"
    command = [sys.executable, "-I", str(cuda.SCRIPT), "reference"]
    process = Process(command, env, 1, 1, (matrix, matrix, matrix), model)
    try:
        assert process.slot is not None
        yield process
    finally:
        process.close()


def order(worker, epoch, rows):
    inputs = np.full((rows, 16), epoch, dtype=np.float16)
    ids = np.zeros((rows, 2), dtype=np.int64)
    weights = np.zeros((rows, 2), dtype=np.float32)
    weights[:, epoch % 2] = 1
    return worker.evaluate_experts(0, epoch, inputs, ids, weights)


def test_idle_resume_and_reply_ownership(worker):
    first = order(worker, 1, 8)
    saved = first.copy()
    time.sleep(.05)
    for i in range(2, 102):
        value = i % 7 + 1
        output = order(worker, value, 1 if i % 2 else 8)
        assert not output[:, 1-value%2].any()
        expected = value ** 2 / (1 + np.exp(-value))
        np.testing.assert_allclose(output[:, value%2], expected, rtol=.002)
    np.testing.assert_array_equal(first, saved)


def test_exit_during_handoff(worker, monkeypatch):
    send = worker.slot.send

    def disconnect(*args):
        send(*args)
        worker.process.kill()

    worker.process.send_signal(signal.SIGSTOP)
    os.waitpid(worker.process.pid, os.WUNTRACED)
    monkeypatch.setattr(worker.slot, "send", disconnect)
    with pytest.raises(ConnectionError, match="exited"):
        order(worker, 1, 1)
    with pytest.raises(ConnectionError, match="disconnected"):
        order(worker, 2, 1)


def test_bitmap_order(worker):
    from moemma.providers.protocol.bitmap import Layout
    layout = Layout(16, 64)
    worker.bitmap.bind(0, layout, [33])
    inputs = np.full(16, 2, np.float16)
    packet = layout.pack(inputs, (1 << 33) | 4, 0)
    empty = layout.pack(inputs, 4, 0)
    values = worker.bitmap.evaluate(0, [packet, empty])
    np.testing.assert_allclose(values[0, 0], 4 / (1 + np.exp(-2)), rtol=.002)
    assert not values[0, 1].any() and not values[1].any()


def test_control_and_registry(worker):
    from moemma.providers.protocol import supervision
    from moemma.providers.protocol.bitmap import Layout
    layout = Layout(16, 16)
    worker.bitmap.bind(0, layout, [1])
    order = layout.pack(np.ones(16, np.float16), 2, 0)
    assert supervision.active()[worker.process.pid] is worker
    worker.cancel()
    with pytest.raises(ConnectionError):
        worker.bitmap.evaluate(0, [order])
    worker.resume()
    result = worker.bitmap.evaluate(0, [order])
    assert result.any()
    worker.close()
    assert worker.process.pid not in supervision.active()

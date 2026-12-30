"""Portable workers push from their executor, independently of the layer merge."""
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from moemma.providers.host import HostBank
from moemma.runtime.nodes import Auxiliary, MainNode, POSTED


class Delayed:
    def __init__(self):
        self.started = Event()
        self.release = Event()

    def evaluate_batch(self, layer, epoch, inputs, ids, weights):
        if epoch == 1:
            self.started.set()
            assert self.release.wait(5), "Dispatch waited on an optional job"
        return inputs.astype(np.float32) * epoch

    def close(self):
        pass


def bind(bank, device, rows=1):
    ids = torch.zeros((rows, 10), device=device, dtype=torch.long)
    weights = torch.full((rows, 10), .1, device=device, dtype=torch.half)
    runtime = SimpleNamespace(device=device)
    layer = bank.layer(0, None)
    return layer.bind(SimpleNamespace(start=0), runtime, ids, weights)


@torch.inference_mode()
def test_optional_push_without_merge_callback(device):
    transport = Delayed()
    bank = HostBank(1, transport)
    try:
        port = bind(bank, device)
        assert port.publish is None
        stream = torch.cuda.current_stream(device)
        x = torch.ones_like(port.output, dtype=torch.float16)
        assert port.worker.submit(x, stream, 1, False) is POSTED
        assert transport.started.wait(5)
        assert port.worker.submit(x, stream, 2, False) is None
        transport.release.set()
        bank.pending.result(timeout=5)
        assert port.flag.item() == 1
        torch.testing.assert_close(port.output, x.float())
        port.worker.weights.zero_()
        assert port.worker.submit(x, stream, 3, False) is POSTED
        bank.pending.result(timeout=5)
        assert port.flag.item() != 3
        assert bank.published == 1
    finally:
        transport.release.set()
        bank.close()


@pytest.mark.parametrize("rows", [1, 4])
@torch.inference_mode()
def test_required_dispatch_overlaps_late_optional(device, rows):
    transport = Delayed()
    bank = HostBank(1, transport)
    try:
        first = bind(bank, device)
        second = first if rows == 1 else bind(bank, device, rows)
        stream = torch.cuda.current_stream(device)
        node = Auxiliary(first.worker, second.worker)
        main = MainNode(0, .5, [node])
        x = torch.ones_like(first.output, dtype=torch.float16)
        y = torch.full_like(second.output, 3., dtype=torch.float16)
        main.issue(x, stream)
        assert not main.required and transport.started.wait(5)
        main.issue(y, stream, verifying=rows > 1)
        assert main.required
        y.zero_()
        transport.release.set()
        main.join(stream)
        assert second.flag.item() == 2
        torch.testing.assert_close(second.output, torch.full_like(second.output, 6.))
        assert bank.published == 2
    finally:
        transport.release.set()
        bank.close()


@torch.inference_mode()
def test_disconnected_optional_transport_can_resume(device):
    class Intermittent(Delayed):
        def evaluate_batch(self, layer, epoch, inputs, ids, weights):
            if epoch == 2:
                raise ConnectionResetError("lost remote")
            return inputs.astype(np.float32) * epoch

    bank = HostBank(1, Intermittent())
    try:
        port = bind(bank, device)
        stream = torch.cuda.current_stream(device)
        x = torch.ones_like(port.output, dtype=torch.float16)
        for epoch, last in ((1, 1), (2, 1), (3, 3)):
            assert port.worker.submit(x, stream, epoch, False) is POSTED
            bank.pending.result(timeout=5)
            assert port.flag.item() == last
        assert bank.channel.dropped == 1
        assert bank.published == 2
    finally:
        bank.close()


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("native", [True, False])
def test_portable_expert_vectors(device, rows, native, read_bitmap):
    class Transport:
        def evaluate(self, layer, epoch, row, ids, weights):
            return row * ((ids + 1) * weights).sum()

        def close(self):
            pass

    def evaluate_experts(layer, epoch, inputs, ids, weights):
        return inputs[:, None, :] * ((ids + 1) * weights)[:, :, None]

    transport = Transport()
    if native:
        transport.evaluate_experts = evaluate_experts
    bank = HostBank(3, transport)
    try:
        layer = bank.layer(0, None)
        inputs = torch.ones((rows, 768), device=device, dtype=torch.float16)
        masks = torch.full((rows,), 1 | (1 << 18), device=device, dtype=torch.int32)
        masks[::2] |= 1 << 17
        frame = read_bitmap(layer, inputs, 16, 3, masks)
        assert not frame.available[:, 0].any()
        assert torch.all(frame.outputs[::2, 1] == 2)
        assert torch.all(frame.outputs[::2, 2] == 3)
        assert torch.all(frame.outputs[1::2, 1] == 3)
        assert frame.available.sum() == rows + (rows + 1) // 2
    finally:
        bank.close()

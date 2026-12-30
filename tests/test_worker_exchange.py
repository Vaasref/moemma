import torch
import pytest

from moemma.runtime import partition_kernels as kernels
from moemma.runtime.letter_kernels import publish, snapshot
from moemma.runtime.streams import _bind


class Exchange:
    def __init__(self, device, optional):
        self.x = torch.zeros(768, device=device, dtype=torch.half)
        self.ids = torch.zeros(10, device=device, dtype=torch.long)
        self.weights = torch.ones(10, device=device, dtype=torch.half)
        self.order = torch.empty_like(self.x)
        self.mass = torch.tensor([1., 1.], device=device)
        self.saved = torch.zeros(1, device=device)
        self.state = torch.zeros(2, dtype=torch.uint64, device=device)
        self.output = torch.full((768,), 5., device=device)
        self.inbox = torch.full_like(self.output, float("nan"))
        self.local = torch.ones_like(self.output)
        logits = torch.zeros(512, device=device)
        ledger = torch.zeros(11, device=device)
        self.merge = _bind(kernels.merge, logits, self.ids, logits, logits, logits, ledger,
                           self.mass, self.mass, logits, (self.inbox,), (self.state,), self.ids,
                           self.local, self.local, None, 1., 2, 2, 32, 0., False, False, False, 1, optional)

    def issue(self, serial):
        snapshot[(1,)](self.x, self.ids, self.weights, self.mass[1:], self.order, self.ids,
                       self.weights, self.saved, self.state, serial, num_warps=1)

    def post(self, serial, discount=.125):
        publish[(1,)](self.output, self.saved, self.inbox, self.state, serial, discount, num_warps=1)


@pytest.mark.parametrize("optional", [True, False])
def test_weight_is_completion(device, optional):
    e = Exchange(device, optional)
    seq = (1 << 32)+3
    e.issue(seq)
    e.post(seq)
    e.merge(1)
    assert torch.all(e.local == 3.)
    assert e.state[0].item() == 1 << 32
    e.mass[1] = 0.
    e.issue(seq+1)
    e.post(seq+1)
    status = e.state.view(torch.float32)
    assert status[0].item() == -1.
    e.merge(2)
    assert torch.all(e.local == 3.)
    assert e.state[0].item() == 1 << 32


def test_late_discount_and_retirement(device):
    e = Exchange(device, True)
    seq = (1 << 32)+3
    e.issue(seq)
    e.merge(1)
    assert torch.all(e.local == 1.)
    e.post(seq)
    e.issue(seq+1)
    e.output.fill_(99.)
    e.post(seq+1)
    e.merge(2)
    torch.testing.assert_close(e.local, torch.full_like(e.local, 13./9.))
    e.issue(seq+(1 << 32))
    e.post(seq)
    e.merge(3)
    torch.testing.assert_close(e.local, torch.full_like(e.local, 13./9.))


@torch.inference_mode()
def test_worker_pulls_latest_and_required_waits_for_its_own_result(device):
    from threading import Event
    from types import SimpleNamespace
    from moemma.providers import Access
    from moemma.providers.host import HostBank
    from moemma.runtime.letterboxes import bind

    class Transport:
        def __init__(self):
            self.started = Event()
            self.release = Event()
            self.calls = []

        def evaluate(self, layer, epoch, row, ids, weights):
            self.calls.append(epoch)
            if epoch == 1:
                self.started.set()
                assert self.release.wait(10)
            return row * weights[0]

        def close(self):
            pass

    transport = Transport()
    bank = HostBank(1, transport)
    lanes = {}
    runtime = SimpleNamespace(layer=SimpleNamespace(cpu_layer_idx=0), device=device, late_weight=.125)
    spec = SimpleNamespace(start=0, device=SimpleNamespace(name="Test"), access=Access.HOST)
    e = Exchange(device, False)
    stream = torch.cuda.current_stream(device)
    try:
        port = bind(lanes, spec, bank.layer(0, None), runtime, e.ids.view(1, 10),
                    e.weights.view(1, 10), e.mass[1:])
        assert port.access is Access.HOST
        e.weights.zero_()
        e.weights[0] = 1.
        e.x.fill_(1.)
        port.worker.submit(e.x, stream, 1, False)
        assert transport.started.wait(10)
        e.x.fill_(2.)
        port.worker.submit(e.x, stream, 2, False)
        e.x.fill_(3.)
        joined = port.worker.submit(e.x, stream, 3, True)
        e.x.fill_(100.)
        transport.release.set()
        joined.enqueue(stream)
        lanes["Test"].drain()
        status = port.flag.view(torch.float32)
        assert status[0].item() == 1.
        assert torch.all(port.output == 3.)
        assert transport.calls == [1, 3]
        assert lanes["Test"].skipped == 1
    finally:
        transport.release.set()
        for lane in lanes.values():
            lane.close()
        bank.close()


def test_two_workers_publish_independently(device):
    first = Exchange(device, True)
    second = Exchange(device, True)
    seq = (1 << 32)+5
    first.issue(seq)
    second.issue(seq)
    first.post(seq)
    second.output.fill_(15.)
    second.post(seq)
    logits = torch.zeros(512, device=device)
    ledger = torch.zeros(11, device=device)
    mass = torch.ones(3, device=device)
    merge = _bind(kernels.merge, logits, first.ids, logits, logits, logits, ledger,
                  mass, mass, logits, (first.inbox, second.inbox), (first.state, second.state),
                  first.ids, first.local, first.local, None, 1., 3, 4, 64, 0., False, False, False, 1, True)
    merge(1)
    assert torch.all(first.local == 7.)
    assert first.state[0].item() == second.state[0].item() == 1 << 32
    first.local.fill_(1.)
    second.issue(seq+1)
    second.post(seq+1)
    merge(2)
    assert torch.all(first.local == 8.)


def test_empty_coefficients_do_not_republish_previous_payload(device):
    e = Exchange(device, False)
    seq = (1 << 32)+7
    e.weights.zero_()
    e.issue(seq)
    e.post(seq, discount=0.)
    status = e.state.view(torch.float32)
    assert status[0].item() == -1.
    e.merge(1)
    assert torch.all(e.local == 1.)


def test_full_width_worker_packet(device):
    from moemma.runtime.worker_packet import _packet

    x, ids, coeff = _packet(device, 2048, 8)
    dst, picks, weights = _packet(device, 2048, 8)
    x.fill_(5.)
    coeff.fill_(.25)
    ids.fill_(227)
    mass = torch.ones(1, device=device)
    saved = torch.empty_like(mass)
    state = torch.zeros(2, dtype=torch.uint64, device=device)
    seq = (1 << 32) + 3
    snapshot[(1,)](x, ids, coeff, mass, dst, picks, weights, saved, state, seq,
                   2048, 8, 228, num_warps=1)
    assert saved.item() == 0.
    assert torch.all(weights == 0.)
    ids[0, -1] = 228
    snapshot[(1,)](x, ids, coeff, mass, dst, picks, weights, saved, state, seq+1,
                   2048, 8, 228, num_warps=1)
    assert saved.item() == 1.
    assert torch.equal(x, dst)
    assert torch.equal(ids, picks)
    total = weights.sum()
    assert total.item() == .25
    output = torch.zeros_like(x, dtype=torch.float)
    src = dst.float()
    publish[(1,)](src, saved, output, state, seq+1, .125, 2048, num_warps=1)
    assert torch.equal(output, src)

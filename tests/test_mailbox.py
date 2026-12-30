from types import SimpleNamespace
from unittest.mock import Mock
import ctypes

import pytest
import torch

from moemma.workers.cpu.mailbox import Mailbox, Ring
from moemma.runtime import partition_kernels as kernels
from moemma.runtime.streams import _bind


def test_stalled_consumer_and_full_ring(device):
    done = (ctypes.c_uint64 * 2)()
    slots = []
    for i in range(2):
        address = ctypes.addressof(done) + i*8
        slots.append(dict(done=address, out_dev=0, sel_dev=0, x_dev=0, w_dev=0, consumed=0, data_ready=0))
    host = SimpleNamespace(slots=slots, num_slots=0, base_ptr=0, gpu_base_ptr=0, seq=0)
    ring = Ring(host, device)
    stream = torch.cuda.current_stream(device)
    worker = SimpleNamespace(layer=1, ids=None, weights=None, width=768, split=128,
                             k=10, issue=Mock(return_value=True))
    for seq in (1, 2):
        assert ring.post(worker, None, stream)[2] == seq
    for _ in range(1000):
        assert ring.post(worker, None, stream) is None
    assert worker.issue.call_count == 2
    done[0] = 1
    worker.issue.return_value = False
    assert ring.post(worker, None, stream) is None
    assert host.seq == 2
    assert ring.posted == 2 and ring.dropped == 1001
    worker.issue.return_value = True
    assert ring.post(worker, None, stream)[2] == 3
    assert worker.issue.call_args.args[6] == 0


def test_merge_samples_only_current_ticket(device):
    x = torch.zeros(512, device=device)
    top = torch.arange(10, device=device)
    ledger = torch.zeros(11, device=device, dtype=torch.double)
    mass = torch.ones(2, device=device)
    out = torch.ones(768, device=device)
    remote = torch.full_like(out, 3.)
    flag = torch.tensor([7], device=device)
    port = Mailbox.__new__(Mailbox)
    port.empty = flag.data_ptr(), remote.data_ptr(), -1
    index = kernels.merge.arg_names.index("flags")
    merge = _bind(kernels.merge, x, top, x, x, x, ledger, mass, mass, x, (remote,), (flag,),
                  top, out, out, None, 1., 2, 2, 32, 0., False, False, False, 1, True,
                  tickets=((index, 0, port),))
    for seq, expected in ((7, 2.), (8, 1.), (-1, 1.), (6, 1.)):
        port.ticket = flag.data_ptr(), remote.data_ptr(), seq
        out.fill_(1.)
        merge(9)
        assert torch.all(out == expected)
        out.fill_(1.)
        merge(10)
        assert torch.all(out == 1.)
    if torch.version.hip:
        check_mapped_row(port, out, merge)
    mass[1] = 0.
    remote.fill_(float("nan"))
    port.ticket = flag.data_ptr(), remote.data_ptr(), 7
    merge(10)
    assert torch.all(out == 1.)


def check_mapped_row(port, out, merge):
    from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer

    seq = (1 << 32) + 7
    done = torch.tensor([seq], pin_memory=True)
    row = torch.full((768,), 5., pin_memory=True)
    flag = cuda_host_get_device_pointer(done.data_ptr())
    data = cuda_host_get_device_pointer(row.data_ptr())
    for ticket, expected in ((7, 1.), (seq, 3.)):
        port.ticket = flag, data, ticket
        out.fill_(1.)
        merge(11)
        assert torch.all(out == expected)
    out.fill_(1.)


def test_slot_reservation_expires_after_loading(device, monkeypatch):
    from exllamav3.model.moe_cpu_host import TUNING
    from moemma.workers.cpu.mailbox import reserve_slots

    monkeypatch.setattr(TUNING, "extra_slots", 0, raising=False)
    args = SimpleNamespace(cpu_budget=1, haste=0., routing="local")
    with reserve_slots(args):
        assert TUNING.extra_slots == 0
    args.haste = .5
    with reserve_slots(args):
        assert TUNING.extra_slots == (4 if torch.version.hip else 0)
    assert TUNING.extra_slots == 0
    args.letterboxes = True
    for args.haste in (0., .5, 1.):
        with reserve_slots(args):
            assert TUNING.extra_slots == (4 if torch.version.hip else 0)
        assert TUNING.extra_slots == 0


def test_required_slot_recovers_sequence_and_only_counts_accepted_jobs():
    from moemma.workers.cpu.slots import RequiredSlot

    done = ctypes.c_uint64(42)
    slot = dict(done=ctypes.addressof(done), sel_dev=1, x_dev=2, w_dev=3, consumed=4, data_ready=5)
    host = SimpleNamespace(slots=[slot], num_slots=0, base_ptr=0, gpu_base_ptr=0, seq=0,
                           specs={1: dict(hi=768, topk=10)})
    channel = RequiredSlot(host, "cpu")
    ext = Mock()
    issue = ext.exl3_moe_split_issue_fused
    issue.side_effect = [False, True]
    job = channel.bind(ext, 1, 128, torch.empty(8, 10, dtype=torch.long), torch.empty(8, 10))
    inputs = torch.empty(8, 768)
    with pytest.raises(RuntimeError, match="ordered merge"):
        job.submit(inputs, None, 0, False)
    issue.assert_not_called()
    with pytest.raises(RuntimeError, match="ring full"):
        job.submit(inputs, None, 0, True)
    assert host.seq == 42 and channel.issued == 0
    job.submit(inputs, None, 0, True)
    assert host.seq == 43 and channel.issued == 1
    assert issue.call_args.args[1:5] == (43, 1, 8, 10)
    ext.exl3_moe_flag_wait.assert_not_called()
    job.enqueue(None)
    ext.exl3_moe_flag_wait.assert_called_once_with(slot["done"], 43, 128)

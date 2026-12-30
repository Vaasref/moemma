"""Exercise the real HIP handoff with a pre-completed host row and no model weights."""
import sys
from types import SimpleNamespace

import pytest
import torch

from moemma.providers import Access
from moemma.workers.cpu.executor import Bank
from moemma.runtime.native.binding import try_bind


def test_missing_development_headers_fall_back_once(monkeypatch):
    from moemma.runtime.native import binding

    def missing_headers():
        raise FileNotFoundError("missing HIP headers")

    monkeypatch.setattr(binding, "load", missing_headers)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(sys, "platform", "linux")
    spec = SimpleNamespace(device=SimpleNamespace(name="CPU"))
    runtime = SimpleNamespace(device=None, late_weight=.125)
    provider = SimpleNamespace(native_route=object())
    lanes = {}
    with pytest.warns(RuntimeWarning, match="CPU using Python dispatch"):
        assert try_bind(lanes, spec, provider, runtime, None, None, None) is None
    assert not lanes
    lanes["CPU"] = object()
    assert try_bind(lanes, spec, provider, runtime, None, None, None) is None


@pytest.mark.skipif(not torch.version.hip or sys.platform != "linux", reason="Linux HIP only")
def test_native_cpu_dispatch(device):
    from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer

    control = torch.zeros(512*1024, dtype=torch.uint8, pin_memory=True)
    ptr = cuda_host_get_device_pointer(control.data_ptr())
    row = torch.full((768,), 7., dtype=torch.float, pin_memory=True)
    base = 400*1024
    slot = dict(data_ready=ptr+base, done=ptr+base+64, consumed=ptr+base+128,
                x_dev=ptr+base+256, sel_dev=ptr+base+2048, w_dev=ptr+base+2304, out=row)
    host = SimpleNamespace(base_ptr=control.data_ptr(), gpu_base_ptr=ptr, slots=[slot], num_slots=0,
                           specs=[dict(hi=768, ho=768, topk=10)])
    runtime = SimpleNamespace(device=device, late_weight=.125, split=128, host=host,
                              layer=SimpleNamespace(cpu_layer_idx=0, _split_spares=0))
    spec = SimpleNamespace(count=1, device=SimpleNamespace(name="CPU"), access=Access.HOST)
    ids = torch.full((1, 10), 128, device=device, dtype=torch.long)
    weights = torch.ones_like(ids, dtype=torch.half)
    x = torch.full((1, 768), 2., device=device, dtype=torch.half)
    mass = torch.ones(1, device=device)
    lanes = {}
    stream = torch.cuda.current_stream(device)
    try:
        port = try_bind(lanes, spec, Bank(spec), runtime, ids, weights, mass)
        assert port is not None
        lane = lanes["CPU"]
        counter = control[base+64:base+72].view(torch.long)
        counter.fill_(1000)
        for i in range(32):
            port.worker.submit(x, stream, i, False)
        joined = port.worker.submit(x, stream, 33, True)
        joined.enqueue(stream)
        lane.drain()
        assert lane.completed + lane.skipped == 33
        status = port.flag.view(torch.float32)
        assert status[0].item() == 1.
        assert torch.all(port.output == 7.)
        assert torch.all(control[base+256:base+1792].view(torch.half) == 2.)
        weights.zero_()
        joined = port.worker.submit(x, stream, 34, True)
        joined.enqueue(stream)
        lane.drain()
        status = port.flag.view(torch.float32)
        assert status[0].item() == -1.
    finally:
        for lane in lanes.values():
            lane.close()


@pytest.mark.skipif(not torch.version.hip or sys.platform != "linux", reason="Linux HIP only")
def test_verification_masks_inactive_host_rows(device):
    from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer
    from moemma.runtime.native.binding import Lane, Binding, cpu_route
    from moemma.runtime import letter_kernels

    control = torch.zeros(512*1024, dtype=torch.uint8, pin_memory=True)
    ptr = cuda_host_get_device_pointer(control.data_ptr())
    out = torch.full((8, 2048), 7., dtype=torch.float, pin_memory=True)
    base = 400*1024
    slot = dict(data_ready=ptr+base, done=ptr+base+64, consumed=ptr+base+128,
                x_dev=ptr+base+256, sel_dev=ptr+base+34048, w_dev=ptr+base+34560,
                out_dev=cuda_host_get_device_pointer(out.data_ptr()))
    host = SimpleNamespace(base_ptr=control.data_ptr(), gpu_base_ptr=ptr,
                           slots=[slot], num_slots=0, cap_rows=8)
    runtime = SimpleNamespace(host=host, split=228, layer=SimpleNamespace(cpu_layer_idx=0))
    stream = torch.cuda.current_stream(device)
    lane = Lane(device, .125, width=2048, k=8, rows=8)
    try:
        x, picks, coeff, saved = lane.example
        ids = torch.zeros_like(picks)
        ids[::2, 0] = 228
        weights = torch.ones_like(coeff)
        mass = torch.ones_like(saved)
        inputs = torch.ones_like(x)
        snapshot = lane.compile(letter_kernels.snapshot, x, ids, weights, mass, x, picks, coeff,
                                saved, lane.state, (1 << 33)+3, 16384, 64, 228, warps=lane.warps)
        packet = ids, weights, mass, torch.empty_like(lane.output)
        route = cpu_route(lane, runtime, packet, snapshot)
        worker = Binding(lane, route)
        counter = control[base+64:base+72].view(torch.long)
        counter.fill_(1000)
        for start in (0, 1):
            ids.zero_()
            ids[start::2, 0] = 228
            joined = worker.submit(inputs, stream, start, True)
            joined.enqueue(stream)
            lane.drain()
            assert torch.all(lane.output[start::2] == 7.)
            assert torch.all(lane.output[1-start::2] == 0.)
    finally:
        lane.close()


@pytest.mark.skipif(not torch.version.hip or sys.platform != "linux", reason="Linux HIP only")
def test_cpu_queue_reuse_and_optional_drop(device):
    from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer
    from moemma.runtime.native.binding import Lane, Binding, cpu_route

    control = torch.zeros(768*1024, dtype=torch.uint8, pin_memory=True)
    ptr = cuda_host_get_device_pointer(control.data_ptr())
    slots = []
    flags = []
    for index in range(2):
        base = 400*1024 + index*128*1024
        flags.append(control[base+64:base+72].view(torch.long))
        out = base+48*1024
        payload = control[out:out+65536].view(torch.float)
        payload.fill_(index+5.)
        slots.append(dict(data_ready=ptr+base, done=ptr+base+64, consumed=ptr+base+128,
                          x_dev=ptr+base+256, sel_dev=ptr+base+34048, w_dev=ptr+base+34560,
                          out_dev=ptr+out))
    host = SimpleNamespace(base_ptr=control.data_ptr(), gpu_base_ptr=ptr,
                           slots=slots, num_slots=0, cap_rows=8)
    runtime = SimpleNamespace(host=host, split=228, layer=SimpleNamespace(cpu_layer_idx=0))
    stream = torch.cuda.current_stream(device)
    lane = Lane(device, .125, width=2048, k=8)
    try:
        x, picks, coeff, saved = lane.example
        ids = torch.zeros_like(picks)
        weights = torch.ones_like(coeff)
        mass = torch.ones_like(saved)
        inputs = torch.ones_like(x)
        packet = ids, weights, mass, torch.empty_like(lane.output)
        route = cpu_route(lane, runtime, packet, None)
        worker = Binding(lane, route)
        assert lane.direct
        for index in range(3):
            worker.submit(inputs, stream, index, False)
        stream.synchronize()
        for flag in flags:
            flag.fill_(1)
        lane.drain()
        assert lane.skipped == 1 and lane.completed == 2
        for index in range(2):
            ids.zero_()
            ids[:, 0] = 228
            worker.submit(inputs, stream, index, True)
            stream.synchronize()
            flags[index].fill_(2)
            lane.drain()
            assert torch.all(lane.output == index+5.)
    finally:
        for flag in flags:
            flag.fill_(1000)
        lane.close()


def test_cpu_queue_selection_tracks_available_transport():
    from moemma.providers.session import WorkerSet
    from moemma.runtime.native.binding import use_cpu_queue

    workers = WorkerSet()
    workers.banks.append((SimpleNamespace(access=Access.HOST), None))
    lane = SimpleNamespace(engine=None, rows=1)
    host = SimpleNamespace(slots=[None]*8, num_slots=4)
    runtime = SimpleNamespace(host=host, haste=1., has_direct_worker=workers.has_direct_worker)
    assert use_cpu_queue(lane, runtime)
    workers.banks.append((SimpleNamespace(access=Access.DIRECT), None))
    runtime.has_direct_worker = workers.has_direct_worker
    assert not use_cpu_queue(lane, runtime)
    runtime.haste = .5
    assert use_cpu_queue(lane, runtime)
    lane.rows = 8
    assert not use_cpu_queue(lane, runtime)
    lane.rows = 1
    host.num_slots = 7
    assert not use_cpu_queue(lane, runtime)

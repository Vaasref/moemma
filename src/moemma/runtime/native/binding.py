"""Bind static HIP kernels and provider storage once at model load."""
import ctypes
import sys
import warnings

import torch

from .. import letter_kernels
from ...providers.protocol.completion import OrderBinding, POSTED, StreamJoin
from ..worker_packet import _packet
from ...providers.protocol import Port
from .build import load

_SAMPLE = (1 << 33) + 3


class Programs:
    def compile(self, kernel, *args, warps=1):
        program = kernel.warmup(*args, grid=(1,), num_warps=warps)
        program._init_handles()
        meta = program.metadata
        if meta.global_scratch_size or meta.profile_scratch_size or meta.num_ctas != 1:
            raise RuntimeError("Unsupported native dispatch kernel layout")
        self.kernels.append(program)
        return program.function, meta.target.warp_size * meta.num_warps, meta.shared


class Lane(StreamJoin, Programs):
    def __init__(self, device, discount, width=768, k=10, rows=1, track=False):
        self.module = load()
        self.kernels = []
        self.stream = torch.cuda.Stream(device=device)
        self.rows = rows
        self.warps = 1 if rows == 1 else 8
        self.output = torch.empty((rows, width), device=device, dtype=torch.float)
        self.state = torch.zeros(3 if track else 2, device=device, dtype=torch.uint64)
        self.slot = None
        self.discount = discount
        self.direct = False
        self.engine = None
        self.dirty = False
        self.example = self.packet(device, k)

    def packet(self, device, k):
        width = self.output.size(1)
        rows = self.rows
        x, ids, weights = _packet(device, width*rows, k*rows)
        mass = torch.empty(1, device=self.output.device)
        return x.view(rows, width), ids.view(rows, k), weights.view(rows, k), mass

    def start_thread(self, device):
        packets = []
        for _ in range(3):
            packets.append(self.packet(device, self.example[1].size(1)))
        coefficients = self.example[2] if self.rows > 1 else None
        publish = self.publisher(coefficients)
        self.engine = self.module.Lane(packets, self.output, self.state, publish, self.stream.cuda_stream)

    def publisher(self, activity):
        return self.compile(letter_kernels.publish, self.output, self.example[3], self.output,
                            self.state, _SAMPLE, self.discount, self.output.numel(),
                            activity, self.rows, self.state.numel() == 3, self.example[1].size(1),
                            warps=self.warps)

    def enqueue(self, stream):
        if not self.direct:
            self.engine.join()

    def drain(self):
        if self.dirty:
            self.engine.drain()
            self.dirty = False

    def close(self):
        if self.engine is not None:
            self.engine.close()

    @property
    def completed(self):
        return self.engine.completed

    @property
    def skipped(self):
        return self.engine.skipped


class Binding(OrderBinding):
    def __init__(self, lane, route):
        self.lane = lane
        self.route = route
        if lane.engine is None:
            lane.start_thread(lane.output.device)

    def submit(self, inputs, stream, epoch, required):
        lane = self.lane
        if lane.direct:
            lane.engine.submit(self.route, inputs, required)
        else:
            lane.engine.submit(self.route, inputs.data_ptr(), stream.cuda_stream, required)
        lane.dirty = True
        return lane if required else POSTED


def bind_queue(lane, host):
    slots = []
    device = lane.output.device
    offset = host.base_ptr - host.gpu_base_ptr
    for slot in host.slots[host.num_slots:]:
        consumed = slot["consumed"] + offset
        done = ctypes.c_uint64.from_address(slot["done"] + offset)
        seq = done.value
        addresses = (slot["data_ready"], slot["done"], slot["consumed"], slot["x_dev"],
                     slot["sel_dev"], slot["w_dev"], slot["out_dev"], consumed)
        saved = torch.empty(1, device=device)
        slots.append(lane.module.ReturnSlot(addresses, seq, saved))
    counts = torch.empty(len(host.slots), device=device, dtype=torch.int32)
    discard = torch.empty_like(saved)
    publish = lane.publisher(counts[1:])
    tensors = lane.output, lane.state, counts, discard
    lane.engine = lane.module.CpuQueue(slots, host.base_ptr, host.gpu_base_ptr + 128,
                                       tensors, publish, lane.stream.cuda_stream)
    lane.direct = True


def cpu_slot(lane, host):
    index = host.num_slots
    slot = host.slots[index]
    done = host.base_ptr + slot["done"] - host.gpu_base_ptr
    seq = ctypes.c_uint64.from_address(done).value
    addresses = (host.base_ptr, host.gpu_base_ptr + 128, slot["data_ready"], slot["done"],
                 slot["consumed"], slot["x_dev"], slot["sel_dev"], slot["w_dev"],
                 slot["out"].data_ptr() if lane.rows == 1 else slot["out_dev"])
    counts = torch.empty(len(host.slots), device=lane.output.device, dtype=torch.int32)
    return lane.module.CpuSlot(addresses, index, seq, counts)


def use_cpu_queue(lane, runtime):
    if lane.engine is not None:
        return lane.direct
    if lane.rows > 1 or len(runtime.host.slots) - runtime.host.num_slots < 2:
        return False
    # At full haste a separate thread keeps CPU submissions off the
    # main stream while a direct peer is already using it.
    return not (getattr(runtime, "has_direct_worker", False) and runtime.haste == 1)


def cpu_route(lane, runtime, packet, snapshot):
    if lane.rows > 32 or (lane.rows > 1 and lane.rows > runtime.host.cap_rows):
        raise ValueError("Verification packet exceeds CPU slot capacity")
    if use_cpu_queue(lane, runtime):
        if not lane.direct:
            bind_queue(lane, runtime.host)
        _, weights, mass = packet[:3]
        stamp = lane.compile(letter_kernels.stamp, weights, mass, lane.example[3],
                             lane.state, _SAMPLE, weights.numel())
        return lane.module.CpuOrder(runtime.layer.cpu_layer_idx, runtime.split, packet[:3], stamp)
    if lane.slot is None:
        lane.slot = cpu_slot(lane, runtime.host)
    return lane.module.CpuRoute(runtime.layer.cpu_layer_idx, packet, snapshot, lane.slot, runtime.split)


def peer_route(lane, runtime, packet, snapshot, peer):
    if lane.engine is None:
        lane.start_thread(peer.x.device)
    return lane.module.PeerRoute(runtime.layer.cpu_layer_idx, packet, snapshot, peer.bc)


def try_bind(lanes, spec, provider, runtime, ids, weights, mass):
    if not torch.version.hip or sys.platform != "linux":
        return None
    factory = getattr(provider, "native_route", None)
    if factory is None:
        return None
    name = spec.device.name
    lane = lanes.get(name)
    if lane is not None and not isinstance(lane, Lane):
        return None
    try:
        if lane is None:
            lane = Lane(runtime.device, runtime.late_weight, getattr(runtime.layer, "expert_size", 768), ids.size(1),
                        track=bool(getattr(runtime, "rank_stats", None)))
        x, picks, coeff, saved = lane.example
        snapshot = lane.compile(letter_kernels.snapshot, x, ids, weights, mass, x, picks, coeff,
                                saved, lane.state, _SAMPLE, x.size(1), ids.size(1))
        route, shift = factory(lane, runtime, ids, weights, mass, snapshot)
    except (ImportError, OSError, TypeError, RuntimeError, AttributeError) as error:
        if name in lanes:
            raise
        if lane is not None:
            lane.close()
        warnings.warn(f"{name} using Python dispatch: {error}", RuntimeWarning)
        return None
    lanes[name] = lane
    return Port(Binding(lane, route), lane.output, lane.state, shift, access=spec.access)

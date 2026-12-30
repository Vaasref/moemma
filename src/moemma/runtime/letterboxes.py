"""Worker-driven single-row decode. Each lane owns its transport and one unread result."""
from threading import Condition, Event, Thread

import torch

from . import letter_kernels as kernels
from ..providers.protocol.completion import OrderBinding, POSTED, StreamJoin
from .nodes import Auxiliary
from .worker_packet import _packet


class Order:
    def __init__(self, device, index, width=768, k=10):
        self.index = index
        self.packet = _packet(device, width, k)
        self.mass = torch.empty(1, device=device)
        self.ready = torch.cuda.Event()
        self.arguments = []
        for value in self.packet:
            self.arguments.append(value.data_ptr())
        self.arguments.append(self.mass.data_ptr())


class Submitted(StreamJoin):
    """Only wait for enqueue here. The GPU waits for the actual weight."""

    def __init__(self):
        self.ready = Event()
        self.error = None

    def enqueue(self, stream):
        if not self.ready.wait(timeout=30):
            raise TimeoutError("Worker failed to schedule required publication")
        if self.error is not None:
            raise RuntimeError("Required worker failed") from self.error


class Lane:
    def __init__(self, device, discount, width=768, k=10, track=False):
        self.stream = torch.cuda.Stream(device=device)
        self.output = torch.empty((1, width), device=device, dtype=torch.float)
        self.state = torch.zeros(3 if track else 2, device=device, dtype=torch.uint64)
        self.discount = discount
        self.orders = (Order(device, 0, width, k), Order(device, 1, width, k))
        self.lock = Condition()
        self.active = self.pending = self.error = None
        self.last = None
        self.serial = self.skipped = self.completed = 0
        self.stopping = False
        self.thread = Thread(target=self.run, name="MoEMMA worker", daemon=True)
        self.thread.start()

    def submit(self, worker, inputs, stream, epoch, required):
        joined = Submitted() if required else None
        with self.lock:
            if self.error is not None or self.stopping:
                if required:
                    raise RuntimeError("Worker unavailable") from self.error
                return POSTED
            if self.pending is not None:
                self.skipped += 1
            order = self.orders[1] if self.active is self.orders[0] else self.orders[0]
            self.serial += 1
            if required or self.last is None or worker.layer <= self.last:
                self.serial += 1 << 32
            self.last = None if required else worker.layer
            worker.post(inputs, order, stream, self.serial)
            self.pending = order, worker, epoch, self.serial, joined
            self.lock.notify()
        return joined or POSTED

    def take(self):
        with self.lock:
            self.active = None
            self.lock.notify_all()
            while self.pending is None and not self.stopping:
                self.lock.wait()
            job = self.pending
            self.pending = None
            if job:
                self.active = job[0]
            return job

    @torch.inference_mode()
    def run(self):
        with torch.cuda.stream(self.stream):
            while job := self.take():
                order, worker, epoch, serial, joined = job
                try:
                    self.stream.wait_event(order.ready)
                    worker.compute(order, self.stream, epoch, serial)
                    if joined:
                        joined.ready.set()
                    self.stream.synchronize()
                    self.completed += 1
                except BaseException as error:
                    with self.lock:
                        self.error = error
                        if joined:
                            joined.error = error
                            joined.ready.set()
                        if self.pending and self.pending[-1]:
                            self.pending[-1].error = error
                            self.pending[-1].ready.set()
                        self.active = self.pending = None
                        self.lock.notify_all()
                    return

    def drain(self):
        with self.lock:
            self.last = None
            if not self.lock.wait_for(lambda: self.active is None and self.pending is None, 30):
                raise TimeoutError("Worker did not drain")

    def close(self):
        with self.lock:
            self.stopping = True
            self.lock.notify_all()
        self.thread.join(timeout=30)
        if self.thread.is_alive():
            raise TimeoutError("Worker did not stop")


class Binding(OrderBinding):
    def __init__(self, lane, layer, ports, ids, weights, mass):
        self.lane = lane
        self.layer = layer
        self.ports = ports
        self.nodes = (Auxiliary(ports[0].worker), Auxiliary(ports[1].worker))
        self.ids, self.weights, self.mass = ids, weights, mass
        order = lane.orders[0]
        x, picks, coeff = order.packet
        # The main routing mass view need not have the same alignment across workers.
        copy = kernels.snapshot.warmup(x, ids, weights, mass, x, picks, coeff, order.mass,
                                        lane.state, (1 << 33)+3, x.size(1), ids.size(1), grid=(1,), num_warps=1)
        send = kernels.publish.warmup(ports[0].output, order.mass, lane.output, lane.state,
                                      (1 << 33)+3, lane.discount, x.size(1), TRACK=lane.state.numel() == 3,
                                      grid=(1,), num_warps=1)
        self.copy = copy[(1, 1, 1)]
        self.send = send[(1, 1, 1)]

    def submit(self, inputs, stream, epoch, required):
        return self.lane.submit(self, inputs, stream, epoch, required)

    def post(self, inputs, order, stream, serial):
        self.copy(inputs.data_ptr(), self.ids.data_ptr(), self.weights.data_ptr(), self.mass.data_ptr(),
                  *order.arguments, self.lane.state.data_ptr(), serial, stream=stream.cuda_stream)
        order.ready.record(stream)

    def compute(self, order, stream, epoch, serial):
        port = self.ports[order.index]
        node = self.nodes[order.index]
        node.issue(order.packet[0], stream, epoch, True, False)
        node.join(stream)
        if port.publish:
            port.publish(epoch)
        self.send(port.output.data_ptr(), order.mass.data_ptr(), self.lane.output.data_ptr(),
                  self.lane.state.data_ptr(), serial, self.lane.discount, stream=stream.cuda_stream)


def bind(lanes, spec, provider, runtime, ids, weights, mass):
    from ..providers.protocol import Port

    from .native.binding import try_bind

    native = try_bind(lanes, spec, provider, runtime, ids, weights, mass)
    if native is not None:
        return native
    name = spec.device.name
    if name not in lanes:
        lanes[name] = Lane(runtime.device, runtime.late_weight, getattr(runtime.layer, "expert_size", 768), ids.size(1),
                           track=bool(getattr(runtime, "rank_stats", None)))
    lane = lanes[name]
    ports = []
    for order in lane.orders:
        _, picks, coeff = order.packet
        port = provider.bind(spec, runtime, picks, coeff)
        if (port.output.device != lane.output.device or port.output.dtype != torch.float32
                or port.output.numel() < lane.output.numel() or not port.output.is_contiguous()):
            raise ValueError(f"{name} must return a contiguous FP32 row on main")
        ports.append(port)
    worker = Binding(lane, runtime.layer.cpu_layer_idx, ports, ids, weights, mass)
    return Port(worker, lane.output, lane.state, port.shift, access=port.access or spec.access)

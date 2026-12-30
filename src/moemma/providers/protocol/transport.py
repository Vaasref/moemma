"""Load weights over pipes and exchange tagged batches with an isolated worker."""
import os
import subprocess
import tempfile
from threading import Lock

import numpy as np

from .bootstrap import EXL3, OWN, manifest_for, send_assignment
from .shared import CANCEL, RUN, STOP, Slot, compile_signal
from . import supervision
from .wire import CONFIG, REQUEST, REPLY, MAGIC, EXPERT_ROWS, HIDDEN, WIDTH, MAX_ROWS, check_config


class Process:
    @classmethod
    def from_assignment(cls, command, env, spec, model_id, experts=None):
        manifest = manifest_for(spec, model_id)
        return cls(command, env, len(manifest["layers"]), spec.count, experts,
                   spec.expert_spec, manifest=manifest)

    def __init__(self, command, env, layers, count, matrices, model=None, *, manifest=None):
        self.bitmap = None
        self.divisors = {}
        self.width = model.width if model else WIDTH
        self.hidden = model.intermediate if model else HIDDEN
        self.k = model.k if model else 10
        self.projections = 3 if model and getattr(model, "gated", True) else 2
        check_config(layers, count, self.width, self.hidden, self.k, self.projections)
        self.layers = layers
        self.slot = None
        self.lock = Lock()
        self.failed = self.stopping = self.closed = False
        with tempfile.TemporaryDirectory() as directory:
            self.process = self.start(command, env, directory)
            supervision.register(self)
            try:
                self.load(layers, count, matrices, manifest)
                if self.slot:
                    from .bitmap_ipc import Client
                    self.slot.peer = self.process.stdout.fileno()
                    self.bitmap = Client(self)
            except BaseException:
                self.close()
                raise

    def start(self, command, env, directory):
        mode = env.get("MOEMMA_IPC", "auto")
        if mode not in ("pipe", "shared", "auto"):
            raise ValueError("MOEMMA_IPC must be auto, shared or pipe")
        fds = ()
        if mode != "pipe" and hasattr(os, "memfd_create"):
            try:
                lib = compile_signal(directory)
                fd = Slot.allocate(self.width, self.k)
                fds = (fd,)
                self.slot = Slot(fd, lib, None)
                command = [*command, "--slot", str(fd), lib]
            except (OSError, subprocess.CalledProcessError):
                for fd in fds:
                    os.close(fd)
                fds = ()
                if mode == "shared":
                    raise
        elif mode == "shared":
            raise RuntimeError("Shared worker transport needs memfd_create")
        try:
            return subprocess.Popen(command, env=env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, pass_fds=fds)
        except BaseException:
            if self.slot:
                self.slot.close()
            raise
        finally:
            for fd in fds:
                os.close(fd)

    def read(self, size):
        data = self.process.stdout.read(size)
        if len(data) != size:
            raise ConnectionError("Worker process closed its output")
        return data

    def load(self, layers, count, matrices, manifest):
        channel = self.process.stdin
        mode = MAGIC
        if manifest is not None:
            mode = OWN if matrices is None else EXL3
        channel.write(CONFIG.pack(mode, layers, count, self.width, self.hidden, self.k, self.projections))
        if manifest is None:
            self.send_matrices(channel, layers, count, matrices)
        else:
            send_assignment(channel, manifest, matrices)
        channel.flush()
        if self.read(4) != mode:
            raise ConnectionError("Unexpected worker handshake")

    def send_matrices(self, channel, layers, count, matrices):
        matrix_bytes = self.width * self.hidden * 2
        total = 0
        for matrix in matrices:
            if matrix.dtype != np.float16 or matrix.nbytes != matrix_bytes or total >= self.projections*layers*count:
                raise ValueError("Unexpected projection size")
            buffer = memoryview(matrix)
            channel.write(buffer.cast("B"))
            total += 1
        if total != self.projections*layers*count:
            raise ValueError("Incomplete expert bank")

    def bind_layer(self, index, module):
        # The isolated worker reconstructs original checkpoint matrices. The main
        # loader can divide the up projection and compensate in the router.
        self.divisors[index] = getattr(module, "interm_div", 1.)

    def evaluate_experts(self, layer, epoch, inputs, ids, weights):
        return self.evaluate_batch(layer, epoch, inputs, ids, weights, per_expert=True)

    def evaluate_batch(self, layer, epoch, inputs, ids, weights, per_expert=False):
        with self.lock:
            if self.failed:
                raise ConnectionError("Isolated worker disconnected")
            try:
                return self.exchange(layer, epoch, inputs, ids, weights, per_expert)
            except ConnectionError:
                self.failed = True
                raise

    def exchange(self, layer, epoch, inputs, ids, weights, per_expert):
        rows = len(inputs)
        channel = self.process.stdin
        if inputs.shape != (rows,self.width) or ids.shape != (rows,self.k) or weights.shape != ids.shape:
            raise ValueError("Invalid activation or route shape")
        if not 0 <= layer < self.layers:
            raise ValueError("Layer outside the worker assignment")
        if not 1 <= rows <= MAX_ROWS:
            raise ValueError("Expected 1 to 8 activation rows")
        mode = rows | EXPERT_ROWS if per_expert else rows
        indices = np.ascontiguousarray(ids, dtype="<i4")
        weights = np.ascontiguousarray(weights, dtype="<f4")
        inputs = np.ascontiguousarray(inputs, dtype="<f2")
        divisor = self.divisors.get(layer, 1.)
        if divisor != 1.:
            weights = weights / divisor
        header = REQUEST.pack(epoch, layer, mode)
        if self.slot:
            self.slot.send(header, inputs, indices, weights)
            reply = self.slot.receive(0, REPLY.size)
        else:
            channel.write(header)
            channel.write(indices.tobytes())
            channel.write(weights.tobytes())
            channel.write(inputs.tobytes())
            channel.flush()
            reply = self.read(REPLY.size)
        if REPLY.unpack(reply) != (epoch, layer, mode):
            raise ValueError("Worker returned a stale or mismatched batch")
        shape = (rows, self.k, self.width) if per_expert else (rows, self.width)
        if self.slot:
            return self.slot.result(shape)
        data = self.read(int(np.prod(shape))*4)
        output = np.frombuffer(data, dtype="<f4")
        return output.reshape(shape)

    def cancel(self):
        if self.slot and not self.stopping:
            self.slot.signal(CANCEL)

    def resume(self):
        # The exchange holds the lock through acknowledgement by the child.
        with self.lock:
            if self.slot and not self.stopping:
                self.slot.signal(RUN)

    def request_stop(self):
        if self.stopping:
            return
        self.stopping = self.failed = True
        if self.slot:
            self.slot.signal(STOP)
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass

    def close(self):
        if self.closed:
            return
        supervision.stop([self])
        with self.lock:
            self.process.stdout.close()
            if self.slot:
                self.slot.close()
            self.closed = True

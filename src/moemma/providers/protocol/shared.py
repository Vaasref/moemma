"""A single serial worker owns the slot from request publication through reply."""
import ctypes as c
import mmap
import os
from pathlib import Path
import subprocess

import numpy as np

from .bitmap import byte_view
from .wire import STATE_OFFSET, TRAILER, slot_bytes


def compile_signal(directory):
    module = Path(__file__)
    source = module.with_name("handoff.c")
    lib = Path(directory) / "signal.so"
    subprocess.run(["cc", "-O3", "-std=c11", "-D_GNU_SOURCE", "-shared", "-fPIC",
                    source, "-o", lib], check=True)
    return str(lib)


RUN, CANCEL, STOP = range(3)


class Slot:
    def __init__(self, fd, lib, peer):
        self.api = c.CDLL(lib)
        self.api.control.argtypes = [c.c_void_p, c.c_int]
        self.api.control.restype = None
        self.api.read_control.argtypes = [c.c_void_p]
        self.api.read_control.restype = c.c_int
        self.api.publish.argtypes = [c.c_void_p, c.c_int]
        self.api.publish.restype = None
        self.api.acquire_slot.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_int]
        self.api.acquire_slot.restype = c.c_int
        self.api.next_publication.argtypes = [c.c_void_p, c.c_int, c.c_int]
        self.api.next_publication.restype = c.c_int
        self.previous = 0
        self.api.publish_vector.argtypes = [c.c_void_p]
        self.api.publish_vector.restype = None
        self.api.take_vector.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
        self.api.take_vector.restype = c.c_int
        self.mapping = mmap.mmap(fd, 0)
        self.peer = peer
        self.header = len(self.mapping) - TRAILER
        address = c.c_char.from_buffer(self.mapping, self.header + STATE_OFFSET)
        self.state = c.addressof(address)

    @staticmethod
    def allocate(width, k):
        fd = os.memfd_create("moemma-worker")
        try:
            os.ftruncate(fd, slot_bytes(width, k))
            return fd
        except BaseException:
            os.close(fd)
            raise

    def signal(self, value):
        self.api.control(self.state, value)

    def control(self):
        return self.api.read_control(self.state)

    def send(self, packet, inputs, indices, weights):
        buf = self.mapping
        size = indices.nbytes
        buf[:size] = byte_view(indices)
        buf[size:2*size] = byte_view(weights)
        start = 2 * size
        buf[start:start+inputs.nbytes] = byte_view(inputs)
        buf[self.header:self.header+len(packet)] = packet
        self.api.publish(self.state, 1)

    def receive(self, owner, size):
        if owner == 1 and self.previous:
            status = self.api.next_publication(self.state, self.previous, self.peer)
            if status < 0:
                raise ConnectionError("Bitmap publication failed")
            if not status:
                return None
            self.previous = 0
        status = self.api.acquire_slot(self.state, owner, self.peer, 250)
        if status < 0:
            raise ConnectionError("Shared worker handoff failed")
        if not status:
            if owner == 1:
                return None
            raise ConnectionError("Isolated worker exited during a request")
        return self.mapping[self.header:self.header+size]

    def reply(self, packet, array):
        self.mapping[:array.nbytes] = byte_view(array)
        self.mapping[self.header:self.header+len(packet)] = packet
        self.api.publish(self.state, 0)

    def result(self, shape):
        # The next request overwrites the slot. Callers may retain a reply.
        view = np.ndarray(shape, dtype="<f4", buffer=self.mapping)
        return view.copy()

    def vector_flags(self, k):
        return self.state - STATE_OFFSET - 4 * k

    def close(self):
        self.mapping.close()

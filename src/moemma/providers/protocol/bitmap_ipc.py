"""One-time global ID binding and single-activation orders for shared slots."""
import numpy as np

from .bitmap import Layout, byte_view, selections
from .evaluation import evaluate
from .wire import REQUEST
from .shared import RUN

BIND = 1 << 30
ORDER = 1 << 28


def wake_word(sequence):
    return 1 | ((1 + sequence % 0x1fffffff) << 2)


class Endpoint:
    def __init__(self, config):
        self.config = config
        self.lookup = {}
        self.residency = 0
        self.layout = None
        self.sequence = 0

    def bind(self, layer, block):
        experts, *ids = block.tolist()
        if not 0 <= layer < self.config.layers or len(ids) > self.config.count:
            raise ValueError("Invalid bitmap assignment")
        if not 0 < experts <= 512 * self.config.layers:
            raise ValueError("Invalid global ID range")
        layout = Layout(self.config.width, experts)
        if self.layout and layout != self.layout:
            raise ValueError("Inconsistent global ID range")
        self.layout = layout
        for local, expert in enumerate(ids):
            if expert >= experts or expert in self.lookup:
                raise ValueError("Invalid global expert ID")
            self.lookup[expert] = layer, local
            self.residency |= 1 << expert

    def dispatch(self, worker, slot, packet):
        sequence, size, mode = REQUEST.unpack(packet)
        if size > slot.header:
            raise ValueError("Order exceeds shared memory")
        if mode == BIND:
            block = np.ndarray(size // 4, "<u4", slot.mapping)
            self.bind(sequence, block)
            slot.reply(packet, np.empty(0, np.uint8))
            return
        if mode != ORDER or sequence <= self.sequence or self.layout is None:
            raise ValueError("Invalid bitmap order sequence")
        self.sequence = sequence
        data = slot.mapping[:size]
        row, mask, _ = self.layout.unpack(data)
        slot.previous = wake_word(sequence)
        count = (mask & self.residency).bit_count()
        if count and slot.control() == RUN:
            results = self.run(worker, row, mask)
            flags = slot.vector_flags(self.config.k)
            for pick in range(count):
                vector = byte_view(results[0, pick])
                start = pick * len(vector)
                slot.mapping[start:start + len(vector)] = vector
                slot.api.publish_vector(flags + 4 * pick)

    def run(self, worker, row, mask):
        ids = np.full((1, self.config.k), -1, np.int32)
        units = np.zeros_like(ids, dtype=np.float32)
        layer = None
        for index, (expert, _) in enumerate(selections(mask, self.residency)):
            current, local = self.lookup[expert]
            if index >= self.config.k or layer is not None and current != layer:
                raise ValueError("Invalid worker selection")
            layer = current
            ids[0, index] = local
            units[0, index] = 1.
        shape = (1, self.config.k, self.config.width)
        if layer is None:
            return np.zeros(shape, np.float32)
        activation = np.frombuffer(row, dtype="<f2")
        inputs = activation[None, :].copy()
        vectors = evaluate(worker, layer, self.sequence, inputs, ids, units, True)
        if vectors.shape != shape:
            raise ValueError("Invalid bitmap worker reply")
        return np.ascontiguousarray(vectors, dtype="<f4")


class Client:
    def __init__(self, process):
        self.process = process
        self.sequence = 0
        self.bound = {}
        self.masks = {}

    def publish(self, number, mode, payload):
        slot = self.process.slot
        data = byte_view(payload)
        if len(data) > slot.header - 4 * self.process.k:
            raise ValueError("Bitmap order exceeds shared memory")
        header = REQUEST.pack(number, len(data), mode)
        slot.mapping[:len(data)] = data
        slot.mapping[slot.header:slot.header + len(header)] = header
        slot.api.publish(slot.state, wake_word(number) if mode == ORDER else 1)
        return header

    def bind(self, layer, layout, ids):
        block = np.array([layout.experts, *ids], dtype="<u4")
        with self.process.lock:
            if layer in self.bound:
                if not np.array_equal(self.bound[layer], block):
                    raise ValueError("Worker assignment changed during binding")
                return
            header = self.publish(layer, BIND, block)
            slot = self.process.slot
            if slot.receive(0, REQUEST.size) != header or slot.control() != RUN:
                raise ConnectionError("Bitmap assignment failed")
            self.layout = layout
            mask = 0
            for expert in ids:
                mask |= 1 << expert
            self.masks[layer] = mask
            self.bound[layer] = block

    def evaluate(self, layer, spans, emit=None):
        process = self.process
        divisor = process.divisors.get(layer, 1.)
        result = None
        if emit is None:
            result = np.zeros((len(spans), process.k, process.width), dtype=np.float32)
        with process.lock:
            if layer not in self.bound or process.failed or process.slot.control() != RUN:
                raise ConnectionError("Bitmap worker is unavailable")
            slot = process.slot
            flags = slot.vector_flags(process.k)
            for row, span in enumerate(spans):
                _, mask, _ = self.layout.unpack(span)
                count = (mask & self.masks[layer]).bit_count()
                if not count:
                    continue
                if count > process.k:
                    raise ValueError("Too many local bitmap picks")
                self.sequence += 1
                end = slot.header - 4 * process.k
                slot.mapping[end:slot.header] = bytes(4 * process.k)
                self.publish(self.sequence, ORDER, span)
                for pick in range(count):
                    if not slot.api.take_vector(flags + 4 * pick, slot.state, slot.peer):
                        process.failed = True
                        raise ConnectionError("Isolated worker stopped during bitmap execution")
                    start = 4 * process.width * pick
                    vector = np.frombuffer(slot.mapping, "<f4", process.width, start)
                    if divisor != 1.:
                        vector = vector / divisor
                    if emit is None:
                        result[row, pick] = vector
                    else:
                        emit(row, pick, vector)
        return result

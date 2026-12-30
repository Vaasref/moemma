"""A small, deliberately slow host implementation of the provider contract."""
import numpy as np

from moemma.providers import Access, Device, MIB, Provider


class Backend(Provider):
    def discover(self):
        yield Device("Ref0", "NumPy reference", 512*MIB, "reference",
                     slot_bytes=28*12*MIB, reserve=128*MIB)

    def access(self, device, main):
        return Access.HOST

    def open(self, device, model_dir, assignments):
        from moemma.providers.weights import matrices

        count = len(next(iter(assignments.values())))
        weights = list(matrices(model_dir, assignments))
        return Reference(weights, count)


class Reference:
    def __init__(self, weights, count):
        self.weights = weights
        self.count = count

    def evaluate(self, layer, epoch, row, ids, weights):
        output = np.zeros_like(row, dtype=np.float32)
        for index, coefficient in zip(ids, weights, strict=True):
            if not coefficient:
                continue
            start = 2*(layer*self.count + index)
            up, down = self.weights[start:start+2]
            hidden = row.astype(np.float32) @ up.astype(np.float32)
            activated = np.square(16*np.tanh(np.maximum(hidden, 0)/16))
            output += coefficient * (activated @ down.astype(np.float32))
        return output

    def close(self):
        self.weights.clear()

"""One portable evaluation contract for host and process workers."""
import numpy as np


def aggregate(worker, layer, epoch, inputs, ids, weights):
    batch = getattr(worker, "evaluate_batch", None)
    if callable(batch):
        return batch(layer, epoch, inputs, ids, weights)
    output = np.zeros(inputs.shape, dtype=np.float32)
    for i in range(len(inputs)):
        if not weights[i].any():
            continue
        row = worker.evaluate(layer, epoch, inputs[i], ids[i], weights[i])
        if np.shape(row) != inputs[i].shape:
            raise ValueError("Invalid worker result")
        output[i] = row
    return output


def evaluate(worker, layer, epoch, inputs, ids, weights, per_expert):
    if not per_expert:
        return aggregate(worker, layer, epoch, inputs, ids, weights)
    separate = getattr(worker, "evaluate_experts", None)
    if callable(separate):
        return separate(layer, epoch, inputs, ids, weights)
    output = np.zeros((*ids.shape, inputs.shape[1]), dtype=np.float32)
    isolated = np.zeros_like(weights)
    for pick in np.flatnonzero(weights.any(axis=0)):
        isolated[:, pick] = weights[:, pick]
        result = aggregate(worker, layer, epoch, inputs, ids, isolated)
        if np.shape(result) != inputs.shape:
            raise ValueError("Invalid worker result")
        output[:, pick] = result
        isolated[:, pick] = 0
    return output

"""Measure the actual peer path before choosing per-layer prediction policies."""
from statistics import median

import numpy as np
import torch

from .timing import measure
from .prediction_profile import calibrate, Cost
from .preloading import Replica


def time_peer(replica, enabled):
    stream = replica.stream
    stream.wait_stream(torch.cuda.current_stream(replica.plan.device))
    sources = []
    for i in range(16):
        sources.append(i % replica.peer_count if enabled else -1)

    def transfer(expert):
        replica.request[0] = expert
        replica.copy(stream=stream.cuda_stream)
        replica.publish(stream=stream.cuda_stream)

    with torch.cuda.stream(stream):
        samples = measure(transfer, sources, 5, 2, torch.cuda)
    return median(samples)/1000


def time_primary(layer, primary, k):
    dev = layer.device
    x = torch.zeros((1, layer.expert_size), dtype=torch.half, device=dev)
    weights = torch.full((1, k), 1/k, dtype=torch.half, device=dev)
    ids = torch.arange(16*k, device=dev) % primary
    rows = ids.view(16, k)

    def run(row):
        layer.bc.run_bszN(x, row, weights, False, False)

    return median(measure(run, rows.split(1), 5, 2, torch.cuda))/1000


@torch.inference_mode()
def automatic(profile, layers, peers, stream, k):
    order = []
    for layer, key in zip(layers, profile.layers, strict=True):
        if layer.key != key or layer.num_experts_per_tok != profile.validation.shape[-1]:
            raise ValueError("Profile does not match the loaded router")
        order.append(layer._split_perm)
    primary = peers[0].first
    peer = peers[0].count
    ranks = np.array(order)
    candidates = calibrate(profile, ranks, primary, peer)
    if not candidates:
        return [], None
    best = candidates[0]
    layer = layers[best.target]
    replica = Replica(layer, peers[best.target], best, stream)
    compute_ms = time_primary(layer, primary, k)
    empty_ms = time_peer(replica, False)
    full_ms = time_peer(replica, True)
    if not 0 < empty_ms < full_ms or compute_ms <= 0:
        return [], None
    samples = profile.validation.shape[1] * profile.validation.shape[2]
    cost = Cost(full_ms-empty_ms, empty_ms, compute_ms, samples)
    choices = calibrate(profile, ranks, primary, peer, cost=cost)
    return choices, cost

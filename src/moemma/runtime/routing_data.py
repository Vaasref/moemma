"""Checkpoint-order routing statistics shared by collection, export and optimization."""
from hashlib import sha256
from pathlib import Path

import numpy as np


def fingerprint(directory):
    config = Path(directory) / "config.json"
    digest = sha256(config.read_bytes())
    return digest.hexdigest()


def pair_counts(source, target, experts):
    """Count every source/target pair once for each aligned pair of top-K sets."""
    if source.shape != target.shape or source.ndim != 3:
        raise ValueError("Expected aligned [prompt, token, pick] arrays")
    offsets = source.astype(np.int64) * experts
    pairs = offsets[..., :, None] + target[..., None, :]
    flat = np.ravel(pairs)
    counts = np.bincount(flat, minlength=experts * experts)
    opportunities = np.bincount(np.ravel(source), minlength=experts)
    return counts.reshape(experts, experts), opportunities


def shortlist(counts, width):
    """Sort by count, then by checkpoint ID. Unobserved continuations have ID -1."""
    ranking = np.argsort(-counts, axis=1, kind="stable")
    ids = ranking[:, :width]
    hits = np.take_along_axis(counts, ids, axis=1)
    ids = np.where(hits > 0, ids, -1)
    return ids.astype(np.int16), hits.astype(np.int32)


def validate_picks(picks, experts):
    if picks.ndim != 4 or min(picks.shape) < 1:
        raise ValueError("Expected nonempty [layer, prompt, token, pick] arrays")
    if not np.issubdtype(picks.dtype, np.integer) or picks.min() < 0 or picks.max() >= experts:
        raise ValueError("Expert ID outside checkpoint range")
    ordered = np.sort(picks, axis=-1)
    if np.any(ordered[..., 1:] == ordered[..., :-1]):
        raise ValueError("Duplicate expert in a top-K set")


def read_energy(data, picks):
    if "calibration_energy" not in data.keys():
        return None
    energy = data.get_tensor("calibration_energy")
    if energy.shape != picks.shape or not np.all(np.isfinite(energy)) or np.any(energy < 0):
        raise ValueError("Invalid calibration energy")
    return energy


def importance_map(picks, energy, experts):
    """Mean contribution per calibration token, counting unselected experts as zero."""
    result = np.empty((len(picks), experts), dtype=np.float32)
    tokens = picks.shape[1] * picks.shape[2]
    for index, row in enumerate(picks):
        weights = np.ravel(energy[index])
        total = np.bincount(np.ravel(row), weights, minlength=experts)
        result[index] = total / tokens
    return result

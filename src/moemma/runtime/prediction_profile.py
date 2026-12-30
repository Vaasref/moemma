"""Portable checkpoint-order shortlists and placement-specific calibration."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from .routing_data import fingerprint, pair_counts, shortlist, validate_picks

PROFILE_NAME = "moemma-routing.safetensors"


def export(trace, output, holdout=4):
    if trace.resolve() == output.resolve():
        raise ValueError("Keep the native trace separate")
    with safe_open(trace, framework="numpy") as data:
        meta = data.metadata()
        picks = data.get_tensor("calibration")
        experts = data.get_tensor("placement").shape[1]
    validate_picks(picks, experts)
    depth, prompts, _, k = picks.shape
    if not 0 < holdout < prompts or not 8 <= experts <= 32768:
        raise ValueError("Need separate training and calibration prompts and 8–32768 experts")
    training = picks[:, :-holdout]
    tables = np.full((depth, 2, experts, 8), -1, dtype=np.int16)
    for target in range(depth):
        for lag in (1, 2):
            if target >= lag:
                counts, _ = pair_counts(training[target-lag], training[target], experts)
                tables[target, lag-1], _ = shortlist(counts, 8)
    digest = meta.get("config") or fingerprint(meta["model"])
    metadata = dict(version="1", layers=meta["layers"], config=digest,
                    top_k=str(k), training_prompts=str(prompts-holdout))
    validation = np.ascontiguousarray(picks[:, -holdout:], dtype=np.int16)
    output.parent.mkdir(parents=True, exist_ok=True)
    tensors = dict(candidates=tables, validation=validation)
    save_file(tensors, output, metadata=metadata)


@dataclass
class Profile:
    layers: list
    candidates: np.ndarray
    validation: np.ndarray


def load(path, directory):
    with safe_open(path, framework="numpy") as data:
        meta = data.metadata()
        if not meta or meta.get("version") != "1" or meta.get("config") != fingerprint(directory):
            raise ValueError("Incompatible MoEMMA profile or model configuration")
        labels = json.loads(meta["layers"])
        tables = data.get_tensor("candidates")
        picks = data.get_tensor("validation")
    if tables.ndim != 4:
        raise ValueError("Invalid prediction table shape")
    depth, _, experts, _ = tables.shape
    validate_picks(picks, experts)
    if (len(labels) != depth or len(set(labels)) != depth or picks.shape[0] != depth
            or picks.shape[-1] != int(meta["top_k"])
            or tables.shape != (depth, 2, experts, 8) or tables.dtype != np.int16
            or tables.min() < -1 or tables.max() >= experts):
        raise ValueError("Invalid MoEMMA routing profile")
    return Profile(labels, tables, picks)


@dataclass
class Choice:
    target: int
    policy: str
    minimum: int
    hits: int
    attempts: int
    score: float
    votes: np.ndarray


def first_remote(rows, target_rank, primary, end):
    ranks = target_rank[rows]
    available = (rows >= 0) & (ranks >= primary) & (ranks < end)
    positions = np.argmax(available, axis=1)
    first = ranks[np.arange(len(rows)), positions]
    return np.where(available.any(axis=1), first, -1)


def winners(votes):
    # Small K. Count matching votes and break ties in router order.
    support = (votes[:, :, None] == votes[:, None, :]).sum(axis=2)
    support[votes < 0] = 0
    rows = np.arange(len(votes))
    best = np.argmax(support, axis=1)
    return votes[rows, best], support[rows, best]


def lower_bound(hits, n):
    # Wilson lower confidence bound, z = 2.
    rate = hits / n
    return (rate + 2/n - 2*np.sqrt(rate*(1-rate)/n + 1/n**2)) / (1 + 4/n)


def calibrate(profile, order, primary, peer, *, cost=None):
    """Select a predictor only when it beats copying the most frequent peer."""
    if primary < 1 or peer < 1 or primary+peer > profile.candidates.shape[2]:
        raise ValueError("Invalid placement sizes")
    if order.shape != (len(profile.layers), profile.candidates.shape[2]) or not np.all(np.sort(order) == np.arange(order.shape[1])):
        raise ValueError("Expected one placement permutation per layer")
    ranks = np.argsort(order, axis=1)
    k = profile.validation.shape[-1]
    picks = profile.validation.reshape(len(order), -1, k)
    choices = []
    for target in range(1, len(order)):
        rows = np.full((2, order.shape[1]), -1, dtype=np.int32)
        votes = []
        for lag in (1, 2):
            if target < lag:
                break
            ids = profile.candidates[target, lag-1]
            remote = first_remote(ids, ranks[target], primary, primary+peer)
            rows[lag-1] = remote[order[target-lag]]
            votes.append(remote[picks[target-lag]])
        variants = {"near": votes[0]}
        if target >= 2:
            variants.update(far=votes[1], pooled=np.concatenate(votes, axis=1))
        actual = ranks[target, picks[target]]
        best = select(target, rows, variants, actual, primary, cost)
        if best is not None:
            choices.append(best)
    choices.sort(key=lambda item: -item.score)
    if cost is None:
        return choices
    return cost.fit(choices, len(order))


def select(target, rows, variants, actual, primary, cost):
    baseline = np.mean(np.any(actual == primary, axis=1))
    best = None
    for name, votes in variants.items():
        candidate, counts = winners(votes)
        correct = np.any(actual == candidate[:, None], axis=1)
        for minimum in (2, 3, 4):
            mask = counts >= minimum
            attempts = int(mask.sum())
            if attempts < 8:
                continue
            hits = int(correct[mask].sum())
            gain = lower_bound(hits, attempts) - baseline
            score = float(gain * attempts / len(actual))
            if cost is not None:
                score /= cost.duration(attempts)
            if score > 0 and (best is None or score > best.score):
                best = Choice(target, name, minimum, hits, attempts, score, rows)
    return best


@dataclass
class Cost:
    copy_ms: float
    launch_ms: float
    compute_ms: float
    samples: int

    def duration(self, attempts):
        return self.launch_ms + self.copy_ms * attempts / self.samples

    def fit(self, choices, depth):
        # Limit estimated side-stream traffic to 15% of routed GPU work.
        remaining = .15 * depth * self.compute_ms
        accepted = []
        for choice in choices:
            duration = self.duration(choice.attempts)
            if duration <= remaining:
                remaining -= duration
                accepted.append(choice)
        return accepted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout", type=int, default=4)
    args = parser.parse_args()
    export(args.trace, args.output, args.holdout)

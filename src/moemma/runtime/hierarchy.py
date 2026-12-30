"""Parse worker priorities and turn frequency ranks into contiguous device ranges."""
from dataclasses import dataclass
from fractions import Fraction
import re

from ..providers import resolve


UNITS = {"mb": 10**6, "gb": 10**9, "mib": 2**20, "gib": 2**30}


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    experts: int | None = None
    memory: int | None = None
    ratio: Fraction | None = None


def parse_worker(text):
    match = re.fullmatch(
        r"([a-z][a-z0-9_-]*)(?:\s*:\s*([0-9]*\.[0-9]+|[0-9]+)\s*(mib|gib|mb|gb)?)?",
        text.strip(), re.I,
    )
    if not match:
        raise ValueError(f"Invalid worker {text!r}")
    label, number, unit = match.groups()
    name = resolve(label).device.name
    if number is None:
        return WorkerSpec(name)
    value = Fraction(number)
    if value <= 0:
        raise ValueError(f"Expected a positive limit for {name}")
    if unit:
        return WorkerSpec(name, memory=int(value * UNITS[unit.lower()]))
    if "." in number:
        return WorkerSpec(name, ratio=value)
    return WorkerSpec(name, experts=int(number))


def parse_workers(text):
    tiers = []
    seen = set()
    rest = text.strip()
    while True:
        if rest.startswith("("):
            body, close, rest = rest[1:].partition(")")
            if not close or "," not in body:
                raise ValueError("A worker group needs at least two workers and a closing parenthesis")
        else:
            body, comma, rest = rest.partition(",")
            rest = comma + rest
        tier = []
        for field in body.split(","):
            spec = parse_worker(field)
            if spec.name in seen:
                raise ValueError(f"Duplicate worker {spec.name}")
            seen.add(spec.name)
            tier.append(spec)
        if len(tier) == 1 and tier[0].ratio:
            raise ValueError(f"{tier[0].name} needs a group to use a relative weight")
        tiers.append(tuple(tier))
        rest = rest.strip()
        if not rest:
            break
        if not rest.startswith(","):
            raise ValueError("Expected a comma between worker tiers")
        rest = rest[1:].strip()
    return tuple(tiers)


@dataclass
class Placement:
    tiers: tuple
    counts: dict
    physical: tuple

    def permutation(self, layer):
        """Map physical slots to frequency ranks, rotating equal-priority ties."""
        ranks = {}
        start = 0
        for tier in self.tiers:
            names = []
            size = 0
            for spec in tier:
                ranks[spec.name] = []
                if self.counts[spec.name]:
                    names.append(spec.name)
                    size += self.counts[spec.name]
            if not names:
                continue
            offset = layer % len(names)
            order = names[offset:] + names[:offset]
            credit = dict.fromkeys(names, 0)
            for rank in range(start, start + size):
                for name in names:
                    credit[name] += self.counts[name]
                owner = max(order, key=credit.__getitem__)
                ranks[owner].append(rank)
                credit[owner] -= size
            start += size
        result = []
        for name in self.physical:
            result.extend(ranks[name])
        return result


def allocate(tiers, capacity, physical, total=512):
    """Fill tiers in priority order, sharing each tier by capped weighted quotas."""
    counts = dict.fromkeys(physical, 0)
    remaining = total
    for tier in tiers:
        limits = {}
        weights = {}
        for spec in tier:
            name = spec.name
            limit = capacity[name]
            if spec.experts is not None:
                limit = min(limit, spec.experts)
            limits[name] = limit
            weights[name] = spec.ratio or Fraction(1)
        for _ in range(remaining):
            winner = None
            best = None
            for name, weight in weights.items():
                if counts[name] >= limits[name]:
                    continue
                priority = weight / (2 * counts[name] + 1)
                if best is None or priority > best:
                    winner, best = name, priority
            if winner is None:
                break
            counts[winner] += 1
            remaining -= 1
    if remaining:
        raise ValueError(f"Worker limits leave {remaining} experts per layer unassigned")
    return Placement(tiers, counts, physical)

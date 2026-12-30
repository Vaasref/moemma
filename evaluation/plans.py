"""Enumerate physical layouts and fit contexts before loading."""
from itertools import combinations

from moemma.providers import MIB, resolve
from moemma.runtime.hierarchy import allocate, parse_worker
from moemma.runtime.replica_sizing import STAGING_SLOTS
from moemma.runtime.worker_memory import capacities
from moemma.runtime.worker_options import declarations, topology


def device(label):
    spec = parse_worker(label)
    return resolve(spec.name)


def labels(values):
    result = []
    seen = set()
    for value in values:
        for label in value.split(","):
            label = label.strip()
            spec = parse_worker(label)
            if spec in seen:
                continue
            seen.add(spec)
            result.append(label)
    return result


def layouts(args):
    mains = labels(args.main)
    if not mains:
        raise ValueError("Select at least one main node")
    for main in mains:
        primary = device(main)
        if not primary.runtime:
            raise ValueError(f"{main} cannot run ExLlamaV3")
    if args.report == "late-hp":
        if len(mains) != 1:
            raise ValueError("late-hp requires exactly one main node")
        yield mains[0], ",".join(args.workers)
        return
    candidates = labels(args.workers)
    for main in mains:
        primary = device(main)
        peers = []
        identities = {}
        for worker in candidates:
            node = device(worker)
            identities[worker] = node.device.identity
            if node.device.identity != primary.device.identity:
                peers.append(worker)
        for size in range(1, len(peers) + 1):
            for subset in combinations(peers, size):
                devices = set()
                for label in subset:
                    devices.add(identities[label])
                if len(devices) == size:
                    yield main, ",".join(subset)


def contexts(options):
    tokens = max(options.tokens, 4 * (options.drafts + 1))
    floor = max(2048, options.prompt_tokens + tokens + options.drafts + 1)
    floor = (floor + 255) // 256 * 256
    size = options.cache_size
    if size < floor or size % 256:
        raise ValueError(f"Cache size must be a multiple of 256, at least {floor}")
    sizes = [size]
    while size > floor:
        size = max(floor, size // 512 * 256)
        sizes.append(size)
    return sizes


def attempts(options, tiers, name, sizes):
    for index, size in enumerate(sizes):
        limits, slot = capacities(tiers, options.model, size, bool(options.drafts), name)
        yield sizes[index:], limits, 1024
    if not options.drafts:
        return
    # At minimum context, reclaim only the slots needed for required weights.
    maximum, _ = capacities(tiers, options.model, size, True, name, 640)
    for count in range(1, maximum[name] - limits[name] + 1):
        reserve = 1024 - (count * slot + MIB - 1) // MIB
        if reserve < 640:
            break
        trial = limits.copy()
        trial[name] += count
        yield [size], trial, reserve


def fit(options, main, workers, model, sizes):
    name, tiers = declarations(main, workers)
    physical = topology(tiers, name)
    total = model.experts if model else 512
    minimum = 2 * model.k if model else 42
    for remaining, limits, reserve in attempts(options, tiers, name, sizes):
        limits[name] = min(limits[name], total - STAGING_SLOTS - 1)
        if limits[name] < minimum:
            continue
        try:
            plan = allocate(tiers, limits, physical, total)
        except ValueError:
            continue
        if plan.counts[name] < minimum:
            continue
        if not min(plan.counts.values()):
            if options.report == "late-hp":
                raise ValueError("A worker has no experts. Limit earlier nodes or share a tier.")
            if "," not in workers:
                continue
            group = "(" + workers + ")"
            _, shared = declarations(main, group)
            plan = allocate(shared, limits, physical, total)
            if not min(plan.counts.values()):
                continue
            workers = group
        return dict(main=main, workers=workers, sizes=remaining, mtp_reserve_mib=reserve)
    raise ValueError("Insufficient capacity even at the shortest context")


def schedule(options, model):
    sizes = contexts(options)
    plans = []
    for main, workers in layouts(options):
        try:
            plan = fit(options, main, workers, model, sizes)
        except ValueError as error:
            if options.report == "late-hp":
                raise
            print(f"Skipping {main} + {workers} — {error}")
            continue
        plans.append(plan)
        note = ""
        if plan["mtp_reserve_mib"] < 1024:
            note = f" · MTP reserve {plan['mtp_reserve_mib']} MiB"
        print(f"Planned {main} + {plan['workers']} · {plan['sizes'][0]:,} context tokens{note}")
    if not plans:
        raise ValueError("No compatible layouts. Check physical overlap, limits and model support.")
    return plans

"""Size replaceable main slots against worker storage after mandatory weights load."""
from .hierarchy import allocate
from ..providers import resolve


STAGING_SLOTS = 4


def replica_plan(plan, limits, target):
    main = plan.physical[0]
    limits = limits.copy()
    room = 0
    for tier in plan.tiers:
        for spec in tier:
            name = spec.name
            if name == main:
                continue
            if spec.experts:
                limits[name] = min(limits[name], spec.experts)
            room += limits[name] - plan.counts[name]
    count = min(target, room)
    limits[main] = plan.counts[main] - count
    total = sum(plan.counts.values())
    return allocate(plan.tiers, limits, plan.physical, total), count


def live_limits(args, required):
    from .worker_memory import worker_storage
    main = resolve(args.main)
    limits = required.counts.copy()
    for tier in required.tiers:
        for spec in tier:
            name = spec.name
            if name == args.main:
                continue
            node = resolve(name)
            size = worker_storage(node, main, getattr(args, "expert_spec", None)) or args.worker_slot
            if node.provider.pinned_backing:
                # The loader already reserved the entire tail in the host arena.
                limits[name] = args.worker_limits[name]
            elif not spec.experts or spec.experts > limits[name]:
                free = node.provider.remaining(node.device)
                limits[name] += max(0, free - node.device.reserve) // size
            if spec.memory is not None:
                limits[name] = min(limits[name], spec.memory // size)
    return limits


def set_plan(args, plan, count):
    from .worker_options import allocations
    args.worker_plan = plan
    args.post_load_slots = count
    args.post_load_active = count > 0
    args.allocations = allocations(args)


def load_workers(workers, args, order, rows, layers):
    required = args.required_plan
    if required is None:
        workers.prepare(args, order, rows)
        return
    target = args.replica_target
    # If only the pinned arena grows, its overlap was funded by model loading.
    for name in required.physical[1:]:
        if args.worker_plan.counts[name] > required.counts[name] and not resolve(name).provider.pinned_backing:
            set_plan(args, required, 0)
            break
    workers.prepare(args, order, rows)
    workers.materialize(layers)
    limits = live_limits(args, required)
    plan, count = replica_plan(required, limits, target)
    if count < target and args.exact_slots:
        raise ValueError(f"Only {count} of {target} requested dynamic slots fit after loading")
    if plan.counts != args.worker_plan.counts:
        apply_overlap(workers, args, order, rows, layers, plan, count)
        count = args.post_load_slots
        plan = args.worker_plan
    if not count:
        args.post_load_auto = False
    print(f"Measured overlap | {count}/{target} dynamic slots per layer | "
          f"{plan.counts[args.main]} fixed | {args.residency[0]} populated")


def apply_overlap(workers, args, order, rows, layers, plan, count):
    import torch

    set_plan(args, plan, count)
    try:
        workers.rebind(args, order, rows, layers)
        return
    except torch.OutOfMemoryError:
        if args.exact_slots or not count:
            raise

    print("Worker memory changed during upload. Keeping the main slots fixed.")
    workers.close()
    set_plan(args, args.required_plan, 0)
    workers.prepare(args, order, rows)
    workers.materialize(layers)

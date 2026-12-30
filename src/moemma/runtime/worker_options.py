"""Translate priority tiers into the static ranges consumed by the routing kernels."""
from .hierarchy import WorkerSpec, allocate, parse_worker, parse_workers
from .replica_sizing import STAGING_SLOTS
from .worker_memory import capacities, worker_storage
from ..providers import preferred, resolve


def topology(tiers, main=None):
    main = main or tiers[0][0].name
    if not resolve(main).runtime:
        raise ValueError("The main node needs a model runtime")
    seen = set()
    order = [main]
    for tier in tiers:
        for spec in tier:
            identity = resolve(spec.name).device.identity
            if identity in seen:
                raise ValueError(f"{spec.name} reuses a device already assigned to another node")
            seen.add(identity)
            if spec.name != main:
                order.append(spec.name)
    return tuple(order)


def default_workers(main):
    try:
        peer = preferred(main)
    except ValueError:
        return "CPU"
    return peer + ",CPU"


def declarations(main, workers):
    if main is None:
        tiers = parse_workers(workers)
        return tiers[0][0].name, tiers
    coordinator = parse_worker(main)
    if coordinator.ratio:
        raise ValueError("Declare relative weights inside a --workers group")
    if workers is None:
        workers = default_workers(coordinator.name)
    tiers = parse_workers(workers)
    if tiers[0] == (WorkerSpec(coordinator.name),):
        raise ValueError(f"{coordinator.name} already runs as --main. Remove it from --workers.")
    for tier in tiers:
        for spec in tier:
            if spec.name == coordinator.name:
                if coordinator.memory is not None or coordinator.experts is not None:
                    raise ValueError("Put the main limit in --workers when it includes the main node")
                return coordinator.name, tiers
    return coordinator.name, ((coordinator,), *tiers)


def configure_workers(parser, args):
    args.worker_plan = None
    args.peer_names = []
    try:
        model = getattr(args, "expert_spec", None)
        if args.main is None and args.workers is None:
            args.main = preferred()
            if model:
                args.workers = "CPU"
        args.main, tiers = declarations(args.main, args.workers)
        physical = topology(tiers, args.main)
        reserve = getattr(args, "mtp_reserve_mib", 1024)
        limits, slot = capacities(tiers, args.model_dir, args.cache_size, args.mtp, args.main, reserve)
        total = model.experts if model else 512
        limits[args.main] = min(limits[args.main], total - STAGING_SLOTS - 1)
        plan = allocate(tiers, limits, physical, total)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.worker_plan = plan
    args.worker_slot = slot
    args.worker_limits = limits
    bind_placement(parser, args, plan)


def bind_placement(parser, args, plan):
    from .node_inventory import devices

    names = devices(args.main, plan.tiers)
    args.indices = dict(zip(names, range(len(names))))
    args.peer_names = []
    first_worker = None
    for name in plan.physical[1:]:
        if not plan.counts[name]:
            continue
        first_worker = first_worker or name
        if resolve(name).provider.local_k_index == 1:
            args.peer_names.append(name)
    peers = args.peer_names
    first = peers[0] if peers else None
    args.direct_pair = (
        len(peers) == 1 and args.indices.get(first) == 1
        and first_worker == first
    )
    args.residency = plan.counts[args.main], plan.counts[first] if first else 0
    if first_worker is None:
        parser.error("Allocate experts to at least one auxiliary")
    if args.routing == "global" and not args.direct_pair:
        parser.error("Global routing requires one direct peer")


def uses_cpu_budget(plan):
    if plan:
        for name in plan.physical[1:]:
            if plan.counts[name] and resolve(name).provider.local_k_index == 2:
                return True
    return False


def configure_cpu(parser, args):
    plan = args.worker_plan
    if plan and not uses_cpu_budget(plan):
        if args.cpu_budget or (args.local_k and args.local_k[2]) or args.pp_cpu_budget:
            parser.error("CPU picks require CPU placement in --workers")
        args.cpu_budget = args.pp_cpu_budget = 0


def account_replicas(parser, args):
    from .replica_sizing import replica_plan

    plan = args.worker_plan
    args.required_plan = None
    args.replica_target = args.post_load_slots
    if plan is None or not args.post_load_active:
        return
    args.required_plan = plan
    preview, count = replica_plan(plan, args.worker_limits, args.replica_target)
    if args.exact_slots and count < args.replica_target:
        parser.error(f"Workers have room for only {count} dynamic slots per layer")
    args.worker_plan = preview
    args.post_load_slots = count
    args.post_load_active = count > 0


def show_workers(args):
    plan = args.worker_plan
    print(f"Main node  {args.main}  {resolve(args.main).device.hardware}")
    print(f"EXL3 slot across all layers  {args.worker_slot / 2**20:.2f} MiB")
    for index, tier in enumerate(plan.tiers, 1):
        for spec in tier:
            count = plan.counts[spec.name]
            node = resolve(spec.name)
            size = 0 if spec.name == args.main else worker_storage(node, resolve(args.main), getattr(args, "expert_spec", None))
            slot = size or args.worker_slot
            size = count * slot / 2**30
            access = "local"
            if spec.name != args.main:
                path = node.provider.access(node.device, resolve(args.main))
                access = f"{path.value}  weights={node.provider.weight_input.value}"
                manifest = getattr(node.provider, "manifest", None)
                if manifest:
                    profile = manifest.select(getattr(args, "expert_spec", None))
                    access += f"  profile={profile['id']}"
            print(f"Tier {index}  {spec.name:9}  {count:3} experts/layer  {size:5.2f} GiB  {access}")
    if args.replica_target:
        print(f"Estimated dynamic main slots per layer  {args.post_load_slots} (target {args.replica_target})")


def worker_minimum(name, local_k):
    node = resolve(name)
    return local_k[node.provider.local_k_index]


def allocations(args):
    if args.worker_plan is None:
        main, peer = args.residency
        if args.post_load_active:
            main -= args.post_load_slots
        return [(args.peer_names[0], peer, args.local_k[1]), ("CPU", 512-main-peer, args.cpu_budget)]
    result = []
    for name in args.worker_plan.physical[1:]:
        count = args.worker_plan.counts[name]
        if count:
            minimum = worker_minimum(name, args.local_k)
            result.append((name, count, minimum))
    return result

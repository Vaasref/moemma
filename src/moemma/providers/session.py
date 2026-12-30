"""Translate the allocator's disjoint intervals to independent worker instances."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace

from . import Access, Device, Node, resolve


@dataclass(frozen=True)
class Assignment:
    device: Device
    model_dir: str
    assignments: dict
    start: int
    count: int
    minimum: int
    rows: int
    main: Node
    index: int
    access: Access = Access.HOST
    expert_spec: object | None = None
    pp_cpu_budget: int | None = None
    expert_returns: bool = False
    layer_keys: tuple = ()
    profile: str = ""


def interval(order, start, count):
    assignments = {}
    for key, ids in order.items():
        if count:
            assignments[key] = tuple(ids[start:start+count])
    return assignments


class WorkerSet:
    def __init__(self):
        self.resources = ExitStack()
        self.banks = []
        self.loaded = {}
        self.priorities = {}

    @property
    def has_direct_worker(self):
        for spec, _ in self.banks:
            if spec.access is Access.DIRECT:
                return True
        return False

    @contextmanager
    def loading(self, args):
        with ExitStack() as stack:
            callbacks = []
            for name, count, minimum in args.allocations:
                if count and minimum:
                    node = resolve(name)
                    reserve = getattr(node.provider, "reserve", None)
                    if reserve:
                        callback = stack.enter_context(reserve(args))
                        if callable(callback):
                            callbacks.append(callback)
            yield callbacks

    def priority(self, key, experts):
        return self.priorities.get(key, range(experts))

    def prepare(self, args, order, rows):
        overlap = args.post_load_slots if args.post_load_active else 0
        self.indices = dict(zip(order, range(len(order))))
        if getattr(args, "expert_returns", False):
            self.priorities = getattr(order, "priorities", {})
        start = args.residency[0] - overlap
        self.primary = start
        main = resolve(args.main)
        for name, count, minimum in args.allocations:
            node = resolve(name)
            if minimum:
                assignments = interval(order, start, count)
                spec = Assignment(node.device, args.model_dir, assignments, start, count,
                                  minimum, rows, main, args.indices.get(name, 0))
                access = node.provider.access(node.device, main)
                if not isinstance(access, Access):
                    raise ValueError(f"{name} must declare Access.DIRECT or Access.HOST")
                spec = replace(spec, access=access, expert_spec=getattr(args, "expert_spec", None),
                               pp_cpu_budget=getattr(args, "pp_cpu_budget", None),
                               expert_returns=getattr(args, "expert_returns", False), layer_keys=tuple(order))
                manifest = getattr(node.provider, "manifest", None)
                if manifest:
                    profile = manifest.select(spec.expert_spec)
                    if count > profile.get("max_assigned", count):
                        raise ValueError(f"{name} exceeds its assignment capacity")
                    spec = replace(spec, profile=profile["id"])
                bank = node.provider.prepare(spec)
                self.resources.callback(bank.close)
                if bank.count != count:
                    raise ValueError(f"{name} returned the wrong number of experts")
                self.banks.append((spec, bank))
            start += count

    def materialize(self, layers):
        for layer in layers:
            self.layer(layer)

    def rebind(self, args, order, rows, layers):
        if len(self.banks) == len(args.allocations) == 1:
            old, bank = self.banks[0]
            name, count, _ = args.allocations[0]
            if hasattr(bank, "prepend") and name == old.device.name and count > old.count:
                start = old.start + old.count - count
                ids = interval(order, start, count)
                spec = replace(old, start=start, count=count, assignments=ids)
                bank.prepend(spec, layers, self.loaded)
                self.banks[0] = (spec, bank)
                self.primary = start
                return
        self.close()
        self.prepare(args, order, rows)
        self.materialize(layers)

    def layer(self, m):
        if m.key in self.loaded:
            return self.loaded[m.key]
        result = []
        for spec, bank in self.banks:
            if not spec.count:
                continue
            bound = bank.layer(self.indices[m.key], m)
            result.append((spec, bound))
        self.loaded[m.key] = result
        return result

    def stop_processes(self):
        from .protocol import supervision
        from .protocol.transport import Process

        children = []
        for _, bank in self.banks:
            transport = getattr(bank, "transport", None)
            if isinstance(transport, Process) and not transport.stopping:
                children.append(transport)
        supervision.stop(children)

    def close(self):
        self.stop_processes()
        self.resources.close()
        self.loaded.clear()
        self.banks.clear()


class PendingRows:
    """Hold input storage until the main stream has joined the prompt worker."""

    def __init__(self, stream, output, *inputs):
        self.stream = stream
        self.output = output
        self.inputs = inputs

    def collect(self):
        import torch
        main = torch.cuda.current_stream(self.output.device)
        main.wait_stream(self.stream)
        self.output.record_stream(main)
        return self.output

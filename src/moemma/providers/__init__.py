"""Public worker discovery API. Keep discovery independent of Torch."""
from dataclasses import dataclass
from functools import cache
from importlib import metadata
import re
import sys

from .protocol import Access, VERSION, WeightInput

MIB = 2**20


@dataclass(frozen=True)
class Device:
    name: str
    hardware: str
    free: int
    identity: str
    selector: str = ""
    slot_bytes: int = 0
    reserve: int = 384 * MIB


class Provider:
    """One slot spans all layers. Only main-capable providers set runtime."""
    protocol_version = VERSION
    weight_input = WeightInput.OWN
    runtime = None
    pinned_backing = False
    local_k_index = 1
    default_timing = (60., 12.)

    def configure_environment(self):
        """Set any required layout options before the main runtime loads."""

    def supports(self, model, main):
        """Opt into layouts beyond the original latent EXL3 worker contract."""
        return model is None

    def model_storage(self, device, main, model):
        return self.storage(device, main)

    def variable_layers(self, main):
        return False

    def remaining(self, device):
        for current in self.discover():
            if current.identity == device.identity:
                return current.free
        return 0

    def direct(self, node):
        return False

    def access(self, device, main):
        """Return transport capability for this pairing, independently of model placement."""
        return Access.DIRECT if self.direct(main) else Access.HOST

    def prepare(self, spec):
        if self.weight_input is WeightInput.EXL3:
            from .weights import packed_experts
            stream = packed_experts(spec.model_dir, spec.assignments, spec.expert_spec)
            try:
                worker = self.open_exl3(spec.device, spec.assignments, stream)
            finally:
                stream.close()
        else:
            worker = self.open(spec.device, spec.model_dir, spec.assignments)
        if hasattr(worker, "layer"):
            return worker
        single = getattr(worker, "evaluate", None)
        batch = getattr(worker, "evaluate_batch", None)
        if spec.access is Access.HOST and (callable(single) or callable(batch)):
            from .host import HostBank
            return HostBank(spec.count, worker, spec.device.name)
        raise TypeError("Expected a worker bank or a host transport with evaluate() or evaluate_batch()")

    def storage(self, device, main):
        return device.slot_bytes

    def discover(self):
        raise NotImplementedError

    def open_exl3(self, device, assignments, experts):
        raise NotImplementedError

    def open(self, device, model_dir, assignments):
        raise NotImplementedError


@dataclass(frozen=True)
class Node:
    provider: Provider
    device: Device

    @property
    def runtime(self):
        return self.provider.runtime


class Registry:
    def __init__(self):
        self.nodes = {}
        self.errors = {}

    def add(self, source, factory):
        try:
            provider = factory()
            version = getattr(provider, "protocol_version", VERSION)
            if version != VERSION:
                raise ValueError(f"Unsupported worker protocol {version}, expected {VERSION}")
            if not isinstance(getattr(provider, "weight_input", WeightInput.OWN), WeightInput):
                raise ValueError("Expected WeightInput.OWN or WeightInput.EXL3")
            pending = {}
            for device in provider.discover():
                manifest = getattr(provider, "manifest", None)
                if manifest and not re.fullmatch(re.escape(manifest.name) + r"(0|[1-9][0-9]*)", device.name):
                    raise ValueError(f"Invalid instance ID {device.name!r} for {manifest.name}")
                key = device.name.casefold()
                if not re.fullmatch(r"[a-z][a-z0-9_-]*", key) or not device.identity:
                    raise ValueError(f"Invalid device {device.name!r}")
                if key in pending or key in self.nodes:
                    raise ValueError(f"Duplicate device name {device.name}")
                if min(device.free, device.reserve, device.slot_bytes) < 0:
                    raise ValueError("Negative memory size")
                pending[key] = Node(provider, device)
            self.nodes.update(pending)
        except Exception as exc:
            self.errors[source] = str(exc)

    def resolve(self, name):
        key = name.casefold()
        node = self.nodes.get(key)
        if node is None and key in ("cpu", "cpu0"):
            node = self.nodes.get("cpu0" if key == "cpu" else "cpu")
        if node is None:
            raise ValueError(f"Unknown or unavailable worker {name}. Check --list-nodes.")
        return node

    def report(self):
        for source, error in self.errors.items():
            print(f"Skipping {source}: {error}", file=sys.stderr)


_model = ...


def select_model(model):
    global _model
    _model = model
    registry.cache_clear()


def discover(plugins):
    from .catalog import register
    result = Registry()
    register(result, model=_model)
    for plugin in plugins:
        def factory():
            create = plugin.load()
            return create()
        result.add(plugin.name, factory)
    return result


@cache
def registry():
    return discover(metadata.entry_points(group="moemma.workers"))


def resolve(name):
    inventory = registry()
    return inventory.resolve(name)


def preferred(exclude=None):
    devices = []
    inventory = registry()
    runtime = inventory.resolve(exclude).runtime if exclude else None
    for node in inventory.nodes.values():
        if not node.runtime or node.device.name == exclude:
            continue
        if not exclude or node.runtime == runtime:
            devices.append(node.device)
    if not devices:
        raise ValueError("No matching main-capable GPU. Check --list-nodes.")
    return max(devices, key=lambda device: device.free).name

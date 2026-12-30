"""Read worker declarations without loading any accelerator libraries."""
from dataclasses import dataclass
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

from . import Device, Provider, WeightInput
from .process import ProcessProvider
from .protocol import VERSION

_source = Path(__file__)
_package = _source.resolve().parents[1]
ROOT = _package / "workers"


def matches(rule, value):
    if isinstance(rule, dict):
        return rule["min"] <= value <= rule["max"] and value % rule.get("multiple_of", 1) == 0
    return rule == "*" or rule == value


def compatible(profile, model):
    for field in ("model_ids", "exl3_bpw", "exl3_codebooks"):
        if field in profile:
            required = getattr(model, field, None)
            if not required or not set(required) <= set(profile[field]):
                return False
    if model is None:
        activation, width, hidden, k = "clamped_relu2", 768, 4096, 10
        params = {"limit": 16.0}
        projections = ["up", "down"]
    else:
        activation, width, hidden, k = model.activation, model.width, model.intermediate, model.k
        params = {}
        projections = ["gate", "up", "down"]
    if profile["activation"] != activation or profile.get("activation_params", {}) != params:
        return False
    if profile["projections"] != projections or profile["bias"]:
        return False
    if profile["input_dtype"] != "fp16" or profile["output_dtype"] != "fp32":
        return False
    if k > profile.get("max_picks", k) or k % profile.get("k_multiple", 1):
        return False
    return (matches(profile["input"], width) and matches(profile["output"], width)
            and matches(profile["intermediate"], hidden))


@dataclass(frozen=True)
class Manifest:
    path: Path
    name: str
    entry: Path
    factory: str
    data: dict

    def select(self, model):
        for profile in self.data["supports"]:
            if compatible(profile, model):
                return profile
        raise ValueError(f"{self.name} has no compatible profile for this expert layout")

    def load_backend(self):
        module = load_module(self)
        factory = getattr(module, self.factory)
        return factory()

    def create(self):
        if self.factory and self.path.parent.parent != ROOT:
            instance = LocalModule(self)
        elif self.factory:
            instance = self.load_backend()
        else:
            instance = Executable(self)
        instance.manifest = self
        return instance


def read_manifest(path):
    with path.open("rb") as file:
        data = tomllib.load(file)
    name = data["name"]
    if not re.fullmatch(r"[A-Za-z](?:[A-Za-z0-9_-]*[A-Za-z_-])?", name):
        raise ValueError("Worker name must end before its numeric selector")
    if data["protocol"] != VERSION or not data["description"]:
        raise ValueError("Invalid protocol or description")
    entry, _, factory = data["entry"].partition(":")
    kind = data["type"]
    if kind not in ("process", "module") or (kind == "module") != bool(factory):
        raise ValueError("Invalid worker entry point")
    if kind == "process" and "shared_memory" not in data["communication"]:
        raise ValueError("Process requires shared_memory")
    relative = Path(entry)
    target = path.parent / relative
    if relative.is_absolute() or not target.is_file():
        raise ValueError(f"Invalid entry {entry}")
    if not data["communication"] or not data["weight_input"] or not data["supports"]:
        raise ValueError("Missing worker capability")
    if not set(data["communication"]) <= {"shared_memory", "pinned", "p2p"}:
        raise ValueError("Unknown communication path")
    if not set(data["weight_input"]) <= {"own", "exl3"}:
        raise ValueError("Unknown expert weight input")
    if data["weight_export"] not in ([], ["exl3"]):
        raise ValueError("Invalid weight export")
    validate_profiles(data["supports"])
    return Manifest(path, name, target, factory, data)


def validate_profiles(profiles):
    seen = set()
    for profile in profiles:
        key = profile["id"]
        if not key or key in seen:
            raise ValueError("Empty or duplicate profile ID")
        seen.add(key)
        for field in ("max_assigned", "max_picks", "k_multiple"):
            limit = profile.get(field, 1)
            if type(limit) is not int or limit < 1:
                raise ValueError(f"Invalid {field} in {key}")
        for field in ("activation", "projections", "bias", "input_dtype", "output_dtype"):
            if field not in profile:
                raise ValueError(f"Missing {field} in {key}")
        for field in ("input", "intermediate", "output"):
            rule = profile[field]
            if isinstance(rule, dict):
                if 0 < rule["min"] <= rule["max"] and rule.get("multiple_of", 1) > 0:
                    continue
            elif rule == "*" or type(rule) is int and rule > 0:
                continue
            raise ValueError(f"Invalid {field} in {key}")


def load_module(manifest):
    directory = manifest.path.parent
    if directory.parent == ROOT and manifest.entry.name == "__init__.py":
        return importlib.import_module("..workers." + directory.name, __package__)
    name = "_moemma_" + manifest.name + "_" + str(abs(hash(directory)))
    spec = importlib.util.spec_from_file_location(name, manifest.entry, submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def instances(manifest, command):
    root = _package.parent
    probe = subprocess.run(command, cwd=root, capture_output=True, timeout=15)
    if probe.returncode:
        message = probe.stderr.decode(errors="replace")
        raise ValueError(message.strip() or "Worker probe failed")
    for record in json.loads(probe.stdout):
        if "number" not in record and manifest.factory:
            yield Device(**record)
            continue
        number = record["number"]
        if type(number) is not int or number < 0:
            raise ValueError("Invalid worker number")
        name = manifest.name + str(number)
        yield Device(name, record["description"], 0, name, str(number), reserve=0)


class LocalModule(Provider):
    """The probe can enumerate instances without importing a plugin on main."""

    def __init__(self, manifest):
        self.manifest = manifest
        self.weight_input = WeightInput(manifest.data["weight_input"][0])
        self.backend = None

    def discover(self):
        command = [sys.executable, "-m", "moemma.providers.probe", str(self.manifest.path)]
        return instances(self.manifest, command)

    def prepare(self, spec):
        if self.backend is None:
            self.backend = self.manifest.load_backend()
            self.backend.manifest = self.manifest
            self.backend.weight_input = self.weight_input
        return self.backend.prepare(spec)


class Executable(ProcessProvider):

    def __init__(self, manifest):
        self.manifest = manifest
        self.weight_input = WeightInput(manifest.data["weight_input"][0])

    def discover(self):
        command = [str(self.manifest.entry), "--discover"]
        return instances(self.manifest, command)

    def command(self, spec):
        return [str(self.manifest.entry), spec.device.selector]

    def model_id(self, spec):
        return Path(spec.model_dir).name


def register(inventory, root=ROOT, model=...):
    groups = {}
    for directory, children, files in os.walk(root):
        for child in list(children):
            if child.startswith(".") or child in ("venv", "build", "dist", "__pycache__"):
                children.remove(child)
        children.sort()
        if "worker.toml" not in files:
            continue
        path = Path(directory) / "worker.toml"
        try:
            manifest = read_manifest(path)
            group = groups.setdefault(manifest.name.casefold(), [])
            group.append(manifest)
        except Exception as exc:
            inventory.errors[str(path)] = str(exc)
    for group in groups.values():
        if len(group) == 1:
            manifest = group[0]
            if model is not ...:
                try:
                    manifest.select(model)
                except ValueError as exc:
                    inventory.errors[manifest.name] = str(exc)
                    continue
            inventory.add(str(manifest.path), manifest.create)
        else:
            for manifest in group:
                inventory.errors[str(manifest.path)] = f"Duplicate worker name {manifest.name}"

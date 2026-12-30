"""Estimate EXL3 expert capacity from tensor headers and free device memory."""
import json
from pathlib import Path
import struct

from ..providers import resolve, MIB
from .replica_sizing import STAGING_SLOTS


def available(name):
    return resolve(name).device.free


def tensors(directory):
    root = Path(directory)
    for shard in root.glob("model*.safetensors"):
        with shard.open("rb") as data:
            length, = struct.unpack("<Q", data.read(8))
            if length > 100_000_000:
                raise ValueError(f"Invalid tensor header in {shard}")
            tensors = json.loads(data.read(length))
        for key, tensor in tensors.items():
            if key != "__metadata__":
                yield key, tensor


def footprint(directory, mtp, experts=512):
    slots = [0] * experts
    base = 0
    for key, tensor in tensors(directory):
        if key == "__metadata__" or (not mtp and key.startswith("mtp.")):
            continue
        start, end = tensor["data_offsets"]
        if ".experts." in key and not key.startswith("mtp."):
            if key.endswith(".mul1"):
                continue
            suffix = key.split(".experts.")[1]
            index = suffix.split(".")[0]
            slots[int(index)] += end - start
        else:
            base += end - start
    if not min(slots):
        raise ValueError(f"Expected an EXL3 checkpoint with {experts} experts")
    return max(slots), base


def worker_storage(node, main, model):
    manifest = getattr(node.provider, "manifest", None)
    if manifest:
        manifest.select(model)
    if model is None:
        return node.provider.storage(node.device, main)
    if not manifest and not node.provider.supports(model, main):
        raise ValueError(f"{node.device.name} does not support this expert layout")
    return node.provider.model_storage(node.device, main, model)


def capacities(tiers, directory, context, mtp, main=None, mtp_reserve_mib=1024):
    if main is None and resolve(tiers[0][0].name).runtime:
        main = tiers[0][0].name
    coordinator = resolve(main) if main is not None else None
    from .expert_spec import describe
    model = describe(directory)
    if model:
        slot, base = footprint(directory, mtp, model.experts)
        kv_bytes = model.kv_bytes
    else:
        slot, base = footprint(directory, mtp)
        kv_bytes = 8192 if mtp else 7168
    limits = {}
    for tier in tiers:
        for spec in tier:
            name = spec.name
            node = resolve(name)
            device = node.device
            free = available(name)
            if name == main:
                # Non-expert weights, FP16 cache, scratch and four staging slots.
                free -= base + context * kv_bytes + 768*MIB + STAGING_SLOTS*slot
                if mtp:
                    # Draft decoding and full prefill chunks retain separate workspaces.
                    free -= mtp_reserve_mib*MIB
            else:
                free -= device.reserve
            if spec.memory is not None:
                free = min(free, spec.memory)
            size = 0
            if main is not None and name != main:
                size = worker_storage(node, coordinator, model)
            capacity = max(0, free // (size or slot))
            manifest = getattr(node.provider, "manifest", None)
            if manifest and name != main:
                profile = manifest.select(model)
                if not device.free and device.identity == device.name:
                    capacity = spec.experts or 0
                    if not capacity:
                        raise ValueError(f"{name} needs an explicit expert count, e.g. {name}:8")
                capacity = min(capacity, profile.get("max_assigned", capacity))
            limits[name] = capacity
    return limits, slot

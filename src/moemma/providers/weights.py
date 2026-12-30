"""Stream EXL3 expert matrices in assigned slot order without loading the model twice."""
from contextlib import ExitStack
from dataclasses import dataclass

from ..runtime.expert_weights import expert_shards, reconstruct


def matrix(shards, key):
    weight = reconstruct(shards, key)
    half = weight.half()
    packed = half.contiguous()
    host = packed.cpu()
    return host.numpy()


@dataclass(frozen=True)
class PackedExpert:
    layer: str
    slot: int
    expert: int
    projections: dict


def projection_keys(layer, expert, model):
    prefix = f"{layer}.experts.{expert}"
    if model and model.gated:
        return (("g", prefix+".gate_proj"), ("u", prefix+".up_proj"), ("d", prefix+".down_proj"))
    return (("u", prefix+".w1"), ("d", prefix+".w2"))


def packed_experts(model_dir, assignments, model=None):
    """Stream original checkpoint tensors on CPU, without reconstructing weights."""
    with ExitStack() as stack:
        shards = expert_shards(stack, model_dir, "cpu")
        for layer, ids in assignments.items():
            for slot, expert in enumerate(ids):
                projections = {}
                for name, prefix in projection_keys(layer, expert, model):
                    fields = {}
                    for field in ("trellis", "su", "sv", "suh", "svh", "bias", "mcg", "mul1"):
                        key = prefix + "." + field
                        if key in shards:
                            fields[field] = shards[key].get_tensor(key)
                    if "trellis" not in fields:
                        raise ValueError(f"No EXL3 weights for {prefix}")
                    projections[name] = fields
                yield PackedExpert(layer, slot, expert, projections)


def matrices(model_dir, assignments, model=None):
    with ExitStack() as stack:
        shards = expert_shards(stack, model_dir)
        for key, ids in assignments.items():
            for expert in ids:
                for _, prefix in projection_keys(key, expert, model):
                    yield matrix(shards, prefix)

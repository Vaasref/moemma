"""Access the original EXL3 expert matrices for export and offline analysis."""
from pathlib import Path

from safetensors import safe_open


def expert_shards(stack, model_dir, device="cuda:0"):
    root = Path(model_dir)
    shards = {}
    for path in sorted(root.glob("model*.safetensors")):
        shard = stack.enter_context(safe_open(path, framework="pt", device=device))
        for key in shard.keys():
            if ".experts." in key:
                shards[key] = shard
    return shards


def reconstruct(shards, key, bits=None):
    from exllamav3.modules.quant.exl3 import LinearEXL3

    options = {}
    for name in ("trellis", "suh", "svh", "su", "sv", "mul1", "mcg"):
        field = key + "." + name
        if field in shards:
            options[name] = shards[field].get_tensor(field)
    k, n, rate = options["trellis"].shape
    if bits is not None and rate != 16 * bits:
        raise ValueError(f"Unexpected bitrate for {key}")
    layer = LinearEXL3(None, k*16, n*16, **options)
    return layer.get_weight_tensor()

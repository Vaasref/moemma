"""Plan from checkpoint metadata, then validate against the loaded expert modules."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re


@dataclass(frozen=True)
class ExpertSpec:
    experts: int
    k: int
    width: int
    intermediate: int
    layers: tuple
    activation: str
    scoring: str
    prompt: str
    kv_bytes: int

    @property
    def gated(self):
        return self.activation == "silu"

    def validate(self, layer):
        actual = (layer.num_experts, layer.num_experts_per_tok, layer.expert_size,
                  layer.intermediate_size, layer.gated, layer.activation_fn, layer.router_type)
        expected = (self.experts, self.k, self.width, self.intermediate, self.gated,
                    self.activation, "std" if self.gated else "ds3")
        if actual != expected:
            raise ValueError(f"{layer.key} expected {expected}, loaded {actual}")
        if self.gated and layer.per_expert_scale is not None:
            raise ValueError("Nonuniform per-expert scaling needs a separate routing policy")

    def frequencies(self, directory):
        return frequency_counts(directory, self)


def calibration_path(root):
    digest = hashlib.sha256(b"moemma-balanced-coverage")
    for item in sorted(root.iterdir()):
        if item.suffix not in (".safetensors", ".json", ".model", ".jinja"):
            continue
        stat = item.stat()
        digest.update(f"{item.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    base = Path(os.environ.get("MOEMMA_CACHE_DIR", cache / "moemma"))
    return base / "frequencies" / digest.hexdigest() / "placement.safetensors"


def read_counts(path):
    from safetensors import safe_open
    with safe_open(path, framework="numpy") as profile:
        metadata = profile.metadata()
        names = json.loads(metadata["layers"])
        counts = profile.get_tensor("frequency")
        return dict(zip(names, counts.tolist(), strict=True))


def frequency_counts(directory, model=None, *, path=None):
    root = Path(directory)
    path = path or calibration_path(root)
    experts = model.experts if model else 512
    layers = model.layers if model else routed_layers(root, experts)
    data = None
    if path.is_file():
        data = read_counts(path)
        if set(data) != set(layers):
            raise ValueError(f"Incorrect routed layer names in {path}")
    result = {}
    for name in layers:
        row = data[name] if data is not None else [1] * experts
        if len(row) != experts or min(row) < 0 or not sum(row):
            raise ValueError(f"Invalid expert frequencies for {name} in {path}")
        result[name] = row
    return result


def routed_layers(root, experts):
    path = root / "model.safetensors.index.json"
    if path.exists():
        data = json.loads(path.read_text())
        keys = data["weight_map"]
    else:
        from .worker_memory import tensors
        keys = []
        for key, _ in tensors(root):
            keys.append(key)
    layers = {}
    for key in keys:
        name, sep, suffix = key.partition(".experts.")
        if not sep or name.startswith("mtp."):
            continue
        index = suffix.partition(".")[0]
        if index.isdigit():
            indices = layers.setdefault(name, set())
            indices.add(int(index))
    if not layers:
        raise ValueError("Expected individually indexed EXL3 experts")
    for name, ids in layers.items():
        if ids != set(range(experts)):
            raise ValueError(f"Missing or incompatible expert tensors in {name}")
    return tuple(sorted(layers, key=layer_number))


def layer_number(key):
    match = re.search(r'\.layers\.(\d+)\.', key)
    return int(match[1]) if match else 0


def describe(directory):
    root = Path(directory)
    path = root / "config.json"
    if not path.is_file():
        return None
    config = json.loads(path.read_text())
    family = config.get("model_type", "")
    if not config or family == "nemochonk":
        return None
    cfg = config.get("text_config", config)
    experts = cfg.get("num_experts") or cfg.get("n_routed_experts", 0)
    k = cfg.get("num_experts_per_tok", 0)
    if not (1 <= k <= 10 and 32 <= experts <= 512 and k < experts):
        raise ValueError(f"Unsupported MoE dimensions E={experts}, K={k}")
    if (cfg.get("hidden_act") != "silu" or cfg.get("n_group", 1) != 1
            or not cfg.get("norm_topk_prob", True) or cfg.get("scoring_func", "softmax") != "softmax"):
        raise ValueError("Expected normalized, ungrouped softmax routing with SiLU experts")
    layers = routed_layers(root, experts)
    heads = cfg.get("num_key_value_heads", 1)
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    attention = cfg.get("layer_types")
    depth = cfg["num_hidden_layers"]
    if attention and "full_attention" in attention:
        depth = attention.count("full_attention")
    prompt = "qwen4" if family.startswith("qwen4") else "mistral3"
    return ExpertSpec(experts, k, cfg["hidden_size"], cfg["moe_intermediate_size"],
                      layers, "silu", "softmax", prompt, 4 * heads * head_dim * depth)

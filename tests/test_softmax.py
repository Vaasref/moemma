"""Softmax dispatch uses native IDs, model-specific scaling and disjoint packet planes."""
import json

import pytest
import torch

from moemma.runtime.expert_spec import describe
from moemma.runtime.mass_matching import PLAN_WIDTH
from moemma.runtime import softmax_kernels as kernels


def test_indexed_softmax_checkpoint(tmp_path):
    cfg = dict(num_experts=128, num_experts_per_tok=4, hidden_size=4096, hidden_act="silu",
               moe_intermediate_size=2048, num_hidden_layers=12, num_attention_heads=32)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(text_config=cfg)))
    tensors = {}
    for layer in (10, 2):
        for expert in range(128):
            tensors[f"model.layers.{layer}.mlp.experts.{expert}.up_proj.trellis"] = "weights"
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps(dict(weight_map=tensors)))
    model = describe(tmp_path)
    assert model.layers == ("model.layers.2.mlp", "model.layers.10.mlp")
    assert model.k == 4 and model.experts == 128 and model.width == 4096
    cfg["n_group"] = 4
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="ungrouped"):
        describe(tmp_path)


@pytest.mark.parametrize("experts,k,scale", [(96, 5, 1.), (128, 4, 128.), (256, 8, 1.), (512, 10, 1.)])
@pytest.mark.parametrize("rows", [1,8])
@pytest.mark.parametrize("mode", ["native", "optional", "required"])
def test_split_softmax(device, experts, k, scale, rows, mode):
    torch.manual_seed(328)
    split = experts//2
    logits = torch.randn((rows, experts), device=device)
    logits[:, :experts] += 1000.
    logits[:, split] = 1005.
    original, top = logits.topk(k)
    w = torch.softmax(original, dim=-1)
    w = (w*scale).half()
    plan = torch.full((rows, PLAN_WIDTH), -1., device=device)
    cache = torch.full((PLAN_WIDTH,), -1., device=device)
    cache[64+split] = 1
    bounds = torch.tensor([[0,split,k,0],[split,experts,k,8]], device=device, dtype=torch.int)
    report = torch.full((30*rows,), -1, device=device, dtype=torch.int16)
    ids = torch.empty(40*rows, device=device, dtype=torch.long)
    weights = torch.empty_like(ids, dtype=torch.half)
    mass = torch.empty((rows,2), device=device)
    if mode == "native":
        kernels.distribute[(rows,)](top,w,bounds,cache,report,plan,ids,weights,mass,k,2,rows,True)
    else:
        ledger = torch.zeros((rows,11), device=device, dtype=torch.double)
        scores = torch.zeros((rows,32), device=device)
        shares = torch.empty_like(mass)
        chosen = torch.empty_like(top)
        kernels.choose[(2*rows,)](logits,chosen,bounds,cache,report,plan,ids,weights,mass,
                                  scores,ledger,experts,k,2,rows,True,32,1.,mode=="optional",k)
        torch.testing.assert_close(chosen, top)
        if mode == "required":
            kernels.match[(rows,)](plan,scores,weights,shares,k,2,rows,32,1.)
            mass = shares
        else:
            mass /= mass.sum(-1, keepdim=True)
    actual = torch.zeros_like(logits)
    for node, start, count in ((0,0,2*k),(1,24*rows,k)):
        physical = ids[start:start+count*rows].view(rows, count)
        coefficients = weights[start:start+count*rows].view(rows, count)
        values = coefficients.float()
        if mode != "native":
            values *= mass[:, node:node+1]*scale
        if node:
            logical = physical-8
            assert not (logical == split).any()
        else:
            logical = torch.where(physical == split+1, split, physical)
        assert not values[physical < 0].count_nonzero()
        actual.scatter_add_(1, logical.clamp_min(0), values)
    target = torch.zeros_like(logits)
    target.scatter_(1, top, w.float())
    torch.testing.assert_close(actual, target, atol=1e-5*scale, rtol=.002)


def test_provider_layout_contract():
    from dataclasses import replace
    from moemma.providers import Provider
    from moemma.workers.vulkan import Backend
    from moemma.runtime.expert_spec import ExpertSpec

    model = ExpertSpec(256, 8, 2048, 512, ("layer",), "silu", "softmax", "qwen4", 1024)
    default_provider = Provider()
    assert default_provider.supports(None, None)
    assert not default_provider.supports(model, None)
    vulkan = Backend()
    assert vulkan.supports(model, None)
    assert not vulkan.supports(replace(model, k=7), None)
    assert not vulkan.supports(replace(model, intermediate=576), None)


def test_checkpoint_frequency_order(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from moemma.runtime.expert_spec import ExpertSpec, calibration_path

    monkeypatch.setenv("MOEMMA_CACHE_DIR", str(tmp_path / "cache"))

    names = ("model.layers.2.mlp", "model.layers.10.mlp")
    model = ExpertSpec(32, 4, 2048, 512, names, "silu", "softmax", "qwen4", 1024)
    default = model.frequencies(tmp_path)
    assert default[names[0]] == [1] * 32
    path = calibration_path(tmp_path)
    path.parent.mkdir(parents=True)
    data = {names[1]: [4] * 32}
    save_file({"frequency": torch.tensor(list(data.values()))}, path, metadata={"layers": json.dumps(list(data))})
    with pytest.raises(ValueError, match="layer names"):
        model.frequencies(tmp_path)
    data[names[0]] = list(range(32))
    save_file({"frequency": torch.tensor(list(data.values()))}, path, metadata={"layers": json.dumps(list(data))})
    result = model.frequencies(tmp_path)
    assert tuple(result) == names
    assert result == data

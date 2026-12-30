import os
from fractions import Fraction
from pathlib import Path

import pytest

from moemma.runtime.hierarchy import allocate, parse_workers
from moemma.runtime.placement import ranked_placement
from moemma.runtime.worker_options import topology

pytestmark = pytest.mark.nogpu


def plan_for(text, limits=None):
    tiers = parse_workers(text)
    physical = topology(tiers)
    return allocate(tiers, limits or dict.fromkeys(physical, 512), physical)


@pytest.mark.parametrize("suffix,size", [
    ("12GiB", 12*2**30), ("3.5GB", 3500000000), ("1024MiB", 2**30), ("250MB", 250000000),
])
def test_units(suffix, size):
    spec = parse_workers("Vulkan0:"+suffix)[0][0]
    assert spec.memory == size


@pytest.mark.parametrize("text", [
    "", "ROCm1:0.5,CPU", "CPU:1.0", "CPU,", ",CPU", "(CPU)", "ROCm1 (CPU,Vulkan0)", "((ROCm1,CPU),Vulkan0)",
    "CPU:0", "CPU:-1", "CPU:3TB", "ROCm1:(CPU,Vulkan0)", "CPU,cpu", "Vulkan0,Vulkan00",
    "ROCm1,(CPU,Vulkan0", "ROCm1,(CPU,Vulkan0),", "Vulkan", "ROCm0:1e2",
])
def test_rejects_bad_syntax(text):
    with pytest.raises(ValueError):
        parse_workers(text)


def test_tiers_split_ranks_and_rotate_ties():
    plan = plan_for(" ROCm1:192, Vulkan0:128, ( Vulkan1:48, CPU ) ")
    assert plan.counts == {"ROCm1":192, "Vulkan0":128, "Vulkan1":48, "CPU":144}
    ranks = plan.permutation(0)
    assert sorted(ranks) == list(range(512))
    assert ranks[:320] == list(range(320))
    assert ranks[320:368] == list(range(321, 512, 4))
    plan = plan_for("ROCm1:192,Vulkan0:200,(Vulkan1,CPU)")
    assert plan.permutation(0)[392:452] == list(range(392, 512, 2))
    assert plan.permutation(1)[392:452] == list(range(393, 512, 2))


def test_ratios_and_redistribution():
    text = "ROCm1:256, Vulkan0:76, (Vulkan1:.5,CPU)"
    plan = plan_for(text)
    assert plan.tiers[2][0].ratio == Fraction(1,2)
    assert plan.counts == {"ROCm1":256, "Vulkan0":76, "Vulkan1":60, "CPU":120}
    plan = plan_for(text, {"ROCm1":256, "Vulkan0":128, "Vulkan1":40, "CPU":512})
    assert plan.counts["Vulkan1"] == 40
    assert plan.counts["CPU"] == 140


def test_fills_available_capacity_and_reports_shortfall():
    caps = {"ROCm1":200, "Vulkan0":175, "Vulkan1":32, "CPU":512}
    plan = plan_for("ROCm1,Vulkan0,(Vulkan1,CPU)", caps)
    assert plan.counts["CPU"] == 105
    with pytest.raises(ValueError, match="105 experts"):
        plan_for("ROCm1,Vulkan0,Vulkan1", caps)


def test_frequency_order_is_packed_for_physical_owners():
    plan = plan_for("ROCm1:192, CPU:128, (Vulkan0, Vulkan1)")
    counts = {}
    for i in range(28):
        counts[f"layer.{i}"] = list(range(512))
    with ranked_placement(counts) as baseline:
        pass
    with ranked_placement(counts, plan) as reordered:
        temporary = Path(os.environ["EXL3_MOE_CPU_SPLIT_STATS"])
        assert temporary.is_file()
        for i, (name, row) in enumerate(reordered.items()):
            assert row[:192] == baseline[name][:192]
            assert row[192:320] == baseline[name][192:320]
            assert row[320:416] == baseline[name][320+i%2::2]
            assert sorted(row) == list(range(512))
    assert not temporary.exists()


def test_cli(monkeypatch):
    from examples.chat import parse_args
    from moemma.runtime import worker_memory

    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (64*2**20, 0))
    monkeypatch.setattr(worker_memory, "available", lambda name: 32*2**30)
    spec = "ROCm1:192, Vulkan0:12GiB, (Vulkan1, CPU)"
    args = parse_args(["-m", "local", "--workers", spec])
    assert args.residency == (192,192)
    assert args.worker_plan.counts["Vulkan1"] == 88 and args.cpu_budget == 1
    assert args.peer_names == ["Vulkan0","Vulkan1"]
    assert args.moe_cpu_split == 316
    args = parse_args(["-m", "local", "--nodes", "ROCm1:272,ROCm0"])
    assert args.residency == (272,240) and args.cpu_budget == 0
    args = parse_args(["-m", "local", "--workers", "ROCm1:192,Vulkan1:48,CPU"])
    assert args.peer_names == ["Vulkan1"]
    with pytest.raises(SystemExit):
        parse_args(["-m", "local", "--workers", spec, "--residency","192","128"])


def test_memory_counts_use_tensor_sizes_and_reserve_existing_allocations(tmp_path, monkeypatch):
    import json
    import struct
    from moemma.runtime import worker_memory

    tensors = {}
    for expert in range(512):
        key = f"layer.experts.{expert}.w1.trellis"
        tensors[key] = {"data_offsets": [0, 1000000]}
    tensors["base"] = {"data_offsets": [0, 100]}
    tensors["mtp.layers.0.ffn.experts.0.w1.trellis"] = {"data_offsets": [0, 500]}
    header = json.dumps(tensors)
    encoded = header.encode()
    path = tmp_path / "model-test.safetensors"
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded)
    assert worker_memory.footprint(tmp_path, True) == (1000000, 600)
    monkeypatch.setattr(worker_memory, "available", lambda name: 384*2**20+123456789)
    tiers = parse_workers("Vulkan0:200MB,Vulkan1:50MB")
    limits, slot = worker_memory.capacities(tiers, tmp_path, 4096, False)
    assert slot == 1000000
    assert limits == {"Vulkan0":123, "Vulkan1":50}


def test_replica_slots_and_explicit_cpu_cap(monkeypatch):
    from examples.chat import parse_args
    from moemma.runtime import worker_memory

    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (64*2**20, 0))
    monkeypatch.setattr(worker_memory, "available", lambda name: 32*2**30)
    base = ["-m","local","--haste","0","--workers"]
    opts = parse_args(base + ["ROCm1:192,Vulkan0:128,CPU"])
    assert opts.post_load_auto
    assert opts.worker_plan.counts == {"ROCm1":144,"Vulkan0":128,"CPU":240}
    assert not parse_args(base + ["ROCm1:192,Vulkan0:128,CPU:192"]).post_load_active
    partial = parse_args(base + ["ROCm1:192,Vulkan0:128,CPU:200"])
    assert partial.post_load_slots == 8
    gpu = parse_args(base + ["ROCm1:192,Vulkan0:340"])
    assert gpu.post_load_slots == 20 and gpu.allocations == [("Vulkan0",340,6)]
    opts = parse_args(base + ["ROCm1:192,Vulkan0:128,CPU:192","--dynamic-ratio","0"])
    assert not opts.post_load_active
    assert opts.worker_plan.counts["CPU"] == 192


def test_main_is_separate_from_priority(monkeypatch, capsys):
    from examples.chat import parse_args
    from moemma.runtime import worker_memory
    from moemma.runtime.worker_options import show_workers

    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (64*2**20, 0))
    monkeypatch.setattr(worker_memory, "available", lambda name: 32*2**30)
    opts = parse_args(["-m", "local", "--main", "ROCm0", "--workers", "ROCm1:192,ROCm0:96,CPU"])
    assert opts.worker_plan.physical == ("ROCm0", "ROCm1", "CPU")
    assert opts.residency == (96,192)
    ranks = opts.worker_plan.permutation(0)
    assert ranks[:72] == list(range(192,264))
    assert ranks[72:264] == list(range(192))
    show_workers(opts)
    assert "Main node  ROCm0" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [
    ["--residency", "192", "128"], ["--peer-backend", "vulkan"],
    ["--main", "CPU"], ["--main", "Vulkan0"], ["--main", "ROCm0", "--workers", "Vulkan0,CPU"],
    ["--main", "ROCm1:128", "--workers", "ROCm1:256,ROCm0"],
])
def test_bad_main_or_removed_option(extra):
    from examples.chat import parse_args
    with pytest.raises(SystemExit):
        parse_args(["-m", "local", *extra])


def test_inventory_does_not_need_a_model(monkeypatch, capsys):
    from moemma.runtime import node_inventory

    def free(name):
        if name == "Vulkan1":
            raise ValueError("absent")
        return 8*2**30

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(node_inventory, "available", free)
    with pytest.raises(SystemExit) as exc:
        node_inventory.bootstrap(["--list-nodes"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "ROCm0" in output and "CPU" in output and "Vulkan1" not in output
    assert "8.00 GiB" in output


def test_main_selects_hip_order_before_import(monkeypatch):
    from moemma.runtime.node_inventory import bootstrap

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    bootstrap(["--main=ROCm0:96"])
    assert os.environ["HIP_VISIBLE_DEVICES"] == "0,1"


def test_repeated_main_fails_before_loading(capsys):
    from examples.chat import parse_args

    with pytest.raises(SystemExit):
        parse_args(["-m", "local", "--main", "ROCm1", "--workers", "rocm1, Vulkan0:12GiB, (Vulkan1, CPU)"])
    assert "Remove it from --workers" in capsys.readouterr().err


def test_mtp_reserves_main_workspace_only(monkeypatch):
    from moemma.runtime import worker_memory

    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (64*2**20, 0))
    monkeypatch.setattr(worker_memory, "available", lambda name: 24*2**30)
    tiers = parse_workers("ROCm1,Vulkan0")
    plain, _ = worker_memory.capacities(tiers, "local", 131072, False)
    draft, _ = worker_memory.capacities(tiers, "local", 131072, True)
    assert plain["ROCm1"] - draft["ROCm1"] == 18  # 128 MiB cache and 1 GiB workspace
    assert plain["Vulkan0"] == draft["Vulkan0"]


@pytest.mark.parametrize("workers, override, expected", [
    ("CPU", None, "1"),
    ("(Vulkan0,CPU)", "0", "0"),
    ("Vulkan0", None, None),
    (None, None, "1"),
])
def test_cpu_weight_layout_at_bootstrap(monkeypatch, workers, override, expected):
    from moemma.runtime.node_inventory import bootstrap

    key = "EXL3_MOE_CPU_FRACTIONAL_SWIZZLE"
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv(key, raising=False)
    if override is not None:
        monkeypatch.setenv(key, override)
    argv = ["--main", "ROCm0"]
    if workers:
        argv.extend(("--workers", workers))
    bootstrap(argv)
    assert os.environ.get(key) == expected

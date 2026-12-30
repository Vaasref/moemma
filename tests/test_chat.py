from types import SimpleNamespace

import pytest
import torch

from examples.chat import NemoFormat, Session, parse_args

pytestmark = pytest.mark.nogpu


@pytest.fixture(autouse=True)
def mock_capacity(monkeypatch):
    from moemma.runtime import worker_memory

    monkeypatch.setattr(worker_memory, "footprint", lambda path, mtp: (64*2**20, 0))
    monkeypatch.setattr(worker_memory, "available", lambda name: 32*2**30)


def test_chat_context_defaults_and_overrides():
    args = parse_args(["-m", "local"])
    assert (args.cache_size, args.max_response_tokens) == (131072, 12288)
    args = parse_args(["-m", "local", "-cs", "8192", "-maxr", "2048"])
    assert (args.cache_size, args.max_response_tokens) == (8192, 2048)


def test_chat_settings():
    args = parse_args(["-m", "local", "--daddy", "--main", "ROCm1:128", "--workers", "ROCm0:96,CPU", "--cpu-budget", "2"])
    assert args.mode == "nemo" and args.daddy
    assert args.cpu_budget == 2 and args.moe_cpu_split == 380
    assert args.moe_cpu_pinned_arena


@pytest.mark.parametrize("extra", [["--residency", "0", "32"], ["-mcs", "8"], ["-tp"],
                                   ["--sequential"], ["--frequency-profile", "other"]])
def test_chat_rejects_incompatible_paths(extra):
    with pytest.raises(SystemExit) as exc:
        parse_args(["-m", "local", *extra])
    assert exc.value.code == 2


def test_chat_template_preserves_turns():
    def render(turns, **options):
        values = []
        for t in turns:
            values.append((t['role'], t['content']))
        assert values == [
            ("system", "S"), ("user", "A"), ("assistant", "B"), ("user", "C")
        ]
        assert options == {"add_generation_prompt": True, "reasoning_effort": "high"}
        return torch.tensor([[1, 2]])

    tokenizer = SimpleNamespace(hf_chat_template=render, encode=lambda *a, **k: torch.tensor([[3]]))
    template = NemoFormat("User", "Assistant")
    assert template.format_ids(tokenizer, "S", [("A", "B"), ("C", None)], True, prefix="D") == [1, 2, 3]


def test_new_reply_resets_only_the_ledger():
    session = Session()
    session.ledger = torch.ones(11)
    assert session.prepare_response(2)
    assert session.ledger.sum() == 11
    assert session.prepare_response(1) is None
    assert session.ledger.sum() == 0


def test_direct_reply_preserves_empty_reasoning_block():
    def render(turns, **options):
        assert turns[1] == dict(role="assistant", content="[THINK][/THINK]OK")
        assert options["reasoning_effort"] == "none"
        return torch.tensor([[10]])

    def encode(text, **options):
        assert text == "[THINK][/THINK]Answer"
        assert options == {"add_bos": False, "encode_special_tokens": True}
        return torch.tensor([[11, 12, 13]])

    template = NemoFormat("User", "Assistant")
    template.set_special({"no_think": True})
    ids = template.format_ids(SimpleNamespace(hf_chat_template=render, encode=encode),
                              "", [("A", "OK"), ("B", None)], False, prefix="Answer")
    assert ids == [10, 11, 12, 13]


def test_local_defaults_and_haste():
    args = parse_args(["-m", "local"])
    assert (args.routing, args.haste, args.cpu_budget) == ("local", 1., 0)
    assert args.residency[0] == args.worker_limits[args.main]
    cpu = parse_args(["-m", "local", "--main", "ROCm1", "--workers", "CPU"])
    assert cpu.cpu_budget == 1
    assert parse_args(["-m", "local", "--haste", "0"]).haste == 0
    assert parse_args(["-m", "local", "--routing", "global"]).cpu_budget == 0
    for extra in (["--haste", "-1"], ["--haste", "nan"], ["--haste", "1.1"],
                  ["--routing", "global", "--haste", ".5"]):
        with pytest.raises(SystemExit):
            parse_args(["-m", "local", *extra])


def test_per_device_picks():
    args = parse_args(["-m", "local", "--main", "ROCm1", "--workers", "CPU",
                       "--local-k", "8", "5", "2", "--pp-cpu-budget", "1"])
    assert tuple(args.local_k) == (8, 5, 2)
    assert args.cpu_budget == 2 and args.pp_cpu_budget == 1
    assert parse_args(["-m", "local", "--cpu-budget", "0"]).local_k == (10, 6, 0)
    for extra in (["--local-k", "0", "6", "2"], ["--local-k", "10", "11", "2"],
                  ["--local-k", "8", "5", "-1"], ["--local-k", "8", "5", "1", "--cpu-budget", "2"],
                  ["--routing", "global", "--local-k", "8", "5", "1"]):
        with pytest.raises(SystemExit):
            parse_args(["-m", "local", *extra])


def test_ranked_placement_is_automatic(monkeypatch):
    import os
    from pathlib import Path
    from moemma.runtime.placement import ranked_placement

    key = "EXL3_MOE_CPU_SPLIT_STATS"
    monkeypatch.setenv(key, "unrelated-profile")
    counts = {}
    for i in range(28):
        counts[f"layer.{i}"] = list(range(512))
    with ranked_placement(counts) as order:
        profile = Path(os.environ[key])
        assert profile.is_file()
        assert len(order) == 28
        original = list(range(512))
        reordered = False
        for indices in order.values():
            assert sorted(indices) == original
            reordered |= indices != original
        assert reordered
    assert os.environ[key] == "unrelated-profile"


def test_precision_mode():
    assert parse_args(["-m", "local", "--precision", ".5"]).precision == .5
    for extra in (["--precision", "nan"], ["--precision", "2"], ["--routing", "global", "--precision", "0"]):
        with pytest.raises(SystemExit):
            parse_args(["-m", "local", *extra])


def test_fixed_mtp():
    base = ["-m", "local", "--haste", "0", "--precision", "1", "--mtp"]
    assert parse_args(base).num_draft_tokens == 3
    assert parse_args(base+["-ndt", "7"]).num_draft_tokens == 7
    for extra in (["-ndt", "8"], ["-ndt", "0"], ["--dynamic_draft"], ["--hybrid_draft_tokens", "2"]):
        with pytest.raises(SystemExit):
            parse_args(base+extra)


def test_vulkan_chat():
    assert parse_args(["-m", "local"]).direct_pair
    base = ["-m", "local", "--main", "ROCm1:192", "--workers", "Vulkan0:128,CPU"]
    assert parse_args(base).peer_names == ["Vulkan0"]
    assert parse_args(base+["--mtp", "--haste", "0", "--precision", "1"]).num_draft_tokens == 3
    with pytest.raises(SystemExit):
        parse_args(base+["--routing", "global"])


def test_two_vulkan_workers_with_cpu():
    base = ["-m", "local", "--main", "ROCm1:192", "--workers", "Vulkan0:128,Vulkan1:48,CPU"]
    args = parse_args(base+["--mtp", "--haste", "0", "--precision", "1"])
    assert args.worker_plan.counts["Vulkan1"] == 48 and args.moe_cpu_split == 316
    with pytest.raises(SystemExit):
        parse_args(base + ["--peer-backend", "rocm"])


def test_expert_cache_setting():
    args = ["-m", "local"]
    assert not parse_args(args).expert_cache
    assert parse_args(args+["--expert-cache"]).expert_cache
    with pytest.raises(SystemExit):
        parse_args(args+["--expert-cache","--routing","global"])


def test_post_load_limits():
    args = ["-m", "local", "--post-load", "--main", "ROCm1:192", "--workers", "CPU"]
    opts = parse_args(args)
    assert opts.expert_cache and opts.post_load_mass == .15
    assert opts.post_load_slots == 48 and opts.moe_cpu_split == 316
    for extra in (["--post-load-slots","151"], ["--post-load-slots","0"], ["--post-load-mass","nan"]):
        with pytest.raises(SystemExit):
            parse_args(args+extra)


def test_post_load_accepts_wait_all():
    args = ["-m","local","--post-load","--haste","0","--precision","1"]
    assert parse_args(args).post_load_active
    assert parse_args(args+["--mtp"]).post_load_active
    assert parse_args(args+["--cpu-budget","0"]).post_load_active


def test_auto_post_load_overrides():
    args = ["-m", "local"]
    for extra in (["--haste","0"], ["--haste","0","--precision","1","--mtp"]):
        opts = parse_args(args+extra)
        assert opts.post_load_auto and opts.post_load_active
    for extra in (["--post-load"], ["--post-load-mass",".2"], ["--post-load-slots","8"]):
        opts = parse_args(args+extra)
        assert opts.post_load_active and not opts.post_load_auto
    for extra in (["--haste","0","--no-post-load"], ["--dynamic-ratio","0"], ["--routing","global"]):
        opts = parse_args(args+extra)
        assert not opts.post_load_auto and not opts.post_load_active
    for extra in (["--post-load"], ["--post-load-mass",".2"], ["--post-load-slots","8"]):
        with pytest.raises(SystemExit):
            parse_args(args+["--no-post-load"]+extra)


@pytest.mark.parametrize("on,landed,expected", [(.08,1,True), (.099,1,False), (.12,1,False), (.08,0,False)])
def test_calibration_freezes_decision(on,landed,expected):
    from moemma.runtime.post_load_calibration import PostLoadCalibration
    from moemma.runtime.layer_cache import CachePool
    pool = CachePool()
    trial = PostLoadCalibration(pool, None, 28).tg
    assert not pool.enabled
    for i in range(100):
        if pool.enabled:
            pool.counters["landed"] = landed
        trial.observe(10. if i in (0,5) else (on if pool.enabled else .1))
        if trial.decision is not None:
            break
    assert trial.decision is expected and pool.enabled is expected
    assert len(trial.samples[0]) == 10
    for _ in range(100):
        trial.observe(.01)
    assert trial.decision is expected and pool.enabled is expected


def test_live_timer_separates_modes_and_uninstalls(monkeypatch):
    from moemma.runtime.post_load_calibration import PostLoadCalibration
    from moemma.runtime.layer_cache import CachePool
    streams = SimpleNamespace(prefill_rows=0)
    pool = CachePool()
    job = SimpleNamespace(is_prefill_done=lambda: False, new_tokens=0)
    class Fake:
        active_jobs = [job]
        max_chunk_size = 512
        chunk = 40
        def iterate(self):
            if job.is_prefill_done():
                job.new_tokens += 1
            else:
                streams.prefill_rows += self.chunk*28
            return ["event"]

    fake = Fake()
    trial = PostLoadCalibration(pool, streams, 28)
    clock = iter([0,5,0,2,0,2,0,2,0,5,0,1,0,1] + list(range(60)))
    monkeypatch.setattr("time.perf_counter", lambda: next(clock))
    trial.install(fake)
    assert fake.iterate() == ["event"]
    assert trial.pp.warmup == 1
    fake.chunk = 512
    for _ in range(6):
        if pool.pp_enabled:
            pool.pp_counters["landed"] = 1
        fake.iterate()
    assert trial.pp.decision is True and pool.pp_enabled
    assert trial.tg.warmup == 4 and not pool.enabled
    job.is_prefill_done = lambda: True
    for _ in range(24):
        assert fake.iterate() == ["event"]
    assert trial.tg.decision is False and not pool.enabled
    assert pool.pp_enabled and trial.done
    assert "iterate" not in vars(fake)


def test_explicit_prediction_profile(tmp_path):
    profile = tmp_path / "moemma-routing.safetensors"
    profile.touch()
    args = ["-m", str(tmp_path)]
    assert parse_args(args).post_load_active
    options = parse_args(args+["--no-post-load"])
    assert options.routing_profile is None
    assert not options.post_load_active
    cpu = parse_args(args + ["--main", "ROCm1", "--workers", "CPU", "--cpu-budget", "1"])
    assert cpu.routing_profile is None
    with pytest.raises(SystemExit):
        parse_args(args + ["--routing-profile", str(profile), "--post-load"])


def test_full_residency_selects_gpu_only_routing():
    args = ["-m", "local", "--main", "ROCm1:280", "--workers", "ROCm0:232", "--haste", "0", "--precision", "1"]
    assert not parse_args(args).post_load_active
    args += ["--dynamic-ratio", "0"]
    opts = parse_args(args)
    assert opts.cpu_budget == opts.pp_cpu_budget == 0
    assert opts.local_k == (10, 6, 0)
    assert opts.moe_cpu_split == 228
    assert not opts.post_load_active
    with pytest.raises(SystemExit):
        parse_args(args + ["--cpu-budget", "1"])
    with pytest.raises(SystemExit):
        parse_args(["-m", "local", "--main", "ROCm1:279", "--workers", "ROCm0:232"])


@pytest.mark.parametrize("extra", [
    [], ["--routing", "global"], ["--haste", "0.5", "--precision", "0.5", "--cpu-budget", "0"],
    ["--main", "ROCm1:280", "--workers", "ROCm0:232", "--haste", "0", "--precision", "1", "--dynamic-ratio", "0"],
    ["--post-load", "--local-k", "5", "4", "0"], ["--main", "ROCm1:192", "--workers", "Vulkan0:128,CPU", "--haste", ".2"],
])
def test_mtp_routing_options(extra):
    args = parse_args(["-m", "local", "--mtp", "-ndt", "7"] + extra)
    assert args.num_draft_tokens == 7


def test_mtp_explicit_routing_profile(tmp_path):
    profile = tmp_path / "moemma-routing.safetensors"
    profile.touch()
    args = parse_args(["-m", str(tmp_path), "--mtp", "--haste", ".5", "--routing-profile", str(profile)])
    assert args.routing_profile == profile
    assert args.cpu_budget == 0

@pytest.mark.parametrize("haste", ["0", ".2", ".5", "1"])
def test_dynamic_default(haste):
    args = parse_args(["-m", "local", "--haste", haste, "--main", "ROCm1:240", "--workers", "ROCm0:224,CPU"])
    assert args.post_load_active and args.post_load_slots == 60
    assert args.post_load_auto == (haste == "0")
    assert args.worker_plan.counts == {"ROCm1":180,"ROCm0":224,"CPU":108}
    assert args.allocations == [("ROCm0",224,6),("CPU",108,1)]


def test_dynamic_ratio():
    base = ["-m", "local", "--main", "ROCm1:240", "--workers", "ROCm0:224,CPU"]
    for ratio, slots in [("0",0), ("0.001",1), ("1/3",60), ("0.5",80), ("1",120)]:
        args = parse_args(base + ["--dynamic-ratio",ratio])
        assert args.post_load_slots == slots
        assert args.worker_plan.counts["ROCm1"] + slots == 240
    for extra in (["-1"], ["inf"], ["nan"], ["1/0"], ["0","--post-load"], [".5","--post-load-slots","1"]):
        with pytest.raises(SystemExit):
            parse_args(base + ["--dynamic-ratio"] + extra)


def test_two_bank_late_weight_overrides():
    base = ["-m", "local", "--letterboxes"]
    assert parse_args(base).expert_returns
    aggregate = base + ["--no-expert-returns"]
    assert parse_args(aggregate).late_weight == .125
    with pytest.raises(SystemExit):
        parse_args(aggregate + ["--late-required", ".75"])
    base.append("--expert-returns")
    args = parse_args(base)
    assert args.late_required == args.late_additional == 1.
    args = parse_args(base + ["--late-weight", ".6", "--late-additional", "0"])
    assert (args.late_required, args.late_additional) == (.6, 0.)
    args = parse_args(base + ["--late-required", ".75", "--late-additional", ".125"])
    assert (args.late_required, args.late_additional) == (.75, .125)
    for option in ("--late-required", "--late-additional"):
        for bad in ("nan", "-.1", "1.1"):
            with pytest.raises(SystemExit):
                parse_args(base + [option, bad])

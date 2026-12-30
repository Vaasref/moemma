"""CLI defaults and compatibility checks for the MoEMMA console."""

import argparse
from fractions import Fraction
import os
from pathlib import Path


def dynamic_ratio(value):
    try:
        ratio = Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError("Use a decimal or fraction such as 0.5 or 1/3")
    if ratio < 0:
        raise argparse.ArgumentTypeError("The dynamic ratio must be nonnegative")
    return ratio


def configure_parser(parser):
    parser.description = "MoEMMA chat for EXL3 MoE models on ROCm or CUDA"
    group = parser.add_argument_group("MoEMMA")
    add_worker_options(group)
    add_cache_options(group)
    add_routing_options(group)
    configure_defaults(parser)


def add_worker_options(group):
    group.add_argument("--rank-stats", type=Path, help="Write worker misses by global expert rank to CSV")
    group.add_argument("--decode-timing", type=Path, help="Write 0–3K costs and live decode intervals to JSON")
    group.add_argument("--main", help="Main ROCm or CUDA node, e.g. ROCm0:128 or CUDA0")
    group.add_argument("--list-nodes", action="store_true", help="List supported devices and free memory, then exit")
    group.add_argument("--workers", "--nodes", help="Frequency tiers after --main, e.g. Vulkan0:12GiB,(Vulkan1,CPU)")
    group.add_argument("--letterboxes", action=argparse.BooleanOptionalAction, default=None,
                       help="Reuse late worker results during decode. With --expert-returns, merge two banks at once.")
    group.add_argument("--late-weight", type=float, default=None,
                       help="Mass multiplier for late letterbox replies (0 to 1, default 1 for expert returns, otherwise 0.125)")
    group.add_argument("--late-required", type=float,
                       help="Multiplier for late canonical picks in two-bank decode (defaults to --late-weight)")
    group.add_argument("--late-additional", type=float,
                       help="Multiplier for late alternatives in two-bank decode (defaults to --late-weight)")
    group.add_argument("--show-workers", action="store_true", help="Print worker placement and exit before loading")


def add_cache_options(group):
    group.add_argument("--routing-profile", type=Path,
                       help="Use a GPU routing prediction profile with static placement")
    policy = group.add_mutually_exclusive_group()
    policy.add_argument(
        "--post-load",
        "--expert-cache",
        dest="expert_cache",
        action="store_true",
        help="Always post-load eligible picks, skipping automatic timing",
    )
    policy.add_argument(
        "--no-post-load", action="store_true", help="Use static placement without calibration"
    )
    group.add_argument(
        "--post-load-mass",
        type=float,
        default=None,
        help="Minimum share of the original top-K mass (default 0.15)",
    )
    size = group.add_mutually_exclusive_group()
    size.add_argument(
        "--dynamic-ratio", type=dynamic_ratio,
        help="Dynamic slots divided by static main slots (default 1/3, zero for static placement)",
    )
    size.add_argument(
        "--post-load-slots",
        type=int,
        help="Dynamic slots per layer (exact count instead of a ratio)",
    )


def add_routing_options(group):
    group.add_argument("--routing", choices=("local", "global"), default="local")
    group.add_argument(
        "--precision",
        type=float,
        default=None,
        help="Local prefill and decode weighting, 0 for all available mass and 1 for top-K mass matching",
    )
    group.add_argument(
        "--haste",
        type=float,
        default=1.0,
        help="Target maximum fraction of rank-weighted remote picks missed during decode, 0 waits for all, 1 never waits",
    )
    group.add_argument("--expert-returns", action=argparse.BooleanOptionalAction, default=None,
                       help="Bitmap orders and per-expert returns for local decode and verification")
    picks = group.add_mutually_exclusive_group()
    picks.add_argument(
        "--local-k",
        nargs=3,
        type=int,
        metavar=("MAIN", "PEER", "CPU"),
        help="Minimum picks per enabled device during local decode (defaults to K, min(K, 6), 1)",
    )
    picks.add_argument(
        "--cpu-budget",
        type=int,
        choices=range(11),
        help="Decode CPU minimum for local routing (default 1, zero disables), count for global (default 0)",
    )
    group.add_argument(
        "--pp-cpu-budget",
        type=int,
        choices=range(11),
        help="Enable streamed prefill for the CPU range and cap average CPU picks per token",
    )


def configure_defaults(parser):
    parser.set_defaults(
        mode=None,
        cache_size=131072,
        max_response_tokens=12288,
        chunk_size=512,
        generator_chunk_size=512,
        moe_cpu_pinned_arena=True,
        no_warmup=True,
        ngram_ram=True,
        blora=False,
    )
    for action in parser._actions:
        if action.dest == "cache_size":
            action.help = "Total context size in tokens (default %(default)s)"
        elif action.dest == "max_response_tokens":
            action.help = "Maximum tokens per response (default %(default)s)"


def configure_prediction(parser, args):
    from .runtime import worker_options
    if args.dynamic_ratio == 0:
        args.no_post_load = True
    if getattr(args, "expert_spec", None):
        return
    compatible = (
        args.routing == "local" and args.direct_pair and not getattr(args, "expert_returns", False)
        and not args.dynamic_ratio and not args.expert_cache
        and args.post_load_slots is None and args.post_load_mass is None
        and args.cpu_budget in (None, 0) and args.pp_cpu_budget in (None, 0)
        and (args.local_k is None or args.local_k[2] == 0)
    )
    if args.routing_profile is not None and not compatible:
        parser.error("--routing-profile requires ROCm local GPU-only routing without post-load")
    cpu_placement = worker_options.uses_cpu_budget(args.worker_plan)
    if cpu_placement and args.routing_profile is not None:
        parser.error("--routing-profile requires all experts on the two ROCm GPUs")
    if args.routing_profile is not None:
        if not args.routing_profile.is_file():
            parser.error("Routing profile does not exist")
        args.cpu_budget = args.pp_cpu_budget = 0


def configure_routing(parser, args):
    if getattr(args, "expert_returns", False):
        if args.routing != "local" or args.routing_profile:
            parser.error("--expert-returns requires local routing without prediction profiles")
    if not 0 <= args.haste <= 1 or (args.routing == "global" and args.haste != 1):
        parser.error("--haste must be in [0, 1] and requires local routing")
    if args.precision is not None and (args.routing != "local" or not 0 <= args.precision <= 1):
        parser.error("--precision must be in [0, 1] and requires local routing")
    if args.routing == "local" and args.precision is None:
        args.precision = 0.0
    if args.local_k is not None:
        main_k, peer_k, cpu_k = args.local_k
        if args.routing != "local" or not (1 <= main_k <= 10 and 1 <= peer_k <= 10 and 0 <= cpu_k <= 10):
            parser.error("--local-k requires local routing, GPU counts 1–10 and CPU count 0–10")
        args.cpu_budget = cpu_k
    else:
        local = args.routing == "local"
        if args.cpu_budget is None:
            args.cpu_budget = 1 if local else 0
        model = getattr(args, "expert_spec", None)
        k = model.k if model else 10
        args.local_k = (k, min(6, k) if local else k, args.cpu_budget)
    if args.pp_cpu_budget is not None and os.environ.get("EXL3_MOE_PREFILL_OVERLAP") == "0":
        parser.error("--pp-cpu-budget requires EXL3_MOE_PREFILL_OVERLAP enabled")


def configure_placement(parser, args):
    primary, peer = args.residency
    model = getattr(args, "expert_spec", None)
    minimum = 2 * model.k if model else 42
    total = model.experts if model else 512
    if not (minimum <= primary < total - 4 and 0 <= peer <= total-primary):
        parser.error(f"Placement needs {minimum}–{total-5} main experts and at most {total} total")
    if args.tensor_parallel or args.gpu_split or args.attn_device is not None or args.layer_map:
        parser.error("Use --main and --workers for expert placement. The base model runs on the primary GPU.")
    ratio = args.dynamic_ratio
    custom = args.post_load_mass is not None or args.post_load_slots is not None
    args.expert_cache = args.expert_cache or custom
    if args.expert_cache or ratio:
        if args.no_post_load or args.routing != "local":
            parser.error("Post-load options require local routing with dynamic placement")
    if args.post_load_mass is None:
        args.post_load_mass = 0.15
    if not 0 <= args.post_load_mass <= 1:
        parser.error("--post-load-mass must be in [0,1]")
    args.post_load_active = args.routing == "local" and not args.no_post_load and not args.routing_profile
    args.post_load_auto = args.post_load_active and args.haste == 0 and not args.expert_cache
    if not args.post_load_active:
        args.post_load_slots = 0
        return
    args.exact_slots = args.post_load_slots is not None
    capacity = primary - minimum
    if args.post_load_slots is None:
        if ratio is None:
            args.post_load_slots = min(capacity, primary // 4)
        else:
            args.post_load_slots = max(1, int(primary * (ratio / (1 + ratio))))
    if not capacity and not args.exact_slots:
        args.post_load_active = args.post_load_auto = False
        return
    if not 1 <= args.post_load_slots <= capacity:
        parser.error(f"Dynamic placement needs at least one dynamic slot and {minimum} static main slots. "
                     "Reduce the ratio or use --dynamic-ratio 0.")


def validate_generation(parser, args):
    if args.draft_model_dir or args.ngram_match_min or args.hybrid_draft_tokens:
        parser.error("MoEMMA supports fixed-width MTP only.")
    if args.mtp:
        if args.num_draft_tokens is None:
            args.num_draft_tokens = 3
        if args.dynamic_draft or not 1 <= args.num_draft_tokens <= 7:
            parser.error("--mtp requires a fixed draft count from 1 to 7")
    if args.lora or getattr(args, "blora", False):
        parser.error("The secondary expert weights require the unmodified checkpoint.")


def configure_late_weights(parser, args):
    if args.late_weight is None:
        args.late_weight = 1. if args.expert_returns else .125
    if not 0 <= args.late_weight <= 1:
        parser.error("--late-weight must be between zero and one")
    if args.late_required is not None or args.late_additional is not None:
        if not (args.expert_returns and args.letterboxes):
            parser.error("--late-required and --late-additional require --expert-returns --letterboxes")
    for name in ("late_required", "late_additional"):
        value = getattr(args, name)
        if value is None:
            setattr(args, name, args.late_weight)
        elif not 0 <= value <= 1:
            option = name.replace("_", "-")
            parser.error(f"--{option} must be between zero and one")


def configure_session(parser, args):
    from .runtime import worker_options

    from .runtime.expert_spec import describe
    try:
        model = args.expert_spec = describe(args.model_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.mode is None:
        args.mode = model.prompt if model else "nemo"
    if model:
        if args.routing != "local" or args.routing_profile:
            parser.error("Global routing and prediction traces require the NemoChonk layout")
        if args.local_k and max(args.local_k) > model.k:
            parser.error(f"Local pick minima cannot exceed the model top-{model.k}")
        if (args.cpu_budget or 0) > model.k or (args.pp_cpu_budget or 0) > model.k:
            parser.error(f"CPU budget exceeds model top-{model.k}")
    worker_options.configure_workers(parser, args)
    configure_prediction(parser, args)
    if args.rank_stats and (args.routing != "local" or args.routing_profile):
        parser.error("--rank-stats requires standard local worker routing")
    if args.expert_returns is None:
        args.expert_returns = args.routing == "local" and not args.routing_profile
    if args.decode_timing and not args.expert_returns:
        parser.error("--decode-timing requires bitmap expert returns")
    if args.letterboxes is None:
        args.letterboxes = args.expert_returns
    configure_late_weights(parser, args)
    if args.letterboxes and (args.routing != "local" or args.routing_profile):
        parser.error("--letterboxes requires local routing with standard workers")
    configure_placement(parser, args)
    worker_options.account_replicas(parser, args)
    worker_options.configure_cpu(parser, args)
    configure_routing(parser, args)
    validate_generation(parser, args)
    args.allocations = worker_options.allocations(args)

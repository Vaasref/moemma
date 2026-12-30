"""Allocate stable per-layer buffers and bind the selected routing policy once."""

import os

import torch
from .mass_matching import PLAN_WIDTH
from .opportunistic_kernels import _dispatch, _prepare, _choose, _finish, _publish
from .streams import _bind
from .placement import check_initial_placement


def validate(
    m, stats, cpu_n, peer, onepass, cpu_transfer, local_topk, haste, precision, gpu_k, cache_pool, ledger
):
    if getattr(peer, "best_effort", False) and (not local_topk or haste == 0 or precision is None):
        raise ValueError("Best-effort peers require local routing, positive haste and explicit precision")
    if local_topk and (not onepass or not peer or not peer.signal or cpu_transfer == "pull"):
        raise ValueError("Local routing requires one-pass, a signaling peer and CPU copy or push")
    if precision is not None and (not local_topk or not 0 <= precision <= 1):
        raise ValueError("precision requires local routing and a value in [0,1]")
    if not local_topk and haste != 1:
        raise ValueError("haste requires local routing")
    if len(gpu_k) != 2 or not (1 <= gpu_k[0] <= 10 and 1 <= gpu_k[1] <= 10):
        raise ValueError("Expected two GPU pick counts in [1, 10]")
    if not local_topk and tuple(gpu_k) != (10, 10):
        raise ValueError("Per-device picks require local routing")
    if cache_pool is not None and not local_topk:
        raise ValueError("Expert caching requires local routing")
    direct = cpu_transfer == "mapped"
    if direct and (not local_topk or peer.flag.dtype != torch.long):
        raise ValueError("Mapped slots need local routing with a system-scope peer flag")
    split = m.cpu_split_first
    spares = m._split_spares
    if cache_pool is not None:
        if not onepass or peer is None:
            raise ValueError("Post-loading requires a local peer")
    if not (
        m.router_type == "ds3"
        and m.routing_cfg.n_group == 1
        and m.num_experts == 512
        and m.num_experts_per_tok == 10
        and (spares == 4 or (cache_pool is not None and 1 <= spares - 4 <= (split - 4) // 4))
        and m.expert_size == 768
        and m.bc is not None
        and not m.bc_sh_exp
        and (onepass if stats is None else stats.shape[1] == 16)
        and 0 <= cpu_n <= 10
    ):
        raise ValueError("Expected fixed-placement NemoChonk split")
    if cpu_transfer != "copy":
        if not onepass or not cpu_n or cpu_transfer not in ("pull", "push", "mapped"):
            raise ValueError("CPU transport experiments require one-pass CPU offload")
    if onepass:
        if ledger.numel() != 11 or not 46 <= split < 512:
            raise ValueError("One-pass decode requires an extra count and a supported static split")
        check_initial_placement(m)


def bind_layer(runtime, ledger, stats, reserve, gpu_k, cache_pool):
    m = runtime.layer
    cfg = m.routing_cfg
    dev = m.device
    peer = runtime.peer
    local_topk = runtime.local_topk
    onepass = runtime.onepass
    top = cfg.selected_experts_bsz1
    # DS3 normally allocates this on first decode. A cold chat session binds
    # the Triton launchers before that forward and needs the same stable pointer.
    if cfg.router_logits_f32_bsz1 is None:
        cfg.router_logits_f32_bsz1 = torch.empty((1, m.num_experts), device=dev, dtype=torch.float)
    runtime.defaults = cfg.routing_weights_bsz1
    if local_topk:
        # Align the bound peer packet inputs on a 16-byte boundary.
        routes = torch.empty((1, 44), device=dev, dtype=torch.long)
        coeff = torch.empty_like(routes, dtype=torch.half)
        runtime.ids, runtime.peer_ids, runtime.early_ids = routes[:, :20], routes[:, 24:34], routes[:, 34:]
        runtime.weights, runtime.peer_weights, runtime.cpu_weights = (
            coeff[:, :20],
            coeff[:, 24:34],
            coeff[:, 34:],
        )
        if cache_pool is not None:
            from .layer_cache import LayerCache

            runtime.cache = LayerCache(cache_pool, m, peer.verify_rows)
        replica = runtime.cache or runtime.replica
        plan = replica.plan if replica else torch.empty(PLAN_WIDTH, device=dev)
    elif onepass:
        from .onepass import PairedRows

        runtime.ids = torch.empty((2, 20), device=dev, dtype=torch.long)
        runtime.early_ids = runtime.ids[:1, :10]
        plan = torch.empty(65, device=dev)
        m.bc = PairedRows(m, runtime.ids)
    else:
        runtime.early_ids = torch.empty_like(top)
        runtime.ids = torch.empty((1, 20), device=dev, dtype=torch.long)
        candidates = torch.empty(32, device=dev, dtype=torch.long)
        plan = torch.empty(125, device=dev)
        runtime.original = torch.empty((1, 768), device=dev)
    if not local_topk:
        runtime.weights = torch.empty_like(runtime.ids, dtype=torch.half)
        runtime.peer_ids, runtime.peer_weights, runtime.cpu_weights = top, runtime.defaults, runtime.defaults
    runtime.cpu_out = torch.empty((1, 768), device=dev)
    peer_out = peer.returned if peer else torch.empty_like(runtime.cpu_out)
    cpu_flag = torch.zeros(1, device=dev, dtype=torch.int)
    if peer and peer.signal:
        peer_flag = peer.flag
    else:
        peer_flag = torch.zeros_like(cpu_flag)
    if local_topk:
        bind_local(runtime, ledger, stats, gpu_k, routes, coeff, plan, peer_flag, cpu_flag, peer_out)
    elif onepass:
        bind_pair(runtime, ledger, stats, plan, peer_flag, cpu_flag, peer_out)
    else:
        bind_overlap(runtime, ledger, stats, reserve, candidates, plan, peer_flag, cpu_flag, peer_out)
    runtime.publish_cpu = _bind(_publish, cpu_flag, None)
    runtime.publish_peer = None if peer and peer.signal else _bind(_publish, peer_flag, None)


@torch.inference_mode()
def writes_expert_rows(layer, scratch, rows, width):
    """Only use scratch rows whose sum reproduces the final projection."""
    device = layer.device
    x = torch.ones((rows, layer.expert_size), dtype=torch.half, device=device)
    slots = rows * width
    local = layer.cpu_split_first - layer._split_spares
    ids = torch.arange(slots, device=device)
    ids.remainder_(local)
    ids = ids.view(rows, width)
    weights = torch.ones_like(ids, dtype=torch.half)
    flat = scratch.view(-1, layer.expert_size)
    outputs = flat[:slots]
    outputs.fill_(float("nan"))
    try:
        layer.bc.run_bszN(x, ids, weights, False, False)
        # Cooperative kernels can leave finite split-K products before rotation.
        vectors = outputs.view(rows, width, layer.expert_size)
        reconstructed = vectors.sum(dim=1)
        reduced = layer.experts_cfg.out_bszn[:rows]
        reference = reduced.float()
        delta = torch.linalg.vector_norm(reconstructed - reference, dim=1)
        scale = torch.linalg.vector_norm(reference, dim=1)
        usable = (scale > 0) & (delta <= scale * 0.002)
        return bool(usable.all())
    finally:
        outputs.zero_()


def primary_partials(runtime, rows=None, width=None):
    if not torch.version.hip:
        return None
    if not getattr(runtime, "expert_returns", False) and not (runtime.haste > 0 and runtime.precision):
        return None
    enabled = os.getenv("EXL3_ROCM_MOE_DECODE", "1")
    if enabled.startswith("0"):
        return None
    scratch = getattr(runtime.layer.experts_cfg, "out_d2", None)
    if scratch is None or not scratch.is_contiguous() or scratch.dtype != torch.float:
        return None
    layer = runtime.layer
    if rows is None:
        rows = getattr(runtime, "verify_rows", getattr(runtime.peer, "verify_rows", 1))
    if width is None:
        width = 2 * layer.num_experts_per_tok
    if scratch.shape[-1] != layer.expert_size or scratch.numel() < rows * width * layer.expert_size:
        return None
    if not writes_expert_rows(layer, scratch, rows, width):
        return None
    return scratch


def bind_local(runtime, ledger, stats, gpu_k, routes, coeff, plan, peer_flag, cpu_flag, peer_out):
    from . import local_topk as local

    m = runtime.layer
    cfg = m.routing_cfg
    dev = m.device
    spares = m._split_spares if runtime.cache or runtime.replica else 0
    top = cfg.selected_experts_bsz1
    extra = local.extra_experts(runtime.haste)
    runtime.bias = cfg.e_score_correction_bias
    if runtime.bias is None:
        runtime.bias = torch.zeros(512, device=dev)
    else:
        bias = runtime.bias.float()
        runtime.bias = bias.contiguous()
    logits = cfg.router_logits_f32_bsz1
    if cfg.gate_tensor_t is None:
        cfg.gate_tensor_t = cfg.gate_tensor.T.contiguous()
    runtime.gate, runtime.row = cfg.gate_tensor_t, logits.view(-1)
    runtime.plan = plan
    runtime.rank = _bind(local._global_top, logits, runtime.bias, top, runtime.defaults, 0.0)
    runtime.exact = runtime.wait_all and runtime.precision == 1 and (runtime.cpu_n > 0 or runtime.full_peer)
    runtime.dispatch = _bind(
        local._select,
        logits,
        runtime.bias,
        ledger,
        routes,
        coeff,
        plan,
        runtime.primary,
        runtime.peer_count,
        runtime.cpu_n,
        extra,
        *gpu_k,
        top,
        cfg.routed_scaling_factor if runtime.exact else 0.0,
        spares,
        grid=3,
    )
    runtime.partials = primary_partials(runtime)
    runtime.project = (
        _bind(
            local._projection,
            logits,
            top,
            routes,
            coeff,
            plan,
            float(runtime.precision),
            spares,
            runtime.partials is not None,
        )
        if runtime.precision and not runtime.exact
        else None
    )

    def bind_merge(src, flag, seq):
        args = (
            logits,
            top,
            plan,
            ledger,
            m.experts_cfg.out_bszn,
            peer_out,
            src,
            peer_flag,
            flag,
            None,
            cfg.routed_scaling_factor,
            runtime.primary,
            runtime.peer_count,
        )
        if runtime.partials is not None:
            if stats is None:
                return _bind(local._combine_live, *args, seq, bool(runtime.cache), runtime.partials, float(runtime.precision))
            return _bind(local._combine, *args, stats, seq, 1, bool(spares), runtime.partials, float(runtime.precision))
        if spares or runtime.precision:
            mode = 2 if runtime.exact else int(bool(runtime.precision))
            if stats is not None:
                return _bind(local._merge_impl, *args, stats, seq, mode, bool(spares))
            kernel = local._merge_cached_live if runtime.cache else local._merge_projected_live
            return _bind(kernel, *args, seq, mode)
        if stats is None:
            return _bind(local._merge_live, *args, seq)
        return _bind(local._merge, *args, stats, seq)

    runtime.finish = bind_merge(runtime.cpu_out, cpu_flag, 0)
    if runtime.direct:
        runtime.streams.map_slots(runtime.host, dev)
        runtime.pulls = []
        for slot, src in enumerate(runtime.host.slots):
            done = torch.frombuffer(runtime.streams.done[slot], dtype=torch.long)
            runtime.pulls.append(bind_merge(src["out"], done, None))


def bind_pair(runtime, ledger, stats, plan, peer_flag, cpu_flag, peer_out):
    from .onepass import _batch, _merge, _merge_live

    m = runtime.layer
    cfg = m.routing_cfg
    top = cfg.selected_experts_bsz1
    runtime.dispatch = _bind(
        _batch,
        cfg.router_logits_f32_bsz1,
        top,
        runtime.defaults,
        m._split_map,
        ledger,
        runtime.ids,
        runtime.weights,
        plan,
        runtime.split,
        runtime.peer_count,
        runtime.cpu_n,
    )

    def bind_merge(src):
        if stats is None:
            return _bind(
                _merge_live,
                cfg.router_logits_f32_bsz1,
                top,
                runtime.defaults,
                plan,
                ledger,
                m.experts_cfg.out_bszn,
                peer_out,
                src,
                peer_flag,
                cpu_flag,
                None,
            )
        return _bind(
            _merge,
            cfg.router_logits_f32_bsz1,
            top,
            runtime.defaults,
            plan,
            ledger,
            stats,
            m.experts_cfg.out_bszn,
            peer_out,
            src,
            peer_flag,
            cpu_flag,
            None,
        )

    runtime.finish = bind_merge(runtime.cpu_out)
    if runtime.cpu_transfer == "pull":
        # Use only the registered UVA aliases. All slots are static.
        runtime.pulls = []
        for slot in runtime.host.slots:
            if slot["out_dev"] != slot["out"].data_ptr():
                raise ValueError("Direct CPU pull requires identical mapped addresses")
            runtime.pulls.append(bind_merge(slot["out"]))


def bind_overlap(runtime, ledger, stats, reserve, candidates, plan, peer_flag, cpu_flag, peer_out):
    m = runtime.layer
    cfg = m.routing_cfg
    top = cfg.selected_experts_bsz1
    runtime.fork, runtime.join = torch.cuda.Event(), torch.cuda.Event()
    runtime.dispatch = _bind(
        _dispatch,
        top,
        m._split_map,
        runtime.early_ids,
        runtime.split,
        runtime.split + runtime.peer_count,
        runtime.cpu_n,
    )
    runtime.prepare = _bind(
        _prepare,
        cfg.router_logits_f32_bsz1,
        top,
        m._split_map,
        runtime.early_ids,
        candidates,
        plan,
        runtime.split,
        runtime.peer_count,
    )
    runtime.choose = _bind(
        _choose, plan, candidates, ledger, peer_flag, cpu_flag, None, runtime.ids, runtime.weights, reserve
    )
    runtime.finish = _bind(
        _finish,
        plan,
        ledger,
        stats,
        m.experts_cfg.out_bszn,
        runtime.original,
        peer_out,
        runtime.cpu_out,
        peer_flag,
        cpu_flag,
        None,
        runtime.defaults,
    )

"""Prompt routing, resident worker dispatch and the remaining host budget."""


def stream_threshold(counts, native, budget):
    # All rows for one expert execute together. Keep the least frequent
    # groups on CPU up to the budget, respecting the native threshold.
    tail = 0
    for count in sorted(counts):
        if count >= native:
            break
        tail += count
        if tail > budget:
            return count
    return native


def limit_prefill(host, cpu_k):
    """Install on the shared single-session worker. Return a cleanup callback."""
    native = host.begin_prefill

    def begin(layer_idx, y, selected_experts, routing_weights,
              precomputed_counts=None, defer_compute=True):
        if precomputed_counts is None:
            raise RuntimeError("The prefill CPU budget requires native histogram overlap")
        state = host._ensure_stream_state(y.device)
        previous = state["stream_t"]
        state["stream_t"] = stream_threshold(precomputed_counts[1], previous, cpu_k*y.shape[0])
        try:
            return native(layer_idx, y, selected_experts, routing_weights,
                          precomputed_counts=precomputed_counts, defer_compute=defer_compute)
        finally:
            state["stream_t"] = previous

    def restore():
        host.begin_prefill = native

    host.begin_prefill = begin
    return restore


def prefill_choices(raw, original, primary, haste, precision, scale, local_mask=None):
    """Fixed-width PP on the native streamed executor. Inputs are logical IDs."""
    import torch

    k = original.shape[1]
    native = torch.zeros_like(raw)
    native.scatter_(1, original, raw.gather(1, original))
    native_total = native.sum(1, keepdim=True)
    # Precision only changes weights. Keep the same original picks and
    # substitute candidates at both ends of the slider.
    priority = native
    local = torch.where(priority > 0, priority, raw-1.)
    local = local[:, :primary] if local_mask is None else local.masked_fill(~local_mask, -torch.inf)
    local_ids = local.topk(k).indices
    if haste == 1:
        ids = local_ids
    else:
        # Admit a fraction of each row's normal off-device demand. This is
        # a work limit, since streamed PP cannot discard late partial rows.
        outside = original >= primary if local_mask is None else ~local_mask[original]
        limit = (outside.sum(1, keepdim=True) * (1.-haste) + .5).long()
        if local_mask is None:
            remote, remote_ids = priority[:, primary:].topk(k)
            remote_ids += primary
        else:
            remote_priority = priority.masked_fill(local_mask, -torch.inf)
            remote, remote_ids = remote_priority.topk(k)
        rank = torch.arange(k, device=raw.device)
        remote = remote.masked_fill((rank >= limit) | (remote <= 0), -torch.inf)
        values = torch.cat((local.gather(1, local_ids), remote), 1)
        candidates = torch.cat((local_ids, remote_ids), 1)
        ids = candidates.gather(1, values.topk(k).indices)
    from .mass_matching import matched_weights

    scores = raw.gather(1, ids)
    kept = native.gather(1, ids) > 0
    weights = matched_weights(scores, kept, native_total, precision)
    return ids, (weights*scale).half()


def route_prefill(bsz, cfg, y, bias, primary, haste, precision, local_mask=None, report_plan=None, pp=False, rank_batch=None):
    import torch

    if bsz == 1:
        from exllamav3.ext import exllamav3_ext as ext
        logits = cfg.router_logits_f32_bsz1
        ext.routing_gemv_f32(y.view(-1), cfg.gate_tensor_t, logits.view(-1))
    else:
        if cfg.gate_tensor_f32 is None:
            gate_weights = cfg.gate_tensor.float()
            cfg.gate_tensor_f32 = gate_weights.contiguous()
        y_view = y.view(bsz, -1)
        logits = y_view.float() @ cfg.gate_tensor_f32
    if bias is None and report_plan is None:
        raw = logits.sigmoid()
        original = raw.topk(cfg.num_experts_per_tok).indices
        ids, weights = prefill_choices(raw, original, primary, haste, precision,
                                       cfg.routed_scaling_factor, local_mask)
        if rank_batch is not None:
            rank_batch.record_prompt(original, ids, weights)
        return ids, weights
    if bias is None:
        bias = torch.zeros(logits.shape[-1], dtype=logits.dtype, device=logits.device)
    from .local_topk import _rank_top
    original = torch.empty((bsz, 10), device=y.device, dtype=torch.long)
    exact = haste == 0 and precision == 1
    weights = torch.empty_like(original, dtype=torch.half) if exact else None
    _rank_top[(bsz,)](logits, bias, original, weights, cfg.routed_scaling_factor if exact else 0.,
                      report_plan, primary if report_plan is not None else 0, pp, num_warps=1)
    ids = original
    if not exact:
        ids, weights = prefill_choices(logits.sigmoid(), original, primary, haste, precision,
                                       cfg.routed_scaling_factor, local_mask)
    if rank_batch is not None:
        rank_batch.record_prompt(original, ids, weights)
    return ids, weights


class Prefill:
    """Reserve resident worker ranges, then apply the current main cache map each batch."""

    def __init__(self, runtime, assignments):
        layer = runtime.layer
        self.base = None
        self.workers = []
        covered = runtime.primary
        for start, count, worker in assignments:
            submit = getattr(worker, "prefill", None)
            if submit is None and hasattr(worker, "bind_prefill"):
                submit = worker.bind_prefill(runtime, start, count)
            if submit is None or getattr(worker, "best_effort", False):
                continue
            if self.base is None:
                self.base = layer._split_map.clone()
            self.workers.append(submit)
            self.base[start:start+count] = -1
            covered += count
        self.complete = covered == layer.num_experts

    def issue(self, runtime, y, ids, weights):
        mapping = self.base
        if runtime.cache:
            mapping = runtime.cache.prefill_map(mapping)
        outputs = []
        for submit in self.workers:
            outputs.append(submit(y, ids, weights, mapping))
        partial = pending = None
        if self.complete:
            ids.copy_(mapping[ids])
        else:
            partial, pending = runtime.submit_mapped(y, len(ids), ids, weights, mapping)
        return partial, ("peer_prefill", outputs, pending)

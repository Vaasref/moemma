"""Fixed-placement NemoChonk decode. Helpers never own the decode stream."""

import torch
from .prefill import Prefill
from ..providers.session import PendingRows
from .nodes import should_join
from .workers import bind_nodes
from .bindings import bind_layer, validate
from .opportunistic_kernels import _dispatch, _prepare, _choose, _finish, _publish, _ready
from .streams import Streams, _bind

__all__ = ["Streams", "attach", "_bind", "_dispatch", "_prepare", "_choose", "_finish", "_publish", "_ready"]


def attach(
    m,
    ledger,
    stats,
    streams,
    cpu_n,
    peer=None,
    reserve=False,
    onepass=False,
    cpu_transfer="copy",
    *,
    local_topk=False,
    haste=1.0,
    precision=None,
    issued=None,
    gpu_k=(10, 10),
    cache_pool=None,
    replica=None,
):
    """Haste controls the fraction of layers that can discard late results."""
    validate(
        m, stats, cpu_n, peer, onepass, cpu_transfer, local_topk, haste, precision, gpu_k, cache_pool, ledger
    )
    runtime = LayerRuntime(
        m, streams, cpu_n, peer, onepass, cpu_transfer, local_topk, haste, precision, issued
    )
    if replica is not None and (cache_pool or cpu_n or not local_topk):
        raise ValueError("Peer prediction requires GPU-only local decode without post-loading")
    if peer:
        runtime.bind_prefill([(runtime.primary, peer.count, peer)])
    runtime.replica = replica
    runtime.predictions = []
    bind_layer(runtime, ledger, stats, reserve, gpu_k, cache_pool)
    if getattr(peer, "verify_rows", 1) > 1 and not (local_topk and runtime.exact):
        from .mtp import Verification
        runtime.verification = Verification(runtime, gpu_k)
    runtime.main = bind_nodes(runtime)
    m.routing_fn = runtime.route
    m.cpu_split_submit = runtime.issue
    m.cpu_split_combine = runtime.collect
    return runtime


class LayerRuntime:
    """One layer owns the routing hooks and retains every bound tensor."""

    def __init__(
        self, layer, streams, cpu_n, peer, onepass, cpu_transfer, local_topk, haste, precision, issued
    ):
        self.layer = layer
        self.native_route = layer.routing_fn
        self.native_submit = layer.cpu_split_submit
        self.native_combine = layer.cpu_split_combine
        self.device = layer.device
        self.split = layer.cpu_split_first
        self.primary = self.split - layer._split_spares
        self.host = layer.cpu_host
        self.streams = streams
        self.peer = peer
        self.best_effort = getattr(peer, "best_effort", False)
        self.peer_count = peer.count if peer else 0
        self.gpu_only = False
        self.prefill = None
        self.full_peer = False
        self.cpu_n = cpu_n
        self.onepass = onepass
        self.cpu_transfer = cpu_transfer
        self.direct = cpu_transfer == "mapped"
        self.local_topk = local_topk
        self.haste = haste
        self.wait_all = haste == 0
        self.precision = precision
        self.issued = issued
        self.cache = None
        self.verification = None
        self.borrowed = None
        self.local_prefill_ids = self.verify_ids = None
        self.report_prefill = False
        if local_topk or cpu_transfer != "copy":
            from exllamav3.ext import exllamav3_ext

            self.ext = exllamav3_ext

    def bind_prefill(self, assignments):
        plan = Prefill(self, assignments)
        if plan.workers:
            self.prefill = plan
            self.full_peer = plan.complete

    def mass_buffers(self):
        """Live local routing views. Copy before the next decode step."""
        if hasattr(self, "batch"):
            return self.row, self.batch.top.flatten(), self.batch.mass[0]
        if not self.local_topk:
            raise ValueError("Mass diagnostics require local top-k routing")
        selected = self.layer.routing_cfg.selected_experts_bsz1
        return self.row, selected.flatten(), self.plan[:3]

    def route(self, bsz, cfg, y, params):
        self.report_prefill = False
        self.local_prefill_ids = self.verify_ids = None
        if bsz != 1 or "recurrent_history" not in params or cfg is not self.layer.routing_cfg:
            return self.route_batch(bsz, cfg, y, params)
        if self.local_topk:
            if self.cache:
                self.cache.begin()
            self.ext.routing_gemv_f32(y.view(-1), self.gate, self.row)
            self.rank()
            for prediction in self.predictions:
                prediction.start()
        else:
            self.native_route(bsz, cfg, y, params)
        if self.dispatch is not None:
            self.dispatch()
        if self.local_topk and self.project:
            self.project()
        return self.ids, self.weights

    def route_batch(self, bsz, cfg, y, params):
        if self.direct or getattr(self, "letterboxes", False):
            self.streams.drain_slots()
        verifying = "recurrent_history" in params
        if verifying and self.verification and cfg is self.layer.routing_cfg:
            if bsz != self.verification.rows or bsz > self.layer._bszn_max():
                raise ValueError("Unexpected MTP verification width")
            return self.verification.route(y, cfg)
        if (
            self.precision is not None
            and cfg is self.layer.routing_cfg
            and not params.get("activate_all_experts")
            and (not verifying or self.exact)
        ):
            from .prefill import route_prefill

            self.report_prefill = bool(
                self.cache and not verifying and bsz >= 8 and self.cache.pool.pp_enabled
            )
            if self.cache and (verifying or self.report_prefill):
                self.cache.begin(self.report_prefill)
            mapping = self.cache.prefill_map() if self.cache and not verifying and not self.exact else None
            local_mask = mapping < self.split if mapping is not None else None
            local_only = self.best_effort or (
                self.gpu_only and not self.full_peer and bsz < self.host.stream_min_rows
            )
            result = route_prefill(
                bsz,
                cfg,
                y,
                self.bias,
                self.primary,
                1. if local_only else self.haste,
                self.precision,
                local_mask,
                self.cache.plan if self.cache and (verifying or self.report_prefill) else None,
                self.report_prefill,
                self.batch if not verifying and getattr(self, "rank_stats", None) else None,
            )
            if mapping is not None and (local_only or self.haste == 1):
                result = mapping[result[0]], result[1]
            if verifying:
                if bsz != self.peer.verify_rows or bsz > self.layer._bszn_max():
                    raise ValueError("Verification needs a matching fixed-width peer packet")
                self.streams.verify_rows += bsz
                self.verify_ids = result[0]
            else:
                self.streams.prefill_rows += bsz
                if local_only or self.haste == 1:
                    self.local_prefill_ids = result[0]
            return result
        return self.native_route(bsz, cfg, y, params)

    def issue(self, y, bsz, sel, w):
        if sel is not self.ids:
            return self.issue_batch(y, bsz, sel, w)
        self.layer._split_prefill_gpu_counts = None
        stream = torch.cuda.current_stream(self.device)
        if self.issued is not None:
            self.issued[0] += 1
        epoch = self.main.issue(y, stream)
        if self.onepass:
            return None, ("opportunistic", epoch, stream)
        return self.issue_overlap(y, stream)

    def issue_batch(self, y, bsz, sel, w):
        if self.verification and sel is self.verification.ids:
            return self.verification.issue(y)
        if sel is self.verify_ids and sel is not None:
            self.layer._split_prefill_gpu_counts = None
            self.peer.verify(y, sel, w)
            if self.full_peer:
                return None, ("verify", None)
            handle = self.host.submit_issue_fused(self.layer.cpu_layer_idx, y, sel, w, None, None, self.split)
            if handle is None:
                raise RuntimeError("Verification batch does not fit the CPU worker slot")
            return None, ("verify", handle)
        if self.local_prefill_ids is not None and sel is self.local_prefill_ids:
            # Local-only prefill already has physical IDs.
            self.local_prefill_ids = None
            self.layer._split_prefill_gpu_counts = None
            return None, None
        if self.direct:
            self.streams.drain_slots()
        if self.prefill:
            if not self.local_topk:
                self.streams.prefill_rows += bsz
            self.layer._split_prefill_gpu_counts = None
            return self.prefill.issue(self, y, sel, w)
        if self.cache:
            return self.submit_mapped(y, bsz, sel, w, self.cache.prefill_map())
        return self.native_submit(y, bsz, sel, w)

    def submit_mapped(self, y, bsz, sel, w, mapping):
        original = self.layer._split_map
        self.layer._split_map = mapping
        try:
            return self.native_submit(y, bsz, sel, w)
        finally:
            self.layer._split_map = original

    def issue_overlap(self, y, main):
        if self.streams.trace is not None:
            marks = []
            for _ in range(4):
                marks.append(torch.cuda.Event(enable_timing=True))
            self.streams.trace.append(marks)
        self.fork.record(main)
        self.streams.policy.wait_event(self.fork)
        if self.streams.trace is not None:
            marks[0].record(main)
        self.layer.bc.run_bszN(y, self.early_ids, self.defaults, False)
        if self.streams.trace is not None:
            marks[1].record(main)
            marks[2].record(self.streams.policy)
        self.prepare(stream=self.streams.policy.cuda_stream)
        if self.streams.trace is not None:
            marks[3].record(self.streams.policy)
        self.join.record(self.streams.policy)
        self.original.copy_(self.layer.experts_cfg.out_bszn[:1])
        main.wait_event(self.join)
        self.choose(self.main.epoch)
        return None, ("opportunistic", self.main.epoch, main)

    def collect(self, out, partial, pending, shape, *args, **kwargs):
        if isinstance(pending, tuple) and pending[0] == "mtp":
            return self.verification.collect(out, pending[1])
        if isinstance(pending, tuple) and pending[0] == "verify":
            rows = out.view(-1, 768)
            if pending[1] is not None:
                self.host.submit_collect_fused(pending[1], rows)
            main = torch.cuda.current_stream(self.device)
            main.wait_event(self.peer.done)
            rows.add_(self.peer.verify_out[: rows.shape[0]])
            if self.cache:
                self.cache.finish()
            return out
        if not isinstance(pending, tuple) or pending[0] != "opportunistic":
            outputs = ()
            if isinstance(pending, tuple) and pending[0] == "peer_prefill":
                _, outputs, pending = pending
            if not outputs or pending is not None or partial is not None:
                out = self.native_combine(out, partial, pending, shape, *args, **kwargs)
            for output in outputs:
                if isinstance(output, PendingRows):
                    output = output.collect()
                rows = out.view_as(output)
                rows.add_(output.to(out.device))
            if self.report_prefill:
                self.cache.finish(pp=True)
            return out
        assert out.data_ptr() == self.layer.experts_cfg.out_bszn.data_ptr()
        if self.main.required:
            self.main.join(pending[2])
        if self.borrowed and self.borrowed.ticket is not None:
            self.borrowed.merge(pending[1])
        else:
            self.finish(pending[1])
        if self.cache:
            self.cache.finish()
        return out

"""Bind the same routing and completion contract for decode and draft verification."""
import torch
import triton

from ..providers.protocol import validate_port
from . import partition_kernels as kernels, expert_returns
from .bindings import primary_partials
from .layer_cache import LayerCache
from .local_topk import _global_top
from .mass_matching import PLAN_WIDTH
from .mtp import Verification
from .nodes import Auxiliary, MainNode
from .opportunistic import LayerRuntime
from .placement import check_initial_placement
from .rank_stats import RankedOrder, RankStats
from .wait_policy import WaitFeedback
from .compute_map import decode_capacity, packet_width
from .streams import _bind


class Batch(Verification):
    shared_mapping = True

    def __init__(self, runtime, assignments, rows, ledger, minimum):
        self.runtime = r = runtime
        self.rows = rows
        self.device = r.device
        self.streams = r.streams
        self.cache = r.cache
        self.first = rows > 1 and self.streams.verification_ledger is None
        if self.first:
            self.streams.verification_ledger = self.empty(11, torch.double)
        self.ledger = ledger if rows == 1 else self.streams.verification_ledger
        self.k = getattr(r.layer, "num_experts_per_tok", 10)
        self.experts = getattr(r.layer, "num_experts", 512)
        self.logits = self.empty(self.experts, torch.float)
        self.top = self.empty(self.k, torch.long)
        self.plans = self.empty(PLAN_WIDTH, torch.float)
        if rows == 1 and r.cache:
            self.plans = r.cache.plan[:PLAN_WIDTH].view(1, -1)
        self.out = r.layer.experts_cfg.out_bszn
        self.minimum = minimum
        self.n = 1+len(assignments)
        self.width = triton.next_power_of_2((self.n+1)*10)
        self.scores = self.empty(self.width, torch.float)
        self.mass = self.empty(self.n, torch.float)
        self.shares = self.empty(self.n, torch.float)
        self.ports = []
        self.publishers = []
        self.feedback = None
        if assignments and 0 < r.haste < 1:
            key = (rows, self.k)
            feedback = self.streams.wait_feedback
            if key not in feedback:
                feedback[key] = WaitFeedback(r.haste, r.layer_count, rows, self.k, self.device)
            self.feedback = feedback[key]
            self.index = r.wait_index
        self.limits = None
        self.control = None
        self.views = None
        self.partials = None
        self.main_width = 2 * self.k
        tables = getattr(r.streams, "local_tables", None)
        if tables and assignments and rows == 1 and r.haste > 0 and r.covered and r.primary >= self.k:
            if self.feedback:
                self.control = self.feedback.controller(self.index)
            capacity = decode_capacity(r.layer)
            self.level_widths = []
            for table in tables:
                width = min(capacity, packet_width(max(table), self.k))
                self.level_widths.append(width)
            self.main_width = max(self.main_width, max(self.level_widths))
            self.limits = torch.tensor(tables, dtype=torch.int32, device=self.device)
            self.limits.clamp_max_(capacity)
        self.padding = max(0, self.main_width - 24)
        self.bind_routes(assignments, minimum)
        if self.limits is not None:
            self.configure_widths()
        if self.channels and not getattr(r.layer, "gated", False):
            width = self.main_width if self.limits is not None else self.ids.size(1)
            self.partials = primary_partials(r, rows, width)
            expert_returns.bind(self)
        else:
            self.bind_kernels()

    def bind_routes(self, assignments, minimum):
        r = self.runtime
        rows = self.rows
        layout = [(0, r.primary, minimum+int((1-r.haste)*self.k+.5), 0)]
        owners = torch.full((self.experts,), -1, dtype=torch.int)
        owners[:r.primary] = 0
        size = (24+16*len(assignments))*rows + self.padding
        ids = torch.empty(size, dtype=torch.long, device=r.device)
        weights = torch.empty_like(ids, dtype=torch.half)
        self.routes, self.coeff = ids, weights
        self.channels = ()
        self.banks = getattr(r, "return_banks", None) if rows == 1 else None
        self.order = None
        if getattr(r, "expert_returns", False) and assignments:
            canonical = torch.empty_like(weights, dtype=torch.float)
            additional = torch.empty_like(canonical)
            self.channels = (canonical, additional)
            from .bitmap import Order
            self.order = Order(self, assignments)
        ranks, replies = self.bind_stats(assignments)
        main_k = self.main_width
        self.ids = ids[:main_k*rows].view(rows, main_k)
        self.weights = weights[:main_k*rows].view(rows, main_k)
        if (r.exact or r.haste == 1 or self.channels) and rows == 1:
            self.ids = self.ids[:, :self.k]
            self.weights = self.weights[:, :self.k]
        for i, (spec, worker) in enumerate(assignments):
            port = self.bind_port(i, spec, worker, ranks, replies)
            self.ports.append(port)
            if not self.order and port.publish:
                self.publishers.append(port.publish)
            stop = spec.start+spec.count
            owners[spec.start:stop] = i+1
            layout.append((spec.start, stop, spec.minimum, port.shift))
        if self.order:
            self.order.bind(self)
        self.owners = owners.to(r.device)
        if r.exact:
            self.layout = ()
            self.bounds = torch.tensor(layout, device=r.device, dtype=torch.int32)
        else:
            self.layout = tuple(layout)
            self.bounds = self.owners

    def bind_stats(self, assignments):
        self.prompt_counts = None
        self.packet = self.routes
        self.rank_io = ()
        stats = getattr(self.runtime, "rank_stats", None)
        if not stats or not assignments:
            return None, None
        ranks, replies, counts = stats.allocate(self, assignments)
        self.packet = (self.routes, ranks)
        coefficients = self.coeff[self.padding:]
        if counts is None:
            self.rank_io = (ranks, coefficients, self.feedback.bind(self.index))
        else:
            self.rank_io = (ranks, replies, counts, coefficients)
            if self.feedback:
                self.rank_io += (self.feedback.bind(self.index),)
        return ranks, replies

    def bind_port(self, index, spec, worker, ranks, replies):
        r = self.runtime
        if self.order:
            return self.order.add(spec, worker, r)
        start = (24 + 16 * index) * self.rows + self.padding
        end = start + self.k * self.rows
        picks = self.routes[start:end].view(self.rows, self.k)
        coeff = self.coeff[start:end].view(self.rows, self.k)
        exchange = self.rows == 1 and getattr(r, "letterboxes", False)
        if exchange:
            from .letterboxes import bind
            port = bind(self.streams.lanes, spec, worker, r, picks, coeff, self.mass[:, index + 1])
        else:
            port = worker.bind(spec, r, picks, coeff)
        width = getattr(r.layer, "expert_size", 768)
        validate_port(spec, port, self.routes.device, self.rows, width, exchange, bool(self.rank_io))
        if ranks is not None:
            port.order = RankedOrder(picks, coeff, ranks[index])
        else:
            return port
        if replies is not None:
            port.returned_ranks = replies[index]
        callback = getattr(port.worker, "bind_order", None)
        if callback is not None:
            callback(port.order)
        return port

    def record_prompt(self, original, selected, weights):
        from .rank_stats import prompt_counts
        if self.prompt_counts is None:
            return
        cache = self.cache.plan if self.cache else None
        prompt_counts[(len(original),)](original.contiguous(), selected.contiguous(), weights.contiguous(),
                                        self.owners, cache, self.prompt_counts, self.k, num_warps=1)

    def configure_widths(self):
        self.views = []
        for width in self.level_widths:
            ids = self.routes[:width]
            weights = self.coeff[:width]
            self.views.append((ids.view(1, width), weights.view(1, width)))
        self.views.append((self.ids, self.weights))
        self.ids, self.weights = self.views[0]

    def optional_routes(self, selector):
        if not self.control:
            return selector(False)
        routes = []
        for level in range(len(self.level_widths)):
            routes.append(selector(False, level))

        def run():
            routes[self.control.action]()

        return run

    def timing(self, wait, level):
        if wait or self.limits is None:
            return self.ledger
        return self.ledger, self.limits[level]

    def main_request(self, level):
        if self.limits is None:
            return self.minimum
        return self.level_widths[level]

    def bind_selector(self, mapping, report, scale, projection, optional=(), wait=False, level=0):
        r = self.runtime
        return _bind(kernels.select, self.logits, r.bias, self.top, self.timing(wait, level), self.layout, self.bounds,
                     mapping, report, self.plans, self.packet, self.coeff, self.scores, self.mass,
                     self.n, self.rows, self.width, self.cache is not None, scale if r.exact else 0.,
                     projection, optional, self.main_width, grid=self.n*self.rows, warps=4 if optional else 1)

    def bind_required(self, mapping, report, scale, projection):
        r = self.runtime
        cached = self.cache is not None
        self.rank = _bind(_global_top, self.logits, r.bias, self.top, self.top, 0., grid=self.rows)
        if r.exact:
            compact = _bind(kernels.exact_route, self.logits, r.bias, self.top, self.bounds, mapping,
                            self.packet, self.coeff, self.mass, self.n, self.rows, cached, scale,
                            grid=self.rows)
            rank = self.rank
            if not cached:
                self.rank = compact
                return None

        full = self.bind_selector(mapping, report, scale, projection)
        if not r.exact:
            return full

        # Active eviction tracking needs the full local candidate list.
        pool = self.cache.pool

        def select():
            if pool.enabled:
                rank()
                full()
            else:
                compact()

        self.rank = select
        return None

    def bind_kernels(self):
        r = self.runtime
        cached = self.cache is not None
        mapping = self.cache.plan if cached else self.plans
        report = self.cache.pool.bind_reports(self.cache, self.rows) if cached else self.plans
        scale = r.layer.routing_cfg.routed_scaling_factor
        self.sum_on_join = r.exact and self.can_sum_on_join()
        if self.sum_on_join:
            pool = self.cache.pool if cached else None
            for port in self.ports:
                port.bind_sum(self.out[:self.rows], pool)
        if r.haste < 1:
            self.bind_matching(mapping, report, scale)
        if r.haste > 0:
            self.bind_optional(mapping, report, scale)

    def bind_matching(self, mapping, report, scale):
        r = self.runtime
        p = float(r.precision)
        deferred = r.partials is not None
        projection = int(bool(p and not r.exact))
        if p == 1 and deferred and r.covered:
            projection = 2
        self.select = self.bind_required(mapping, report, scale, projection)
        self.pack = None
        if projection == 1:
            self.pack = _bind(kernels.project, self.logits, self.top, self.coeff, self.scores,
                              self.shares, self.n, self.rows, self.width, p, deferred, grid=self.rows)
        self.finish = self.bind_merge(mapping, report, scale, p, deferred, False)

    def should_wait(self):
        main = self.runtime.main
        if self.feedback:
            main.next_required = self.feedback.decide(self.index)
            if self.control and self.views:
                self.ids, self.weights = self.views[self.control.action]
                self.runtime.ids, self.runtime.weights = self.ids, self.weights
        return main.next_required

    def bind_optional(self, mapping, report, scale):
        r = self.runtime
        policy = (self.minimum, float(r.precision))
        fast = self.bind_selector(mapping, report, scale, 0, policy)
        combine = self.bind_merge(mapping, report, scale, 0., False, True)
        if r.haste == 1:
            self.rank, self.finish = fast, combine
        else:
            rank, select, pack, finish = self.rank, self.select, self.pack, self.finish

            def schedule():
                if self.should_wait():
                    rank()
                    select()
                    if pack:
                        pack()
                    self.finish = finish
                else:
                    fast()
                    self.finish = combine

            self.rank = schedule
        self.select = self.pack = None

    def bind_merge(self, mapping, report, scale, p, deferred, bounded):
        r = self.runtime
        outputs, flags, tickets = [], [], []
        for port in self.ports:
            if bounded and port.mailbox is not None:
                tickets.append((kernels.merge.arg_names.index("flags"), len(flags), port.mailbox))
            outputs.append(port.output)
            flags.append(port.flag)
        kernel = kernels.merge
        shape = ()
        gated = getattr(r.layer, "gated", False)
        if gated or self.rank_io:
            kernel = kernels.merge_rows
            shape = (r.layer.expert_size, self.k, gated, self.rank_io)
        return _bind(kernel, self.logits, self.top, self.plans, mapping, report, self.ledger,
                     self.mass, self.shares, self.scores,
                     tuple(outputs), tuple(flags),
                     self.owners, self.out, r.partials if deferred else self.out, None,
                     scale, self.n, triton.next_power_of_2(self.n), self.width,
                     p, deferred, r.exact, self.cache is not None, self.rows, bounded, *shape, grid=self.rows,
                     warps=4 if deferred else 1, tickets=tickets)

    def can_sum_on_join(self):
        if self.rank_io:
            return False
        for port in self.ports:
            if port.publish or not getattr(port, "bind_sum", None):
                return False
        return bool(self.ports)

    def merge(self, epoch):
        if self.sum_on_join and (not self.cache or not self.cache.pool.enabled):
            return
        for publish in self.publishers:
            publish(epoch)
        self.finish(epoch)


def attach(layer, ledger, streams, workers, args, rows, pool, *, verification_factory=None):
    check_initial_placement(layer)
    runtime_type = LayerRuntime
    batch_type = Batch
    if getattr(args, "expert_spec", None):
        from .softmax import SoftmaxRuntime, SoftmaxBatch
        runtime_type = SoftmaxRuntime
        batch_type = SoftmaxBatch
    r = runtime_type(layer, streams, args.cpu_budget, None, True, "copy", True,
                     args.haste, args.precision, None)
    boxes = getattr(args, "letterboxes", False)
    r.expert_returns = getattr(args, "expert_returns", False)
    r.letterboxes = boxes and not r.expert_returns
    r.return_banks = None
    if boxes and r.expert_returns:
        from .bitmap import RollingBanks
        if streams.return_banks is None:
            streams.return_banks = RollingBanks(r.device)
        r.return_banks = streams.return_banks
    r.rank_stats = getattr(streams, "rank_stats", None)
    if 0 < args.haste < 1:
        r.layer_count = len(workers.indices)
        r.wait_index = workers.indices[layer.key]
        if r.rank_stats is None:
            r.rank_stats = RankStats(None)
    r.has_direct_worker = getattr(workers, "has_direct_worker", False)
    r.late_weight = getattr(args, "late_weight", .125)
    if r.return_banks:
        r.late_required = getattr(args, "late_required", r.late_weight)
        r.late_additional = getattr(args, "late_additional", r.late_weight)
    r.predictions = []
    r.replica = None
    r.verify_rows = rows
    fixed = getattr(workers, "primary", r.primary)
    if pool:
        r.cache = LayerCache(pool, layer, rows, fixed)
    cfg = layer.routing_cfg
    if cfg.gate_tensor_t is None:
        cfg.gate_tensor_t = cfg.gate_tensor.T.contiguous()
    r.gate = cfg.gate_tensor_t
    r.bias = cfg.e_score_correction_bias
    if r.bias is None:
        r.bias = torch.zeros(layer.num_experts, device=r.device)
    else:
        bias = r.bias.float()
        r.bias = bias.contiguous()
    assignments = workers.layer(layer)
    if fixed > r.primary:
        # Keep the loader's CPU offset and promote the unused cache prefix permanently.
        layer._split_map[r.primary:fixed] = torch.arange(r.primary, fixed, device=r.device)
        r.primary = fixed
    ranges = []
    covered = r.primary
    for spec, worker in assignments:
        covered += spec.count
        ranges.append((spec.start, spec.count, worker))
        source = getattr(worker, "expert_sources", None)
        if r.cache and source:
            r.cache.sources.append((spec, source))
    r.covered = covered == layer.num_experts
    bitmap_prompt = r.expert_returns and assignments and r.covered and getattr(args, "pp_cpu_budget", None) is None
    if not bitmap_prompt:
        r.bind_prefill(ranges)
    r.exact = r.wait_all and r.precision == 1 and r.covered
    r.partials = primary_partials(r) if batch_type is Batch and not r.expert_returns else None
    if r.expert_returns:
        r.depth = len(workers.indices)
        r.index = workers.indices[layer.key]
        r.priority = workers.priority(layer.key, layer.num_experts)
        for spec, worker in assignments:
            if not getattr(worker, "bind_experts", None):
                raise ValueError(f"{spec.device.name} lacks per-expert returns")
    minimum = args.local_k[0]
    batch = batch_type(r, assignments, 1, ledger, minimum)
    r.batch = batch
    r.ids, r.weights = batch.ids, batch.weights
    r.row, r.plan = batch.logits.view(-1), batch.plans[0]
    r.rank, r.dispatch, r.project, r.finish = batch.rank, batch.select, batch.pack, batch.merge
    if rows > 1:
        make_verification = verification_factory or batch_type
        r.verification = make_verification(r, assignments, rows, ledger, minimum)
    nodes = []
    if not batch.order:
        for i, port in enumerate(batch.ports):
            verify = r.verification.ports[i].worker if r.verification else None
            nodes.append(Auxiliary(port.worker, verify))
    r.main = MainNode(layer.cpu_layer_idx, args.haste, nodes, adaptive=batch.feedback is not None)
    if batch.order:
        r.main.decode_order = batch.order
        if bitmap_prompt:
            from .bitmap_prefill import Prompt
            r.prefill = Prompt(batch)
            r.full_peer = True
        if r.verification:
            r.main.verify_order = getattr(r.verification, "order", None)
    layer.routing_fn = r.route
    layer.cpu_split_submit = r.issue
    layer.cpu_split_combine = r.collect
    return r

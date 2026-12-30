"""Manage the dynamic expert slots of each main layer."""
from collections import Counter, deque

import torch
from .mass_matching import PLAN_WIDTH
from .replica_sizing import STAGING_SLOTS


class Timeouts:
    """One visit per decode step, independent of sequence rollback."""

    def __init__(self, first, slots):
        self.ids = list(range(first, first+slots))
        self.idle = [0]*slots

    def visit(self, used, requests, busy=(), limit=None):
        for slot, expert in enumerate(self.ids):
            self.idle[slot] = 0 if expert in used else self.idle[slot]+1
        if not requests:
            return []
        victims = []
        for slot, expert in enumerate(self.ids):
            if slot not in busy and expert not in used:
                victims.append(slot)
        victims.sort(key=self.idle.__getitem__, reverse=True)
        # Reserve each victim at most once per batch.
        demand = Counter()
        for expert in requests:
            if expert not in self.ids:
                demand[expert] += 1
        replacements = []
        for slot, (expert, _) in zip(victims[:limit], demand.most_common()):
            replacements.append((slot, self.ids[slot], expert))
        return replacements


class ReportGroup:
    """Consecutive layers share a pinned copy, with separate buffers per decode width."""

    capacity = 7

    def __init__(self, rows, device, width=20):
        self.layers = []
        self.free = ([], [])
        self.device_cache = None
        self.rows = rows
        self.picks = width * rows
        self.buffer = torch.empty((self.capacity, (width + 10)*rows), device=device, dtype=torch.int16)

    def bind(self, layer):
        self.layers.append(layer)
        return self.buffer[len(self.layers)-1]

    def finish(self, layer):
        if self.layers[-1] is layer:
            if self.device_cache:
                self.device_cache.submit(self.rows)
                return
            layer.pool.enqueue(self, self.buffer[:len(self.layers)], False, self.picks)

    def visit(self, reports, postload, pp, primary_count):
        for layer, report in zip(self.layers, reports, strict=True):
            layer.visit(report, postload, pp, primary_count)


class CachePool:
    """Poll small pinned reports while subsequent layers run. No host wait in decode."""

    def __init__(self, threshold=.15, *, admit_nonlocal=False):
        if not 0 <= threshold <= 1:
            raise ValueError("Post-load mass must be in [0, 1]")
        self.enabled = True
        self.pp_enabled = False
        self.pp_counters = Counter()
        self.threshold = threshold
        self.admit_nonlocal = admit_nonlocal
        self.queue = deque()
        from .expert_transfer import mode
        self.transfer_mode = mode()
        self.transfers = {}
        self.devices = []
        self.reader = None
        self.groups = {}
        self.counters = Counter()

    def bind_reports(self, layer, rows, width=20):
        width = max(20, width)
        group = self.groups.get(rows)
        if group is None or len(group.layers) == group.capacity or group.picks != width * rows:
            group = ReportGroup(rows, layer.layer.device, width)
            self.groups[rows] = group
        layer.reports[rows] = group
        return group.bind(layer)

    def enqueue(self, owner, source, pp, primary_count):
        free = owner.free[pp]
        if free and free[-1][1].shape == source.shape:
            event, report = free.pop()
        else:
            event = torch.cuda.Event()
            report = torch.empty_like(source, device="cpu", pin_memory=True)
        report.copy_(source, non_blocking=True)
        event.record()
        self.queue.append((owner, event, report, pp, primary_count))

    def poll(self, postload=True):
        while self.queue and self.queue[0][1].query():
            layer, event, report, pp, primary_count = self.queue.popleft()
            enabled = self.pp_enabled if pp else self.enabled
            layer.visit(report.tolist(), postload and enabled, pp, primary_count)
            layer.free[pp].append((event, report))

    def from_checkpoint(self, cache, expert, slot):
        if self.reader is None:
            from .checkpoint_transfer import CheckpointQueue
            self.reader = CheckpointQueue()
        return self.reader.submit(cache, expert, slot)

    def drain(self):
        if self.reader is not None:
            self.reader.drain()
            self.reader = None
        for worker in self.devices:
            worker.drain()
        # Only for teardown and benchmark boundaries.
        if self.queue:
            self.queue[-1][1].synchronize()
            self.poll(postload=False)


class LayerCache:
    reports = None
    background = None

    def __init__(self, pool, layer, rows=1, fixed=None):
        from exllamav3.modules.block_sparse_mlp_cpu import _split_slot_linears
        self.pool, self.layer = pool, layer
        self.reports = {}
        self.host_first = layer.cpu_split_first - layer._split_spares
        self.first = self.host_first if fixed is None else fixed
        slots = layer.cpu_split_first - self.first
        self.host = layer.cpu_host
        self.index = layer.cpu_layer_idx
        self.stream = self.host.promo_stream(layer.device)
        slot_linears = []
        for s in range(slots):
            slot_linears.append(_split_slot_linears(layer, self.first + s))
        self.slots = slot_linears
        # The loader already loaded the complete frequency-ranked GPU
        # prefix. Only the last four physical slots are transfer staging.
        active = slots - STAGING_SLOTS
        if not layer._split_seeded or active <= 0:
            raise ValueError("Post-loading needs a ranked prefix and four staging slots")
        self.policy = Timeouts(self.first, active)
        self.physical = list(range(active))
        self.staging = list(range(active, slots))
        self.filling = {}
        self.sources = []
        self.free = ([], [])
        # 0:41 routing plan, 41 threshold, 64:576 logical ID -> slot,
        # 576:596 primary logical picks, 596 onward original top-ten reports, one per row.
        self.plan = torch.full((max(PLAN_WIDTH, 596+10*max(8, rows)),), -1., device=layer.device, dtype=torch.float)
        self.plan[41].fill_(pool.threshold)
        self.plan[64+self.first:64+self.first+active] = torch.arange(active, device=layer.device)
        self.batch_report = torch.empty(30*rows, device=layer.device)
        self.report = (self.plan[576:596+10*rows], self.plan[576:676])
        self.unbacked = set()
        for expert in range(self.host_first, getattr(layer, "num_experts", 512)):
            if not self.host.promote_ready(self.index, expert - self.host_first):
                self.unbacked.add(expert)

        from .cache_updates import bind_promotion
        self.promotion = None
        if self.unbacked:
            self.checkpoint = layer._split_saved_lists_ref()
        else:
            self.promotion = bind_promotion(self)

    def prefill_map(self, base=None):
        if base is None:
            base = self.layer._split_map
        slots = self.plan[64:64+getattr(self.layer, "num_experts", 512)].long()
        return torch.where(slots >= 0, self.first+slots, base)

    def begin(self, pp=False):
        if not (self.pool.pp_enabled if pp else self.pool.enabled):
            return
        if self.background:
            self.background.begin()
        self.pool.poll()
        if not self.filling:
            return
        for slot, (event, old, expert, dest, counts) in list(self.filling.items()):
            if event.query():
                # Both writes precede the next dispatch on the routing stream.
                if self.promotion:
                    self.promotion.publish(old, expert, dest)
                else:
                    self.plan[64+old].fill_(-1)
                    self.plan[64+expert].fill_(dest)
                self.staging.append(self.physical[slot])
                self.physical[slot] = dest
                self.policy.ids[slot] = expert
                self.policy.idle[slot] = 0
                del self.filling[slot]
                counts["landed"] += 1
                counts["evictions"] += 1

    def finish_batch(self, plans):
        if not self.pool.enabled:
            return
        rows = len(plans)
        if self.reports:
            self.reports[rows].finish(self)
            return
        picks = self.batch_report[:20*rows]
        requests = self.batch_report[20*rows:]
        picks = picks.view(rows, 20)
        picks.copy_(plans[:, 576:596])
        requests = requests.view(rows, 10)
        requests.copy_(plans[:, 596:606])
        self.finish(batch=True)

    def finish(self, pp=False, batch=False):
        if not (self.pool.pp_enabled if pp else self.pool.enabled):
            return
        if not pp and self.reports:
            self.reports[1].finish(self)
            return
        source = self.batch_report if batch else self.report[pp]
        primary_count = source.numel()*2//3 if batch else 20
        self.pool.enqueue(self, source, pp, primary_count)

    def visit(self, report, postload=True, pp=False, primary_count=20):
        counts = self.pool.pp_counters if pp else self.pool.counters
        counts["visits"] += 1
        used, requests = set(), []
        for i, value in enumerate(report):
            code = value if self.reports and not pp else int(value)
            if code < 0:
                continue
            if i < primary_count:
                if not pp:
                    used.add(code)
                continue
            counts["remote_top"] += 1
            if 512 <= code < 1024:
                used.add(code-512)
                counts["hits"] += 1
            elif code >= 2048:
                counts["heavy_on_time"] += 1
                if self.pool.admit_nonlocal:
                    requests.append(code-2048)
                    counts["requests"] += 1
            elif code >= 1024:
                counts["missing"] += 1
                if code < 1536:
                    requests.append(code-1024)
                    counts["requests"] += 1
        demand = []
        if requests and postload and self.staging:
            pending = set()
            for entry in self.filling.values():
                pending.add(entry[2])
            for expert in requests:
                if expert not in pending:
                    demand.append(expert)
        changes = self.policy.visit(used, demand, self.filling, len(self.staging))
        if not changes:
            return
        # A staging slot may have been retired on a previous visit. Order
        # the transfer stream after its last possible reader, never vice versa.
        self.stream.wait_stream(torch.cuda.current_stream(self.layer.device))
        for slot, old, expert in changes:
            dest = self.staging.pop()
            if self.promotion:
                event = self.promotion.submit(expert-self.host_first, dest)
            elif expert in self.unbacked:
                event = self.pool.from_checkpoint(self, expert, dest)
                counts["checkpoint_reads"] += 1
            else:
                event = self.host.promote_expert(self.index, expert-self.host_first, self.slots[dest])
            self.filling[slot] = (event, old, expert, dest, counts)
            counts["fills"] += 1

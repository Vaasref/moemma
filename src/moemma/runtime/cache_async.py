"""One in-flight copy batch per group, with publication on the routing stream."""
import torch
import triton

from . import cache_kernels as kernels
from .cache_updates import UnsupportedLayout
from .expert_transfer import configure
from .streams import _bind


COUNTERS = ("visits", "remote_top", "hits", "missing", "heavy_on_time", "requests", "fills", "landed")


class DeviceCache:
    def __init__(self, layers):
        first = layers[0]
        self.pool = first.pool
        self.device = first.plan.device
        self.stream = first.stream
        self.ready = torch.cuda.Event()
        self.finished = torch.cuda.Event()
        self.busy = False
        self.selectors = {}
        self.layers = layers
        self.depth = len(layers)
        largest = 0
        for layer in layers:
            largest = max(largest, len(layer.physical))
        self.width = triton.next_power_of_2(largest)
        self.stats = torch.zeros((self.depth, 8), device=self.device, dtype=torch.long)
        self.jobs = self.empty(16)
        self.idle = self.empty(self.width)
        self.ids = self.empty(self.width)
        self.physical = self.empty(self.width)
        self.bind_tables()
        for rows, group in first.reports.items():
            self.bind_selector(rows, group)

    def empty(self, size):
        return torch.zeros((self.depth, size), device=self.device, dtype=torch.int32)

    def bind_tables(self):
        config, plans, staging, sources, targets = [], [], [], [], []
        src, dst = 0, 0
        for index, layer in enumerate(self.layers):
            count = len(layer.physical)
            config.append((count, src-layer.host_first, dst))
            plans.append(layer.plan.data_ptr())
            staging.append(layer.staging[::-1])
            self.ids[index, :count] = torch.arange(layer.first, layer.first+count, device=self.device)
            self.physical[index, :count] = torch.arange(count, device=self.device)
            promotion = layer.promotion
            mapped = promotion.mapped_sources(layer)
            if getattr(layer, "sources", None):
                configure(layer, mapped)
            sources.append(mapped)
            targets.append(promotion.destinations)
            src += len(promotion.addresses)
            dst += len(layer.slots)
        self.config = torch.tensor(config, device=self.device, dtype=torch.int32)
        self.staging = torch.tensor(staging, device=self.device, dtype=torch.int32)
        pointers = torch.tensor(plans, device=self.device, dtype=torch.long)
        self.publish = _bind(kernels.publish, pointers, self.config, self.ids, self.idle, self.physical,
                             self.staging, self.jobs, self.stats, self.width, grid=self.depth)
        parts = tuple(self.layers[0].promotion.parts)
        tiles = 8
        self.copy = _bind(kernels.transfer, torch.cat(sources), torch.cat(targets), self.jobs,
                          parts, tiles, 512, grid=self.depth*tiles, warps=4)

    def bind_selector(self, rows, group):
        picks = triton.next_power_of_2(10*rows)
        select = _bind(kernels.choose, group.buffer, self.config, self.ids, self.idle, self.staging,
                       self.jobs, self.stats, rows, self.width, picks, group.picks // rows,
                       grid=self.depth, warps=4)
        self.selectors[rows] = select

    def begin(self):
        if self.busy and self.finished.query():
            self.publish()
            self.busy = False

    def submit(self, rows):
        if self.busy:
            self.pool.counters["skipped_visits"] += self.depth
            return
        # Selection snapshots the report before the next forward can overwrite it.
        self.selectors[rows]()
        self.ready.record()
        self.stream.wait_event(self.ready)
        self.copy(stream=self.stream.cuda_stream)
        self.finished.record(self.stream)
        self.busy = True

    @torch.inference_mode()
    def drain(self):
        if self.busy:
            self.finished.synchronize()
            self.begin()
        values = self.stats.sum(0)
        for key, value in zip(COUNTERS, values.tolist(), strict=True):
            self.pool.counters[key] += value
        self.pool.counters["evictions"] = self.pool.counters["landed"]
        self.stats.zero_()


def prepare(pool, layers):
    bind_groups(pool, layers)
    for cache in layers:
        group = cache.reports.get(1)
        if group and group.device_cache:
            continue
        if getattr(cache, "sources", None):
            configure(cache)


def bind_groups(pool, layers):
    if pool.devices or pool.admit_nonlocal or pool.pp_enabled:
        return
    for cache in layers:
        group = cache.reports.get(1)
        if not group or group.layers[0] is not cache:
            continue
        if not compatible(group.layers):
            continue
        try:
            worker = DeviceCache(group.layers)
        except UnsupportedLayout:
            continue
        pool.devices.append(worker)
        cache.background = worker
        for report in cache.reports.values():
            report.device_cache = worker


def compatible(layers):
    first = layers[0]
    for layer in layers:
        if not layer.promotion or layer.promotion.parts != first.promotion.parts:
            return False
        if layer.stream != first.stream:
            return False
        for report in layer.reports.values():
            if report.layers != layers:
                return False
    return True

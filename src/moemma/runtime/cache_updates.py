"""Repack one staged CPU expert and copy its side tensors on the promotion stream."""
import torch
import triton
import triton.language as tl

from .streams import _bind


@triton.jit
def _packed_index(i, TK: tl.constexpr, TN: tl.constexpr, SIZE: tl.constexpr,
                  GROUP: tl.constexpr, PLANAR: tl.constexpr):
    tile = i // SIZE
    k = tile // TN
    n = tile % TN
    band = (n // GROUP * TK + k) * GROUP + n % GROUP
    h = i % SIZE
    if PLANAR:
        if SIZE % 16 == 8:
            h = h ^ 1
            h = 8 * (h % (SIZE // 8)) + h // (SIZE // 8)
        else:
            word = h // 2
            h = 16 * (word % (SIZE // 16)) + 2 * (word // (SIZE // 16)) + h % 2
    return band * SIZE + h


@triton.jit
def _restore(sources, targets, expert, slot, parts: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for part in tl.static_range(len(parts)):
        first, stop, size, tk, tn, width, group, planar = parts[part]
        if (pid >= first) & (pid < stop):
            i = (pid - first) * BLOCK + tl.arange(0, BLOCK)
            src = tl.load(sources + expert * len(parts) + part)
            dst = tl.load(targets + slot * len(parts) + part)
            j = i
            if group:
                j = _packed_index(i, tk, tn, width, group, planar)
            x = tl.load(src.to(tl.pointer_type(tl.int16)) + j, i < size, 0)
            tl.store(dst.to(tl.pointer_type(tl.int16)) + i, x, i < size)


@triton.jit
def _publish(plan, old, mapping):
    expert = mapping % 512
    destination = mapping // 512
    tl.store(plan + 64 + old, -1.)
    tl.store(plan + 64 + expert, destination.to(tl.float32))


class UnsupportedLayout(Exception):
    """Use the host's general promotion path for this layer."""


def bind_promotion(cache):
    if not cache.plan.is_cuda or cache.stream is None or not hasattr(cache.host, "_promo_state"):
        return None
    try:
        return Promotion(cache)
    except UnsupportedLayout:
        return None


class Promotion:
    """Static copy descriptors. Only the source and spare slot vary during decode."""

    def __init__(self, cache):
        from exllamav3.ext import exllamav3_ext as ext
        self.copy = ext.cuda_memcpy_async
        self.stream = cache.stream
        self.device = cache.layer.device
        self.blocks = 0
        self.parts = []
        self.offsets = {}
        self.projections = {}
        self.weights = {}
        self.direct = set()
        self.peer_launch = None
        self.sources = []
        self.targets = []
        self.addresses = []
        host = cache.host
        index = cache.index
        spec = host.specs[index]
        self.size = spec["expert_bytes"]
        state = host._promo_state(self.device)
        self.raw = state["raw"].data_ptr()
        for chunk, offset in host.layer_blocks[index]:
            self.addresses.append(host.arena_views[chunk].data_ptr() + offset)
        layout, _ = host._stream_layout(spec)
        aux = host.aux[index]
        for _, name, linear, offset, size in host._promo_parts(index, cache.slots[0]):
            projection = ("g", "u", "d").index(name)
            linears = []
            for slot in cache.slots:
                linears.append(slot[projection])
            self.projections[name] = len(self.parts)
            self.add_weights(linears, offset, size, layout[projection])
            for attr in ("suh", "svh", "bias"):
                self.add_aux(linears, attr, aux.get(f"{attr}_{name}"))
        sources = self.table(self.sources)
        targets = self.table(self.targets)
        self.destinations = targets
        self.origins = sources
        self.launch = _bind(_restore, sources, targets, None, None, tuple(self.parts), 512,
                            grid=self.blocks, warps=4)
        self.commit = _bind(_publish, cache.plan, None, None)
        self.events = []
        for slot in cache.slots:
            self.events.append(torch.cuda.Event())
        del self.sources, self.targets

    def add_weights(self, linears, offset, size, layout):
        group, planar = layout
        weights = linears[0].trellis
        if not weights.is_contiguous() or weights.nbytes != size:
            raise UnsupportedLayout
        native = weights.view(torch.int16)
        if native.ndim != 3 or offset + size > self.size:
            raise UnsupportedLayout
        tk, tn, width = native.shape
        if group and (tn % group or width % 8):
            raise UnsupportedLayout
        if planar and width % 16 and group != 2:
            raise UnsupportedLayout
        targets = []
        for linear in linears:
            targets.append(linear.trellis)
        self.weights[len(self.parts)] = targets
        self.offsets[len(self.parts)] = offset
        raw = [self.raw + offset] * len(self.addresses)
        self.add(raw, targets, tk, tn, width, group, planar)

    def add_aux(self, linears, attr, values):
        reference = getattr(linears[0], attr, None)
        if values is None or reference is None:
            return
        sources = []
        for tensor in values:
            if tensor is None or tensor.device != self.device or not tensor.is_contiguous():
                raise UnsupportedLayout
            if tensor.dtype != reference.dtype or tensor.shape != reference.shape:
                raise UnsupportedLayout
            sources.append(tensor.data_ptr())
        targets = []
        for linear in linears:
            targets.append(getattr(linear, attr, None))
        self.add(sources, targets)

    def table(self, columns):
        rows = list(zip(*columns, strict=True))
        return torch.tensor(rows, device=self.device, dtype=torch.long)

    def add(self, sources, targets, tk=1, tn=1, width=1, group=0, planar=0):
        size = targets[0].nbytes
        if size % 2 or len(sources) != len(self.addresses):
            raise UnsupportedLayout
        pointers = []
        for target in targets:
            if target is None or target.dtype != targets[0].dtype or target.shape != targets[0].shape:
                raise UnsupportedLayout
            if target.nbytes != size or not target.is_contiguous() or target.device != self.device:
                raise UnsupportedLayout
            pointers.append(target.data_ptr())
        self.sources.append(sources)
        self.targets.append(pointers)
        start = self.blocks
        self.blocks += triton.cdiv(size // 2, 512)
        self.parts.append((start, self.blocks, size // 2, tk, tn, width, group, planar))

    def mapped_sources(self, cache):
        from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer
        host = cache.host
        bases = {}
        pointers = []
        for chunk, offset in host.layer_blocks[cache.index]:
            if chunk not in bases:
                address = host.arena_views[chunk].data_ptr()
                try:
                    bases[chunk] = cuda_host_get_device_pointer(address)
                except RuntimeError as error:
                    raise UnsupportedLayout("Arena has no GPU mapping") from error
                if not bases[chunk]:
                    raise UnsupportedLayout("Arena has no GPU mapping")
            pointers.append(bases[chunk] + offset)
        mapped = self.origins.clone()
        base = torch.tensor(pointers, device=self.device, dtype=torch.long)
        for column, offset in self.offsets.items():
            mapped[:, column] = base + offset
        return mapped

    def enable_direct(self, start, end, table):
        from .expert_transfer import native_launcher
        if self.peer_launch is None:
            self.peer_sources = self.origins.clone()
            self.peer_launch = native_launcher(self, self.peer_sources)
        self.peer_sources[start:end] = table
        self.direct.update(range(start, end))

    def stage(self, expert, slot, stream):
        self.copy(self.raw, self.addresses[expert], self.size, 1)
        self.launch(expert, stream, slot)

    def submit(self, expert, slot):
        with torch.cuda.stream(self.stream):
            if expert in self.direct:
                self.peer_launch(expert, self.stream.cuda_stream, slot)
            else:
                self.stage(expert, slot, self.stream.cuda_stream)
            event = self.events[slot]
            event.record(self.stream)
            return event

    def publish(self, old, expert, destination):
        self.commit(old, seq=destination * 512 + expert)

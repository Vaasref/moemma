"""One-way ROCm peer reads into the four reserved primary expert slots."""
import torch
from .mass_matching import PLAN_WIDTH
import triton
import triton.language as tl

from .streams import _bind
from .local_topk import _rank_top
from .opportunistic_kernels import _publish


@triton.jit
def _land(plan, request, first: tl.constexpr, early: tl.constexpr):
    ready = tl.atomic_xchg(request+7, 0, sem="acq_rel", scope="gpu")
    src = tl.load(request)
    if (ready != 0) & (src >= 0):
        slot = tl.load(request+1)
        old = tl.load(request+2+(slot+1)%4)
        tl.store(plan+64+old, -1., old >= 0)
        tl.store(plan+64+first+src, slot.to(tl.float32))
        tl.store(request+2+slot, first+src)
        tl.store(request+1, (slot+1)%4)
        tl.store(request+6, tl.load(request+6)+1)
        if early:
            tl.store(request+8, tl.load(request+8)+1)
            tl.store(plan+42, (first+src).to(tl.float32))


@triton.jit
def _rank_and_land(logits, bias, top, weights, plan, request, first: tl.constexpr):
    _rank_top(logits, bias, top, weights, 0., None, 0)
    tl.store(plan+42, -1.)
    _land(plan, request, first, True)


@triton.jit
def _predict(near, far, votes, plan, request, first: tl.constexpr, minimum: tl.constexpr):
    _land(plan, request, first, False)
    i = tl.arange(0, 32)
    a = tl.load(near+i, i < 10, 0)
    b = tl.load(far+i-10, (i >= 10) & (i < 20), 0)
    expert = tl.load(votes + tl.where(i < 10, a, b+512), i < 20, -1)
    count = tl.sum((expert[:, None] == expert[None, :]).to(tl.int32), 1)
    best = tl.max(tl.where(expert >= 0, count*32+31-i, -1), 0)
    pick = tl.max(tl.where(i == 31-best%32, expert, -1), 0)
    uncached = tl.load(plan + 64 + pick, pick >= first, 0.) < 0
    send = (best >= minimum*32) & uncached
    tl.store(request, tl.where(send, pick-first, -1))


@triton.jit
def _predict_batch(near, far, votes, plan, request, first: tl.constexpr,
                   minimum: tl.constexpr, rows: tl.constexpr):
    # One staging slot per layer. Count votes within a row, then prefer earlier drafts on ties.
    _land(plan, request, first, False)
    i = tl.arange(0, 256)
    row = i//32
    j = i%32
    a = tl.load(near+row*10+j, (row < rows) & (j < 10), 0)
    b = tl.load(far+row*10+j-10, (row < rows) & (j >= 10) & (j < 20), 0)
    expert = tl.load(votes+tl.where(j < 10, a, b+512), (row < rows) & (j < 20), -1)
    count = tl.full((256,), 0, tl.int32)
    for k in tl.static_range(20):
        other = tl.gather(expert, row*32+k, axis=0)
        count += (expert == other).to(tl.int32)
    remote = tl.load(plan+64+expert, expert >= first, 0.) < 0
    best = tl.max(tl.where(remote, count*256+255-i, -1), 0)
    pick = tl.max(tl.where(i == 255-best%256, expert, -1), 0)
    tl.store(request, tl.where(best >= minimum*256, pick-first, -1))


@triton.jit
def _copy(request, source, dest, sizes, block: tl.constexpr):
    src = tl.load(request)
    if src >= 0:
        slot = tl.load(request+1)
        tile = tl.program_id(0)
        for part in tl.static_range(6):
            size = tl.load(sizes+part)
            a = tl.load(source + src*6 + part)
            b = tl.load(dest + slot*6 + part)
            for pos in range(tile*block, size, tl.num_programs(0)*block):
                j = pos + tl.arange(0, block)
                values = tl.load(a.to(tl.pointer_type(tl.int32))+j, j < size, 0)
                tl.store(b.to(tl.pointer_type(tl.int32))+j, values, j < size)


def destinations(layer, first):
    from exllamav3.modules.block_sparse_mlp_cpu import _split_slot_linears

    rows = []
    for index in range(first, first+4):
        _, up, down = _split_slot_linears(layer, index)
        rows.append((up.trellis, up.suh, up.svh, down.trellis, down.suh, down.svh))
    return rows


def bind_copy(layer, peer, request):
    rows = destinations(layer, peer.first)
    source, dest = [], []
    sizes = []
    block = 1024
    for part, tensor in zip(peer.storage, rows[0], strict=True):
        if not part.is_contiguous() or part[0].nbytes != tensor.nbytes or tensor.nbytes % 4:
            raise ValueError("Incompatible peer projection layout")
        sizes.append(tensor.nbytes // 4)
    for row in rows:
        for tensor, size in zip(row, sizes, strict=True):
            if not tensor.is_contiguous() or tensor.nbytes != size*4:
                raise ValueError("Invalid spare slot layout")
            dest.append(tensor.data_ptr())
    for i in range(peer.count):
        for part in peer.storage:
            source.append(part.data_ptr() + i*part.stride(0)*part.element_size())
    dev = layer.device
    return _bind(_copy, request, torch.tensor(source, device=dev), torch.tensor(dest, device=dev),
                 torch.tensor(sizes, device=dev), block, grid=48)


class Replica:
    def __init__(self, layer, peer, choice, stream):
        if layer._split_spares != 4 or peer.first != layer.cpu_split_first-4:
            raise ValueError("Prediction requires four dedicated staging slots")
        self.choice = choice
        self.peer_count = peer.count
        self.stream = stream
        self.plan = torch.full((PLAN_WIDTH,), -1., device=layer.device)
        self.plan[41] = 0.15
        # Source, staging slot, four slot owners, landings, ready flag, timely landings.
        self.request = torch.tensor([-1, 0, -1, -1, -1, -1, 0, 0, 0], device=layer.device, dtype=torch.int32)
        self.copy = bind_copy(layer, peer, self.request)
        self.publish = _bind(_publish, self.request[7:], 1)
        self.ready = torch.cuda.Event()
        self.done = torch.cuda.Event()
        self.pending = False
        self.busy = 0

    def connect(self, runtimes):
        target = self.choice.target
        runtime = runtimes[target]
        cfg = runtime.layer.routing_cfg
        runtime.rank = _bind(_rank_and_land, cfg.router_logits_f32_bsz1, runtime.bias,
                             cfg.selected_experts_bsz1, runtime.defaults, self.plan, self.request, runtime.primary)
        rows = self.choice.votes.copy()
        source = target-1
        if self.choice.policy == "far":
            rows[0] = -1
            source -= 1
        elif self.choice.policy == "near":
            rows[1] = -1
        near = runtimes[target-1].layer.routing_cfg.selected_experts_bsz1
        far = runtimes[max(0, target-2)].layer.routing_cfg.selected_experts_bsz1
        if self.choice.policy == "far":
            near = far
        votes = torch.tensor(rows, device=self.plan.device)
        self.predict = _bind(_predict, near, far, votes, self.plan, self.request,
                             runtimes[target].primary, self.choice.minimum)
        if runtime.verification:
            self.accept = _bind(_land, self.plan, self.request, runtime.primary, True)
            near_batch = runtimes[target-1].verification.top
            far_batch = runtimes[max(0, target-2)].verification.top
            if self.choice.policy == "far":
                near_batch = far_batch
            self.predict_batch = _bind(_predict_batch, near_batch, far_batch, votes, self.plan,
                                       self.request, runtime.primary, self.choice.minimum, runtime.verification.rows)
        runtimes[source].predictions.append(self)

    def start(self, batch=False):
        if self.pending and not self.done.query():
            self.busy += 1
            return
        if batch:
            self.predict_batch()
        else:
            self.predict()
        self.ready.record()
        self.stream.wait_event(self.ready)
        self.copy(stream=self.stream.cuda_stream)
        self.publish(stream=self.stream.cuda_stream)
        self.done.record(self.stream)
        self.pending = True


def bind_replicas(layers, peers, choices, stream):
    replicas = {}
    for choice in choices:
        t = choice.target
        replicas[t] = Replica(layers[t], peers[t], choice, stream)
    return replicas

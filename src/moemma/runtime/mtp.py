"""Fixed-width verification with separate expert buffers and debt per row."""
import torch
from .mass_matching import PLAN_WIDTH

from . import local_topk, mtp_kernels
from .opportunistic_kernels import _publish
from .streams import _bind


class Verification:
    shared_mapping = False

    def __init__(self, runtime, gpu_k):
        self.runtime = runtime
        m = runtime.layer
        peer = runtime.peer
        rows = self.rows = peer.verify_rows
        self.device = m.device
        self.streams = runtime.streams
        self.first = self.streams.verification_ledger is None
        if self.first:
            self.streams.verification_ledger = self.empty(11, torch.double)
        self.ledger = self.streams.verification_ledger
        self.logits = self.empty(512, torch.float)
        self.top = self.empty(10, torch.long)
        self.defaults = self.empty(10, torch.half)
        self.plans = self.empty(PLAN_WIDTH, torch.float)
        self.cpu_out = self.empty(768, torch.float)
        self.cpu_flag = torch.zeros(1, device=m.device, dtype=torch.int)
        self.publish = _bind(_publish, self.cpu_flag, None)
        self.out = m.experts_cfg.out_bszn
        self.cache = runtime.cache or runtime.replica
        self.spares = m._split_spares if self.cache else 0
        self.bias = runtime.bias if runtime.local_topk else m.routing_cfg.e_score_correction_bias
        if self.bias is None:
            self.bias = torch.zeros(512, device=m.device)
        self.scale = m.routing_cfg.routed_scaling_factor
        self.rank = _bind(local_topk._global_top, self.logits, self.bias, self.top,
                          self.defaults, 0. if runtime.local_topk else self.scale, grid=rows)
        if runtime.local_topk:
            self.bind_local(gpu_k)
        else:
            self.bind_global()

    def empty(self, width, dtype):
        return torch.empty((self.rows, width), device=self.device, dtype=dtype)

    def bind_local(self, gpu_k):
        r = self.runtime
        self.routes = self.empty(44, torch.long)
        self.coeff = self.empty(44, torch.half)
        ids = self.empty(40, torch.long)
        weights = self.empty(40, torch.half)
        self.ids, self.peer_ids, self.cpu_ids = self.planes(ids)
        self.weights, self.peer_weights, self.cpu_weights = self.planes(weights)
        extra = local_topk.extra_experts(r.haste)
        self.select = _bind(mtp_kernels.select, self.logits, self.bias, self.ledger, self.routes,
                            self.coeff, self.plans, self.top, r.primary, r.peer_count, r.cpu_n,
                            extra, *gpu_k, self.spares, grid=self.rows*3)
        partials = getattr(r, "partials", None)
        deferred = partials is not None
        self.pack = _bind(mtp_kernels.pack, self.logits, self.top, self.routes, self.coeff,
                          self.plans, ids, weights, r.precision or 0., self.spares, deferred, grid=self.rows)
        self.merge = _bind(mtp_kernels.merge, self.logits, self.top, self.plans, self.ledger,
                           self.out, r.peer.verify_out, self.cpu_out, r.peer.flag, self.cpu_flag,
                           None, self.scale, r.primary, r.peer_count, int(bool(r.precision)),
                           bool(r.cache), partials if deferred else self.out,
                           r.precision if deferred else 0., grid=self.rows)

    def planes(self, buf):
        flat = buf.view(-1, 10)
        primary, peer, cpu = flat.split((2*self.rows, self.rows, self.rows))
        return primary.view(self.rows, 20), peer, cpu

    def bind_global(self):
        r = self.runtime
        ids = self.empty(40, torch.long)
        weights = self.empty(40, torch.half)
        self.ids = ids.view(-1, 20)
        self.weights = weights.view(-1, 20)
        r.layer.bc.bind_verification(self.ids, self.rows)
        self.peer_ids = self.empty(10, torch.long)
        self.peer_weights = self.defaults
        self.cpu_ids = self.empty(10, torch.long)
        self.cpu_weights = self.defaults
        self.select = _bind(mtp_kernels.global_select, self.logits, self.top, self.defaults,
                            r.layer._split_map, self.ledger, self.ids, self.weights, self.plans,
                            r.split, r.peer_count, r.cpu_n, grid=self.rows)
        self.merge = _bind(mtp_kernels.global_merge, self.logits, self.top, self.defaults,
                           self.plans, self.ledger, self.out, r.peer.verify_out, self.cpu_out,
                           r.peer.flag, self.cpu_flag, None, grid=self.rows)
        self.compact = self.empty(768, torch.float)

    def route(self, y, cfg):
        r = self.runtime
        if self.first:
            self.ledger.zero_()
        if r.cache:
            r.cache.begin()
        if cfg.gate_tensor_f32 is None:
            gate = cfg.gate_tensor.float()
            cfg.gate_tensor_f32 = gate.contiguous()
        inputs = y.view(self.rows, -1)
        torch.mm(inputs.float(), cfg.gate_tensor_f32, out=self.logits)
        self.rank()
        if r.replica:
            r.replica.accept()
        for prediction in r.predictions:
            prediction.start(batch=True)
        if self.cache and not self.shared_mapping:
            self.plans[:, 41:576].copy_(self.cache.plan[41:576])
        if self.select is not None:
            self.select()
        if r.local_topk:
            if self.pack is not None:
                self.pack()
        else:
            self.peer_ids.copy_(self.top)
            self.cpu_ids.copy_(self.ids[::2, :10])
        self.streams.verify_rows += self.rows
        return self.ids, self.weights

    def issue(self, y):
        r = self.runtime
        r.layer._split_prefill_gpu_counts = None
        stream = torch.cuda.current_stream(self.device)
        epoch = r.main.issue(y, stream, verifying=True)
        return None, ("mtp", epoch)

    def collect(self, out, epoch):
        r = self.runtime
        if r.main.required:
            r.main.join(torch.cuda.current_stream(self.device))
        self.merge(epoch)
        if r.cache:
            r.cache.finish_batch(self.plans)
        if not r.local_topk:
            self.compact.copy_(self.out[:2*self.rows:2])
            self.out[:self.rows].copy_(self.compact)
        return out

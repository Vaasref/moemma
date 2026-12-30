"""Resident ROCm expert execution for prompt, decode and verification rows."""
from copy import copy
from contextlib import contextmanager
import os

import torch

from ...providers.direct import check_host_plane
from exllamav3.ext import exllamav3_ext as ext

from ...runtime.worker_packet import _send, _send_verify, _packet, _packet_arguments, host_projection, send_rows, send_prefill


@contextmanager
def peer_constructor(gated):
    # RDNA setup uses torch.cat on the secondary, which may lack PyTorch kernels
    # even with a multi-target EXL3 build. Use the fused cooperative executor.
    key = "EXL3_ROCM_MOE_DECODE"
    if not gated:
        yield
        return
    previous = os.environ.get(key)
    os.environ[key] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key)
        else:
            os.environ[key] = previous


class PeerExperts:
    """Mirror an interval of worker weights once, then exchange activation rows only."""

    def __init__(self, m, transport, count=192, weighted=False, direct=False, verify_rows=1, start=0, device=1, previous=None):
        self.dev = dev = torch.device("cuda", device)
        self.count = count
        self.weighted = weighted
        first = m.cpu_split_first + start
        self.width = m.expert_size
        self.k = m.num_experts_per_tok
        self.gated = m.gated
        activation = "silu" if m.gated else "clamped_relu2"
        if m.activation_fn != activation or not 0 < count <= m.num_experts-first+m._split_spares:
            raise ValueError(f"Unsupported ROCm interval or activation at {m.key}")
        if not 1 <= verify_rows <= 8 or (verify_rows > 1 and not (weighted and direct)):
            raise ValueError("Verification needs a direct weighted peer with at most eight rows")
        self.spares = m._split_spares
        self.verify_rows = verify_rows
        self.first = first - m._split_spares
        h, inter, rows = m.expert_size, m.intermediate_size_padded, self.k*verify_rows
        self.prefill_rows = verify_rows
        if direct and weighted:
            self.prefill_rows = min(8, m._bszn_cap())
            rows = max(rows, self.k * self.prefill_rows)
        self.storage = []

        def alloc(*shape, dtype=torch.half):
            return torch.empty(shape,device=dev,dtype=dtype)

        added = count
        if previous is not None:
            added -= previous.count
            if added <= 0 or self.first + added != previous.first:
                raise ValueError("Expected a contiguous prefix of new experts")
            self.storage.extend(previous.storage)

        tables = []
        self.trellis = {}

        def table(t, index):
            self.storage.append(t)
            pointers = []
            for row in t:
                pointers.append(row.data_ptr())
            if previous is not None:
                for row in previous.storage[index]:
                    pointers.append(row.data_ptr())
            tables.append(pointers)
            return torch.tensor(pointers, device=dev, dtype=torch.long)

        def projection(key, i, example, multi):
            t, u, v = host_projection(m, added, key, i, example, start)
            offset = 3 * (i - int(not m.gated))
            matrix = table(t.to(dev), offset)
            self.trellis[key] = (t[0].nbytes, tables[offset])
            return (matrix, table(u.to(dev), offset+1),
                    table(v.to(dev), offset+2), multi.K, multi.mcg, multi.mul1)

        if m.gated:
            gate = projection("g", 0, m.gates[0].inner, m.multi_gate)
        up = projection("u",1,m.ups[0].inner,m.multi_up)
        if not m.gated:
            gate = up
        down = projection("d",2,m.downs[0].inner,m.multi_down)
        combined = up[:3]
        if m.gated:
            combined = []
            for part in range(3):
                pairs = list(zip(tables[part], tables[3+part], strict=True))
                combined.append(torch.tensor(pairs, device=dev, dtype=torch.long))
        yh = alloc(2*rows,h)
        gu = alloc(2*rows,1,inter)
        act = alloc(rows,1,inter)
        out = alloc(rows,1,h,dtype=torch.float)
        self.expert_rows = out
        self.result = alloc(rows,h,dtype=torch.float)
        # Stage constants on the host to avoid a device fill on mixed GPU architectures.
        host_counters = torch.zeros(4096, dtype=torch.int)
        ctr = host_counters.to(dev)
        # Only the fused decode entry point is used here. Projection tables
        # reference self.storage. This block only runs routed experts.
        dummy = alloc(1)
        # For a fixed native route the helper sees logical IDs directly.
        if weighted:
            from ...runtime.placement import check_initial_placement
            check_initial_placement(m)
            first -= m._split_spares
        act_limit = m.act_limit
        # BC infers gating from this list. The fused run_bszN uses only the peer pointer tables.
        gate_marker = [m.gates[0].inner.bc] if m.gated else []
        def block(dst):
            return ext.BC_BlockSparseMLP(
                yh,yh[:rows],gu,gu[:rows],gu[rows:],act,act,out,out,
                None,ctr,yh[rows:],dummy,dummy,first,first+count,
                *gate,*up,*down,m.gated,False,False,None,None,act_limit,
                gate_marker,[],[],*combined,dst,None,None,None,
                sh_coop=False,act_clamped_relu2=not m.gated)

        self.mode = "copy"
        self.packed = self.signal = False
        self.transport = transport
        with torch.cuda.device(dev), peer_constructor(m.gated):
            self.bc = block(self.result)
            self.local_bc = self.bc
            self.local_output = self.result
            if direct:
                # The RDNA down kernel writes the final vector directly on
                # the primary through the peer mapping. No separate copy.
                self.primary = torch.empty_like(self.result, device=m.device)
                self.push_bc = block(self.primary)
                self.bind_output = block
        if weighted:
            self.x = alloc(1,h)
            self.ids = alloc(1,self.k,dtype=torch.long)
            self.weights = alloc(1,self.k)
            self.result = self.result[:1]
        else:
            self.x = alloc(rows,h)
            self.ids = alloc(rows,1,dtype=torch.long)
            host_weights = torch.ones((rows, 1), dtype=torch.half)
            self.weights = host_weights.to(dev)
        self.returned = torch.empty_like(self.result,device=m.device)
        if direct:
            if verify_rows > 1:
                self.verify_out = self.primary[:verify_rows]
                self.verify_packet = (alloc(verify_rows, h), alloc(verify_rows, self.k, dtype=torch.long),
                                      alloc(verify_rows, self.k))
            self.primary = self.primary[:1]

    def bind_experts(self, spec, runtime, ids, weights):
        from .returns import bind
        return bind(self, spec)

    def variant(self, mode):
        """Share weights and scratch across mutually exclusive timing runs."""
        if mode not in ("copy","push","pull","packed","signal","fast","bound") or not self.weighted or not hasattr(self,"primary"):
            raise ValueError("Expected a weighted peer initialized for direct access")
        other = copy(self)
        other.mode = mode
        other.packed = mode in ("packed","fast","bound")
        other.signal = mode in ("signal","fast","bound")
        if other.packed:
            other.x, other.ids, other.weights = _packet(self.dev, self.width, self.k)
        if mode == "bound":
            other.ready = torch.cuda.Event()
            other.done = torch.cuda.Event()
            # Compile once. The model supplies different activation pointers
            # during decode, so only cache the destination and launch stub.
            packet = (other.x, other.ids, other.weights)
            example, other.dst = _packet_arguments(packet, self.primary.device)
            kernel = send_rows if self.gated else _send
            other.shape = (self.width, self.k) if self.gated else ()
            other.send = kernel.warmup(*example,*packet,*other.shape,grid=(1,),num_warps=4)[(1,1,1)]
            if self.verify_rows > 1:
                packet = self.verify_packet
                sample, other.verify_dst = _packet_arguments(packet, self.primary.device)
                kernel = send_rows if self.gated else _send_verify
                other.verify_shape = other.shape if self.gated else (self.first, self.first+self.count, self.spares)
                other.send_verify = kernel.warmup(
                    *sample, *packet, *other.verify_shape,
                    grid=(self.verify_rows,), num_warps=4)[(self.verify_rows, 1, 1)]
        if other.signal:
            other.flag = torch.zeros(1, device=self.primary.device, dtype=torch.long)
            other.flag_ptr = other.flag.data_ptr()
        if mode in ("push","packed","signal","fast","bound"):
            other.bc = self.push_bc
            other.returned = self.primary
        elif mode == "pull":
            # The primary's merge kernel reads this only on an epoch hit.
            other.returned = self.result
        return other

    def redirect_host(self, dest):
        """Bind the required verification output to a mapped host plane."""
        from exllamav3.model.model_tp_cuda import cuda_host_get_device_pointer

        if self.mode != "bound" or self.verify_rows <= 1:
            raise ValueError("Expected a bound multi-row ROCm peer")
        check_host_plane(dest, self.verify_out.shape)
        with torch.cuda.device(self.dev):
            if cuda_host_get_device_pointer(dest.data_ptr()) != dest.data_ptr():
                raise ValueError("ROCm verification requires a directly mapped host plane")
            self.bc = self.bind_output(dest)

    def native_route(self, lane, runtime, ids, weights, mass, snapshot):
        from ...runtime.native.binding import peer_route
        if self.mode != "bound":
            raise RuntimeError("Native dispatch requires a bound peer")
        packet = ids, weights, mass, self.returned
        return peer_route(lane, runtime, packet, snapshot, self), 0

    def expert_sources(self):
        return self.trellis

    def prefill(self, y, ids, weights, mapping):
        """Route the peer partition in batches through its resident fused kernel."""
        n = ids.shape[0]
        main = torch.cuda.current_stream(y.device)
        remote = torch.cuda.current_stream(self.dev)
        x = torch.empty((n, self.width), device=self.dev, dtype=torch.half)
        picks = torch.empty_like(ids, device=self.dev)
        coeff = torch.empty_like(weights, device=self.dev)
        out = torch.empty((n, self.width), device=self.dev, dtype=torch.float)
        send_prefill[(n,)](y, ids, weights, x, picks, coeff, self.width, self.k,
                           mapping, self.first, self.first+self.count, num_warps=4)
        remote.wait_stream(main)
        with torch.cuda.device(self.dev):
            for start in range(0, n, self.prefill_rows):
                stop = min(start+self.prefill_rows, n)
                self.local_bc.run_bszN(x[start:stop], picks[start:stop], coeff[start:stop], False)
                out[start:stop].copy_(self.local_output[:stop-start])
        return out

    def verify(self, x, ids, weights, epoch=None):
        packet = self.verify_packet
        main = torch.cuda.current_stream(x.device)
        if x.shape != (self.verify_rows, self.width) or x.dtype != torch.half or not x.is_contiguous():
            raise ValueError("Expected contiguous fp16 MTP latent rows")
        self.send_verify(x.data_ptr(), ids.data_ptr(), weights.data_ptr(), *self.verify_dst,
                         *self.verify_shape, stream=main.cuda_stream)
        self.ready.record(main)
        with torch.cuda.device(self.dev):
            remote = torch.cuda.current_stream(self.dev)
            remote.wait_event(self.ready)
            self.bc.run_bszN(*packet, False)
            if epoch is not None:
                ext.exl3_moe_flag_write(self.flag_ptr, epoch)
            self.done.record(remote)

    def start(self, x, ids, main, weights=None, epoch=None):
        if self.packed:
            bound = self.mode == "bound"
            if bound:
                self.send(x.data_ptr(), ids.data_ptr(), weights.data_ptr(), *self.dst, *self.shape,
                          stream=main.cuda_stream)
                self.ready.record(main)
            else:
                _send[(1,)](x, ids, weights, self.x, self.ids, self.weights, num_warps=4)
            with torch.cuda.device(self.dev):
                remote = torch.cuda.current_stream(self.dev)
                if bound:
                    remote.wait_event(self.ready)
                else:
                    remote.wait_stream(main)
                self.bc.run_bszN(self.x,self.ids,self.weights,False)
                if self.signal:
                    ext.exl3_moe_flag_write(self.flag_ptr, epoch)
                    return remote.record_event(self.done if bound else None)
            self.transport.wait_stream(remote)
            return

        # Cross-device copy_ synchronizes source and destination streams.
        # Keep both copies away from the primary expert stream.
        self.transport.wait_stream(main)
        with torch.cuda.stream(self.transport):
            self.ids.copy_(ids, non_blocking=True)
            self.x.copy_(x, non_blocking=True)
            if self.weighted:
                self.weights.copy_(weights, non_blocking=True)
            with torch.cuda.device(self.dev):
                self.bc.run_bszN(self.x,self.ids,self.weights,False)
                if self.signal:
                    ext.exl3_moe_flag_write(self.flag_ptr, epoch)
                    stream = torch.cuda.current_stream(self.dev)
                    return stream.record_event()
            if self.mode == "copy":
                self.returned.copy_(self.result, non_blocking=True)
            else:
                # Only the notification stream waits. Its next operation
                # publishes the epoch on the primary after the remote stores.
                self.transport.wait_stream(torch.cuda.current_stream(self.dev))

    def finish(self, values):
        stream = torch.cuda.current_stream(values.device)
        stream.wait_stream(self.transport)
        if self.mode == "pull":
            raise ValueError("Direct pull requires the one-pass merge kernel")
        values[:self.returned.shape[0]].add_(self.returned)


def make_peers(layers, weighted=False, direct=False, count=192, verify_rows=1):
    if direct:
        from ...runtime.transfer import enable_peer_io
        if not weighted:
            raise ValueError("Direct access requires one weighted row")
        enable_peer_io()
    transport = torch.cuda.Stream(device=layers[0].device)
    results = []
    for m in layers:
        results.append(PeerExperts(m, transport, count=count, weighted=weighted, direct=direct, verify_rows=verify_rows))
    return results


class Bank:
    def __init__(self, spec):
        self.spec = spec
        self.count = spec.count
        self.transport = None

    def close(self):
        if self.transport is not None:
            torch.cuda.synchronize(self.spec.index)

    def layer(self, index, module, previous=None):
        from ...providers.direct import Direct
        spec = self.spec
        if self.transport is None:
            from ...runtime.transfer import enable_peer_io
            enable_peer_io(spec.index)
            self.transport = torch.cuda.Stream(device=0)
        start = spec.start - (module.cpu_split_first-module._split_spares)
        peer = PeerExperts(module, self.transport, spec.count, True, True, spec.rows,
                           start=start, device=spec.index, previous=previous)
        return Direct(peer.variant("bound"))

    def prepend(self, spec, layers, loaded):
        self.spec = spec
        self.count = spec.count
        for index, module in enumerate(layers):
            _, old = loaded[module.key][0]
            updated = self.layer(index, module, old.peer)
            loaded[module.key] = [(spec, updated)]

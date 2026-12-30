"""Vulkan expert execution specialized at build time for the selected layer shape."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import torch

from ...providers.direct import check_host_plane
from .prefill import Prompt, ROWS

P, U, Z = C.c_void_p, C.c_uint32, C.c_size_t


class Params(C.Structure):
    _fields_ = [
        ("first", U), ("count", U), ("rows", U),
        ("upWords", U), ("downWords", U),
        ("upU", U), ("upV", U), ("down", U), ("downU", U), ("downV", U),
        ("limit", C.c_float), ("gate", U), ("gateU", U), ("gateV", U), ("gateWords", U),
    ]


@lru_cache(maxsize=1)
def _build(width=768, inner=4096, k=10, depth=28, gated=False, expert_returns=False):
    defines = [f"-DEXPERT_RETURNS={int(expert_returns)}", f"-DEXPERT_PROMPT_ROWS={ROWS}", f"-DEXPERT_WIDTH={width}", f"-DEXPERT_INNER={inner}", f"-DEXPERT_K={k}",
               f"-DEXPERT_DEPTH={depth}", f"-DEXPERT_GATED={int(gated)}"]
    src = Path(__file__).parent
    with tempfile.TemporaryDirectory() as temp:
        lib = Path(temp)/"worker.so"
        spv = Path(temp)/"expert.spv"
        subprocess.run(["glslangValidator", "-V", *defines, src/"expert.comp", "-o", spv], check=True)
        subprocess.run(["g++", "-std=c++17", "-O2", "-fPIC", "-shared", *defines, src/"worker.cpp",
                        "-lvulkan", "-o", lib], check=True)
        api = C.CDLL(str(lib))
        code = spv.read_bytes()
    for name, result, args in (
        ("create", P, [P, Z, U, C.c_char_p]), ("destroy", None, [P]), ("error", C.c_char_p, []),
        ("can_import", C.c_int, [P]), ("import", C.c_int, [P,C.c_int,Z]),
        ("layer", P, [P, P, P, P, P, P, Z]), ("free_layer", None, [P]),
        ("disable_export", None, [P]), ("export", C.c_int, [P, P]), ("prompt", None, [P]), ("status", C.c_int, [P]), ("run", None, [P]), ("single", None, [P]), ("run_to", None, [P]), ("bitmap", None, [P]),
    ):
        fn = getattr(api, "vkpeer_"+name)
        fn.argtypes, fn.restype = args, result
    return api, code


class Worker:
    """One serialized stream and Vulkan queue. Drain before freeing layer storage."""

    def __init__(self, rows, device, model=None, expert_returns=False):
        self.width = model.width if model else 768
        self.inner = model.intermediate if model else 4096
        self.k = model.k if model else 10
        self.gated = bool(model and model.gated)
        self.vectors = self.k if expert_returns else 1
        depth = len(model.layers) if model else 28
        if self.width % 128 or self.inner % 128 or self.k % 2:
            raise ValueError("Vulkan requires 128-aligned projections and an even top-K")
        if not 1 <= rows <= 8:
            raise ValueError("Expected 1 to 8 Vulkan rows")
        self.device = device
        self.rows = rows
        self.layers = []
        self.prompt = None
        self.stream = torch.cuda.Stream(device=0)
        if torch.version.hip:
            from ..rocm import library
            self.driver = library()
            self.enqueue = self.driver.hipLaunchHostFunc
            self.push = self.driver.hipMemcpyAsync
            self.push.argtypes = [P, P, Z, C.c_int, P]
        else:
            self.driver = C.CDLL("libcuda.so.1")
            self.enqueue = self.driver.cuLaunchHostFunc
        self.enqueue.argtypes = [P, P, P]
        self.api, code = _build(self.width, self.inner, self.k, depth, self.gated, expert_returns)
        self.handle = self.api.vkpeer_create(code, len(code), rows, device.encode())
        if not self.handle:
            error = self.api.vkpeer_error()
            raise RuntimeError(error.decode())

        from .shared import share_results
        from ...runtime.expert_transfer import mode
        try:
            if not torch.version.hip or mode() == "ram":
                self.api.vkpeer_disable_export(self.handle)
            self.results = share_results(self)
        except Exception:
            self.api.vkpeer_destroy(self.handle)
            self.handle = None
            raise

    def mapped_address(self, tensor):
        if not torch.version.hip:
            return None
        address = P()
        lookup = self.driver.hipHostGetDevicePointer
        lookup.argtypes = [C.POINTER(P), P, U]
        if lookup(C.byref(address), tensor.data_ptr(), 0):
            return None
        return address.value

    def check(self):
        status = self.api.vkpeer_status(self.handle)
        if status:
            raise RuntimeError(f"Vulkan submission failed ({status})")

    def close(self):
        if self.handle:
            torch.cuda.synchronize(0)
            try:
                self.check()
            finally:
                for layer in self.layers:
                    if layer.imported is not None:
                        layer.imported.close()
                    self.api.vkpeer_free_layer(layer.handle)
                self.layers.clear()
                self.api.vkpeer_destroy(self.handle)
                self.handle = None
                self.results = None


class VulkanPeer:
    packed = signal = weighted = True

    def __init__(self, worker, first, count, limit, parts, extra=None, spares=4):
        self.worker = worker
        self.extra = extra
        self.first, self.count = first, count
        if extra is not None:
            if extra.first != first+count or extra.verify_rows != worker.rows or extra.worker is worker:
                raise ValueError("Vulkan peers need adjacent ranges and independent queues")
            self.count += extra.count
        self.width = worker.width
        self.verify_rows = rows = worker.rows
        self.transport = worker.stream
        self.done = torch.cuda.Event()
        self.ready = torch.cuda.Event()
        self.bind_input(rows, spares)
        if rows > 1:
            self.bind_single()
        offset = self.bind_output(rows)
        self.imported = None
        self.trellis = {}
        position = 0
        for index, part in enumerate(parts):
            if index % 3 == 0:
                name = ("u", "d", "g")[index//3]
                self.trellis[name] = (position, part.nbytes//count)
            position += part.nbytes
        self.handle = self.upload(first, count, limit, parts, offset)
        if worker.prompt is None:
            worker.prompt = Prompt(worker)
        self.prompt_args = (P * 3)(self.handle, worker.prompt.input.data_ptr(), worker.prompt.output.data_ptr())
        self.callback = worker.api.vkpeer_run
        self.callback_arg = self.handle
        self.target = (P * 2)(self.handle, self.staging_ptr)
        worker.layers.append(self)

    def bind_input(self, rows, spares):
        from ...runtime.worker_packet import _send, _send_verify, allocate_packet, send_rows

        self.packet, views = allocate_packet("cuda:0", rows*self.width, rows*self.worker.k)
        self.packet_host = torch.empty_like(self.packet, device="cpu", pin_memory=True)
        self.mapped = self.worker.mapped_address(self.packet_host) if self.extra is None else None
        base = self.packet.data_ptr()
        target = self.mapped or base
        destinations = []
        for view in views:
            destinations.append(target + view.data_ptr() - base)
        self.dst = tuple(destinations)
        self.bounds = (self.first, self.first+self.count, spares) if rows > 1 else ()
        send = _send_verify if rows > 1 else _send
        if self.worker.gated or self.worker.vectors > 1:
            self.bounds = (self.width, self.worker.k)
            send = send_rows
        kernel = send.warmup(*views, *views, *self.bounds, grid=(rows,), num_warps=4)
        self.send = kernel[(rows, 1, 1)]

    def bind_single(self):
        from ...runtime.worker_packet import allocate_packet, send_rows
        worker = self.worker
        packet, views = allocate_packet(self.packet.device, self.width, worker.k)
        self.single_size = packet.numel()
        base = self.mapped or self.packet.data_ptr()
        pointers = []
        for view in views:
            pointers.append(base + view.data_ptr() - packet.data_ptr())
        self.single_dst = tuple(pointers)
        kernel = send_rows.warmup(*views, *views, self.width, worker.k, grid=(1,), num_warps=4)
        self.single_send = kernel[(1, 1, 1)]

    def bind_experts(self, spec, runtime, ids, weights):
        from .bitmap import BitmapReader
        from ...providers.protocol import BitmapPort
        if self.worker.vectors != ids.size(1):
            raise ValueError("Vulkan worker was loaded for aggregate returns")
        size = ids.numel()
        return BitmapPort(BitmapReader(self), output=self.returned[:size], access=self.access)

    def upload(self, first, count, limit, parts, offset):
        worker = self.worker
        rows = self.verify_rows
        sizes = []
        for t in parts:
            sizes.append(t.nbytes)
        dimensions = [(self.width, worker.inner), (worker.inner, self.width)]
        if worker.gated:
            dimensions.append(dimensions[0])
        if len(parts) != 3 * len(dimensions):
            raise ValueError("Projection count does not match the Vulkan shader")
        for i, (k, n) in enumerate(dimensions):
            t, u, v = parts[i*3:i*3+3]
            if (t.shape[:3] != (count,k//16,n//16) or t.dtype != torch.int16 or
                    t.shape[3] not in (16,24,32,40,48,56,64) or
                    u.numel() != count*k or v.numel() != count*n or u.dtype != v.dtype or
                    u.dtype != torch.float16):
                raise ValueError(f"Unsupported Vulkan projection layout {t.shape}, {u.shape}, {v.shape}")
        for tensor in parts:
            if tensor.is_cuda or not tensor.is_contiguous():
                raise ValueError('Expected contiguous CPU tensors')
        word_offsets = []
        for index in range(1, 6):
            word_offsets.append(sum(sizes[:index]) // 4)
        gate = []
        if worker.gated:
            for index in range(6, 9):
                gate.append(sum(sizes[:index]) // 4)
            gate.append(parts[6].shape[-1]//2)
        p = Params(first, count, rows, parts[0].shape[-1]//2, parts[3].shape[-1]//2,
                   *word_offsets, limit, *gate)
        pointers = []
        for tensor in parts:
            pointers.append(tensor.data_ptr())
        handle = worker.api.vkpeer_layer(worker.handle, C.byref(p),
            (P*len(parts))(*pointers), (Z*len(parts))(*sizes),
            self.packet_host.data_ptr(), self.staging_ptr, offset)
        if not handle:
            error = worker.api.vkpeer_error()
            raise RuntimeError(error.decode())
        return handle

    def redirect_host(self, dest):
        """Keep the caller's registered output alive until the stream drains."""
        if self.worker.results is not None or self.extra is not None:
            raise ValueError("A separate host-backed Vulkan worker is required")
        check_host_plane(dest, self.verify_out.shape)
        self.out_host = dest
        self.target = (P * 2)(self.handle, dest.data_ptr())
        self.callback = self.worker.api.vkpeer_run_to
        self.callback_arg = C.addressof(self.target)
        self.staging_ptr = None

    def bind_output(self, rows):
        from ...runtime.streams import _bind
        from ...runtime.opportunistic_kernels import _publish

        self.flag = torch.zeros(1, device="cuda:0", dtype=torch.long)
        self.publish = _bind(_publish, self.flag, None)
        from ...providers import Access
        shared = self.worker.results
        self.access = Access.DIRECT if shared is not None else Access.HOST
        rows *= self.worker.vectors
        offset = len(self.worker.layers)*rows*self.width
        self.staging_ptr = None
        if shared is None:
            self.returned = torch.empty((rows, self.width), device="cuda:0", dtype=torch.float)
            self.out_host = torch.empty_like(self.returned, device="cpu", pin_memory=True)
            self.staging_ptr = self.out_host.data_ptr()
            size = self.worker.vectors * self.width * self.returned.element_size()
            self.single_push_args = (self.returned.data_ptr(), self.staging_ptr, size,
                                     1, self.transport.cuda_stream)
            self.push_args = (self.returned.data_ptr(), self.staging_ptr, self.returned.nbytes,
                              1, self.transport.cuda_stream)
        else:
            buffer = shared.narrow(0, offset, rows*self.width)
            self.returned = buffer.view(rows, self.width)
        self.verify_out = self.returned
        return offset*self.returned.element_size()

    def variant(self, mode):
        if mode != "bound":
            raise ValueError("The Vulkan worker supports bound packets only")
        return self

    def expert_sources(self):
        from .weights import ImportedWeights
        if not torch.version.hip or self.extra is not None:
            return None
        if self.imported is None:
            self.imported = ImportedWeights(self)
        return self.imported.projections(self.trellis, self.count)

    def prefill(self, y, ids, weights, mapping):
        from ...providers.session import PendingRows

        job = self.worker.prompt.submit(self, y, ids, weights, mapping)
        if self.extra is None:
            return job
        other = self.extra.prefill(y, ids, weights, mapping)
        self.transport.wait_stream(other.stream)
        with torch.cuda.stream(self.transport):
            job.output.add_(other.output)
        return PendingRows(self.transport, job.output, job, other)

    def verify(self, x, ids, weights, epoch=None):
        self.start(x, ids, torch.cuda.current_stream(x.device), weights, epoch)

    def start(self, x, ids, main, weights, epoch):
        single = self.verify_rows > 1 and len(ids) == 1
        if x.shape != (len(ids), self.width) or x.dtype != torch.half or not x.is_contiguous():
            raise ValueError("Unexpected Vulkan row shape")
        if not single and len(ids) != self.verify_rows:
            raise ValueError("Unexpected Vulkan row shape")
        # Pack once, before the CPU tail is submitted. Each Vulkan shader
        # filters the same logical IDs by its own disjoint resident range.
        if single:
            self.single_send(x.data_ptr(), ids.data_ptr(), weights.data_ptr(), *self.single_dst,
                             self.width, self.worker.k, stream=main.cuda_stream)
        else:
            self.send(x.data_ptr(), ids.data_ptr(), weights.data_ptr(), *self.dst, *self.bounds,
                      stream=main.cuda_stream)
        self.ready.record(main)
        self._enqueue(self.packet, self.ready, single)
        if self.extra is not None:
            self.extra._enqueue(self.packet, self.ready, single)
            self.extra.done.record(self.extra.transport)
            self.transport.wait_event(self.extra.done)
            with torch.cuda.stream(self.transport):
                self.returned.add_(self.extra.returned)
        if epoch is not None:
            self.publish(epoch, self.transport.cuda_stream)
        self.done.record(self.transport)
        return self.done

    def _enqueue(self, packet, ready, single=False):
        self.worker.check()
        self.transport.wait_event(ready)
        if packet is not self.packet or not self.mapped:
            with torch.cuda.stream(self.transport):
                size = self.single_size if single else packet.numel()
                self.packet_host[:size].copy_(packet[:size], non_blocking=True)
        callback = self.worker.api.vkpeer_single if single else self.callback
        arg = C.addressof(self.target) if single else self.callback_arg
        self.enqueue_result(callback, arg, single)

    def enqueue_result(self, callback, arg, single):
        status = self.worker.enqueue(self.transport.cuda_stream, callback, arg)
        if status:
            raise RuntimeError(f"Stream host callback failed ({status})")
        if self.staging_ptr is None:
            return
        if torch.version.hip:
            args = self.single_push_args if single else self.push_args
            status = self.worker.push(*args)
            if status:
                raise RuntimeError(f"Vulkan result push failed ({status})")
        else:
            with torch.cuda.stream(self.transport):
                rows = self.worker.vectors if single else len(self.returned)
                self.returned[:rows].copy_(self.out_host[:rows], non_blocking=True)


def make_peer(worker, m, count, *, start=0, extra=None):
    from moemma.runtime.worker_packet import host_projection
    first = m.cpu_split_first - m._split_spares
    from ...runtime.placement import check_initial_placement
    check_initial_placement(m)
    activation = "silu" if worker.gated else "clamped_relu2"
    if (m.gated != worker.gated or m.activation_fn != activation or
            m.expert_size != worker.width or m.intermediate_size_padded != worker.inner or
            start < 0 or count < 1 or first+start+count > m.num_experts):
        raise ValueError(f"Vulkan projection mismatch at {m.key}")
    parts = []
    projections = [("u", 1, m.ups[0].inner), ("d", 2, m.downs[0].inner)]
    if worker.gated:
        projections.append(("g", 0, m.gates[0].inner))
    elif not m.act_limit:
        raise ValueError("Expected a positive clamped ReLU limit")
    for key, i, example in projections:
        if not example.mul1 or example.mcg:
            raise ValueError("Vulkan needs the EXL3 mul1 codebook")
        t,u,v = host_projection(m, count, key, i, example, start)
        parts.extend((t.view(torch.int16),u,v))
    return VulkanPeer(worker, first+start, count, m.act_limit, parts, extra, m._split_spares)

class VulkanPeers:
    """Own the two optional Vulkan transports for a chat or benchmark session."""

    def __init__(self, rows, extra_count=0, devices=None):
        if devices is None:
            from ...providers import registry
            from . import Backend
            devices = []
            inventory = registry()
            for node in inventory.nodes.values():
                if isinstance(node.provider, Backend):
                    devices.append(node.device.selector)
        if len(devices) < 1 + bool(extra_count):
            raise ValueError("Too few Vulkan devices for the requested benchmark")
        self.main = Worker(rows, devices[0])
        self.extra_count = extra_count
        try:
            self.extra = Worker(rows, devices[1]) if extra_count else None
        except BaseException:
            self.main.close()
            raise

    def load(self, layers, count):
        peers = []
        for m in layers:
            extra = (make_peer(self.extra, m, self.extra_count, start=count)
                     if self.extra is not None else None)
            peers.append(make_peer(self.main, m, count, extra=extra))
        return peers

    def close(self):
        try:
            self.main.close()
        finally:
            if self.extra is not None:
                self.extra.close()


class Bank:
    def __init__(self, spec):
        self.spec = spec
        self.count = spec.count
        self.worker = Worker(spec.rows, spec.device.selector, spec.expert_spec, spec.expert_returns)

    def close(self):
        self.worker.close()

    def layer(self, index, module):
        from ...providers.direct import Direct
        spec = self.spec
        start = spec.start-(module.cpu_split_first-module._split_spares)
        return Direct(make_peer(self.worker, module, spec.count, start=start))

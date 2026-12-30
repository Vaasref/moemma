"""Batched prompt packets share the worker queue and resident weight tables."""
import ctypes as C

import torch

from ...runtime.worker_packet import allocate_packet, send_prefill
from ...providers.session import PendingRows

ROWS = 32


class Prompt:
    def __init__(self, worker):
        self.width = worker.width
        self.k = worker.k
        packet, _ = allocate_packet("cpu", ROWS*self.width, ROWS*self.k)
        self.input = torch.empty_like(packet, pin_memory=True)
        self.output = torch.empty((ROWS, self.width), dtype=torch.float, pin_memory=True)

    def pack(self, peer, y, ids, weights, mapping):
        chunks = (len(ids)+ROWS-1)//ROWS
        packets = torch.empty((chunks, self.input.numel()), device=y.device, dtype=torch.half)
        a = ROWS*self.width
        b = a + 4*ROWS*self.k
        for index, packet in enumerate(packets):
            start = index*ROWS
            n = min(ROWS, len(ids)-start)
            picks = packet[a:b].view(torch.long)
            if n < ROWS:
                picks[n*self.k:].fill_(-1)
            send_prefill[(n,)](y[start:], ids[start:], weights[start:], packet, picks, packet[b:],
                               self.width, self.k, mapping, peer.first, peer.first+peer.count,
                               num_warps=4)
        return packets

    def submit(self, peer, y, ids, weights, mapping):
        peer.worker.check()
        packets = self.pack(peer, y, ids, weights, mapping)
        out = torch.empty((len(ids), self.width), dtype=torch.float, device=y.device)
        stream = peer.transport
        stream.wait_stream(torch.cuda.current_stream(y.device))
        with torch.cuda.stream(stream):
            for index, packet in enumerate(packets):
                self.input.copy_(packet, non_blocking=True)
                worker = peer.worker
                status = worker.enqueue(stream.cuda_stream, worker.api.vkpeer_prompt,
                                        C.addressof(peer.prompt_args))
                if status:
                    raise RuntimeError(f"Vulkan prompt callback failed ({status})")
                target = out[index*ROWS:(index+1)*ROWS]
                target.copy_(self.output[:len(target)], non_blocking=True)
        return PendingRows(stream, out, packets)

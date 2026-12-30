"""Global expert ranks for worker orders and their matching completions."""
import csv
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class RankedOrder:
    ids: torch.Tensor
    weights: torch.Tensor
    ranks: torch.Tensor


class RankStats:
    def __init__(self, path):
        self.path = path
        self.entries = []

    def allocate(self, batch, assignments):
        workers = len(assignments)
        shape = (workers, batch.rows, batch.k)
        orders = torch.zeros(shape, device=batch.device, dtype=torch.int16)
        if self.path is None:
            return orders, None, None
        replies = torch.zeros_like(orders)
        phase = "TG" if batch.rows == 1 else "MTP"
        counts = torch.zeros((workers, 4, 512), device=batch.device, dtype=torch.long)
        if phase == "TG":
            batch.prompt_counts = torch.zeros_like(counts)
        for index, (spec, _) in enumerate(assignments):
            layer = batch.runtime.layer.key
            name = spec.device.name
            self.entries.append((phase, layer, name, batch.rows, counts[index]))
            if phase == "TG":
                self.entries.append(("PP", layer, name, 0, batch.prompt_counts[index]))
        return orders, replies, counts

    def reset(self):
        for _, _, _, _, counts in self.entries:
            counts.zero_()

    def write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("phase", "layer", "worker", "rows", "rank", "ordered", "active",
                             "returned", "skipped", "late", "missed"))
            for phase, layer, worker, rows, counts in self.entries:
                columns = counts.tolist()
                for rank, (ordered, active, returned, skipped) in enumerate(zip(*columns), 1):
                    if ordered or skipped:
                        late = active-returned
                        writer.writerow((phase, layer, worker, rows, rank, ordered, active,
                                         returned, skipped, late, skipped+late))


@triton.jit
def store_picks(packet, offset, physical, mask):
    if tl.constexpr(isinstance(packet, tl.tuple)):
        tl.store(packet[0]+offset, physical, mask)
    else:
        tl.store(packet+offset, physical, mask)


@triton.jit
def rank_picks(packet, keys, ranked, node, row, count, ROWS: tl.constexpr, K: tl.constexpr):
    if tl.constexpr(isinstance(packet, tl.tuple)):
        if node > 0:
            lane = tl.arange(0, 16)
            chosen = tl.gather(ranked, lane, axis=0)
            higher = keys[None, :] > chosen[:, None]
            rank = 1 + tl.sum(higher.to(tl.int32), 1)
            offset = ((node-1)*ROWS+row)*K + lane
            tl.store(packet[1]+offset, tl.where(lane < count, rank, 0), lane < K)


@triton.jit
def record_reply(metadata, node, row, enabled, arrived, ROWS: tl.constexpr, K: tl.constexpr):
    orders = metadata[0]
    if tl.constexpr(len(metadata) == 3):
        weights = metadata[1]
    else:
        weights = metadata[3]
    lane = tl.arange(0, 16)
    offset = ((node-1)*ROWS+row)*K + lane
    loaded_rank = tl.load(orders+offset, lane < K, 0)
    rank = loaded_rank.to(tl.int32)
    pos = (24+16*(node-1))*ROWS+row*K+lane
    weight = tl.load(weights+pos, lane < K, 0.)
    ordered = rank > 0
    active = ordered & enabled & (weight != 0.)
    returned = active & arrived
    if tl.constexpr(len(metadata) != 4):
        budget = metadata[-1] + rank - 1
        canonical = active & (rank <= K)
        tl.atomic_add(budget, 1, canonical, sem="relaxed")
        tl.atomic_add(budget + K, 1, canonical & ~returned, sem="relaxed")
    if tl.constexpr(len(metadata) != 3):
        replies, counts = metadata[1], metadata[2]
        tl.store(replies+offset, tl.where(returned, rank, 0), lane < K)
        bins = counts + (node-1)*4*512 + rank-1
        tl.atomic_add(bins, 1, ordered, sem="relaxed")
        tl.atomic_add(bins+512, 1, active, sem="relaxed")
        tl.atomic_add(bins+1024, 1, returned, sem="relaxed")


@triton.jit
def prompt_counts(original, selected, weights, owners, cache, counts, K: tl.constexpr):
    lane = tl.arange(0, 16)
    offset = tl.program_id(0)*K+lane
    expert = tl.load(original+offset, lane < K, 0)
    node = tl.load(owners+expert)
    remote = (lane < K) & (node > 0)
    if cache is not None:
        remote &= tl.load(cache+64+expert) < 0
    picks = tl.load(selected+offset, lane < K, -1)
    w = tl.load(weights+offset, lane < K, 0.)
    match = expert[:, None] == picks[None, :]
    kept = tl.sum(match.to(tl.int32), 1) > 0
    active = tl.sum((match & (w[None, :] != 0.)).to(tl.int32), 1) > 0
    bins = counts + (node-1)*4*512 + lane
    tl.atomic_add(bins, 1, remote & kept, sem="relaxed")
    tl.atomic_add(bins+512, 1, remote & active, sem="relaxed")
    tl.atomic_add(bins+1024, 1, remote & active, sem="relaxed")
    tl.atomic_add(bins+1536, 1, remote & ~kept, sem="relaxed")

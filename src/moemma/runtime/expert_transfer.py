"""Choose expert transfer sources once per worker and projection layout."""
import os
from functools import partial
from statistics import median

import torch

from ..providers.protocol import projection_addresses
from .cache_kernels import transfer
from .streams import _bind


def mode():
    setting = os.getenv("MOEMMA_EXPERT_TRANSFER", "auto")
    value = setting.lower()
    if value not in ("auto", "ram", "p2p"):
        raise ValueError("MOEMMA_EXPERT_TRANSFER must be auto, ram or p2p")
    return value


def direct_table(promotion, tables, start, count):
    if not tables or start < 0 or start+count > len(promotion.addresses):
        return None
    columns = {}
    for name, column in promotion.projections.items():
        size = promotion.parts[column][2] * 2
        addresses = projection_addresses(tables, name, size, count)
        if addresses is None:
            return None
        columns[column] = addresses
    sources = promotion.origins[start:start+count].clone()
    for column, addresses in columns.items():
        sources[:, column] = torch.tensor(addresses, device=sources.device, dtype=torch.long)
    return sources


def native_launcher(promotion, table):
    from .cache_updates import _restore
    parts = []
    for part in promotion.parts:
        parts.append((*part[:6], 0, 0))
    return _bind(_restore, table, promotion.destinations, None, None, tuple(parts), 512,
                 grid=promotion.blocks, warps=4)


def tag_native(promotion, table):
    # A negative trellis pointer marks native tile order in a mixed source table.
    for column in promotion.offsets:
        if promotion.parts[column][6]:
            table[:, column].neg_()


def batch_probe(promotion, sources, expert, slot):
    jobs = torch.full((16,), -1, device=sources.device, dtype=torch.int32)
    jobs[0] = expert
    jobs[1] = slot
    return _bind(transfer, sources, promotion.destinations, jobs, tuple(promotion.parts),
                 8, 512, grid=8, warps=4)


def elapsed(copies):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for copy in copies:
        copy()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)*1000/len(copies)


def compare(ram, peer):
    samples = ([], [])
    for i in range(6):
        for index in (i % 2, 1-i % 2):
            samples[index].append(elapsed((ram, peer)[index]))
    return median(samples[0]), median(samples[1])


def choose(policy, valid, ram_us, peer_us):
    if not valid or policy == "ram":
        return False
    return policy == "p2p" or peer_us < .95*ram_us


def trials(cache, start, direct, mapped):
    promotion = cache.promotion
    left, right = cache.staging[-2:]
    ram, peer = [], []
    if mapped is None:
        stream = torch.cuda.current_stream(promotion.device)
        launch = native_launcher(promotion, direct)
    # Rotate through several distinct experts to avoid timing one hot allocation.
    for i in range(8):
        offset = i % len(direct)
        if mapped is None:
            ram.append(partial(promotion.stage, start+offset, left, stream.cuda_stream))
            peer.append(partial(launch, offset, stream.cuda_stream, right))
        else:
            ram.append(batch_probe(promotion, mapped, start+offset, left))
            peer.append(batch_probe(promotion, direct, offset, right))
    return ram, peer


def probe(cache, name, policy, start, direct, mapped):
    promotion = cache.promotion
    left, right = cache.staging[-2:]
    ram, peer = trials(cache, start, direct, mapped)
    for copy in ram + peer:
        copy()
    for column in promotion.projections.values():
        reference = promotion.weights[column][left]
        result = promotion.weights[column][right]
        if not torch.equal(reference.view(torch.int16), result.view(torch.int16)):
            print(f"Expert transfer | {name} | RAM | direct weight mismatch")
            return False
    ram_us, peer_us = compare(ram, peer)
    use_peer = choose(policy, True, ram_us, peer_us)
    selected = "P2P" if use_peer else "RAM"
    print(f"Expert transfer | {name} | RAM {ram_us:.1f} us | P2P {peer_us:.1f} us | {selected}")
    return use_peer


def configure(cache, mapped=None):
    promotion = cache.promotion
    policy = cache.pool.transfer_mode
    if not promotion or policy == "ram":
        return
    decisions = cache.pool.transfers
    layout = tuple(promotion.parts)
    for spec, source in cache.sources:
        key = (spec.device.name, layout, mapped is not None)
        if decisions.get(key) is False:
            continue
        start = spec.start - cache.host_first
        try:
            tables = source()
        except (OSError, NotImplementedError):
            tables = None
        table = direct_table(promotion, tables, start, spec.count)
        if table is None:
            continue
        if mapped is not None:
            tag_native(promotion, table)
        if key not in decisions:
            decisions[key] = probe(cache, key[0], policy, start, table, mapped)
        if not decisions[key]:
            continue
        end = start + spec.count
        if mapped is not None:
            mapped[start:end] = table
        else:
            promotion.enable_direct(start, end, table)

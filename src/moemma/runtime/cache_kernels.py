"""Plan, stage and publish cache changes without a host report round trip."""
import triton
import triton.language as tl


@triton.jit
def _native(i, TK: tl.constexpr, TN: tl.constexpr, SIZE: tl.constexpr,
            GROUP: tl.constexpr, PLANAR: tl.constexpr):
    tile = i // SIZE
    band = tile // GROUP
    k = band % TK
    n = band // TK * GROUP + tile % GROUP
    h = i % SIZE
    if PLANAR:
        if SIZE % 16 == 8:
            h = ((h % 8) * (SIZE // 8) + h // 8) ^ 1
        else:
            h = (h % 16 // 2) * (SIZE // 8) + 2 * (h // 16) + h % 2
    return (k * TN + n) * SIZE + h


@triton.jit
def transfer(sources, targets, jobs, parts: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    layer = tl.program_id(0) // TILES
    tile = tl.program_id(0) % TILES
    for request in tl.range(0, 4):
        job = jobs + layer * 16 + request * 4
        expert = tl.load(job)
        if expert >= 0:
            slot = tl.load(job + 1)
            for part in tl.static_range(len(parts)):
                first, stop, size, tk, tn, width, group, planar = parts[part]
                src = tl.load(sources + expert * len(parts) + part)
                dst = tl.load(targets + slot * len(parts) + part)
                native = src < 0
                src = tl.abs(src)
                for block in tl.range(tile, stop-first, TILES):
                    i = block * BLOCK + tl.arange(0, BLOCK)
                    j = i
                    if group:
                        j = tl.where(native, i, _native(i, tk, tn, width, group, planar))
                    values = tl.load(src.to(tl.pointer_type(tl.int16)) + i, i < size, 0)
                    tl.store(dst.to(tl.pointer_type(tl.int16)) + j, values, i < size)


@triton.jit
def choose(report, config, ids, idle, staging, jobs, stats,
           ROWS: tl.constexpr, SLOTS: tl.constexpr, PICKS: tl.constexpr, MAIN: tl.constexpr = 20):
    layer = tl.program_id(0)
    cfg = config + layer * 3
    count = tl.load(cfg)
    src = tl.load(cfg+1)
    dst = tl.load(cfg+2)
    r = report + layer * ROWS * (MAIN + 10)
    lane = tl.arange(0, SLOTS)
    index = layer * SLOTS + lane
    expert = tl.load(ids+index)
    age = tl.load(idle+index)
    used = tl.full((SLOTS,), False, tl.int1)
    for row in tl.range(ROWS):
        j = tl.arange(0, triton.next_power_of_2(MAIN))
        loaded_pick = tl.load(r + row*MAIN + j, j < MAIN, -1)
        pick = loaded_pick.to(tl.int32)
        loaded_code = tl.load(r + ROWS*MAIN + row*10 + j, j < 10, -1)
        code = loaded_code.to(tl.int32)
        hit = tl.where((code >= 512) & (code < 1024), code-512, -1)
        match = (pick[None,:] == expert[:,None]) | (hit[None,:] == expert[:,None])
        used = used | (tl.max(match.to(tl.int32), 1) != 0)
    age = tl.where(used, 0, tl.minimum(age, 2147483646)+1)
    tl.store(idle+index, age)
    rank = tl.where((lane < count) & ~used, age, -1)

    j = tl.arange(0, PICKS)
    loaded_code = tl.load(r + ROWS*MAIN + j, j < ROWS*10, -1)
    code = loaded_code.to(tl.int32)
    wanted = (code >= 1024) & (code < 1536)
    votes = tl.sum((code[:,None] == code[None,:]).to(tl.int32), 1)
    priority = tl.where(wanted, votes*PICKS + PICKS-j, 0)
    fills = tl.full((), 0, tl.int32)
    for choice in tl.static_range(4):
        best = tl.max(priority, 0)
        new = tl.max(tl.where(priority == best, code-1024, -1), 0)
        oldest = tl.max(rank, 0)
        victim = tl.min(tl.where(rank == oldest, lane, SLOTS), 0)
        valid = (best > 0) & (oldest >= 0)
        spare = tl.load(staging + layer*4 + choice)
        job = jobs + layer*16 + choice*4
        tl.store(job, tl.where(valid, src+new, -1))
        tl.store(job+1, dst+spare)
        tl.store(job+2, victim)
        tl.store(job+3, new)
        fills += valid.to(tl.int32)
        priority = tl.where(code == new+1024, 0, priority)
        rank = tl.where(lane == victim, -1, rank)

    s = stats + layer*8
    tl.store(s, tl.load(s)+1)
    tl.store(s+1, tl.load(s+1)+tl.sum((code >= 0).to(tl.int32), 0))
    tl.store(s+2, tl.load(s+2)+tl.sum(((code >= 512) & (code < 1024)).to(tl.int32), 0))
    tl.store(s+3, tl.load(s+3)+tl.sum(((code >= 1024) & (code < 2048)).to(tl.int32), 0))
    tl.store(s+4, tl.load(s+4)+tl.sum((code >= 2048).to(tl.int32), 0))
    tl.store(s+5, tl.load(s+5)+tl.sum(wanted.to(tl.int32), 0))
    tl.store(s+6, tl.load(s+6)+fills)


@triton.jit
def publish(plans, config, ids, idle, physical, staging, jobs, stats, SLOTS: tl.constexpr):
    layer = tl.program_id(0)
    loaded_mapping = tl.load(plans+layer)
    mapping = loaded_mapping.to(tl.pointer_type(tl.float32)) + 64
    j = tl.arange(0, 4)
    job = jobs + layer*16 + j*4
    valid = tl.load(job) >= 0
    destination = tl.load(job+1) - tl.load(config+layer*3+2)
    index = layer*SLOTS + tl.load(job+2)
    new = tl.load(job+3)
    old = tl.load(ids+index, valid, 0)
    retired = tl.load(physical+index, valid, 0)
    tl.store(mapping+old, -1., valid)
    tl.store(mapping+new, destination.to(tl.float32), valid)
    tl.store(staging+layer*4+j, retired, valid)
    tl.store(physical+index, destination, valid)
    tl.store(ids+index, new, valid)
    tl.store(idle+index, 0, valid)
    s = stats+layer*8+7
    tl.store(s, tl.load(s)+tl.sum(valid.to(tl.int32), 0))

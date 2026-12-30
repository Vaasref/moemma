"""Main-side packing and weight export shared by the GPU transports."""
import torch
import triton
import triton.language as tl


@triton.jit
def _send(x, ids, weights, dst_x, dst_ids, dst_weights):
    # One primary launch writes straight to the secondary's fixed input packet.
    c = tl.arange(0, 1024)
    j = tl.arange(0, 16)
    tl.store(dst_x+c, tl.load(x+c, c < 768, 0.), c < 768)
    tl.store(dst_ids+j, tl.load(ids+j, j < 10, 0), j < 10)
    tl.store(dst_weights+j, tl.load(weights+j, j < 10, 0.), j < 10)


@triton.jit
def _send_verify(x, ids, weights, dst_x, dst_ids, dst_weights,
                 PRIMARY: tl.constexpr, END: tl.constexpr, SPARES: tl.constexpr=4):
    # The peer filters logical IDs by its own range. Remove that range
    # locally and translate only the CPU tail past the dynamic and staging slots.
    row = tl.program_id(0)
    c = tl.arange(0, 1024)
    j = tl.arange(0, 16)
    i = row*10+j
    expert = tl.load(ids+i, j < 10, 0)
    tl.store(dst_ids+i, expert, j < 10)
    tl.store(dst_weights+i, tl.load(weights+i, j < 10, 0.), j < 10)
    tl.store(dst_x+row*768+c, tl.load(x+row*768+c, c < 768, 0.), c < 768)
    local = tl.where(expert < PRIMARY, expert, tl.where(expert < END, -1, expert+SPARES))
    if SPARES > 4:
        local = tl.where(expert <= -2, -2-expert, local)
    tl.store(ids+i, local, j < 10)


def _packet_arguments(packet, device):
    examples = []
    destinations = []
    for tensor in packet:
        examples.append(torch.empty_like(tensor, device=device))
        destinations.append(tensor.data_ptr())
    return examples, tuple(destinations)


def allocate_packet(device, width, k):
    start = (width + 7) // 8 * 8
    end = start + 4*k
    buf = torch.empty(end+k, device=device, dtype=torch.half)
    id_words = buf[start:end]
    ids = id_words.view(torch.long)
    return buf, (buf[:width][None], ids[None], buf[end:][None])


def _packet(device, width=768, k=10):
    _, views = allocate_packet(device, width, k)
    return views


def host_projection(m, count, key, i, example, start=0):
    """Restore native EXL3 tile order from the frequency-ranked CPU arena."""
    from exllamav3.model.moe_cpu_host import _copy_unpacked
    host, layer = m.cpu_host, m.cpu_layer_idx
    for local in range(start, start + count):
        if not host.promote_ready(layer, local):
            from .checkpoint_transfer import read_projection
            first = m.cpu_split_first - m._split_spares + start
            return read_projection(m, i, first, count, example)
    spec = host.specs[layer]
    layout, _ = host._stream_layout(spec)
    size = spec["proj_bytes"][i]
    offset = sum(spec["proj_bytes"][:i])
    assert example.bias is None and size == example.trellis.nbytes
    packed = torch.empty((count,*example.trellis.view(torch.int16).shape),dtype=torch.int16)
    for c in range(count):
        chunk, pos = host.layer_blocks[layer][start+c]
        pos = (pos + offset)//2
        src = host.arena_views[chunk][pos:pos+size//2].view(packed.shape[1:])
        _copy_unpacked(packed[c],src,*layout[i])
    aux = host.aux[layer]
    stacked = torch.stack(list(aux['suh_' + key][start:start + count]))
    u = stacked.cpu()
    v_stacked = torch.stack(list(aux['svh_' + key][start:start + count]))
    v = v_stacked.cpu()
    assert u[0].shape == example.suh.shape and v[0].shape == example.svh.shape
    return packed.view(example.trellis.dtype), u, v


@triton.jit
def send_rows(x, ids, weights, dst_x, dst_ids, dst_weights, H: tl.constexpr, K: tl.constexpr):
    send_prefill(x, ids, weights, dst_x, dst_ids, dst_weights, H, K, None, 0, 0)


@triton.jit
def send_prefill(x, ids, weights, dst_x, dst_ids, dst_weights, H: tl.constexpr, K: tl.constexpr,
                 mapping, first, end):
    row = tl.program_id(0)
    c = tl.arange(0, triton.next_power_of_2(H))
    j = tl.arange(0, triton.next_power_of_2(K))
    a = row*H+c
    b = row*K+j
    tl.store(dst_x+a, tl.load(x+a, c < H, 0.), c < H)
    expert = tl.load(ids+b, j < K, -1)
    if mapping is not None:
        owned = (expert >= first) & (expert < end)
        slot = tl.load(mapping+expert, owned, 0)
        expert = tl.where(owned & (slot == -1), expert, -1)
    tl.store(dst_ids+b, expert, j < K)
    tl.store(dst_weights+b, tl.load(weights+b, j < K, 0.), j < K)

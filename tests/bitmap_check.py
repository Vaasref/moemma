"""Run under TRITON_INTERPRET=1 in a fresh interpreter."""
from types import SimpleNamespace
import torch

from moemma.runtime import bitmap
from moemma.providers.protocol.bitmap import selections


def receive(order, node, source, frame=None):
    from moemma.runtime.bitmap_kernels import acquire, deliver
    if frame is None:
        frame = order.bank
    lookup = torch.full((512,), -1, dtype=torch.int32)
    spec = order.assignments[node][0]
    for index in range(spec.count):
        lookup[order.priority[spec.start + index]] = index
    ids = torch.empty((len(frame.span), order.k), dtype=torch.long)
    units = torch.empty_like(ids, dtype=torch.half)
    slots = torch.empty_like(ids, dtype=torch.int32)
    acquire[(len(frame.span),)](frame.bitmap, frame.address, lookup, ids, units, slots,
                                512, order.k, order.layout.size, order.first, 32)
    deliver[(ids.numel(),)](source, slots, frame.outputs, frame.available, 8)
    return ids, units, slots


def build(index, rolling, rows=1):
    width, k, experts = 8, 10, 512
    device = torch.device("cpu")
    layer = SimpleNamespace(expert_size=width, routing_cfg=SimpleNamespace(routed_scaling_factor=1.))
    priority = list(range(experts))
    priority[50], priority[31] = priority[31], priority[50]
    r = SimpleNamespace(index=index, layer=layer, priority=priority, depth=4, precision=0.,
                        late_required=.5, late_additional=.125)
    routes = torch.full((56 * rows,), -1, dtype=torch.long)
    base = torch.zeros_like(routes, dtype=torch.float)
    extra = torch.zeros_like(base)
    ports = []
    assignments = []
    for i, start in enumerate((16, 48)):
        port = SimpleNamespace(flag=torch.zeros(1, dtype=torch.long), shift=-start,
                               output=torch.zeros(rows, k, width), worker=None, mailbox=None)
        ports.append(port)
        assignments.append((SimpleNamespace(start=start, count=32), None))
    for row in range(rows):
        base[row * 20] = 1.
        left = 24 * rows + row * k
        right = 40 * rows + row * k
        routes[left:left+2] = torch.tensor([16, 0])
        routes[right] = 2
        base[left] = 1.
        extra[left+1] = 1.
        base[right] = 1.
        ports[0].output[row, 0] = 2.
        ports[0].output[row, 1] = 4.
        ports[1].output[row, 0] = 8.
    ranks = torch.arange(k)
    batch = SimpleNamespace(runtime=r, rows=rows, k=k, device=device, experts=experts, banks=rolling,
                            routes=routes, channels=(base, extra), ports=ports,
                            partials=torch.ones(rows, 10, width),
                            logits=torch.zeros(rows, experts), top=ranks.repeat(rows, 1),
                            ids=torch.zeros(rows, k), out=torch.zeros(rows, width),
                            owners=torch.zeros(experts), rank_io=(), cache=None)
    order = bitmap.Order(batch, assignments)
    order.bind(batch)
    order.bind_merge(batch, batch.owners, batch.owners)
    return batch, order


def check_prompt(batch, order):
    from moemma.runtime.bitmap_prefill import prepare, reduce_prompt
    ids = torch.full((2, 10), 1, dtype=torch.long)
    ids[0, :3] = torch.tensor([16, 50, 32])
    coeff = torch.ones_like(ids, dtype=torch.half)
    coeff[0, :3] = torch.tensor([.5, .25, .75])
    mapping = torch.arange(512)
    mapping[16:] = -1
    mapping[32] = 3
    batch.owners = torch.zeros(512, dtype=torch.int32)
    batch.owners[16:48] = 1
    batch.owners[48:80] = 2
    frame = bitmap.Frame(order.layout, 2, 10, "cpu")
    prepare[(2,)](torch.ones(2, 8, dtype=torch.half), *frame.destinations(), ids, coeff, mapping, batch.owners,
                  order.priority, frame.weights, frame.available, 2, order.first, 8, 512, 10,
                  order.layout.size)
    for i, port in enumerate(batch.ports):
        _, units, _ = receive(order, i, port.output, frame)
        assert units[0].sum() == 1 and not units[1].any()
    assert ids[0, 2] == 3
    reduce_prompt[(2,)](*frame.arrays(), batch.out, frame.capacity, order.width)
    assert torch.all(batch.out[0] == 3.)


def check_peer(batch, order):
    from moemma.workers.rocm.returns import unpack, scatter, release
    lookup = torch.full((512,), -1, dtype=torch.int32)
    lookup[16], lookup[32] = 0, 16
    bank = order.bank
    x = torch.empty(2, 8, dtype=torch.half)
    picks = torch.empty(2, 10, dtype=torch.long)
    units = torch.empty_like(picks, dtype=torch.half)
    slots = torch.empty_like(picks, dtype=torch.int32)
    unpack[(2,)](bank.input, bank.bitmap, bank.address, lookup, x, picks, units, slots,
                 2, 8, 512, 10, order.layout.size, order.first)
    assert picks[:, :2].tolist() == [[0, 16], [0, 16]]
    assert slots[:, :2].tolist() == [[0, 2], [20, 22]]
    assert torch.equal(x, bank.input)
    receipts = torch.zeros_like(bank.available, dtype=torch.int32)
    scatter[(20,)](batch.ports[0].output, slots, bank.outputs, receipts, 8)
    release[(1,)](receipts, bank.available, 40)
    assert bank.available.sum() == 4


def check_softmax():
    from moemma.runtime.softmax_kernels import choose
    batch, _ = build(1, None)
    batch.runtime.layer.gated = True
    batch.runtime.layer.interm_div = 1.
    batch.partials = None
    batch.runtime.precision = 1.
    batch.k = 4
    batch.ids = torch.empty(1, 4)
    batch.logits.fill_(-20.)
    batch.logits[0, [0, 16, 32, 50]] = 0.
    batch.plans = torch.zeros(1, 600)
    batch.out.fill_(1.)
    assignments = []
    for i, start in enumerate((16, 48)):
        assignments.append((SimpleNamespace(start=start, count=32), None))
        port = batch.ports[i]
        port.output = port.output[:, :4].contiguous()
        port.flag.fill_(1)
    order = bitmap.Order(batch, assignments)
    order.bind(batch)
    order.bind_merge(batch, batch.plans, batch.plans)
    bounds = torch.tensor([[0, 16, 4, 0], [16, 48, 4, -16], [48, 80, 4, -48]], dtype=torch.int32)
    choose[(3,)](batch.logits, batch.top, bounds, batch.plans, batch.plans, batch.plans,
                 batch.routes, torch.zeros_like(batch.routes, dtype=torch.half), torch.zeros(3),
                 batch.channels, torch.zeros(11), 512, 4, 3, 1, False, 64, 1., False, 4)
    order.publish(torch.zeros(8, dtype=torch.half))
    for i, port in enumerate(batch.ports):
        receive(order, i, port.output)
    order.finish(1)
    torch.testing.assert_close(batch.out, torch.full_like(batch.out, 15/4))


def interpreted(kernel, *args, grid, pointers=()):
    def launch(*values):
        for i, pointer in zip(pointers, values, strict=True):
            assert args[i].data_ptr() == pointer
        kernel[(grid,)](*args)
    return launch


def exercise():
    bitmap.bind_buffers = interpreted
    rolling = bitmap.RollingBanks("cpu")
    first, a = build(0, rolling)
    second, b = build(1, rolling)
    sequence = torch.arange(8, dtype=torch.half)
    inputs = sequence.view(1, 8)
    a.publish(inputs)
    _, mask, offset = a.layout.unpack(a.bank.span[0].numpy())
    assert offset == 0
    assert list(selections(mask, mask)) == [(16, 0), (31, 1), (32, 2)]
    ids, _, slots = receive(a, 0, first.ports[0].output)
    assert slots[0, :2].tolist() == [0, 2]
    assert ids[0, :2].tolist() == [0, 16]
    a.finish(1)
    torch.testing.assert_close(first.out, torch.full_like(first.out, 7/3))
    assert not a.bank.available.any()
    receive(a, 1, first.ports[1].output)
    b.publish(inputs)
    b.finish(1)
    torch.testing.assert_close(second.out, torch.full_like(second.out, 5/1.5))
    assert rolling.recovered.tolist() == [1, 0]
    b.finish(1)
    assert torch.all(second.out == 1)
    second.ports[0].flag.fill_(1)
    first.routes.fill_(-1)
    a.publish(inputs)
    a.finish(2)
    assert torch.all(first.out == 1)
    ids, units, _ = receive(a, 0, first.ports[0].output)
    assert torch.all(ids == -1) and not units.any()
    multi, order = build(2, None, 2)
    order.publish(inputs.repeat(2, 1))
    multi.ports[0].flag.fill_(2)
    multi.ports[1].flag.fill_(2)
    check_peer(multi, order)
    receive(order, 1, multi.ports[1].output)
    order.finish(2)
    torch.testing.assert_close(multi.out, torch.full_like(multi.out, 15/4))
    check_prompt(multi, order)
    check_softmax()


if __name__ == "__main__":
    exercise()

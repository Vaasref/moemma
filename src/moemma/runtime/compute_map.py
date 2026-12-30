"""Time local decode costs. Worker timings are diagnostic only."""
from statistics import median
from time import perf_counter

import torch

from .bitmap import Frame
from .haste import STEP_US
from .publication import Channel
from .timing import measure

MULTIPLE = 3


def packet_width(count, k):
    return max(1, (count + k - 1) // k) * k


def local_packet(layer, count, sweep):
    k = layer.num_experts_per_tok
    width = min(packet_width(count, k), decode_capacity(layer))
    indices = torch.arange(width, device=layer.device)
    indices = (indices + sweep * k) % (layer.cpu_split_first - layer._split_spares)
    ids = indices.view(1, width)
    ids[:, count:] = -1
    weights = torch.ones((1, width), device=layer.device, dtype=torch.half)
    weights[:, count:] = 0
    return layer.bc, ids, weights


def representatives(items, count=5):
    if len(items) <= count:
        return items
    result = []
    for i in range(count):
        result.append(items[i * (len(items) - 1) // (count - 1)])
    return result


def local_curve(layers, first, last):
    layer = layers[0]
    width = layer.expert_size
    x = torch.ones((1, width), device=layer.device, dtype=torch.half)
    size = last - first + 1
    samples = []
    for count in range(size):
        samples.append([])

    def run(packet):
        block, ids, weights = packet
        block.run_bszN(x, ids, weights, False, False)

    for sweep in range(3):
        for i in range(size):
            index = (i + sweep * size // 3) % size
            packets = []
            for sample in layers:
                packets.append(local_packet(sample, first + index, sweep))
            samples[index].extend(measure(run, packets, 3, 1, torch.cuda))
    curve = []
    for values in samples:
        curve.append(median(values))
    return curve


def shared_time(batches):
    packets = []
    for batch in batches:
        layer = batch.runtime.layer
        if layer.shared_experts and not layer.bc_sh_exp:
            x = torch.ones((1, 1, layer.hidden_size), device=batch.device, dtype=torch.half)
            packets.append((layer.shared_experts, x))
    if not packets:
        return 0.

    def run(packet):
        shared, x = packet
        shared.forward(x, {"use_lora": False})

    times = measure(run, packets, 5, 2, torch.cuda)
    return median(times)


def probe_orders(exchange, name, group):
    reader = exchange.workers[name]
    samples = representatives(group)
    probes = []
    for order in samples:
        engine = reader.engines[order.channel]
        ranks = []
        for rank, physical in enumerate(engine.lookup):
            if physical >= 0:
                ranks.append(order.first + rank)
        capacity = getattr(engine.worker, "probe_capacity", order.k)
        engine.probe_widths = [order.k]
        for multiple in range(2, MULTIPLE + 1):
            width = multiple * order.k
            if width <= capacity and width - order.k < len(ranks):
                engine.probe_widths.append(width)
        probes.append((order, engine, ranks))
    return probes


def worker_packet(exchange, probe, count):
    order, engine, ranks = probe
    width = packet_width(count, order.k)
    if width not in engine.probes:
        width = order.k
    channel = Channel(exchange)
    channel.key = engine.probes[width]
    channel.count = 1
    rows = max(1, (count + width - 1) // width)
    frame = Frame(order.layout, rows, width, order.device)
    frame.input.fill_(1)
    for row in range(rows):
        start = row * width
        frame.expected[row] = min(width, count - start)
        mask = 0
        for rank in ranks[start:min(start + width, count)]:
            mask |= 1 << rank
        data = bytearray(mask.to_bytes(order.layout.words * 4, "little"))
        frame.bitmap[row].copy_(torch.frombuffer(data, dtype=torch.int32))
        frame.address[row] = start * order.width * 4
    return channel, frame


def worker_curve(exchange, probes, k):
    stream = torch.cuda.current_stream(exchange.device)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def run(channel, frame):
        frame.available.zero_()
        begin.record(stream)
        channel.publish(frame, stream)
        frame.wait_for_slots(exchange)
        end.record(stream)
        end.synchronize()
        return 1000 * begin.elapsed_time(end)

    curve = []
    maximum = MULTIPLE * k
    single = maximum
    for order, engine, ranks in probes:
        maximum = min(maximum, len(ranks))
        single = min(single, max(engine.probes))
    samples = []
    for count in range(maximum + 1):
        samples.append([])
    for sweep in range(3):
        for i in range(maximum + 1):
            count = (i + sweep * (maximum + 1) // 3) % (maximum + 1)
            for probe in probes:
                channel, frame = worker_packet(exchange, probe, count)
                run(channel, frame)
                channel, frame = worker_packet(exchange, probe, count)
                samples[count].append(run(channel, frame))
                if int(frame.available.sum()) != count:
                    raise RuntimeError(f"Incomplete calibration packet at {count} picks")
    for times in samples:
        curve.append(median(times))
    return dict(round_trip_us=curve, single_pass=min(single, maximum))


def capacity(curve, deadline):
    count = 0
    for picks, cost in enumerate(curve):
        if cost <= deadline:
            count = picks
    return count


def limits(local, k, allowance):
    optional = []
    for hits, cost in enumerate(local[:k + 1]):
        plateau = capacity(local, cost * 1.01 + allowance)
        optional.append(max(1, hits, plateau))
    return optional


def decode_capacity(layer):
    k = layer.num_experts_per_tok
    slots = layer._bszn_cap() * k
    if torch.version.hip:
        # exl3_rocm_moe_decode_fits checks slots and segment counters.
        projections = 2 if layer.gated else 1
        width = max(layer.expert_size, projections * layer.intermediate_size_padded)
        segments = max(1, (width + 127) // 128)
        slots = min(slots, 160, 32768 // segments)
    return min(slots, layer.cpu_split_first - layer._split_spares)


@torch.inference_mode()
def prepare(layers, streams, args):
    diagnostic = getattr(args, "decode_timing", None)
    if not getattr(args, "expert_returns", False) or not (args.haste or diagnostic):
        return
    eligible = []
    for layer in layers:
        if decode_capacity(layer) >= layer.num_experts_per_tok:
            eligible.append(layer)
    if not eligible:
        return
    started = perf_counter()
    k = eligible[0].num_experts_per_tok
    samples = representatives(eligible)
    maximum = min(map(decode_capacity, samples))
    local = local_curve(samples, 0, k)
    steps = STEP_US if 0 < args.haste < 1 else STEP_US[:1]
    deadline = max(local) * 1.01 + max(steps)
    while len(local) <= maximum:
        end = min(maximum, len(local) - 1 + k)
        band = local_curve(samples, len(local), end)
        local.extend(band)
        if min(band) > deadline and (not diagnostic or end >= MULTIPLE * k):
            break
    tables = []
    for step in steps:
        tables.append(limits(local, k, step))
    streams.local_tables = tables
    streams.local_curve = local
    streams.local_seconds = perf_counter() - started


def describe(name, curve):
    values = []
    for value in curve:
        values.append(f"{value:.1f}")
    print("Decode timing |", name, f"| µs for 0..{len(curve)-1} picks |", " ".join(values))


@torch.inference_mode()
def start(runtimes, exchange, report=None):
    if not report:
        exchange.start()
        return
    batches = []
    orders = {}
    for runtime in runtimes:
        batch = runtime.batch
        if not batch.order or runtime.primary < batch.k:
            continue
        batches.append(batch)
        for spec, _ in batch.order.assignments:
            group = orders.setdefault(spec.device.name, [])
            group.append(batch.order)
    probes = {}
    for name, group in orders.items():
        probes[name] = probe_orders(exchange, name, group)
    exchange.start()
    if not batches:
        print("Decode timing unavailable without a routed layer with K local experts")
        return
    started = perf_counter()
    with torch.cuda.device(exchange.device):
        samples = representatives(batches)
        k = batches[0].k
        streams = batches[0].streams
        local = streams.local_curve
        from .decode_timing import Profile
        describe("main", local)
        shared = shared_time(samples)
        workers = {}
        if exchange.native:
            for name, group in probes.items():
                workers[name] = worker_curve(exchange, group, k)
                describe(name, workers[name]["round_trip_us"])
        else:
            print("Worker timing unavailable without native HIP readers")
        elapsed = perf_counter() - started + streams.local_seconds
        print(f"Decode timing | shared {shared:.1f} µs | calibrated in {elapsed:.3f} s")
        return Profile(report, samples, dict(k=k, local_us=local, shared_us=shared,
                                            workers=workers, sweep_s=elapsed))

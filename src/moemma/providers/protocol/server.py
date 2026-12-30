"""Standalone local worker endpoint. Requires NumPy and the worker's own backend."""
from dataclasses import dataclass
import json
import os
import sys

import numpy as np

from .bootstrap import OWN, EXL3, MAX_MANIFEST, check_manifest, read_exact, read_block, read_experts
from .evaluation import evaluate
from .bitmap_ipc import Endpoint, BIND, ORDER
from .shared import Slot
from .wire import CONFIG, REQUEST, MAGIC, EXPERT_ROWS, MAX_ROWS, check_config, slot_bytes


@dataclass(frozen=True)
class Config:
    layers: int
    count: int
    width: int
    hidden: int
    k: int
    projections: int
    mode: bytes = MAGIC
    model_id: str | None = None
    assignments: dict | None = None


def startup(source):
    header = read_exact(source, CONFIG.size)
    magic, *fields = CONFIG.unpack(header)
    check_config(*fields)
    if magic == MAGIC:
        config = Config(*fields)
        return config, matrices(source, config)
    if magic not in (OWN, EXL3):
        raise ValueError("Unsupported worker wire version")
    manifest = json.loads(read_block(source, MAX_MANIFEST))
    check_manifest(manifest, fields[0], fields[1])
    config = Config(*fields, magic, manifest["model_id"], dict(manifest["layers"]))
    stream = read_experts(source, manifest) if magic == EXL3 else iter(())
    return config, stream


def matrices(source, config):
    size = 2 * config.width * config.hidden
    for _ in range(config.layers * config.count * config.projections):
        data = read_exact(source, size)
        yield np.frombuffer(data, dtype="<f2")


def open_slot(config):
    if "--slot" not in sys.argv:
        return None
    index = sys.argv.index("--slot")
    fd = int(sys.argv[index + 1])
    try:
        if os.fstat(fd).st_size != slot_bytes(config.width, config.k):
            raise ValueError("Invalid shared slot size")
        return Slot(fd, sys.argv[index + 2], sys.stdin.fileno())
    finally:
        os.close(fd)


def dispatch(worker, config, packet, slot):
    epoch, layer, mode = REQUEST.unpack(packet)
    rows = mode & ~EXPERT_ROWS
    if not 1 <= rows <= MAX_ROWS or layer >= config.layers:
        raise ValueError("Invalid work order")
    count = rows * config.k
    size = 8 * count + rows * config.width * 2
    data = slot.mapping if slot else read_exact(sys.stdin.buffer, size)
    ids = np.ndarray((rows, config.k), "<i4", data)
    weights = np.ndarray(ids.shape, "<f4", data, 4 * count)
    inputs = np.ndarray((rows, config.width), "<f2", data, 8 * count)
    separate = bool(mode & EXPERT_ROWS)
    result = evaluate(worker, layer, epoch, inputs, ids, weights, separate)
    expected = (rows, config.k, config.width) if separate else inputs.shape
    array = np.ascontiguousarray(result, dtype="<f4")
    if array.shape != expected:
        raise ValueError("Invalid worker reply shape")
    if slot:
        slot.reply(packet, array)
    else:
        sys.stdout.buffer.write(packet)
        sys.stdout.buffer.write(array.tobytes())
        sys.stdout.buffer.flush()


def serve(factory):
    source = sys.stdin.buffer
    config, stream = startup(source)
    slot = open_slot(config)
    endpoint = Endpoint(config)
    worker = factory(config, stream)
    try:
        if next(stream, None) is not None:
            raise ValueError("Worker did not consume the full expert bank")
        sys.stdout.buffer.write(config.mode)
        sys.stdout.buffer.flush()
        while True:
            packet = slot.receive(1, REQUEST.size) if slot else source.read(REQUEST.size)
            if not packet:
                return
            if slot and REQUEST.unpack(packet)[2] in (BIND, ORDER):
                endpoint.dispatch(worker, slot, packet)
            else:
                dispatch(worker, config, packet, slot)
    finally:
        worker.close()
        if slot:
            slot.close()

"""Assignment-aware worker startup. Inference packets are the same in every mode."""
import json
from struct import Struct

OWN = b"MA01"
EXL3 = b"MX01"
SIZE = Struct("<I")
MAX_MANIFEST = 16 << 20
MAX_EXPERT = 1 << 30


def read_exact(source, size):
    data = source.read(size)
    if len(data) != size:
        raise EOFError("Incomplete worker packet")
    return bytearray(data)


def read_block(source, limit):
    size, = SIZE.unpack(read_exact(source, SIZE.size))
    if not 0 < size <= limit:
        raise ValueError("Invalid worker startup block size")
    return read_exact(source, size)


def write_block(channel, data, limit):
    if not 0 < len(data) <= limit:
        raise ValueError("Invalid worker startup block size")
    channel.write(SIZE.pack(len(data)))
    channel.write(data)


def check_manifest(manifest, layers, count):
    if not isinstance(manifest.get("model_id"), str) or not manifest["model_id"]:
        raise ValueError("Expected a model identifier")
    entries = manifest.get("layers")
    if not isinstance(entries, list) or len(entries) != layers:
        raise ValueError("Expected all routed layers in order")
    seen = set()
    for name, ids in entries:
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("Invalid layer name")
        seen.add(name)
        if not isinstance(ids, list) or len(ids) > count:
            raise ValueError("Invalid expert assignment")
        for expert in ids:
            if type(expert) is not int or expert < 0:
                raise ValueError("Invalid checkpoint expert ID")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate expert assignment")


def manifest_for(spec, model_id):
    entries = []
    for key in spec.layer_keys or spec.assignments:
        ids = spec.assignments.get(key, ())
        entries.append([key, list(ids)])
    manifest = dict(model_id=model_id, layers=entries)
    check_manifest(manifest, len(entries), spec.count)
    return manifest


def send_assignment(channel, manifest, experts):
    document = json.dumps(manifest, separators=(",", ":"))
    write_block(channel, document.encode("utf-8"), MAX_MANIFEST)
    if experts is None:
        return
    from safetensors.torch import save
    stream = iter(experts)
    for layer, ids in manifest["layers"]:
        for slot, expert in enumerate(ids):
            item = next(stream, None)
            if item is None or (item.layer, item.slot, item.expert) != (layer, slot, expert):
                raise ValueError("Wrong EXL3 expert order")
            tensors = {}
            for name, fields in item.projections.items():
                for field, value in fields.items():
                    tensors[name+"."+field] = value
            write_block(channel, save(tensors), MAX_EXPERT)
    if next(stream, None) is not None:
        raise ValueError("Unexpected extra expert")


def read_experts(source, manifest):
    for _, ids in manifest["layers"]:
        for _ in ids:
            yield bytes(read_block(source, MAX_EXPERT))

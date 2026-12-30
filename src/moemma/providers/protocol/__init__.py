"""Worker protocol v1. Importable without a device runtime or model library."""
from dataclasses import dataclass
from enum import Enum

VERSION = 1


class WeightInput(Enum):
    """Where the worker obtains its expert parameters."""
    OWN = "own"
    EXL3 = "exl3"


class Access(Enum):
    """Where the result travels. Independent of process and weight placement."""
    DIRECT = "direct"
    HOST = "host"


@dataclass
class BitmapPort:
    """Direct readers write into the bank. Tile readers provide output scratch."""
    worker: object
    shift: int = 0
    output: object = None
    access: Access | None = None


@dataclass
class Port:
    """Aggregate transport used by explicit submit/collect callers."""
    worker: object
    output: object
    flag: object
    shift: int
    publish: object = None
    bind_sum: object = None
    mailbox: object = None
    access: Access | None = None
    order: object = None
    returned_ranks: object = None


def validate_access(spec, port):
    name = spec.device.name
    if port.access is None:
        port.access = spec.access
    if not isinstance(port.access, Access):
        raise ValueError(f"{name} must select HOST or DIRECT result access")


def validate_output(spec, output, device, rows, width):
    import torch

    if (output is None or output.dtype != torch.float32 or output.device != device
            or output.numel() < rows * width or not output.is_contiguous()):
        raise ValueError(f"{spec.device.name} must provide contiguous FP32 rows on main")


def validate_port(spec, port, device, rows, width, exchange=False, ranks=False):
    import torch

    validate_access(spec, port)
    validate_output(spec, port.output, device, rows, width)
    name = spec.device.name
    if not callable(getattr(port.worker, "submit", None)):
        raise TypeError(f"{name} must implement submit for aggregate dispatch")
    if port.mailbox is not None and not callable(getattr(port.mailbox, "take", None)):
        raise TypeError(f"{name} must implement mailbox.take")
    flag_type = torch.uint64 if exchange else torch.long
    flag_size = 1
    if exchange:
        flag_size = 3 if ranks else 2
    if (port.flag.dtype != flag_type or port.flag.device != device
            or port.flag.numel() != flag_size or not port.flag.is_contiguous()):
        raise ValueError(f"{name} must publish contiguous FP32 rows and a compatible signal on main")


def projection_addresses(tables, name, size, count):
    """An incomplete optional peer export leaves the host source in place."""
    if not isinstance(tables, dict):
        return None
    entry = tables.get(name)
    if not isinstance(entry, (tuple, list)) or len(entry) != 2:
        return None
    actual, addresses = entry
    if actual != size or not isinstance(addresses, (tuple, list, range)) or len(addresses) != count:
        return None
    for address in addresses:
        if not isinstance(address, int) or not 0 < address < 2**63 or address % 2:
            return None
    return addresses

"""One fixed-size work order. All offsets are bytes from the start of the order."""
from dataclasses import dataclass
import struct


def byte_view(data):
    view = memoryview(data)
    return view.cast("B")


@dataclass(frozen=True)
class Layout:
    width: int
    experts: int

    def __post_init__(self):
        if min(self.width, self.experts) < 1:
            raise ValueError("Empty work order geometry")

    @property
    def words(self):
        return (self.experts + 31) // 32

    @property
    def mask_offset(self):
        return (2 * self.width + 3) & -4

    @property
    def bank_offset(self):
        return (self.mask_offset + self.words * 4 + 7) & -8

    @property
    def size(self):
        return self.bank_offset + 8

    def pack(self, activation, execution, bank):
        data = bytearray(self.size)
        row = byte_view(activation)
        if len(row) != 2 * self.width or execution < 0 or execution.bit_length() > self.experts:
            raise ValueError("Work order does not match binding")
        data[:len(row)] = row
        size = self.words * 4
        data[self.mask_offset:self.mask_offset + size] = execution.to_bytes(size, "little")
        struct.pack_into("<Q", data, self.bank_offset, bank)
        return data

    def unpack(self, data):
        view = byte_view(data)
        if len(view) != self.size:
            raise ValueError("Invalid packet size")
        bank, = struct.unpack_from("<Q", view, self.bank_offset)
        mask = int.from_bytes(view[self.mask_offset:self.mask_offset + self.words * 4], "little")
        if mask.bit_length() > self.experts:
            raise ValueError("Nonzero bitmap padding")
        return view[:self.width * 2], mask, bank


def selections(execution, residency):
    """Yield (global ID, bank slot) in priority order, skipping unowned bits."""
    local = execution & residency
    while local:
        bit = local & -local
        yield bit.bit_length() - 1, (execution & (bit - 1)).bit_count()
        local ^= bit

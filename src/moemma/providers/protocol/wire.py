from struct import Struct

CONFIG = Struct("<4sIIIIII")
REQUEST = Struct("<QII")
REPLY = REQUEST
MAGIC = b"ME04"
EXPERT_ROWS = 1 << 31
WIDTH = 768
HIDDEN = 4096
MATRIX_BYTES = WIDTH * HIDDEN * 2

MAX_ROWS = 8
TRAILER = 64
STATE_OFFSET = 32


def check_config(layers, count, width, hidden, k, projections):
    if not (1 <= layers <= 1024 and 1 <= count <= 512 and 1 <= k <= 10
            and projections in (2, 3) and 1 <= width <= 32768 and 1 <= hidden <= 32768):
        raise ValueError("Invalid bank header")


def slot_bytes(width, k):
    stride = max(8 * k + 2 * width, 4 * k * width)
    capacity = (MAX_ROWS * stride + 63) // 64 * 64
    return capacity + TRAILER

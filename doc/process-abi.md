# Local process ABI

The [host adapter](providers.md) implements the [worker standard](worker-protocol.md)
over shared memory. This page describes its binary layout.

## Shared bitmap orders

The [bitmap endpoint](../src/moemma/providers/protocol/bitmap_ipc.py) uses the same
shared slot and 16-byte control header as the compatibility path. The
header fields are a uint64 tag, a uint32 payload size in bytes and a
uint32 operation. Integers and floats use little-endian storage.

| Operation | Tag | Payload |
| --- | --- | --- |
| `0x40000000` | Layer index | uint32 global expert count followed by uint32 global IDs in local storage order |
| `0x10000000` | Increasing publication sequence | One [work order](worker-protocol.md#4-work-orders) |

The [layout](../src/moemma/providers/protocol/bitmap.py) starts with W FP16 values,
aligns the uint32 bitmap to four bytes and aligns the uint64 return
offset to eight bytes. The offset identifies the row's vector area in
the main-side bank. Only setup echoes a header. For an order, the
publisher sets the wake word to `1 | ((1 + sequence % 0x1fffffff) << 2)`.
The process remembers its last wake word privately. Bit 1 is reserved
for sleeping on the futex. The process writes each selected FP32 vector at
byte offset `4 * local_pick * width` in the shared region. The K FP32
flags immediately before the trailer start at zero. After writing each
vector the worker releases its flag as 1. The adapter acquires the flag,
clears it, and forwards that vector to the corresponding global slot.
The adapter skips empty local selections. The worker receives
no merge weights. The control word at trailer offset 36 holds RUN (0),
CANCEL (1) or STOP (2). Cancellation discards outstanding replies.
The host resumes only after the exchange lock is released. Shutdown
uses one five-second grace period across the worker set.

## Launch and setup

Subclass [ProcessProvider](../src/moemma/providers/process.py) and supply discovery,
`command(spec)` and `model_id(spec)`. Use a stable identifier for the exact
model revision. The child can use [serve(factory)](../src/moemma/providers/protocol/server.py)
or implement the [binary layout](../src/moemma/providers/protocol/me04.h). The factory
receives a config and an iterator, consumes setup data and returns the
portable evaluator described in the [provider guide](providers.md#portable-implementation). It must reject incompatible assignments before
acknowledging setup. See the [standalone example](../examples/reference_provider/process_worker.py)
and [adapter tests](../tests/test_worker_protocol.py).

All integers are little-endian. Startup on stdin uses four magic bytes
and six uint32 values in order, layers, maximum local count, width, hidden
width, K and projection count. Limits are 1–1024 layers, 1–512 local
experts per layer maximum, 1–32768 for both widths, K 1–10 and two or
three projections. A block is a uint32 length followed by that many bytes.

| Magic | Data following the header |
| --- | --- |
| MA01 | One UTF-8 JSON assignment block. The process owns the weights. |
| MX01 | The same assignment, then one safetensors block per assigned expert in layer and slot order. Tensor names are projection.field, such as u.trellis. |
| ME04 | Compatibility mode for the isolated Torch backend. Uniform count, dense FP16 matrices in layer and slot order, optional gate then up then down. Up and gate have shape W × hidden, down has shape hidden × W. |

The assignment is a JSON object with `model_id` and ordered `layers`, for
example `{"model_id":"revision-7","layers":[["layer0",[]],["layer1",[7,3]]]}`.
The manifest limit is 16 MiB and each expert block is limited to 1 GiB.
The child echoes the four magic bytes on stdout once ready. Reserve stdout
for protocol data. EOF or peer exit closes the session.

## Aggregate and pipe compatibility requests

One request is outstanding per process. The 16-byte request header is
uint64 epoch, uint32 layer and uint32 mode. Bit 31 requests separate
returns. Remaining bits specify R from 1 to 8. Payloads are contiguous,
row-major, in order of int32 IDs [R,K], FP32 coefficients [R,K] and
FP16 inputs [R,W]. Echo the header exactly and return FP32 output in the
agreed shape. The main adapter validates the header before publication.

On Linux the launcher appends `--slot FD LIBRARY`. Map the inherited
memfd shared and use the supplied [handoff library](../src/moemma/providers/protocol/handoff.c).
Payload starts at byte zero. Reserve 64 trailing bytes after rounding
the largest eight-row payload to 64-byte alignment. The trailer starts
with the header and holds the atomic ownership word at offset 32.
Main owns the initial slot. Main publishes to owner 1, the worker acquires
it, consumes inputs, writes results and publishes back to owner 0. Use
`acquire_slot(state, owner, peer_fd, spin_us)` and `publish(state, owner)`.
Acquisition returns 1 for ownership, 0 for disconnect and −1 for failure.
The worker monitors stdin and main monitors child stdout. The library owns
the sleep bit. Never retain slot views after handing off ownership.
Without a slot, headers and payloads use the same byte order on stdin
and stdout. See [process configuration](providers.md#isolated-processes).

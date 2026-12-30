# Main and auxiliary nodes

The main node owns the model state, router, expert placement, haste policy,
mass accounting and merge. An auxiliary node evaluates assigned experts.
The [work order design](worker-protocol.md#4-work-orders) supplies one
activation, a bitmap and a return bank reference. The worker knows
its expert weights and activation function from initialization.
It has no use for the tokenizer, attention,
KV cache, sampling, speculative rollback or the rest of the model.

## Result delivery

The standard path publishes one [order](worker-protocol.md#4-work-orders)
per activation. Readers produce [per-expert returns](#per-expert-returns).
The [letterbox](letterboxes.md) holds the weights, slot availability
and vectors. Only the main node reads the weights.

| Phase | Current results | Previous layer |
|---|---|---|
| Prefill | Wait for every requested slot after applying the prompt quota | Never read |
| Single-token generation | Follow the layer's wait policy | Include eligible late results when letterboxes are enabled |
| MTP verification | One wait decision for the batch, separate slots per row | Never read |

## Autonomous workers

### Host CPU placement

The host chooses CPU affinity. This requires no worker protocol fields.
The placement goal is to keep the thread driving inference free to run
while readers watch for orders and wait for device writes.

1. Respect the CPUs available to the host before reserving cores.
   Group logical processors by physical core using the system topology.
2. Where capacity permits, reserve a physical core for the main host.
   Prefer one logical processor per remaining core for CPU expert math.
3. Give reader threads unused logical processors on separate cores.
   With simultaneous multithreading (SMT), these can be siblings of
   CPU compute threads. They share execution resources, so measure
   both expert throughput and host scheduling delay.
4. If there are too few processors or no affinity support, allow shared
   scheduling. Worker compatibility is independent of CPU placement.

On Linux, [reader placement](../src/moemma/runtime/reader_affinity.py) runs once
when the CPU pool has automatically reserved host capacity. It applies
only to internal reader threads. Explicit `EXL3_MOE_HOST_LPS`, disabled
CPU pinning and unavailable spare processors leave the inherited mask
in place. External worker processes manage their own compute threads.

### Publication and completion

The [exchange](../src/moemma/runtime/publication.py) holds one published span per
session. At startup each worker registers its layer and shape handlers
and starts a persistent reader thread. The main node writes the orders,
records a device event for their visibility and advances the shared
sequence by the number of activations. A single notification wakes readers.
There is no per-worker call in this path.

On Linux with HIP, sessions using ROCm, Vulkan and CPU bitmap workers can run
the [reader loops](../src/moemma/runtime/native/readers.h) in C++. Initialization
prepares the kernel handles and storage for each registered shape.
The [CPU reader](../src/moemma/workers/cpu/stage.py) decodes the bitmap directly into
the mapped CPU slot. It copies an activation only for selected local picks.
The CPU reserves enough space for both verification and prefill. With
the default HIP prefill policy it groups up to 256 prompt rows per
handoff regardless of draft width. It submits only the rows present
in the last group.
Vulkan reads a contiguous copy of the orders in a stream callback.
Empty tiles skip execution. The Vulkan worker decodes the order once
and copies only selected vectors when staging results in RAM.
The main GPU reads selected vectors directly
from shared device storage or mapped host memory after the callback.
The peer reader reuses receipt storage and publishes availability on
the main GPU after the peer writes finish. A session with a worker
that needs the Python loop uses Python readers throughout. The same
fallback applies if the HIP extension cannot be built.

Each reader remembers the last sequence it acquired. It waits on the
publication event in its own stream before accessing the span. It may
skip superseded optional work. A reader still computing an older span
keeps that storage alive. Reusing the same layer while a reader is busy
gives the new order separate storage.

The [main node](../src/moemma/runtime/bitmap.py) keeps a private count of selected
slots per row. When it needs the results, it observes availability for
the compact prefix of that length before merging. Rows with zero picks
need no response. A reader receives the same order at every haste.
Optional merges consume the available slots immediately. If a reader
still uses a bank at reuse time, the publisher rotates to another bank.
The original bank stays alive until it can be reused safely.

The native HIP reader uses mapped flags for prefill, decode and MTP
verification when the host and device addresses match and the main GPU
passes a one-time atomic exchange test on pinned memory. The main thread
checks that its published packet is visible before reading the flags.
The pinned allocator keeps the flags alive through the GPU merge.
If either check fails, the flags stay in VRAM and a GPU check returns
a single value to the host. The result vectors stay in VRAM in both cases.

For each required slot the [host wait](../src/moemma/runtime/native/slot_wait.h)
spins for up to 128 pauses on x86. CPUs advertising MONITORX and MWAITX
then monitor the slot, recheck it and sleep for up to 65,536 timer ticks
at a time. Every wakeup rechecks availability. A timeout never authorizes
a missing result. Other CPUs continue polling with periodic yields.
The merge consumes each flag once. Workers send no acknowledgement.

## Porting a worker

Start with the [worker standard](worker-protocol.md), the [manifest
and adapter guide](providers.md) and the [process ABI](process-abi.md).
The host handles ranking, weights, wait policy and dynamic placement.

### Optional resident prefill

The [bitmap prefill adapter](../src/moemma/runtime/bitmap_prefill.py) publishes the
whole layer's prompt in one span, with one order per activation. Each
worker advances through it independently at its own kernel width.
The main GPU runs its local experts before joining the required results
at the residual addition. An explicit PP CPU budget or incomplete worker
coverage uses the native streaming fallback.

A worker with a resident prompt kernel can supply `prefill` or
`bind_prefill` for the [streaming path](runtime.md#prefill-ownership).
Explicit aggregate dispatch has a separate adapter outside the bitmap worker contract.

## Worker misses by global router rank

Add `--rank-stats runs/ranks.csv` to a local chat command. On session close
the CSV records separate PP, TG and fixed-width MTP counts per layer,
worker and global rank. Rank 1 wins the original router ordering. A rank
larger than K identifies an alternative even if it is the worker's best
local pick. Rank 0 denotes padding internally and never enters the CSV.
The measurement covers the standard worker router. Prompt rows use
logical owners before the prompt scheduler batches or streams their work.

| Phase | Unit counted | Meaning of a miss |
|---|---|---|
| PP | Original top-K pick outside main residency, including the live cache lookup | The prompt policy omitted it before dispatch. Submitted prompt work is required. |
| TG | One active auxiliary expert in a decode order | Its worker did not return this order by the merge deadline. |
| MTP | One active auxiliary expert in a verification row | Same deadline rule as TG. All computed draft rows count, including rejected drafts. |

`rows` is zero for variable prompt batches, one for decode and the window
width for verification. `ordered` includes zero-weight picks. `active`
excludes zero coefficients and rows with no assigned mass. `returned`
counts active picks delivered by the deadline. `skipped` counts omitted
PP picks. `late` includes dropped orders and equals active minus returned.
`missed` is skipped plus late. For the PP omission rate divide skipped by
ordered plus skipped. For the TG or MTP loss rate divide late by active.
Sum counts before dividing. Absent bins have zero observations.

The GPU keeps the full histograms until export. At intermediate haste,
the [wait policy](runtime.md#haste-and-precision) also tracks active and
late top-K picks in separate compact counters, even without CSV export.
Resetting the export counters leaves the waiting policy intact. Compare
timings with equivalent instrumentation.

## Per-expert returns

Standard local routing uses [bitmap orders](../src/moemma/runtime/bitmap.py) by
default. Each contiguous order contains an FP16 input, the global
execution bitmap and a 64-bit byte offset into the binding's vector
storage. The router excludes experts served by dynamic main slots.
The worker's private lookup maps selected global IDs to its own storage.
Ranks and both routing coefficients stay on the main node.

The [worker adapter](../src/moemma/runtime/worker_engine.py) uses the popcount of
all earlier selected bits to locate each result. A worker writes the
unweighted vector before releasing its availability. The merge atomically
exchanges each availability value for zero, so a concurrent write is
either consumed once or left for the next read. Decode checks the
current and preceding routed layers.
Verification uses independent current-only banks per row.
Use `--no-letterboxes` to turn off late merging or `--no-expert-returns`
to select aggregate dispatch.

With target top-K mass T, received canonical mass C and received
additional mass A, the scale is

```text
fraction = clamp((T − C) / A, 0, 1)     when A > 0, otherwise 0
alpha = (1 − precision) + precision × fraction
weight = canonical + alpha × additional
```

The merged sum is normalized by C + alpha × A and multiplied by the
model routing scale. With no available mass the routed contribution
is zero. At P1 a missing canonical pick can therefore activate many
alternatives proportionally. There is no second sort.

Rank logs count selected unit-weight jobs before the final precision blend.
Only the canonical ranks affect the slip budget.

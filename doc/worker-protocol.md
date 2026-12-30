# MoEMMA Worker Standard

## 1. Worker definition

A **worker** evaluates assigned experts for one activation vector at a
time. It reads a shared execution bitmap, computes the selected experts
it owns and publishes one unweighted vector per expert. The destination
slot identifies the contribution. The worker publishes availability
after the vector is visible.

The same contract applies to modules and separate processes.

**Must** identifies a condition of interoperability. **May** identifies
an optional capability. A worker must meet the requirements of every
capability it advertises.

## 2. Identity, manifest and initialization

### Worker ID

A public worker ID joins an implementation name and a nonnegative decimal
instance number, as in `ROCm1`, `Vulkan2` or `CPU0`. The name starts with
an ASCII letter, uses letters, digits, underscores or hyphens, and ends
in a non-digit. Names compare case-insensitively. The final run of digits
is the number. Use canonical decimal spelling without leading zeros.

Only the worker interprets the number. It often selects hardware. A worker
may offer instances 2 and 17 alone. Numbers have no implied relationship
across implementations. Configuration options and allocation limits are
outside the ID.

Discovery returns the available instance numbers and a short description
for each. An implementation with no available instances returns an empty
list. Discovery records contain only the number and description.

### Manifest

Each implementation supplies a UTF-8 `worker.toml`. A manifest describes
one implementation and one or more complete computation profiles. For
example, this worker supports a fixed expert shape.

```toml
name = "NemoVulkan"
description = "Clamped squared ReLU experts"
protocol = 1
type = "process"
entry = "./worker"
communication = ["shared_memory", "pinned"]
weight_input = ["exl3"]
weight_export = []

[[supports]]
id = "clamped-768"
activation = "clamped_relu2"
activation_params = { limit = 16.0 }
projections = ["up", "down"]
bias = false
input = 768
intermediate = 4096
output = 768
input_dtype = "fp16"
output_dtype = "fp32"
max_picks = 10
```

All top-level fields shown are required. The name excludes the instance
number. The description identifies the implementation before discovery.
The protocol number identifies the major version of this contract.

| Field | Declaration |
| --- | --- |
| `type`, `entry` | `process` with an executable path or `module` with a module entry point |
| `communication` | Supported paths from `shared_memory`, `pinned` and `p2p`. A process must support shared memory for local control and orders. |
| `weight_input` | One or both of `own` and `exl3` |
| `weight_export` | Empty for no export, or `["exl3"]` for compatible EXL3 export |
| `supports` | Ordered list of independent profiles with unique string IDs |

A profile declares the expert function, projection names, bias support,
geometry, input and output types, as shown in the example.
`activation_params` specifies named constants for parameterized functions.
For gated SiLU, use `activation = "silu"` with projections
`["gate", "up", "down"]`. The projection list describes the function's
inputs in order. Bias is a boolean indicating whether the function uses
projection biases.

Each dimension accepts a positive integer, an inclusive range such as
`{ min = 128, max = 4096, multiple_of = 128 }`, or `"*"` for any positive
size. The range step constraint is optional and tests divisibility by
`multiple_of`. Optional `max_assigned` and `max_picks` limit assigned
experts per layer and requested experts per activation for this worker.
Optional `k_multiple` requires the model’s top-K to be divisible by that value.
Optional `model_ids`, `exl3_bpw` and `exl3_codebooks` list accepted model
revisions, projection bit rates and codebooks. Omit a restriction only
when every value in that category is supported for the profile.

The caller matches a complete profile before initialization. The worker
does not need to implement a compatibility evaluator.

### Initialization

The caller supplies the instance number, selected profile ID, exact model
revision, expert function and parameters, concrete dimensions and numerical
formats. The assignment identifies layer keys and the model expert IDs for
each layer. It maps each assigned model expert to a stable global ID,
a bit position in the execution bitmap. The worker builds its residency
mask and local lookup once. An empty assignment for a layer is valid.

The binding specifies the weight input method, communication paths, work
packet dimensions, buffer layouts and control space.
The worker uses these values to establish its execution path once.
It signals readiness after it can accept orders. If the instance is
unavailable or setup fails, it reports failure before accepting work.

Ordinary orders carry only values that vary between submissions. Changes
to the assignment, selected profile or other fixed parameters require
explicit rebinding or reinitialization.

## 3. Expert weights

A worker must support at least one weight input method.

- **Worker-owned weights.** The worker receives the assignment without
  a tensor upload. It must confirm that it can evaluate the specified
  experts for the agreed model revision.
- **Supplied EXL3 weights.** The worker receives the packed tensors for
  each assigned expert. Each transfer must identify the layer, expert,
  projection and tensor field, either explicitly or by agreed assignment
  order. The worker must receive the tensor shapes, data types, byte
  lengths and EXL3 encoding metadata needed to interpret the data.

An EXL3 expert includes the up and down projections and the gate projection
when present. Each projection includes its trellis and all applicable
sign, scale, codebook and bias data. The worker must reject a missing or
incompatible required field.

### Optional expert weight export

A worker may expose weights independently of how it received them or
how it publishes computation results. An export must identify the
model revision, layer, expert IDs, projections, encoding, tensor layouts
and accessible buffers. A partial export must identify exactly which
fields it provides.

The worker must keep exported data readable and unchanged until the
recipient releases it. It must report an unavailable export so the
caller can use another source. A worker without export support has no
obligation to supply weights back to the caller.

## 4. Work orders

A **work order** is one contiguous span shared by all workers. It contains
exactly three fields. The binding fixes input width W, global expert count
G, field offsets, alignment and the interpretation of the bank reference.

| Field | Type | Meaning |
| --- | --- | --- |
| Input | FP16[W] | One activation vector |
| Execution bitmap | uint32[⌈G / 32⌉] | One bit per global expert ID requested for remote execution |
| Return bank | Agreed address or offset | Destination for this activation's results |

The bank reference must resolve to the same logical bank for every worker.
A shared mapping can use a byte offset from an agreed base. No process
needs another process's private pointer.

Each order selects experts from one routed layer. Global ID `e` occupies
bit `e % 32` of word `floor(e / 32)`, least significant bit first. Unused
high bits are zero. The activation and bank apply to every selected bit.
Prefill uses the same order per activation. The packet carries no layer
number, ID list, ranks, coefficients or batch header.

### Selection and compact slots

A worker intersects the execution bitmap with its residency mask. Visit
owned selections in ascending global ID order. Lower IDs within a layer
have higher execution priority. Parallel execution can finish out of order.

For every owned selection, count set bits **before** its ID in the
**published execution bitmap**, including selections owned by other workers.

```text
local = execution & residency
slot(e) = popcount(execution[0:e])
```

The interval excludes bit `e`. A sequential scan can increment a slot
counter for every selected bit, including those it skips. A parallel
implementation can sum popcounts of earlier words and count lower bits
in the current word. An empty intersection requires no output.

For example, the published bits are 2, 5, 6, 8 and 11. A worker owning
5 and 11 writes slots 1 and 4. Counting only its local selections would
incorrectly produce slots 0 and 1.

### Publication and acquisition

A persistent control space remains accessible while an order is executing.
It holds the following fields outside the work order.

| Field | Type | Initial value | Meaning |
| --- | --- | ---: | --- |
| `sequence` | uint64 | 0 | Latest fully published order. Zero means no order yet. |
| `signal` | uint32 | 0 | Execution control for the binding |

The publisher finishes writing the packet before advancing `sequence`
with release ordering. A worker acquires the sequence before reading the
packet. Each worker tracks its own last acquired sequence. An unchanged
value provides no new work. A newer value identifies the latest available
order. For example, a transition from 42 to 45 allows the worker to skip
orders 43 and 44.

Workers do not acknowledge orders or signal that an order is complete.
The only result signal is availability for each individual slot. The
publisher can advance without waiting for any worker. If the main node
needs specific results, it keeps the order available and observes those
slots. A span of several activations reserves one sequence number per
order. Publishing it advances the counter to the last number in that
span. The sequence never rolls back, including after speculative
rejection or cancellation. Establish a new binding before counter wrap.

The worker must acquire a coherent packet. The transport must protect
input storage while in use or provide a way to detect
replacement during acquisition and discard a torn copy. Advancing the
counter alone does not protect a buffer from concurrent writes.
Polling and notifications are both valid. Control changes must be
observable even when the sequence does not advance.

## 5. Worker output

A **letterbox bank** has capacity C for the full selection across all
workers. The execution bitmap must contain at most C set bits. The binding
fixes C, output width D and the offsets and strides of these arrays.

| Array | Type | Writer |
| --- | --- | --- |
| Required weights | FP32[C] | Main node |
| Additional weights | FP32[C] | Main node |
| Availability | FP32[C] | Worker publishes 1, reader clears to 0 |
| Expert outputs | FP32[C, D] | Worker writes one unweighted vector per owned slot |

The main node prepares the weights in compact slot order before publication.
Workers need access only to their output and availability destinations.
They never read, copy or apply routing weights. A result carries no ID.

### Publication and consumption

1. Each selected slot has a single writer. Write the complete vector into
   the designated bank and make it visible before releasing availability
   as 1. Leave an uncomputed slot at 0.
2. The reader acquires availability before using the vector. Consume a
   published contribution once and clear only its availability. A concurrent
   publication must either be consumed or remain visible for the next read.
   Never clear a slot observed empty over a newly published result.
3. Keep the weights and published vector stable through consumption. The
   reader may revisit the same bank for late results. Unavailable slots
   contribute nothing regardless of stale vector contents.
4. A late writer always targets its original bank. Before reassignment,
   exclude outstanding writes and reads, reset availability and prepare
   the new weights. Vector storage needs no clearing.

For the example above, a worker finishing expert 11 first publishes
availability at slot 4. Slot 1 stays empty until expert 5 finishes.
Both slots already have their own weights.

## 6. Communication interfaces

A worker must support at least one agreed result path. A shared memory
process may publish into its shared region for a host adapter to forward.
The adapter owns forwarding and buffer reuse.

| Interface | Worker obligations |
| --- | --- |
| Direct device access or peer-to-peer transfer (P2P) | Use the agreed device mapping or transfer destination. Make each vector visible to the receiving device before publishing its availability. |
| Pinned host RAM | Write to the agreed host buffers. Preserve the data until the receiving device finishes reading or copying it. |
| Separate local process using shared memory | Use the agreed shared regions, offsets and lengths. Interpret addresses relative to the mapping. Keep private pointers inside their originating process. |

The binding must specify the byte order, offsets, strides, capacities
and visibility rules for exchanged buffers. The order sequence publishes
the packet. Each availability flag publishes one vector. Neither side
requires a per-order handshake or a barrier across workers.

A worker may support several paths. If a mapping fails, the parties may
select another mutually supported path before submitting work. Otherwise
the worker must report that the binding failed.

## 7. Lifecycle and failure handling

### Execution control

| Signal | Value | Worker behavior |
| --- | ---: | --- |
| `RUN` | 0 | Acquire and execute new work. |
| `CANCEL` | 1 | Stop accepting orders and abandon outstanding work as soon as practical. Acknowledge cancellation and wait for `RUN` or `STOP`. |
| `STOP` | 2 | Stop accepting orders, abandon outstanding work, release resources and exit the process or return from the module. |

`STOP` takes precedence in every state and is terminal. A blocked worker
must be woken when the signal changes. The worker may observe a request
at any safe interruption point. Late execution alone does not cancel an
order.

Cancellation is asynchronous. The publisher pauses submissions and holds
`CANCEL` until the worker acknowledges it or the binding is retired.
Cancellation covers all submissions through the last published sequence.
The worker acknowledges cancellation through lifecycle control once old
work can no longer publish or access buffers that might be reused.
Already issued operations may finish privately. On resumption the worker
accepts only a newer sequence. No cancelled result may become visible as
a valid contribution.

A separate process must detect loss of its host and terminate. A module
must cooperate with shutdown and release outstanding accesses before
unloading.

### Order and buffer lifetime

- **Acquisition.** Read only coherent packets for the active assignment.
- **Results.** Publish each available contribution independently. Leave
  missing slots empty. A worker with no applicable picks writes nothing.
- **Unavailability.** A disconnected worker leaves missing slots empty.
  The binding must prevent stale data from appearing in a later bank.
- **Reassignment and shutdown.** Stop accepting work under the old
  assignment. Complete or cancel outstanding accesses, release exports
  and retire shared buffers only after all users have released them.

## 8. Conformance

A conforming worker implements the common order and result contract,
one weight input method and one result path. Test each advertised
capability independently and in the combinations the worker supports.

| Test | Expected observation |
| --- | --- |
| Initialization | An advertised instance binds the selected profile once. Multiple orders execute without renegotiation. An unavailable instance fails before readiness. |
| Instance discovery | A worker offering 2 and 17 reports both and receives the requested number unchanged. |
| Publication | An unchanged counter produces no duplicate work. A jump allows skipped orders. Racing a new publication against acquisition never produces mixed inputs. |
| Independent progress | Pause a reader. The publisher and other readers can advance without an acknowledgement from the paused reader. |
| Global bitmap | With G = 33, IDs 0, 31 and 32 set words `0x80000001` and `0x00000001`. A worker owning 31 and 32 writes only slots 1 and 2. |
| Priority | With selections 2, 5, 6, 8 and 11, a serial worker owning 5 and 11 starts 5 first. |
| Independent weights | Change only the bank weights. The worker produces the same vector and leaves both arrays untouched. |
| Empty selection | No applicable bits produces no writes. |
| Independent results | Consume one ready slot once. A second result published during the read remains available if missed. |
| Bank reuse | A late result stays in its original bank. Reassignment cannot expose an earlier vector as ready. |
| Weight input and export | Each input method reproduces the agreed expert function. Exported fields match their declared layout and stay valid through release. |
| Cancellation | Cancel while computing, then resume with a higher sequence. No cancelled result lands, even after speculative rejection or bank reuse. |
| Stop | Wake an idle worker and interrupt a busy worker. Both release shared accesses. STOP during CANCEL also terminates the worker. |
| Host disappearance | A separate process detects host loss while idle or busy and exits. |
| Transport and shutdown | For each supported path, delay a write, disconnect during an order and reuse the buffers after teardown. No partial or stale vector appears as a new result. |

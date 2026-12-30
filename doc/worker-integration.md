# MoEMMA worker integration design

This document specifies how MoEMMA discovers, selects, initializes and
supervises workers. It accompanies the [worker standard](worker-protocol.md).
See the [adapter guide](providers.md) for Python entry points and the
[local process ABI](process-abi.md) for shared memory offsets.

## Packaging and discovery

The discovery root is `src/moemma/workers/`. Each `worker.toml` declares one
implementation. A repository can supply several manifests in subdirectories.
Directory names carry no selection semantics.

```text
src/moemma/
├── providers/                   shared interfaces and host adapters
└── workers/
    ├── rocm/worker.toml
    ├── vulkan/worker.toml
    ├── cpu/worker.toml
    └── local/                   ignored by the MoEMMA repository
        └── my-workers/          independent Git checkout
            ├── .git/
            ├── generic/worker.toml
            └── specialized/worker.toml
```

Clone a worker repository under `src/moemma/workers/local/` to keep its source,
dependencies and commit history independent. Discovery requires no edits
to an upstream registry. Only install trusted workers. A probe executes
worker code even when its execution environment is isolated.

1. Recursively find manifests in stable relative-path order. Skip Git
   metadata, virtual environments, build output and directory symlinks.
   Read TOML without importing modules or running executables.
2. Validate protocol version, names, entry points and profiles. Reject
   duplicate implementation names case-insensitively and identify all
   conflicting paths. A malformed manifest disables only that implementation.
3. When a model is supplied, match the static computation requirements
   before probing. Record a reason for each rejected implementation.
4. Probe remaining implementations in separate processes. Return the
   available instance numbers and descriptions. A failed or timed-out
   probe produces a diagnostic and leaves other workers available.
5. Form public IDs by appending the canonical decimal number to the
   declared name. Reject duplicate IDs. Resolve selections case-insensitively
   and preserve the declared spelling for display.

### Entry points

Resolve each entry relative to its manifest. A process entry identifies
an executable, which can itself be a launcher for a private environment.
A module entry has the form `./worker.py:Backend`. Import each selected
module under a unique package name so its relative imports remain local.
An in-process module shares the host's runtime and dependency environment.

For discovery, invoke the executable with `--discover` or call the module
factory's `discover()` in the probe interpreter. The probe returns a list
of records with `number` and `description`. Process probes write one UTF-8
JSON array to stdout and diagnostics to stderr. A probe might return
these two instances.

```json
[{"number":2,"description":"Local accelerator"},{"number":17,"description":"Alternate configuration"}]
```

Only selected modules load into the main interpreter. Executables perform
initialization and computation in their own processes. The host never
imports their runtime dependencies. Use the same launch environment
for probing and execution.

## Model compatibility and selection

Build an explicit description for every model, including each distinct
routed layer shape. Read the model configuration and checkpoint metadata
before loading expert weights. Include the model revision, function and
activation parameters, projection order, bias, widths, tensor types,
EXL3 encoding and work limits. Model names alone cannot
establish compatibility.

Match each candidate against the [manifest fields](worker-protocol.md#manifest).
All requirements must match within one profile. Never combine fields
from different profiles. If several profiles match, select the first
in declaration order. Put a specialized profile before a broader one
when both apply. If no single profile covers the proposed binding, reject
it and report the unmet requirement.

- Match exact dimensions by equality. For a range check both inclusive
  limits and divisibility. A wildcard accepts any positive dimension.
- Check every supplied activation parameter and every projection.
  For supplied EXL3 tensors, check all required bit rates and codebooks.
  For worker-owned weights, check the declared model revision restriction.
- Require a common communication path and weight input method. A direct
  mapping may fall back to an advertised host path during initialization.
  Weight export is optional and independent of result access.
- Check known pick limits before probing. Recheck allocation-dependent
  limits once assignments are known and before loading weights. Never
  silently truncate a required assignment.

The following module example supports a range of gated geometries and one
fixed ungated geometry. It illustrates selection using the same evaluator
as the specialized process in the standard.

```toml
name = "Example"
description = "Gated SiLU and clamped squared ReLU experts"
protocol = 1
type = "module"
entry = "./worker.py:Backend"
communication = ["pinned", "p2p"]
weight_input = ["exl3"]
weight_export = ["exl3"]

[[supports]]
id = "gated"
activation = "silu"
projections = ["gate", "up", "down"]
bias = false
input = { min = 128, max = 4096, multiple_of = 128 }
intermediate = { min = 128, max = 4096, multiple_of = 128 }
output = "*"
input_dtype = "fp16"
output_dtype = "fp32"
max_picks = 10

[[supports]]
id = "clamped"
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

| Example request | Expected selection |
| --- | --- |
| Qwen4 35B, gated SiLU, 2048 → 512 → 2048 | `gated` |
| NemoChonk, clamped squared ReLU with limit 16, 768 → 4096 → 768 | `clamped` |
| Gated SiLU, 768 → 4096 → 768 | `gated` |
| Clamped squared ReLU, 2048 → 512 → 2048 | Reject even though the dimensions match another profile |
| Eleven picks assigned to one worker in one order | Reject for both profiles |

### User selection

```text
--main ROCm0 --workers "ROCm1,Vulkan1:4GiB,CPU0"
```

The host parses allocation syntax separately and passes only the selected
number to the named implementation as its instance selector. It does
not infer device indices, compare numbers across names or require a
physical identifier. Reject duplicate selections of the same public ID.
An explicit selection that is unavailable or incompatible fails with
the ID and reason. Never substitute another implementation silently.

- `--list-nodes` lists public IDs and descriptions. With a model, include
  the matching profiles and rejection reasons. Report statically excluded
  implementations by name without launching a probe or guessing IDs.
- `--show-workers` shows the resolved IDs, selected profiles, chosen
  communication and weight paths, limits and planned allocation. Identify
  any choices still subject to successful mapping at initialization.

## Binding and execution

Initialize each selected worker with its instance number, chosen profile,
exact dimensions and function parameters, assignment, weight input,
packet shapes, control space and result buffers. Bind the execution path
before accepting work. A worker supporting multiple profiles only needs
to initialize the selected one. Setup failure retires the incomplete
binding and releases acquired resources.

Keep the selected profile fixed until an explicit rebind. Send only the
changing order data described by the [worker standard](worker-protocol.md#4-work-orders).
An ordinary submission performs no compatibility search or device selection.

### Global expert map

Give each routed layer a contiguous range of global IDs. Within each
range, use measured occurrence and importance to put preferred experts
first. Keep this permutation fixed for the session. Bind each worker's
assigned IDs to its local expert storage. The resulting order gives a
serial worker a priority heuristic without sending per-token ranks.

The main node derives remote eligibility from the placement map. A
dynamic slot masks the corresponding worker pick only after the new
weights are usable. Eviction restores the worker's eligibility. Publish
the updated mapping between orders. Each eligible ID has one writer.

### Dispatch and return slots

```text
execution = requested & remote_eligibility
local     = execution & worker_residency
```

The main node publishes the same `execution` bitmap to every worker.
Each worker computes `local` independently. Both sides derive compact
slots by counting preceding set bits in `execution`. A main-resident
expert removed before publication takes no remote slot.

Allocate capacity C for the largest permitted remote selection across
all workers, including alternatives. For decode and verification, reserve K slots per
participating worker per row. Prompt rows need K slots in total.
Never truncate a bitmap to fit a bank.

During routing, write required and additional weights directly to the
[letterbox arrays](worker-protocol.md#5-worker-output) in compact slot
order. Clear availability before publication. Keep the weights outside the published
span so workers can read the entire order without fetching them.
The merge needs no separate copy of the routing weights.

### Rolling banks

For each independent activation stream, reserve one bank per routed
layer and an empty predecessor for layer zero. Concurrent activations
need independent bank lifetimes. The first layer omits the previous read.
Prefill and verification use only the current bank for each row.

| Routed layer | Previous bank | Current bank |
| --- | --- | --- |
| 0 | Permanently empty | 0 |
| 1 | 0 | 1 |
| L − 1 | L − 2 | L − 1 |
| 0 of the next token | Permanently empty | 0 |

One merge scans every slot in both banks. Count only complete vectors.
Use the current bank's weights unchanged. Apply separate late factors
to required and additional weights from the previous bank before mass
accounting and normalization. Clear availability only for consumed
contributions. Leave the vectors and weights in place.

A result missed on the current read can still contribute on the next
routed layer's read. After that window it expires. The empty predecessor
prevents the final layer's late results entering the next token.
Reset expired availability before reuse, once old accesses have ceased.
A full token's delay alone cannot establish safe reuse.

When a reader still holds a bank at reuse time, [rotate the bank](../src/moemma/runtime/bitmap.py).
Retain its storage and launch arguments until its reader releases it.

### Publication and cancellation

For each shared packet, finish writing before publishing its new sequence.
Give each reader an independent acquisition position. Protect the packet
while any reader needs it. A reader may skip obsolete optional work.
Retain required work until every required recipient has completed, failed
or been cancelled. Sequence advancement is independent of model rollback.

Cancellation invalidates pending results immediately. Hold `CANCEL` while
waiting for acknowledgement from each affected worker. Keep old buffers
unavailable for reuse while they can still be written. Resume acknowledged
bindings with `RUN` and a higher sequence. Retire unresponsive bindings
through the shutdown procedure. Ordinary late work remains eligible under
the letterbox lifetime rules.

## Host supervision

Register every child at launch, including probes and partially initialized
workers. Record the implementation, instance ID when known, PID, retained
process handle, communication resources and lifecycle state. Keep records
through exit and reaping. Use the retained handle to identify a live child.
A recorded PID alone can belong to a different process after reuse.

Use one shutdown deadline for the entire group. The proposed default
grace period is five seconds. Start the deadline before issuing stop
requests. Do not spend a separate grace period on each worker.

1. Stop submissions. Publish `STOP` to every initialized worker, including those
   cancelling, and wake all blocked readers. Close the startup channel
   for children that have no control space yet.
2. Request cooperative module shutdown and observe all child exits
   concurrently until the shared deadline.
3. Force-terminate remaining owned child processes through their retained
   handles. Reap them and close their handles. Never force-terminate a
   thread inside the host.
4. Release shared regions and device mappings only after all outstanding
   accesses have ceased. If a module cannot quiesce, report the failure
   and keep its live resources protected until host exit.

For unexpected host loss, provide a lifetime notification independent
of ordinary work publication. On POSIX, the child can monitor EOF on a
dedicated channel whose only writer belongs to the host. On Windows,
the child can wait on a retained host process handle. Arrange for the
notification to remain observable while the worker is busy. An idle
worker must also wake on host loss. No platform-specific signal handler
is required by the worker standard.

## Integration validation

| Scenario | Acceptance criterion |
| --- | --- |
| Nested independent checkout | Two manifests under one local Git checkout are discovered without a registry edit. The parent repository ignores the checkout. |
| Isolation | Probe a module and two executables with conflicting dependencies. Only the selected module enters the host interpreter. |
| Discovery failures | Malformed TOML, duplicate names, repeated instance numbers, missing dependencies and a failed probe each produce an attributable diagnostic. Unrelated workers remain selectable. |
| Model selection | Exercise the example table, two overlapping profiles, an incompatible codebook and an unavailable requested instance. A statically excluded executable never starts. |
| Specialization | Count initialization calls across repeated orders, prefill and speculative rollback. Only an explicit rebind repeats initialization. |
| Dynamic placement | Promote and evict an expert. Verify a single execution owner and identical compact offsets across workers on each order. |
| Rolling merge | Publish during a read, after the late window and between tokens. Each result contributes at most once and only within its window. |
| Capacity | Exercise the maximum combined selection and reject an undersized binding. |
| Packet races | Delay one reader while publishing new optional work. No reader combines two sequences. A required order cannot be skipped. |
| Cancellation | Cancel during computation, then resume. No stale contribution appears. STOP supersedes a pending cancellation. |
| Shutdown | Mix idle, busy, failed and unresponsive children with a cooperative module. Verify a single grace period, complete reaping and safe buffer retirement. |
| Host disappearance | End the host while a child is idle and while it is computing. Verify termination in both cases. |

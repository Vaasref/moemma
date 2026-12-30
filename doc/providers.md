# Worker adapters

[Worker standard](worker-protocol.md) · [Manifest and host responsibilities](worker-integration.md) · [Local process ABI](process-abi.md)

The main node runs the model through ExLlamaV3 on CUDA or ROCm.
A worker needs to implement only the expert computations it advertises.
It can use an independent runtime and communicate through the
[worker protocol](worker-protocol.md).

The [catalog](../src/moemma/providers/catalog.py) discovers worker manifests and matches
a complete profile to the model before loading. Run
`./moemma --list-nodes` to see the available instances.
The host checks device identity for built-in backends when that information
is available. A third-party discovery record needs only an instance number
and description.

| Provider | Assignment and execution |
| --- | --- |
| [ROCm](../src/moemma/workers/rocm) | Main or auxiliary. Direct peers require matching compiled kernels and bidirectional peer access with the main GPU. A CUDA main uses an isolated HIP worker. |
| [Vulkan](../src/moemma/workers/vulkan) | Independent PCI-addressed workers using the EXL3 mul1 shader. |
| [CPU](../src/moemma/workers/cpu) | Native ExLlamaV3 CPU expert engine with host backing. |
| [CUDA](../src/moemma/workers/cuda) | Main or auxiliary. Workers use a separate NVIDIA PyTorch process and resident FP16 weights. Hardware validation pending. |

The default local router binds one interval per enabled worker. The
number of workers and their backend order come from the placement.
Every worker covers its resident global hits. Local minima also supply
alternatives unless the router can prove that all their weights are zero
under the selected policy.
The [worker tree](../src/moemma/workers/) describes how each backend consumes the
shared bitmap. Each worker has a [persistent reader](nodes.md#autonomous-workers)
that consumes published spans and writes unweighted vectors into compact
slots. [Prompt dispatch](nodes.md#optional-resident-prefill) uses
bitmap orders for fully covered placement without a CPU streaming budget.
Global routing and the GPU prediction profile target a direct ROCm pair.

ROCm names follow HIP indices. The probe runs in a child before chat
sets HIP visibility. Vulkan names follow ascending PCI addresses among
discovered compute candidates. Vulkan discovery compiles a small C++
probe with g++ and Vulkan headers. The executor uses glslangValidator,
a compute queue, shader FP16, PCI bus info and coherent staging buffers.
Weights upload once through a staging copy. Drivers must support the
layer's storage buffer range and report a usable local memory budget.
Discovery alone cannot confirm execution.

[Two-bank decode](letterboxes.md#two-banks-for-per-expert-returns) can consume late per-expert results at the following routed layer.

## CUDA next to ROCm

Select the main with `--main ROCm0` or `--main CUDA0` using the
indices reported by `--list-nodes`. The main interpreter needs the
matching Torch, Triton and ExLlamaV3 builds, console hooks and installed
worker plugins. Set `MOEMMA_CUDA_PYTHON` or `MOEMMA_ROCM_PYTHON` to an
absolute interpreter path to switch environments before importing Torch.
An isolated worker only needs NumPy and its backend's Torch build.
Use `MOEMMA_CUDA_VISIBLE_DEVICES` to limit the NVIDIA inventory.

```bash
export MOEMMA_MODEL="your-checkpoint-directory"
export MOEMMA_CUDA_PYTHON=/path/to/nvidia-venv/bin/python
export MOEMMA_ROCM_PYTHON=/path/to/amd-venv/bin/python
./moemma --list-nodes
./moemma --main ROCm0:64 --workers 'CUDA0:8,CPU' --show-workers
./moemma --main CUDA0:64 --workers 'ROCm0:8,CPU' --show-workers
MOEMMA_TEST_CUDA=1 .venv/bin/python -m pytest tests/test_providers.py -k cuda_protocol
```

The main expands assigned EXL3 projections for isolated workers. Estimate
FP16 weight storage as two bytes per parameter across all assigned projections
and layers. For example, the two 768 × 4096 matrices in a NemoChonk expert
use 12 MiB per layer. The main uses the checkpoint's packed EXL3 sizes. A process validates its PCI
address and keeps one shared request outstanding. The isolated CPU
reference exercises bitmap requests and aggregate compatibility mode.

## Add a provider

Install a trusted worker under [workers/local](../src/moemma/workers/) with a
`worker.toml`. Module entries provide a factory with `discover()` and
`prepare(spec)`. The host supplies the chosen profile as `spec.profile`.
Use `spec.device.selector` for the opaque instance number. Executable
workers can use the [shared slot](process-abi.md).

### Result transport

The [worker set](../src/moemma/providers/session.py) assigns each layer an interval of
experts. The bank created by `prepare(spec)` exposes its expert count,
a `layer(index, module)` method and `close()`. Repeated requests for a
layer reuse the same weights. The host can replace the assignment during
initialization to accommodate dynamic main slots.

The layer's `bind_experts(spec, runtime, ids, weights)` returns a
[BitmapPort](../src/moemma/providers/protocol/__init__.py). Its worker implements
one of the two reader interfaces below. The private ID and unit-weight
tensors are scratch for fixed-width engines. The main node keeps the
routing coefficients, rank metadata and wait decisions.

| Field | Use |
|---|---|
| `worker` | Reader for this layer and tile size |
| `shift` | Add to a logical expert index to get the worker storage index. Defaults to zero. |
| `access` | Inherit the planned path or specify `Access.HOST` or `Access.DIRECT` after mapping. |
| `output` | Contiguous FP32 scratch on the main device for a tile reader. Direct writers and readers with a mapped output can omit it. |

The [engine](../src/moemma/runtime/worker_engine.py) registers a reader once per
shape. Its stream orders all reads and writes for this worker.

- **Tile reader.** Implement `run_tile(inputs, stream)`. Fill private
  scratch in ascending selected global ID order, padded to K per row.
  The adapter copies selected vectors into compact slots. A reader can
  also implement `bind_bitmap(layout, span, global_ids)` to read the
  contiguous packet. See [Vulkan](../src/moemma/workers/vulkan/bitmap.py) and
  [CPU](../src/moemma/workers/cpu/returns.py).
- **Direct reader.** Implement `consume_orders(view, stream, sequence, engine)`.
  Write each vector to its [global slot](worker-protocol.md#selection-and-compact-slots)
  and publish its availability after the write. Include dependencies from
  other streams on the reader stream. See [ROCm](../src/moemma/workers/rocm/returns.py).

Neither method returns a ticket or needs an order completion word.
The main node can consume available slots while others are still empty.

### Portable implementation

A host backend can return a [HostBank](../src/moemma/providers/host.py) wrapping its
transport. The [host reader](../src/moemma/providers/host_bitmap.py) uses the shared
bitmap endpoint when available. It forwards each vector immediately.
For array evaluators implement
`evaluate_experts(layer, sequence, inputs, ids, units)` and return FP32
vectors shaped `(rows, K, width)`. Inputs are FP16. Ignore entries with
zero units before indexing. Release resources in `close()`. The
[evaluator](../src/moemma/providers/protocol/evaluation.py) can adapt existing
single-row implementations by evaluating one expert at a time.

The [reference module](../examples/reference_provider/reference_worker.py)
and [process example](../examples/reference_provider/process_worker.py)
show the setup. Aggregate `bind` and `submit` adapters are used only for
explicit aggregate dispatch.

### Isolated processes

Isolated CUDA and ROCm workers default to a private Linux shared
memory slot per worker. The launcher passes the file descriptor to
the child and closes its copy after mapping. Startup sends the assignment and any supplied weights through stdin. During inference the [slot](../src/moemma/providers/protocol/shared.py)
carries the control header and bitmap order. Only the worker may
overwrite it with a result after the main process hands it off. The host
adapter forwards each selected vector as its availability flag appears.
It can reuse the private staging slot after reading the selected vectors.
An empty local selection requires no exchange.

The [native handoff](../src/moemma/providers/protocol/handoff.c) polls for up to 250 µs
then sleeps on a futex. While asleep, it checks for peer exit every 20 ms.
The main model thread can keep running during optional work. A disconnected
worker loses its optional orders and raises an error on required work.
This detects process exit. A live but stalled worker can still delay a
required join.

`MOEMMA_IPC=auto` uses shared memory when Linux memfd and the C compiler
are available. It retains the previous transport as a startup fallback.
Set `MOEMMA_IPC=shared` to require shared memory. Direct workers retain
their existing execution paths.
CUDA hardware validation remains outstanding.

## Measuring overlap

After mandatory weights load, `Provider.remaining(device)` returns free
bytes before the device reserve. The default queries discovery again
and matches physical identity. Override this method when the provider
can return a more accurate reading. The native CPU bank shares the
loader’s already allocated pinned arena and needs no additional upload.
The coordinator honors expert and byte caps before binding final
intervals. A provider can receive a new assignment during startup if
the measured interval changes. Inference uses the final binding throughout.

## Optional expert transfers

A layer worker can expose `expert_sources()` to let the main GPU read
immutable EXL3 trellises directly when filling dynamic slots. This is
independent of how the worker receives orders or returns results.
Providers without this hook use host backing or the checkpoint fallback. A worker can
return `None` if peer access is unavailable.

Return a dictionary with `u` and `d` entries and a `g` entry for gated
models. Each value is a pair of the byte count per projection per expert
and a sequence of positive, aligned byte addresses in the main GPU's
address space. Order the addresses by the worker's assigned logical
expert IDs for that layer. The layout must match the main EXL3 trellis,
including tile order. Side tensors already live on main. Keep the weights
readable until all pending copies complete and the worker closes.

Local ROCm workers reuse existing peer pointers. Vulkan exports its
immutable weight allocation using an opaque Linux file descriptor.
HIP maps it on the main GPU. The Vulkan worker retains the mapping
until teardown. The driver determines physical placement and PCIe routing.
The implementation makes no explicit host copy on that path.

The [selector](../src/moemma/runtime/expert_transfer.py) checks projection sizes,
compares a trial fill with the host version in spare slots and times both
paths. It chooses independently per worker, projection layout and cache
scheduler. The background scheduler uses the same device job queue
regardless of source. Expert transfers need no additional worker commands
or host polling during inference.

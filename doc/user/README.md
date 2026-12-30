# Running MoEMMA

Run the examples at the MoEMMA repository root after following the
[installation steps](../../README.md#installation). For Python commands
in this guide, first run `source scripts/environment.sh`. Build ExLlamaV3 for the main CUDA or ROCm GPU and any in-process GPU
workers using that extension. Other workers can use their own runtime.
Direct ROCm transfers require peer access between the participating GPUs.

Chat and the checkpoint presets look under the checkout's `models/`
directory, which can be a symlink. Set `MOEMMA_MODELS` to override it.
Run `./moemma --list-models` and pass a directory name or path with
`-m`. This overrides the `MOEMMA_MODEL` chat default.
Use the [first-run commands](../../README.md#first-run)
to list nodes and inspect the plan before allocating weights.
Run [placement calibration](calibration.md) once per model with the selected workers.
For gated checkpoints see [model compatibility and frequency calibration](models.md).
See [project status](../status.md) for the tested configurations.

See [benchmarks](evaluation.md) to compare worker layouts or routing settings.

## CPU expert layout

ExLlamaV3 selects the worker thread count from physical cores and host
reservations. Override it with `EXL3_MOE_CPU_THREADS` or chat's `-mct`.

The Nemo launchers leave CPU kernel selection to ExLlamaV3. Chat enables
fractional swizzling when the worker list includes CPU or uses the default
workers. On supported AVX2
tiers, this repacks 1.5, 2.5 and 3.5 bpw weights once during loading.
The first streamed packed layer may allocate a 64 MiB GPU workspace
if integer layers have not already allocated it.

Set `EXL3_MOE_CPU_FRACTIONAL_SWIZZLE=0` to opt out. For custom entry
points, set it to `1` before importing ExLlamaV3 so the loader and worker
use the same layout. An explicit `EXL3_MOE_CPU_TIER` is respected.

## Worker hierarchy

List the supported hardware without loading Torch or the model. The list
uses provider probes and reports free memory before reservations.
See [providers](../providers.md) for setup, CUDA and third-party workers.
Choose a checkpoint with `MOEMMA_MODEL` or `-m`. Replace the sample
IDs with available nodes. The same worker hierarchy syntax applies to
any supported model. Preview the split before loading weights.

```bash
./moemma --list-nodes
./moemma --main ROCm0 --workers CPU --show-workers
./moemma --main CUDA0 --workers 'Vulkan0:4GiB,CPU' --show-workers
```

Use `--main` for the node that runs the base model and coordinates routing.
It gets first pick by default. Leave it out of `--workers` in that case.
Chat rejects a redundant first tier containing just the bare main name.
MTP placement reserves an extra GiB on the main GPU for decode and
prefill workspaces so longer follow-ups can use full prefill chunks.
To give another device the hottest experts, put the main node explicitly
in the tier list and specify its limit there. For example, both commands
use ROCm1 as main. The second gives ROCm0 first pick.

```bash
./chat_nemo.sh --main ROCm1:96 --workers ROCm0:192,CPU
./chat_nemo.sh --main ROCm1 --workers ROCm0:192,ROCm1:96,CPU
```

Without `--main`, the first node in `--workers` coordinates inference.
Without either flag, chat selects the main GPU with the most free memory.
NemoChonk fills that GPU, then a second GPU on the same runtime if available,
then CPU. Gated softmax models default to the main GPU and CPU. Capacity
accounts for model weights, context, staging and scratch space.
With only `--main`, another GPU on its runtime and then the CPU fill any remainder.

Each comma introduces a lower priority tier.
Parentheses put workers in the same tier. For each layer the loader sorts
experts by [balanced coverage](calibration.md#balanced-coverage). It fills higher tiers first and
interleaves ranks within a tier in proportion to the final slot counts.
The first pick in a tie rotates across layers. Each worker's assignments
are then packed together for the existing routing kernels. A worker gets
zero slots if earlier tiers already hold the entire model.

| Declaration | Meaning |
| --- | --- |
| `ROCm0` | Fill up to estimated free capacity |
| `ROCm0:192` | At most 192 experts per routed layer |
| `Vulkan0:12GiB` | At most 12 GiB of resident expert tensors across all routed layers |
| `(Vulkan1:0.5,CPU)` | Relative weights 0.5 and 1.0, roughly one third and two thirds |
| `(Vulkan1:48,CPU)` | Equal shares until Vulkan1 reaches 48 or runs out of space |

Only decimal values inside groups are weights. Use `2.0` for twice the
default weight. Unspecified and capped workers have weight 1.0. If one
hits its limit, its peers share the remainder. Memory accepts decimal MB
and GB or binary MiB and GiB, including fractional amounts. All entries
are limited by estimated available memory. Placement fails before model
load if the workers cannot cover all experts.

Device numbers are local to each provider. Use `--list-nodes` to check
the inventory. A device can appear under more than one backend. Use
distinct physical devices for the main node and auxiliary workers.
The hierarchy controls placement. Haste, precision and local K still control inference.
`--nodes` is an alias for `--workers`.

The estimate reads tensor sizes from the EXL3 headers, free VRAM from
Linux DRM and available RAM from MemAvailable. It reserves main-model
weights, estimated context storage, scratch and four staging slots.
The byte cap applies to expert weights assigned to the worker. Process
memory also includes runtime allocations and the CPU backing store for
remote weights. Other programs can change available memory after the
preview. The preview estimates the overlap. Once the model, KV cache
and required worker weights are resident, chat checks worker headroom
again. The `Measured overlap` line gives the final split. Any main
slots that lack backing capacity remain fixed and populated. When
no overlap fits, chat runs with a fully fixed main. Each layer retains
at least 42 fixed main slots.

## Full GPU residency

For example, split a 512-expert layer across two ROCm GPUs with peer access

```bash
./chat_nemo.sh --main ROCm0:280 --workers ROCm1:232 --dynamic-ratio 0 --haste 0 --precision 1
```

This fills all 512 expert positions per layer and automatically sets both
CPU expert budgets to zero for local ROCm routing. The split loader still
requires host RAM. The primary runs ranks 0–279 and the peer runs 280–511.
With haste zero and precision one both prefill and decode use all original
top-ten picks. Haste one keeps prefill local and can drop late peer outputs.

## Chat

See [GPU expert preloading](prediction.md) for explicit profile selection
and the export command.

The [chat entry point](../../examples/chat.py) uses the pinned prompt templates
and the [MoEMMA console](../../examples/console.py). The `chat_nemo.sh`
wrapper passes `MOEMMA_MODEL` and enables throughput reporting.

```bash
./chat_nemo.sh
./chat_nemo.sh --no_think --prompt "Explain why leaves change color."
./chat_nemo.sh --local-k 10 6 2
./chat_nemo.sh --pp-cpu-budget 1
./chat_nemo.sh --haste 0.5
./chat_nemo.sh --haste 0
./chat_nemo.sh --routing global
./chat_nemo.sh --help
```

Use `/h` for commands, `/tps` to toggle speed reporting and `/x` to exit.
Use `--think` for high reasoning effort or `--no_think` to supply a closed
reasoning block in the NemoChonk prompt. The model may emit reasoning
with its default settings. NemoChonk chat defaults to a 131,072-token context
including up to 12,288 tokens per reply. The console reserves the reply
budget when fitting history. Adjust these limits with `-cs` and `-maxr`.

Local chat uses [balanced coverage](calibration.md) when available and checkpoint order otherwise. On the example
two-GPU host, 192 main and 128 secondary slots leave 192 CPU experts
before allocating dynamic slots. At full default overlap the main holds 144 fixed
experts and 48 dynamic slots. The secondary owns the next 128 and CPU owns
the remaining 240. A cached expert is skipped by its backing worker.

NemoChonk chat defaults to `--routing local --haste 1 --precision 0 --local-k 10 6 1`. The three
counts set the requested number of local picks for the main GPU, each
auxiliary GPU and the CPU. Enabled nodes keep every original top-ten
pick they own. Four CPU hits raise a request of one to four. A smaller
partition can supply only its resident experts. Use `--cpu-budget N` to
set the CPU count alone. Zero disables CPU decode. H0P1 preserves the
original top ten when all owners participate. Timing feedback and
precision filtering can reduce additional work below the configured count.

Local prefill keeps ten slots per row. Haste 1 restricts these to primary
GPU experts. Haste 0 permits the full original off-device count. Precision 0
favors sigmoid mass and precision 1 favors native weights. Try
`--haste 0.5 --precision 1` to keep about half the off-device demand.
The [runtime guide](../runtime.md) covers the weighting rules.

Add `--rank-stats runs/ranks.csv` to export
[expert misses by global router rank](../nodes.md#worker-misses-by-global-router-rank)
when chat closes. The CSV separates prefill omissions, generation misses
and MTP verification misses by worker and layer.

By default CPU, Vulkan and local ROCm workers run prompt picks from
their own weights. A dynamic hit takes precedence on the main device.
Setting `--pp-cpu-budget 1` opts the CPU range into native streaming and
limits CPU computation to one assignment per token
**on average in each streamed layer and chunk**. Excess expert groups
stream to the main GPU. This can add transfer time and leaves short chunks
(below 32 rows by default) on the normal CPU split path. It requires
the default native histogram overlap.

Haste controls how often the main node can proceed with missing remote
picks. H0 waits for every requested result. H1 never waits. Between
those endpoints each layer tracks missed remote picks weighted by rank.
When misses exceed the allowance, single-token decode can spend more
time on local experts before falling back to a wait. The feedback arrives
asynchronously, so short bursts can exceed the target. MTP verification
has its own balance and waits directly when it owes work.

The [timing map](../runtime.md#decode-timing-map) sets the amount of
optional local work by measured cost. The main GPU can run more than
the original top ten, including more than twenty, if those experts fit
the time allowance and the backend can execute them. Each worker still
receives at most ten picks per token.

### Precision during generation

The default [per-expert merge](../nodes.md#per-expert-returns) uses
the same weighting rule whether or not a layer waits. It keeps the
scores of the original top ten and scales the additional scores together.

- **P0** uses all available additional mass.
- **P1** uses only enough additional mass to fill the missing original
  mass, or all of it when there is too little. With full coverage a
  waiting round requests only original picks. An optional round can
  request replacements if an original pick is remote. NemoChonk filters
  small alternatives with a [haste-dependent threshold](../letterboxes.md).
- **P0.5** uses the midpoint of the two additional-mass scales.

For example, with 20% missing and 40% available as alternatives, the
merge keeps 40%, 30% or 20% at P0, P0.5 or P1 respectively, then
normalizes the combined contributions. The [late weights](../letterboxes.md)
apply before this calculation. Chat defaults to full late weights.

Prefill uses score-ordered replacements. Neither prefill nor multi-row
verification includes late results. A measured mass shortfall does not
request extra picks on the next layer.

Use `--routing global` for the previous global top-ten router with
replacement and a default CPU budget of zero. The first reply can
include kernel setup time.

The launcher supports one completion at a time with conventional decode
or the checkpoint's built-in MTP head. Fixed-width MTP works with local and global routing.
Local routing keeps your haste, precision and per-device minimums.
CPU experts are optional. The default is three drafts. Select one to
seven with `-ndt`. The usual placement and cache restrictions still apply.

```bash
./chat_nemo.sh --haste 0 --precision 1 --mtp
./chat_nemo.sh --main ROCm0:272 --workers ROCm1:240 --dynamic-ratio 0 --haste 0.5 --precision 0.5 --mtp -ndt 7 -cs 4096 -maxr 512
```

With full coverage at haste zero and precision one, verification skips
zero-weight alternatives. Other settings route each proposal independently.
Dynamic drafting, external drafters,
n-gram drafting, tensor parallelism and adapters are unsupported. Use `./moemma -m MODEL_DIR` to select the checkpoint directly.

## Per-layer expert cache

Local routing targets dynamic main slots at every haste. They start
populated with the next coverage-ranked experts. Workers hold backing
copies and skip any expert currently cached on the main node.

`--dynamic-ratio` divides dynamic slots by fixed main slots. The default
ratio of 1/3 targets 60 dynamic and 180 fixed slots on a 240-slot main.
Use `--dynamic-ratio 0.5` for 80 dynamic and 160 fixed slots, or
`--dynamic-ratio 0` for static placement. Positive ratios round down
to whole slots with a minimum target of one. A ratio is a ceiling.
For example, if workers can cover 12 duplicates, that 240-slot main
keeps 228 fixed and 12 dynamic. If no overlap fits, all 240 slots stay
fixed. Use `--post-load-slots` for a required
count. Startup reports an error if that count cannot fit.

With local `--haste 0`, chat automatically
compares frozen placement with post-loading independently for prompt
processing (PP) and generation (TG). No extra prompts are run. The
first few seconds of each phase can have variable throughput. Each
decision locks for this session. The exit summary includes both timings.

- PP times two full uncached chunks per setting after one warmup chunk
  each, excluding mixed prefill and generation steps. It needs six
  full chunks, usually 3,072 prompt tokens plus a tail. Samples carry
  across turns. Short prompts alone leave PP uncalibrated.
- TG measures roughly a second of decode rounds per setting after four
  warmup rounds each. MTP uses time per verification round to avoid
  choosing based on random changes in draft acceptance.
- A phase keeps post-loading if a cache fill completed and median elapsed
  time fell by at least 2%. Turning off transfers leaves the current
  mapping in use. Both phases share resident experts, so an enabled
  phase can still update the placement used by the other.

Use `--post-load` (alias `--expert-cache`) to force post-loading or
`--no-post-load` to skip calibration and use the static memory layout.
Setting `--post-load-mass` or `--post-load-slots` explicitly also forces
post-loading. At haste zero the trigger is an original top-K pick
absent from the main GPU with at least 15% of the row's original top-K
weight. Prefill takes candidates from the last eight rows of a chunk.
At positive haste, decode post-loads qualifying picks missing at merge.

```bash
./chat_nemo.sh --haste 0 --precision 1
./chat_nemo.sh --main ROCm0:192 --workers Vulkan0:128,Vulkan1:48,CPU --haste 0 --precision 1 --mtp
./chat_nemo.sh --post-load --haste 0.5 --precision 0.5
```

At `--main ROCm0:192 --workers Vulkan0:128,Vulkan1:48,CPU` both configurations start
with the same 192 coverage-ranked experts on the main GPU.

| Device | Static ranks | Initial ranks with post-load |
| --- | --- | --- |
| Main GPU | 1–192 | 1–144 fixed and 145–192 replaceable |
| First worker | 193–320 | 145–272 |
| Second worker | 321–368 | 273–320 |
| CPU-only with both peers | 369–512 | 321–512 |

The first worker masks each expert while its main GPU copy is active.
Four additional staging slots per layer hold transfers. Prefill and
decode see all 192 active experts, even while transfers are pending.
The placement persists across turns.

The exit summary reports `remote_top` (original picks outside the
static main GPU range), `hits` (served by the cache), `missing` (absent at
merge), `requests` (qualifying nonlocal picks at haste zero, qualifying missing picks otherwise), `fills` (copies
started), `landed` (copies made visible) and `evictions`.

## Experimental Vulkan peer

Use `--main ROCm0:192 --workers Vulkan0:128,CPU` for local routing with either regular decode
or fixed-width MTP. Vulkan identifies each card by PCI address. Verify its index with `--list-nodes`.

```bash
./chat_nemo.sh --main ROCm0:192 --workers Vulkan0:128,CPU
./chat_nemo.sh --main ROCm0:192 --workers Vulkan0:128,CPU --haste 0 --precision 1 --mtp
```

Only the main GPU needs HIP support for this example. The Vulkan worker needs Vulkan
1.2, shader float16, PCI bus info, memory budget reporting, host-coherent
staging memory, device-local storage, Vulkan headers and loader, g++ and
glslangValidator. It builds in a temporary directory on first use
in each process.
Compatible HIP systems can share the result allocation with Vulkan
through DMA-BUF. Otherwise results use pinned host staging.
See the [runtime notes](../runtime.md#vulkan-execution) for the transfer protocol.

### Add another Vulkan worker

Insert `Vulkan1:48` before CPU to assign the next 48 experts per layer
to a second Vulkan worker. Check its available memory with `--list-nodes`.

```bash
./chat_nemo.sh --main ROCm0:192 --workers Vulkan0:128,Vulkan1:48,CPU --haste 0 --precision 1 --mtp
```

With 192 main and 128 first-peer slots, this leaves 144 CPU-only experts before allocating dynamic slots.
Each Vulkan card receives its own minimum and local top picks.
Positive haste can accept either result independently. At haste zero MTP waits for both. Prefill continues on the main GPU and CPU.

## Dynamic expert transfer source

`MOEMMA_EXPERT_TRANSFER=auto` is the default. During initialization,
MoEMMA times filling spare slots from pinned RAM and from each compatible
worker. Direct access must match the host weights and reduce median fill
time by more than 5%. The choice persists for the session.

Use `MOEMMA_EXPERT_TRANSFER=ram` to skip peer weight imports and force
RAM, for example to diagnose an external GPU link. Use
`MOEMMA_EXPERT_TRANSFER=p2p` to benchmark direct reads even when they
measure slower. Unsupported workers and failed weight checks still use
RAM. These settings affect cache fills only. Prompt packets, worker
results and the decision to request a cached expert use their existing paths.

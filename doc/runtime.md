# Routing and worker execution

[Chat](../examples/chat.py) binds the standard local route once per layer through
[partitions.attach](../src/moemma/runtime/partitions.py). The same batch implementation
handles single-token decode and fixed-width verification. The parent
[ExLlamaV3 module](../vendor/exllamav3/exllamav3/modules/block_sparse_mlp.py) retains model
weights, streamed execution and expert kernels. The generator owns KV state
and speculation rollback.

The [checkpoint description](../src/moemma/runtime/expert_spec.py) checks the indexed expert set and validates each loaded layer. NemoChonk uses corrected sigmoid scores for ranking. The [softmax path](../src/moemma/runtime/softmax.py) uses native routing for exact prefill. Bitmap decode and verification recompute the top K in [the selector](../src/moemma/runtime/softmax_kernels.py), even at H0P1. Ties and floating-point reductions can differ from native.

## Where to make changes

- [Main and auxiliary nodes](nodes.md) define the work packet, buffer ownership and per-layer wait policy.
- [Partitions](../src/moemma/runtime/partitions.py) binds each layer to the selected workers. [Publication](../src/moemma/runtime/publication.py) exposes the order span to independent readers.
- [Worker execution](../src/moemma/runtime/worker_engine.py) maps the bitmap to local kernels. [Return banks](../src/moemma/runtime/bitmap.py) hold per-expert results for the [merge](../src/moemma/runtime/bitmap_kernels.py).
- [Resident prefill](../src/moemma/runtime/bitmap_prefill.py) dispatches prompt rows to their owners. [Streaming prefill](../src/moemma/runtime/prefill.py) handles the remaining layouts.
- [Post-load calibration](../src/moemma/runtime/post_load_calibration.py) measures prefill and decode separately.

## NemoChonk MTP verification

The checkpoint drafts one to seven tokens. The target verifies them
together with the current token in a batch of two to eight rows.
The [local partition kernels](../src/moemma/runtime/partition_kernels.py) use one
wait decision per layer and independent weights per row. With complete
coverage at H0P1 only the canonical top ten contribute. Verification
has separate banks and observes the selected slots of each current row.
Late single-token results stay in their original decode banks.

### Main execution and verification width

At setup, [the binding](../src/moemma/runtime/bindings.py) runs a sample
batch with the requested geometry and checks whether the engine writes
each expert vector. The scratch allocation alone cannot tell us which
kernel the engine used. Decode and fixed-width verification can select
different kernels on the same layer.

When individual outputs are available, the merge weights each local
expert after observing worker returns. With only a combined output, the
selector applies relative weights to local picks before execution. The
merge scales their combined contribution by the recovered local mass.
It cannot change the relative weight of two local picks at that point.
Worker selection, worker return slots and draft count stay the same.

## Vulkan execution

The [Vulkan reader](../src/moemma/workers/vulkan/bitmap.py) stages one contiguous
order span in host memory. A stream callback selects local experts, runs
the shader and waits on its own Vulkan fence. Empty selections skip the
dispatch. The main GPU reads the selected FP32 vectors from a shared
allocation or pinned host staging and publishes each slot. This private
fence never enters the main node's wait policy.

## Placement

[Explicit calibration](user/calibration.md) ranks each layer by balanced coverage of H0P1 picks. Conversations have equal weight and split their vote evenly across the phases processed by that layer. The
[split loader](../vendor/exllamav3/exllamav3/modules/block_sparse_mlp_cpu.py) reorders the
weights and router columns together. Its initial slot map accounts for the configured
dynamic primary slots. Each worker receives its assigned interval. The loader retains host
weights for streamed prefill where required.
The backing layout remains fixed throughout a run.

## Per-layer cache

The default local [post-load cache](../src/moemma/runtime/layer_cache.py) uses a per-layer
logical expert to physical slot table. The primary routing
kernel uses this table to mask the corresponding remote candidates
and to issue local work. No peer-side residency state is needed.
Projection uses the original logical IDs stored by selection.

At positive haste, the merge kernel checks slot availability. Only missing global picks above or at the
configured threshold can request a copy. At haste zero all nonlocal
global picks meeting the threshold qualify. In verification the ranker
reports all rows. In prefill it reports the last eight rows without
changing the logical expert IDs. PP and TG use separate pinned report
buffers and counters. No prefill report is made for chunks shorter
than eight tokens.

For partitioned decode, selection records the logical main picks in a row
sized for the calibrated width, with space for at least 20 picks. Merge
appends ten admission codes. Each entry uses 16 bits. Up to seven
consecutive layers share a group. Positive-haste chat uses the
[GPU cache controller](../src/moemma/runtime/cache_async.py) for groups with a common
layout, a shared transfer stream and GPU-visible pinned weights.

After the last merge in a group, a GPU kernel reads the reports, updates
idle counters and chooses up to four replacements per layer. Repeated
requests within MTP verification take priority, with ties broken by
first appearance. A separate stream reads the selected compressed
weights directly from mapped host memory, restores their layout and
copies auxiliary tensors into spare slots. Only this stream waits for
the selection event. At the next group entry a nonblocking event check
allows the routing stream to publish all completed mappings together.
If the group is still busy it retains its current mapping and skips
that round of cache feedback. The in-flight job list stays untouched.
The final drain publishes any remaining updates and collects counters.
Decode and MTP keep separate reports and share one set of live mappings.

At zero haste and for unsupported groups the host reads grouped reports
through pinned buffers and queues transfers. On NemoChonk this uses
four report copies per token or verification round.

The [session calibrator](../src/moemma/runtime/post_load_calibration.py) runs on the real chat
generator at haste zero. It times frozen placement followed by active
copies independently in each phase. Frozen mode skips polling and
report copies while retaining the lookup table and overlapping peer
allocation. The manual static option avoids that allocation. The
timer ignores interactive delays and removes itself after both
decisions. An incomplete phase continues collecting samples across
turns. See the [user guide](user/README.md#per-layer-expert-cache).

Idle counters advance once per visit and reset on any local use.
The loader puts the highest-frequency experts on the primary.
The dynamic portion overlaps the start of the worker allocation. The primary masks
these duplicates from remote dispatch. An unused expert with the
longest idle time becomes the victim. The new copy goes to one of four
staging slots, leaving the victim routable until the copy completes.
The routing stream switches both mappings before the same dispatch
and retires the old physical slot to the staging pool. The transfer
stream waits for prior readers before reusing a retired slot. Prefill
uses the current placement for both selection and ID translation.

On the host-managed path the [promotion kernel](../src/moemma/runtime/cache_updates.py) binds source and
destination tables when the layer loads. The host queues one pinned
DMA and one kernel on the existing promotion stream. The kernel restores
packed weights and copies scale and bias tensors. Only a completed
event allows the routing stream to retire the previous mapping and
publish the new one. Unsupported layouts use the general host promotion
path. Eviction leaves the helper weights intact.

Decode never waits for a fill. Transfers still share bandwidth and GPU
resources with inference.

## Local decode in chat

The [partition kernel](../src/moemma/runtime/partition_kernels.py) launches one workgroup
per node and row on the main GPU for NemoChonk using the same router logits. Each ranks its own disjoint
range by sigmoid activation plus correction bias. Dynamic hits are excluded from remote orders. MoEMMA uses the same ranking key for global and local
selection, including ROCm DS3 tie order. Global picks on each device
form a prefix of its local list. Each enabled device starts with the larger of
its local minimum and its global hit count, capped by residency. A CPU
minimum of zero disables CPU decode. Unused slots contain ID -1 and
zero weight. The native reference still has ten picks, so accounting
checks each original expert's rank within its own partition.

With complete coverage, H0P1 requests only original picks. At positive
haste, a required round at P1 also drops unnecessary alternatives. On
optional NemoChonk rounds P1 keeps replacements above the
[minimum share](letterboxes.md) when an original pick is remote. The
softmax selector does not apply the NemoChonk cutoff on optional rounds.

The [bitmap merge](../src/moemma/runtime/bitmap_kernels.py) applies the two late
multipliers before summing canonical and additional mass. It uses
[one scale for alternatives](nodes.md#per-expert-returns) on both waiting
and optional rounds. P0 keeps all additional mass. P1 scales it down to
the remaining shortfall, ignoring gaps at or below one millionth of the
target. Intermediate precision interpolates those scales before
normalization. A late contribution is eligible at the immediately following
routed layer with the same vector width. Prompt and verification rows use
current results only.

When individual main outputs are available the merge applies the scale to
each vector. The aggregate main-output fallback fixes the relative local
weights before execution. The merge can adjust the whole main share but
cannot reweight individual local experts after remote arrivals.
No local route carries a mass-loss request into the next layer.

### Decode timing map

Chat [measures local expert costs](../src/moemma/runtime/compute_map.py) for optional
single-token bitmap routing with full coverage and at least K fixed main
experts. The rank budget alone selects required and optional rounds.
Required rounds keep the configured selection policy. Optional rounds
start within 1% of the measured local hit cost, with at least one
eligible pick where possible. The controller can increase this allowance
when weighted misses accumulate. The selection kernel reads a table
indexed by local hits. K specifies the original router selection. The
main node can execute more than K or 2K when the measured curve permits.
Calibration times successive K-wide groups until a whole group exceeds
the largest time allowance or the sampled layers run out of resident
experts or kernel capacity. Each step uses a preallocated view wide
enough for its measured choices. The selector still retains canonical
hits and applies precision filtering. Each auxiliary worker can select up to K experts per row.
Worker latency never enters this calculation. Prefill and multi-row
verification use their own policies.

Add `--decode-timing runs/decode.json` to chat for a diagnostic run.
This also profiles H0. The diagnostic sweep covers at least 0 to 3K
picks where residency and the backend permit. It times shared expert work separately.
Native HIP readers measure isolated round trips from publication through
completion, including the zero-pick case. Above each worker's
`single_pass` count, the same activation uses multiple K-wide rows.
Probes use private storage and never enter the rolling banks or miss counters.
Ordinary startup sends no benchmark orders to workers.

The [live capture](../src/moemma/runtime/decode_timing.py) samples up to five layers.
After four one-token decode visits it records the next sixteen per layer
and removes its hooks. Session close writes the JSON. Each sample has
host elapsed and main stream intervals in microseconds for routing,
publication, local and shared compute, joining and merging. Publication
includes the interval from returning selected IDs through publishing the
bitmap. Merge includes cache bookkeeping. Host and GPU intervals overlap.
Worker round trips also overlap main work. Do not add these timelines.
Instrumentation affects scheduling, so use ordinary chat for throughput.

### Haste and precision

For NemoChonk prefill, let R be the number of native top-ten experts outside the
primary GPU. Allow up to round-half-up((1 − haste) × R) remote slots.
Keep the original local picks and the highest scoring originals within
the remote allowance. Fill vacant slots with the highest remaining primary
sigmoid scores. Precision changes only the weights for a given candidate set.
Standard bitmap prefill executes the selected remote picks on their owners.

For prefill, normalize available scores at precision zero. At precision
one, retain each available original score divided by the original top-K
total. Spend the remaining share on substitutes in descending score
order, clipping the last one to fit. If their combined scores fall short,
scale them proportionally to fill the gap. If there are no substitutes,
normalize the surviving originals. Interpolate between these distributions
and restore the model's routed scaling factor. The per-expert decode and
verification rule is described in [local decode](#local-decode-in-chat).

For intermediate haste h, standard worker routing uses a
[slip budget](../src/moemma/runtime/wait_policy.py) per layer. Each active remote
pick of global rank r from 1 through K contributes weight
`log(K + 2 − r) / log(K + 1)`. Other ranks contribute zero. For K = 10
the weights at ranks 1, 5 and 10 are 1, 0.812 and 0.289. These weights
guide the decision to do more work or wait. They do not rescale expert outputs.

The layer starts optional. Each update adds missed weight minus h times
all active remote weight to its debt. Successful picks earn credit, capped at one rank-one
pick per row to keep old successes from hiding a new slowdown. No remote
demand leaves the balance unchanged. H0 always waits and H1 never waits.

On single-token bitmap decode with full coverage the
[feedback controller](../src/moemma/runtime/haste.py) first tries to use additional
main experts while workers finish. The main GPU has precomputed choices
for approximately 10 and 20 µs above its local cost. A missed pick with
positive debt can raise the allowance once the previous choice has
reported back. Another miss at the highest allowance, or debt of at least
1.5 rank-one picks, triggers a wait. The layer waits until debt is repaid.
Half a rank-one pick of credit steps the allowance down.

Each layer compares missed weight divided by requested weight between
ordinary optional rounds and those with extra compute. After at least
eight units of requested weight in each group, a trial with no improvement
pauses extra compute for sixteen units of ordinary optional demand.
During this pause, positive debt triggers a wait directly. Required
rounds do not contribute to the comparison. Multi-row verification
and other paths without a local timing map wait on positive debt.

The merge compares requested picks with the current bank's available
slots. A contribution recovered at the following layer still counts as late. Decode and verification each copy one compact counter array per
pass to pinned RAM. The first participating layer polls the previous copy
without blocking and keeps its last decision if the copy is pending.
Feedback can lag by several passes, so the allowance is a target over time.
Verification counts work actually submitted even on rejected drafts.
Prefill keeps its separate per-row quota. CSV export remains optional.
Readers receive the same packet format at any haste. Each MTP
batch has one wait decision per layer and independent weights per row.

With aggregate worker returns, waiting layers can use score-ordered
projection. Optional layers discount noncanonical scores by
`1 − precision` before execution. These are separate from bitmap routing.

### Prefill ownership

A fully covered bitmap configuration without a CPU streaming budget
publishes the [selected prompt orders](nodes.md#optional-resident-prefill)
and joins the requested slots before residual addition. A dynamic hit runs
on the main device. Haste affects the choice of experts before publication.

Other configurations use [resident and streamed prefill](../src/moemma/runtime/prefill.py).
A worker's optional `prefill(y, ids, weights, mapping)` handles only its
interval and skips experts already on main. The adapter retains the input
tensors until its output is ready. The native scheduler handles remaining
ranges. All contributions join before post-normalization and cache reporting.

### Streamed prefill

The optional [prefill budget](../src/moemma/runtime/prefill.py) uses the native count
histogram to lower the GPU streaming threshold for one layer and chunk.
It keeps the least frequent expert groups on CPU up to the requested
average. Tied groups move together, so the actual count may be lower.
Native IDs and weights are preserved. The threshold is restored after
dispatch, including on exceptions. Decode counts do not affect prefill.


See [benchmark methodology](user/evaluation.md) for speed, quality and expert counts.

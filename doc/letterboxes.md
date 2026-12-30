# Worker letterboxes for optional merges

## Two banks for per-expert returns

Standard local chat uses [rolling banks](../src/moemma/runtime/bitmap.py). Each routed
layer owns a bank. The first layer reads only its own bank.
The merge reads the current bank and its predecessor. It clears availability
only for consumed slots. Routing weights remain in the bank and vectors
stay untouched. A late contribution is eligible at the next layer only.

Use `--no-letterboxes` for current-only merging. The compatibility option
`--no-expert-returns --letterboxes` selects the aggregate exchange below.

Use `--late-required` for late canonical top-K picks and
`--late-additional` for late alternatives. Both accept 0 through 1.
Each inherits `--late-weight` unless explicitly set. The shared value
defaults to 1 in two-bank mode.

For example, `--late-required 0.75 --late-additional 0.125` retains
three quarters of each late canonical weight and one eighth of each
late alternative weight. These multipliers apply before the merge
computes its missing mass, precision blend and normalization. On-time
weights are unchanged. A zero multiplier still consumes the result.

On NemoChonk at precision 1, per-expert orders always keep available global top-K
picks. If a round waits for every worker and coverage is complete, the
selector requests only those picks. It also skips alternatives when all
top-K picks reside on the main node. Otherwise, each alternative must
exceed a share of the original top-K mass that grows linearly from
0.0001% at haste 0 to 1% at haste 1. This cutoff uses the router weight
before compensation. The actual shortfall becomes known at merge time.
Precision 1 ignores shortfalls of at most one part per million of the
target mass to avoid amplifying summation noise.

## Ownership and reuse

The main node stores both coefficients and clears availability before
publishing an order. Each worker writes its unweighted FP32 vector to
the [compact slot](worker-protocol.md#selection-and-compact-slots) and
publishes that slot as available. An empty selection produces no write.
The [merge](../src/moemma/runtime/bitmap_kernels.py) exchanges each availability
value for zero. A write that loses the race with this read remains
available until the next read or bank reset.

Only single-token decode uses the preceding bank. The first routed layer
has no predecessor, so the final layer cannot contribute to a new token.
Prompt processing and verification use independent current rows.
When an old reader is still writing, [the publisher](../src/moemma/runtime/bitmap.py)
rotates to fresh storage. The next order cannot receive a stale vector.

Only results available at the original merge affect the
[rank-based wait policy](runtime.md#haste-and-precision) and cache admission.
A later contribution remains a miss in the rank CSV. With rank tracking,
`streams.return_banks.recovered` counts late canonical and additional
picks before either discount or precision scaling.

## Other execution modes

Explicit aggregate dispatch uses a [separate scheduler](../src/moemma/runtime/letterboxes.py).
Its per-worker storage and synchronization are private to that mode.

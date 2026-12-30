# GPU expert preloading

For compatible two-GPU chat, select the prediction profile explicitly. From the MoEMMA root try

```bash
./chat_nemo.sh --routing-profile runs/moemma-routing.safetensors \
    --main ROCm0:280 --workers ROCm1:232 --haste 1 --precision 0.5
```

Only use a profile from the same checkpoint. The loader checks the configuration
digest, layer keys and dimensions. Different weights can share a configuration.

An explicit profile selects the two-GPU preloader in place of dynamic slots.
[Balanced coverage](calibration.md) determines the initial ranking. The
prediction profile supplies only successor candidates and validation picks.
Use the profile with a compatible ROCm pair. Haste zero keeps placement static.

## Export

The exporter uses the calibration partition of a native routing trace.
Run it on a machine with access to the original model directory for its
configuration digest.

```bash
.venv/bin/python -m moemma.runtime.prediction_profile \
  runs/nemo/native.safetensors \
  runs/moemma-routing.safetensors
```

With the default sample, the first 12 prompts build top-eight successor
IDs for one and two routed layers ahead. The remaining four prompts supply
validation picks. The evaluation partition stays out of the profile.

## Load and decode

The loader converts checkpoint IDs into actual placement ranks. Each source
expert votes for its first peer-resident candidate. The loader tests L−1,
L−2 and pooled votes at thresholds of two, three and four per target layer.
The candidate must beat the observed hit rate of the highest-ranked peer
expert using a Wilson lower bound and at least eight attempts. This is a
selection heuristic on correlated tokens.

Warm probes measure a local expert batch, empty copy launches and transfers
of different peer experts. The loader ranks policies by estimated extra hits
per millisecond and budgets 15% of measured routed compute time for expected
side-stream traffic. Actual latency depends on overlap and contention.
Weak evidence or high costs can leave every layer static.

During decode, the main GPU reads both projections and their scales from the
auxiliary GPU directly. Each selected layer rotates three visible dynamic slots and
one staging slot through the four reserved positions. The side stream
publishes completion. The target router samples it once and masks the peer
only after a copy lands. A late copy can be used on a later token.
The main stream never waits for a new cached expert. The host checks a completion
event before reusing a request. No routing picks return to the host.

Preloading runs during decode and MTP verification. Each proposal votes
separately. The layer stages at most one candidate per round, choosing
the strongest agreement and preferring earlier rows on ties. At haste one prefill is local
to the main GPU. With all 512 experts resident, lower haste uses both GPUs directly.
Partial placement at lower haste can stream prefill weights from the loader's RAM
arena for GPU computation. Small batches below the streaming threshold
stay local. The shared loader still allocates host storage and initializes
a worker. No CPU expert computation is requested by this policy.
Experts outside both GPU intervals are unavailable during decode.

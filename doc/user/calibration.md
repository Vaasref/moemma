# Placement calibration

Choose a model and preview the worker split with `--show-workers`. Run
calibration once on any layout that fits the checkpoint and sample. Changing
the worker mix or memory limits does not require another calibration.

```bash
export MOEMMA_MODEL="your-checkpoint-directory"
./moemma calibrate -cs 4096 -maxr 512
./moemma -cs 4096 -maxr 512
```

Calibration loads the model once using MoEMMA at haste 0 and precision 1.
It starts in checkpoint order when there are no measurements. Available
profiles can seed the initial placement. Chat never runs this step on its
own. Session timing for dynamic slots remains independent.

The default sample uses 32 first turns spread across the pinned engine's
[seed conversations](../../vendor/exllamav3/sc_trace.py), the checkpoint's
chat template and up to 128 generated tokens per turn. Set `--prompts` and
`--tokens` to change the sample. Use direct generation without drafting
or DADDy so every observed route belongs to the sampled conversation.
The [question battery](evaluation.md) stays separate.

## Balanced coverage

Coverage is the fraction of the router's top-K picks resident on a node.
Each conversation contributes one vote per routed layer. For each phase,
divide the number of times an expert was picked by the total picks in that
phase. Average the prefill and generation fractions equally. If a layer only
runs during generation, use the generation fractions alone.

Average those votes across conversations and sort experts by descending
score, breaking ties in checkpoint order. This gives the highest expected
pick coverage for each fixed number of resident experts on the measured
sample. A long prompt or reply cannot outweigh a shorter conversation.
The worker hierarchy assigns the ranked experts to available slots.

The launcher stores the profile under `.cache/moemma/frequencies/`.
Use `MOEMMA_CACHE_DIR` to relocate it. Model file names, sizes and
modification times determine the cache key. Repeat the command to replace
a profile after a successful measurement. The checkpoint stays read-only.
The profile contains only the layer names and normalized scores in checkpoint
order. Prediction profiles affect preloading only.

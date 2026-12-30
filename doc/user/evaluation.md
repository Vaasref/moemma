# Benchmarks

After [installation](../../README.md#installation), activate the same environment
and run the commands from the checkout root. The optional dependencies supply
plotting and a progress bar.

```bash
python -m pip install -e '.[chat,bench]'
./moemma --list-models
./moemma full-system
./moemma late-hp
```

Each command lists main and worker nodes when called without node options.
Discovery checks installed runtimes and device memory. Build the ExLlamaV3
extension for all architectures running its kernels, including auxiliary
ROCm cards. Vulkan workers use their own shaders.
Add `-m MODEL` to filter by checkpoint, or set `MOEMMA_MODEL`.
Substitute IDs from the inventory in the examples.
Use `--plan` to check layouts and context sizes without loading weights.

## Compare layouts

```bash
./moemma full-system -m MODEL --main ROCm0 ROCm1 --workers ROCm0 ROCm1 CPU
```

For each main GPU, the runner tries every nonempty subset of the workers.
It excludes the main GPU from that layout's workers and rejects combinations
that use the same physical device twice. Worker order sets placement priority.
When a selected worker would receive no experts, the runner tries sharing a
tier among the auxiliaries. Node capacity limits such as `Vulkan0:8GiB` apply
to each combination. The global context ceiling is `-cs 8192`. The runner
reduces it in steps down to 2,048 tokens or the space needed for the prompt,
answer and drafts, whichever is larger. At minimum context, MTP runs can
reassign up to 384 MiB of the 1,024 MiB draft workspace reserve to required
expert weights. The plan shows the reduced reserve. This estimate cannot
guarantee that the model will fit at runtime. The CSV records each actual context,
expert split and dynamic slot count.

The default uses seven MTP drafts, 1,025 input tokens, 128 generated tokens
and two passes each at H0P1, H0.5P0.5 and H0P0. Choose `--drafts 0` for
a model without MTP. Adjust `--passes`, `--prompt-tokens` and `--tokens`
to change the workload. Warmup and loading time are excluded. Each pass
counts its uncached prompt once. The PNG shows generation above prefill
in tokens per second. The CSV contains the individual passes.

## Compare late merging with skipping

```bash
./moemma late-hp -m MODEL --main ROCm0 --workers "ROCm1, CPU"
```

Supply one main and one [worker hierarchy](README.md#worker-hierarchy).
The default grid crosses haste 0, 0.2, 0.5 and 1 with precision 0, 0.5 and 1.
For a short run add `--haste 0 0.5 --precision 1 --tokens 16`.

Native ExLlamaV3 generates greedy continuations for three prompts. Each
native run uses the engine's main GPU and host split for its reference.
The requested worker hierarchy runs the MoEMMA passes. Each
policy processes the prompts afresh and scores those same tokens without
speculation. KL uses the full vocabulary in the native-to-MoEMMA direction.
Late merges scale required weights by 0.5 and additional weights by 0.125.
The control zeros both factors. Haste zero waits for all results, so both
columns use one run. A separate replay counts expert contributions to keep
instrumentation out of the timings.

The 32 local multiple-choice questions include 11 social and emotional
scenarios. Each configuration scores its own chat-formatted inputs.
Accuracy uses the highest-scoring answer label. The CSV gives perplexity
for both the instruction and the full template. Question scoring uses the
late-merge policy and a native reference.

## Output

The total progress bar tracks completed passes and shows the active layout,
policy and stage. Each run writes only PNG and CSV files under `reports/`.
Use `--output DIRECTORY` to keep runs separate. The late report includes
per-pass, per-position and expert-count CSVs alongside the summary.

# MoEMMA

**Mixture of Expert Mass-Matching Alternative** is an experimental expert router for ExLlamaV3. It splits experts across devices and lets the main GPU decide when to wait for remote results. You can trade output fidelity for latency by adjusting how often it waits and how much weight it gives alternative experts.

[Runner guide](doc/user/README.md) · [Worker standard](doc/worker-protocol.md) · [Integration design](doc/worker-integration.md) · [Project status](doc/status.md) · [Self-calibration](doc/user/calibration.md) · [MIT license](LICENSE)

The main node runs ExLlamaV3 on a CUDA or ROCm GPU. Auxiliary workers
can use other hardware and runtimes. Each worker declares which expert
computations it supports. See [model requirements](doc/user/models.md)
and [worker providers](doc/providers.md) for compatibility.

Standard local routing uses [autonomous workers](doc/nodes.md#autonomous-workers).
The main node publishes one shared span of bitmap orders. Each reader
independently selects its own work and writes into compact return slots.
See the [worker tree](src/moemma/workers/).

## Installation

Clone this repository with `--recurse-submodules`, or initialize the pinned
[official ExLlamaV3 checkout](vendor/exllamav3) from the MoEMMA root.
Use a dedicated environment so the engine and its compiled extension stay
separate from any system installation.

```bash
git submodule update --init --recursive
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'setuptools>=77' wheel ninja
```

Install the PyTorch and Triton builds for your GPU in this environment.
For CUDA, use a matching CUDA toolkit to build the extension. For ROCm,
see the [Linux installation example](doc/user/rocm.md). Keep the selected
architectures exported in the shell that runs the build.

```bash
EXLLAMA_NOCOMPILE=1 python -m pip install --no-build-isolation -e ./vendor/exllamav3
python -m pip install --no-build-isolation -e '.[chat,test]'
./scripts/build-engine.sh
python -m pip check
```

Use `source scripts/environment.sh` before invoking benchmark or test
modules from the repository root. The chat launcher sets these paths
automatically. It does not activate or install into an external environment.

The build uses the installed toolkit. For ROCm, set `PYTORCH_ROCM_ARCH`
to the semicolon-separated architecture IDs of the GPUs running HIP kernels.
Use `rocminfo` to identify them. Vulkan workers compile separately. See the [runner guide](doc/user/README.md).

## First run

Run [placement calibration](doc/user/calibration.md) once per checkpoint on any setup that fits. The same balanced ranking works across worker layouts. Chat reads the saved profile. Without it, chat starts in checkpoint order and never launches calibration.

Put checkpoint directories under `models/` or link that directory to
your model collection. Git ignores both forms. Set `MOEMMA_MODELS` to
use a different collection. Listing checks for a `config.json` in each
immediate subdirectory. Preview placement to check model support.

```bash
./moemma --list-models
./moemma --list-nodes
export MOEMMA_MODEL="your-checkpoint-directory"
./moemma --show-workers
./moemma calibrate
./moemma --haste 0 --precision 1 -tps
```

Use any listed name or an explicit directory with `-m`. Existing paths are
relative to the calling directory. Set `MOEMMA_MODEL` to choose a default
when you omit `-m`. The shortcut `./chat_nemo.sh` defaults to the NemoChonk
Nano 95B A7B Preview EXL3 3.12 bpw folder and enables speed reporting.

Automatic placement selects the main GPU with the most free memory.
Check the preview and the final allocation after load. The preview estimates
capacity and cannot verify kernel compatibility. To limit main GPU usage,
choose a listed device and a cap such as `--main ROCm0:128 --workers CPU`.

For example, `--main CUDA0 --workers '(Vulkan0, CPU)'` shares the remaining experts between two workers. Substitute IDs from `--list-nodes`. Higher tiers get experts with higher coverage scores. Parentheses share a tier. Check physical IDs before mixing GPU backends. See [tier syntax and limits](doc/user/README.md#worker-hierarchy).

## Choosing a policy

Start with `--haste 0 --precision 1` (H0P1) to check coverage. When every owner participates, this preserves the original top-K routing weights. Different reduction orders can still change logits. The default H1P0 prioritizes progress and can change the prompt state as well as generated text.

| Control | Default | Effect |
|---|---|---|
| `--haste` | 1 | Target maximum fraction of rank-weighted remote picks missed during decode and verification. Zero always waits and one never waits. Prefill also limits remote picks as haste rises. |
| `--precision` | 0 | Zero uses all available mass. One uses alternatives to cover missing original mass. See [precision during generation](doc/user/README.md#precision-during-generation). |
| `--local-k` | K, min(K, 6), 1 | Main, each auxiliary GPU and CPU minima. Enabled nodes cover their resident global hits. A zero CPU budget disables CPU decode. |
| `--dynamic-ratio` | 1/3 | Dynamic slots divided by fixed main slots. Zero requests static placement. [Post-load timing](doc/user/README.md#per-layer-expert-cache) can disable transfers. |
| `--mtp` | off | Fixed-width speculation with three drafts by default. Use `--mtp -ndt 7` for seven. |
| `--expert-returns` | on for standard local routing | [Bitmap orders](doc/nodes.md#per-expert-returns) and compact returns. Use `--no-expert-returns` for aggregate dispatch. |
| `--letterboxes` | on with expert returns | [Rolling banks](doc/letterboxes.md#two-banks-for-per-expert-returns) give late replies one more routed layer. Use `--no-letterboxes` for current results only. |

Chat defaults to 131,072 context tokens and up to 12,288 response tokens. For a smaller test use `-cs 8192 -maxr 512`. The pinned engine supports standard sampling. `--daddy` requires an engine providing `DADDySampler`. Use `--help` for the full option list.

## Benchmarks

Install the optional tools with `python -m pip install -e '.[chat,bench]'`.
Run `./moemma full-system` or `./moemma late-hp` to list nodes.
[Choose layouts and run the reports](doc/user/evaluation.md) to compare
throughput across machines or late merging against skipping on one layout.

## Using the package

The [package](src/moemma/) imports `exllamav3` normally. Its
[session](src/moemma/session.py) owns placement, routing and worker lifetime.
Only the [launcher](scripts/environment.sh) selects the vendored engine.
The [chat example](examples/chat.py) supplies the console, templates and
argument parsing. Embedding the runtime does not require the console.

## Working on MoEMMA

| Task | Start here |
|---|---|
| Understand the routing and merge | [Node responsibilities](doc/nodes.md), [runtime](doc/runtime.md), [batch binding](src/moemma/runtime/partitions.py), [kernels](src/moemma/runtime/partition_kernels.py) |
| Add a backend | [Provider guide](doc/providers.md), [reference provider](examples/reference_provider/), [built-in workers](src/moemma/workers/) |
| Place experts | [Balanced coverage](doc/user/calibration.md), [predictive loading](doc/user/prediction.md) |
| Measure quality and speed | [Quick questions, PPL and KL](doc/user/evaluation.md) |
| Validate changes | [Tests](tests/), [hardware checks](doc/status.md#verification) |

Keep local diagnostics and generated measurements under `runs/`. The release excludes reports, traces and cached placement data.

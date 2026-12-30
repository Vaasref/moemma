# Model compatibility

MoEMMA uses ExLlamaV3 to load the checkpoint and checks the routed
layers against the worker profiles. A worker can support one geometry
or a range of geometries. Use `./moemma -m "$MOEMMA_MODEL" --list-nodes`
to inspect candidates for a checkpoint. Discovery alone cannot confirm
that all kernels run on the chosen devices.

## Gated EXL3 models

Use the [chat runner](README.md) from the MoEMMA root. Set `MOEMMA_MODEL` to select the checkpoint. Substitute the device IDs from `--list-nodes`.

```bash
export MOEMMA_MODEL="your-checkpoint-directory"
./moemma --main ROCm0:120 --workers CPU -cs 4096 -maxr 512 --show-workers
./moemma --main ROCm0:120 --workers CPU -cs 4096 -maxr 512 --haste 0 --precision 1
```

| Checkpoint tested | Experts | K | Input width | Intermediate |
|---|---:|---:|---:|---:|
| Qwen4 35B A3B | 256 | 8 | 2048 | 512 |
| Qwen3.8 Flash Next | 512 | 10 | 2560 | 640 |
| Mistral Small 4 119B | 128 | 4 | 4096 | 2048 |

Larger contexts leave less space for experts. The capacity estimate includes the cache and staging buffers. Check the final allocation after load. The main keeps at least 2K fixed experts. The split loader needs four staging slots and at least one offloaded expert. The default local minima are K on main, up to six on each auxiliary GPU and one on CPU. Keep every owner enabled for H0P1.

The loader reads `config.json` and individual EXL3 expert keys. It accepts a uniform routed shape, 32–512 experts, K from 1 through 10, normalized ungrouped softmax and gated SiLU. ExLlamaV3 must support the model and expose compatible split layers. Model-specific per-expert scaling needs a separate policy. Vulkan currently requires both widths divisible by 128 and even K. The console uses the Qwen4 prompt format for the tested Qwen checkpoints and Mistral 3 for Mistral Small 4. Check `--modes` for other formats.

The local route supports haste, precision and dynamic slots. With full bitmap coverage and no CPU streaming budget, prefill dispatches remote picks to their owners. Other layouts use the [streaming path](../../src/moemma/runtime/prefill.py). Decode and fixed-width verification dispatch to assigned workers. Use `--mtp -ndt 7` with a supported draft head. Qwen4 was tested with MTP. Global routing and predictive profiles still require the NemoChonk layout.

## Sigmoid routing

The specialized NemoChonk path requires 28 routed layers, 512 experts
per layer, top-10 selection and ungated experts. See the [runner guide](README.md)
for layout examples. Other sigmoid architectures require separate validation.

## Placement calibration

Run [placement calibration](calibration.md) to rank experts by balanced prefill and generation coverage.


See [benchmarks](evaluation.md) for comparison against native inference.

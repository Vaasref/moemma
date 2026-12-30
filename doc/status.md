# Project status

[Runner guide](user/README.md) · [Worker standard](worker-protocol.md)

MoEMMA is experimental. NemoChonk has the broadest hardware coverage.
[Gated models](user/models.md) have shorter matched-residency checks on
Qwen4, Qwen3.8 Flash Next and Mistral Small 4. NVIDIA and mixed CUDA/ROCm
execution still require hardware verification.

The pinned engine supplies MTP. DADDy requires an engine that exports that sampler.

## Quality and failure modes

- H0P1 preserves canonical picks with complete coverage. Floating-point
  reductions and tie handling can still affect logits.
- Haste changes prompt processing. Evaluate each configuration from
  fresh prompt state. Check accuracy, repetition and KL alongside
  perplexity. See the [question battery](user/evaluation.md).
- Optional work can be missed. Required results and shutdown can still
  depend on a slow worker. A process that exits is detectable. A live
  worker that stalls can delay a required merge.
- The [main node](nodes.md) checks mapped atomic exchanges before using
  the host wait path. Devices that fail the check use flags in VRAM.

## Verification

From the repository root, run `source scripts/environment.sh`. Select the main GPU using your runtime's visibility settings. Enable Vulkan
tests only on a compatible host. Add `MOEMMA_TEST_DUAL_VULKAN=1` for two Vulkan workers.

```bash
.venv/bin/python -m pytest -q tests/test_bitmap.py tests/test_worker_capacity.py
MOEMMA_TEST_VULKAN=1 OMP_NUM_THREADS=2 \
  .venv/bin/python -m pytest -q tests/test_vulkan.py tests/test_slot_flags.py
```

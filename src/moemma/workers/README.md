# Worker implementations

Each backend lives beside its `worker.toml`. See the [worker standard](../../../doc/worker-protocol.md)
for the order and return contract and the [adapter guide](../../../doc/providers.md)
for the Python entry points.

| Directory | How it reads bitmap orders |
| --- | --- |
| [cpu](cpu/) | The GPU adapter translates selected bits into rows for the native CPU expert engine. |
| [rocm](rocm/) | The peer reads the published span directly, decodes its own selection and writes the selected vectors through peer access. |
| [vulkan](vulkan/) | A host callback unpacks the selection for the Vulkan shader. |
| [cuda](cuda/) | A separate Torch process reads the shared memory order. The same executable can host isolated HIP workers. |

Put independent checkouts under `src/moemma/workers/local/`. The catalog finds nested
manifests, skips directory symlinks and reports duplicate names. A local
Python module runs discovery in a separate interpreter. An executable
receives `--discover` and returns a JSON array with `number` and
`description`. Only install trusted workers.

From the MoEMMA repository root, set `MOEMMA_MODEL` to a checkpoint name or path.

```bash
source scripts/environment.sh
./moemma --list-nodes
./moemma -m "$MOEMMA_MODEL" --list-nodes
.venv/bin/python -m pytest tests/test_bitmap.py tests/test_shared_worker.py
```

Discovery records with no capacity estimate need an explicit expert
limit such as `Example17:8`. A process receives its instance number as
the first argument on launch and uses the [process ABI](../../../doc/process-abi.md).

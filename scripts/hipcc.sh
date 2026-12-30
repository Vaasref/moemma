#!/usr/bin/env bash
set -euo pipefail

# LLVM's greedy register allocator can stall on the emulated WMMA kernel.
if [[ " $* " == *"/igemm_had_rocm.hip "* && " $* " == *" --offload-arch=gfx1030 "* ]]; then
    export HIPCC_COMPILE_FLAGS_APPEND="${HIPCC_COMPILE_FLAGS_APPEND:-} -Xarch_gfx1030 -mllvm=-vgpr-regalloc=basic"
fi
exec "$ROCM_HOME/bin/hipcc" "$@"

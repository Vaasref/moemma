#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
cd "$engine"
sdk=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/_rocm_sdk_devel
if [[ -x "$sdk/bin/hipcc" && -z "${ROCM_HOME:-}" && -z "${ROCM_PATH:-}" ]]; then
    export ROCM_HOME="$sdk" ROCM_PATH="$sdk"
    export PATH="$sdk/bin:$PATH"
    export HIP_CLANG_PATH="$sdk/lib/llvm/bin"
    export HIP_DEVICE_LIB_PATH="$sdk/lib/llvm/amdgcn/bitcode"
    export CC="${CC:-$HIP_CLANG_PATH/clang}" CXX="${CXX:-$HIP_CLANG_PATH/clang++}"
    hip_version=$("$python_bin" -c 'import torch; print(torch.version.hip or "")')
    if [[ -n "$hip_version" ]]; then
        export HIPCC_COMPILE_FLAGS_APPEND="${HIPCC_COMPILE_FLAGS_APPEND:-} --hip-version=$hip_version"
        if [[ -z "${PYTORCH_NVCC:-}" && -f "$sdk/.info/version" && "$(<"$sdk/.info/version")" == 10.0.0 ]]; then
            export PYTORCH_NVCC="$root/scripts/hipcc.sh"
        fi
    fi
fi
export MAX_JOBS="${MAX_JOBS:-8}"
exec "$python_bin" setup.py build_ext --inplace

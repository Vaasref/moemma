#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/environment.sh"
export HF_HUB_OFFLINE=1
export MOEMMA_MODEL="${MOEMMA_MODEL:-NemoChonk-Nano-95B-A7B-Preview-exl3-sc_3.12bpw}"
exec "$root/moemma" -tps "$@"

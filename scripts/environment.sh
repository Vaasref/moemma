# Source from repository launchers.
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
engine="$root/vendor/exllamav3"
if [[ ! -f "$engine/exllamav3/model/config.py" ]]; then
    echo "Initialize the pinned engine with git submodule update --init --recursive" >&2
    exit 1
fi
python_bin="$root/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    echo "Create the project .venv as described in README.md" >&2
    exit 1
fi
export PATH="$root/.venv/bin:$PATH"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$root/src:$root:$engine:$engine/examples"
export TORCH_EXTENSIONS_DIR="$root/.venv/torch_extensions"
export MOEMMA_CACHE_DIR="${MOEMMA_CACHE_DIR:-$root/.cache/moemma}"

"""Local checkpoint selection shared by the console and benchmark drivers."""
import os
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
directory = Path(os.environ.get("MOEMMA_MODELS") or ROOT / "models")
MODELS = directory.expanduser()
NEMO = "NemoChonk-Nano-95B-A7B-Preview-exl3-sc_3.12bpw"
QWEN = "Qwen4-35B-A3B-exl3"


def checkpoint(value):
    path = Path(value)
    path = path.expanduser()
    if path.is_absolute() or path.is_dir() or os.sep in value:
        return path
    return MODELS / path


def list_models():
    if not MODELS.is_dir():
        raise SystemExit(f"Create a models directory or symlink at {MODELS}, or set MOEMMA_MODELS.")
    print(f"Checkpoint directories in {MODELS}")
    for path in sorted(MODELS.iterdir()):
        config = path / "config.json"
        if config.is_file():
            print(path.name)


def bootstrap_chat():
    from moemma.runtime.node_inventory import bootstrap

    argv = sys.argv[1:]
    if "--list-models" in argv:
        list_models()
        raise SystemExit(0)
    supplied = False
    for index, option in enumerate(argv):
        flag, equals, value = option.partition("=")
        if flag not in ("-m", "--model_dir", "--model-dir"):
            continue
        supplied = True
        argv[index] = "-m"
        if equals:
            argv[index] = f"-m={checkpoint(value)}"
        elif index + 1 < len(argv) and not argv[index + 1].startswith("-"):
            argv[index + 1] = str(checkpoint(argv[index + 1]))
    default = os.environ.get("MOEMMA_MODEL")
    if default and not supplied:
        argv.extend(["-m", str(checkpoint(default))])
    sys.argv[1:] = argv
    bootstrap(argv)

"""Build the small host-side dispatcher against the active EXL3 and Torch binaries."""
from functools import cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile

import torch


@cache
def load():
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3 import __file__ as package
    from torch.utils.cpp_extension import ROCM_HOME, get_default_build_root

    if not ROCM_HOME:
        raise RuntimeError("The ROCm development headers are unavailable")
    source = Path(__file__).parent
    headers = Path(package).parent / "exllamav3_ext"
    hip = Path(ROCM_HOME)
    torch_dir = Path(torch.__file__).parent
    binary = Path(ext.__file__)
    cmd = [
        os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-fPIC", "-shared",
        "-fvisibility=hidden", "-pthread", "-D__HIP_PLATFORM_AMD__", "-DUSE_ROCM",
        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
        "-include", str(headers/"rocm/compat.h"), "-I"+str(headers/"rocm/include"),
        "-I"+str(headers), "-I"+str(hip/"include"), "-I"+str(torch_dir/"include"),
        "-I"+sysconfig.get_path("include"), str(source/"dispatch.cpp"), str(binary),
        "-L"+str(torch_dir/"lib"), "-L"+str(hip/"lib"),
        "-ltorch_python", "-ltorch_cpu", "-lc10", "-lc10_hip", "-lamdhip64",
    ]
    command = repr(cmd)
    signature = sha256(command.encode())
    for path in (binary, headers/"cpu/moe_handoff.h", headers/"libtorch/blocksparse_mlp_hip.h"):
        modified = str(path.stat().st_mtime_ns)
        signature.update(modified.encode())
    signature.update(torch.__version__.encode())
    for path in sorted(source.iterdir()):
        if path.suffix in (".cpp", ".h"):
            signature.update(path.read_bytes())
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()
    folder = Path(root) / "moemma" / signature.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "_moemma_dispatch.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            output = Path(temp) / target.name
            result = subprocess.run([*cmd, "-o", str(output)], capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr[:2500])
            output.replace(target)
    spec = spec_from_file_location("_moemma_dispatch", target)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

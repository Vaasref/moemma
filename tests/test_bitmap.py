"""Portable wire checks and CPU execution of the actual dispatch kernels."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

from moemma.providers import Registry
from moemma.providers.catalog import ROOT, read_manifest, register
from moemma.providers.protocol.bitmap import Layout, selections

pytestmark = pytest.mark.nogpu


def test_span_and_interleaved_slots():
    layout = Layout(7, 65)
    row = np.arange(7, dtype=np.float16)
    execution = 1 | (1 << 31) | (1 << 32) | (1 << 64)
    packet = layout.pack(row, execution, 0x100000008)
    activation, mask, offset = layout.unpack(packet)
    np.testing.assert_array_equal(np.frombuffer(activation, np.float16), row)
    assert mask == execution and offset == 0x100000008
    assert list(selections(mask, (1 << 31) | (1 << 64))) == [(31, 1), (64, 3)]
    packet[layout.mask_offset + 8] |= 2
    with pytest.raises(ValueError):
        layout.unpack(packet)


def test_manifest_discovery(tmp_path):
    source = ROOT / "cpu" / "worker.toml"
    text = source.read_text()
    docs = text.replace('name = "CPU"', 'name = "Demo"')
    folder = tmp_path / "local" / "test" / "worker"
    folder.mkdir(parents=True)
    (folder / "worker.toml").write_text(docs)
    (folder / "__init__.py").write_text("""from moemma.providers import Provider, Device
class Backend(Provider):
    def discover(self):
        yield Device('Demo17', 'reference', 1, 'virtual')
""")
    inventory = Registry()
    register(inventory, tmp_path)
    node = inventory.resolve("demo17")
    assert node.provider.manifest.select(None)["id"] == "clamped"
    (tmp_path / "worker.toml").write_text(docs)
    (tmp_path / "__init__.py").write_text("")
    inventory = Registry()
    register(inventory, tmp_path)
    assert len(inventory.errors) == 2 and not inventory.nodes


def test_manifest_geometry():
    from types import SimpleNamespace
    profile = SimpleNamespace(activation="silu", width=2048, intermediate=512, k=8)
    for name in ("cpu", "rocm", "vulkan", "cuda"):
        manifest = read_manifest(ROOT / name / "worker.toml")
        assert manifest.select(profile)["id"] == "gated"
        assert manifest.select(None)["id"] == "clamped"
    profile.k = 7
    with pytest.raises(ValueError):
        manifest = read_manifest(ROOT / "vulkan" / "worker.toml")
        manifest.select(profile)


def test_interpreted_kernels():
    source = Path(__file__)
    check = source.with_name("bitmap_check.py")
    env = dict(os.environ, TRITON_INTERPRET="1")
    subprocess.run([sys.executable, str(check)],
                   env=env, check=True, timeout=60)


def test_vulkan_queue_unpack(tmp_path):
    import ctypes as c
    import shutil
    from moemma.workers.vulkan.bitmap import Job

    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("Vulkan queue test requires a C++ compiler")
    shim = tmp_path / "queue.cpp"
    shim.write_text('''#include "bitmap.h"
extern "C" void decode(const BitmapJob* job, void* dest) {
    unpackOrders(*job, dest, 8, 2);
}
''')
    library = tmp_path / "queue.so"
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-I", ROOT / "vulkan",
                    shim, "-o", library], check=True)
    decode = c.CDLL(str(library)).decode
    decode.argtypes = [c.POINTER(Job), c.c_void_p]
    decode.restype = None
    layout = Layout(8, 65)
    sequence = np.arange(16, dtype=np.float16)
    rows = sequence.reshape(2, 8)
    packets = layout.pack(rows[0], 1 | (1 << 31) | (1 << 64), 0)
    packets += layout.pack(rows[1], 1 << 64, 64)
    span = (c.c_uint8 * len(packets)).from_buffer(packets)
    lookup = (c.c_uint32 * 4)(31, 7, 64, 3)
    job = Job(None, None, c.addressof(span), c.addressof(lookup), 2,
              layout.size, layout.mask_offset, 2)
    result = c.create_string_buffer(72)
    decode(c.byref(job), result)
    np.testing.assert_array_equal(np.frombuffer(result, np.float16, 16), rows.ravel())
    np.testing.assert_array_equal(np.frombuffer(result, np.int64, 4, 32), [7, 3, 3, -1])
    np.testing.assert_array_equal(np.frombuffer(result, np.float16, 4, 64), [1, 1, 1, 0])

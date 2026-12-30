import pytest
import torch

from moemma.runtime import bitmap
from moemma.runtime.bitmap_kernels import deliver
from moemma.providers.protocol.bitmap import Layout


@pytest.mark.parametrize("mapped", [False, True])
def test_slot_publication(device, mapped):
    with torch.cuda.device(device):
        frame = bitmap.Frame(Layout(64, 32), 8, 10, device)
        if mapped:
            frame.map_flags()
        assert frame.available.is_cpu == (mapped and bitmap.supports_mapped_flags(device))
        assert frame.available.is_cpu == frame.expected.is_cpu
        slots = torch.arange(80, dtype=torch.int32, device=device)
        vectors = torch.randn((8, 10, 64), device=device)
        deliver[(80,)](vectors, slots, frame.outputs, frame.available, 64, num_warps=4)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(frame.outputs, vectors)
        torch.testing.assert_close(frame.available, torch.ones_like(frame.available))

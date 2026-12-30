"""ROCm peer access for static weighted expert outputs."""
from ..workers.rocm import library
import torch


def enable_peer_io(index=1):
    if not torch.version.hip or torch.cuda.device_count() <= index:
        raise ValueError("Expected two ROCm devices")
    hip = library()
    for src, dst in ((0,index),(index,0)):
        if not torch.cuda.can_device_access_peer(src,dst):
            raise RuntimeError(f"No peer access from {src} to {dst}")
        with torch.cuda.device(src):
            status = hip.hipDeviceEnablePeerAccess(dst,0)
            if status == 704:  # hipErrorPeerAccessAlreadyEnabled
                hip.hipGetLastError()
            elif status:
                raise RuntimeError(f"Enabling HIP peer access {src} -> {dst} failed ({status})")

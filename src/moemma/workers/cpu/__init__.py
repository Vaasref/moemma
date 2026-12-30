import os
from pathlib import Path
from ...providers import WeightInput, Device, Provider, MIB


class Backend(Provider):
    weight_input = WeightInput.EXL3
    pinned_backing = True
    local_k_index = 2
    default_timing = (30., 46.)

    def configure_environment(self):
        os.environ.setdefault("EXL3_MOE_CPU_FRACTIONAL_SWIZZLE", "1")

    def supports(self, model, main):
        return True

    def variable_layers(self, main):
        return True

    def reserve(self, args):
        from .mailbox import reserve_slots
        return reserve_slots(args)

    def prepare(self, spec):
        from .executor import Bank
        return Bank(spec)

    def discover(self):
        meminfo = Path("/proc/meminfo")
        info = meminfo.read_text()
        for line in info.splitlines():
            if line.startswith("MemAvailable:"):
                yield Device("CPU0", "Host RAM", int(line.split()[1])*1024, "host", reserve=1024*MIB)
                return

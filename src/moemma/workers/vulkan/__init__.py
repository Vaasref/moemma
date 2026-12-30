import subprocess
import tempfile
from pathlib import Path
from ...providers import WeightInput, Device, Provider


class Backend(Provider):
    weight_input = WeightInput.EXL3
    def supports(self, model, main):
        return model is None or (model.width % 128 == 0 and model.intermediate % 128 == 0 and model.k % 2 == 0)

    def variable_layers(self, main):
        return True

    def prepare(self, spec):
        from .executor import Bank
        return Bank(spec)

    def discover(self):
        module = Path(__file__)
        source = module.with_name("probe.cpp")
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp)/"probe"
            subprocess.run(["g++", "-std=c++17", str(source), "-lvulkan", "-o", binary],
                           check=True, capture_output=True, timeout=20)
            data = subprocess.check_output([binary], text=True, timeout=10)
        for i, line in enumerate(sorted(data.splitlines())):
            pci, free, name = line.split(" ", 2)
            yield Device(f"Vulkan{i}", name, int(free), pci, pci)

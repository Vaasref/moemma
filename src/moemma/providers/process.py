"""Assignment-aware launcher for a local worker executable."""
import os

from . import Provider, WeightInput


class ProcessProvider(Provider):
    def command(self, spec):
        raise NotImplementedError

    def model_id(self, spec):
        raise NotImplementedError

    def environment(self, spec):
        return os.environ.copy()

    def prepare(self, spec):
        from .host import HostBank
        from .protocol.transport import Process

        experts = None
        if self.weight_input is WeightInput.EXL3:
            from .weights import packed_experts
            experts = packed_experts(spec.model_dir, spec.assignments, spec.expert_spec)
        try:
            channel = Process.from_assignment(self.command(spec), self.environment(spec), spec,
                                              self.model_id(spec), experts)
        finally:
            if experts is not None:
                experts.close()
        return HostBank(spec.count, channel, spec.device.name)

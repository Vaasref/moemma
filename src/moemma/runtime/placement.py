"""One expert order for chat, calibration and evaluation."""

from contextlib import contextmanager
import json
import os
import tempfile
from pathlib import Path


class ExpertOrder(dict):
    """Keep the original bitmap order through later cache resizing."""

    def __init__(self):
        parent = super()
        parent.__init__()
        self.priorities = {}


def worker_order(scores, plan, model):
    experts = model.experts if model else 512
    depth = len(model.layers) if model else 28
    if len(scores) != depth:
        raise ValueError(f"Expected {depth} routed layers")
    order = ExpertOrder()
    priorities = {}
    for layer, (name, row) in enumerate(scores.items()):
        if len(row) != experts or min(row) < 0 or not sum(row):
            raise ValueError(f"Invalid expert frequencies for {name}")
        ranked = sorted(range(experts), key=row.__getitem__, reverse=True)
        if plan is not None:
            permutation = tuple(plan.permutation(layer))
            if sorted(permutation) != list(range(experts)):
                raise ValueError(f"Invalid expert permutation for {name}")
            order.priorities[name] = permutation
            assigned = []
            for rank in permutation:
                assigned.append(ranked[rank])
            ranked = assigned
        order[name] = ranked
        priority = [0] * experts
        for position, expert in enumerate(ranked):
            priority[expert] = experts - position
        priorities[name] = priority
    return order, priorities


@contextmanager
def ranked_placement(scores, plan=None, model=None):
    order, priorities = worker_order(scores, plan, model)
    key = "EXL3_MOE_CPU_SPLIT_STATS"
    previous = os.environ.get(key)
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "frequency.json"
        path.write_text(json.dumps(priorities))
        os.environ[key] = str(path)
        try:
            yield order
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def check_initial_placement(layer):
    spares = layer._split_spares
    primary = layer.cpu_split_first - spares
    expected = list(range(primary))
    expected.extend(range(layer.cpu_split_first, getattr(layer, "num_experts", 512) + spares))
    if layer._split_map.tolist() != expected:
        raise ValueError("Expected initial expert placement")

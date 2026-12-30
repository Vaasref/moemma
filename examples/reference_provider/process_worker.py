"""Run with python -m examples.reference_provider.process_worker."""
from moemma.providers.protocol.server import serve
from .reference_worker import Reference


def load(config, matrices):
    if config.projections != 2:
        raise ValueError("This example implements two-projection experts")
    weights = []
    for _ in range(config.layers * config.count):
        up = next(matrices)
        down = next(matrices)
        weights.append(up.reshape(config.width, config.hidden))
        weights.append(down.reshape(config.hidden, config.width))
    return Reference(weights, config.count)


if __name__ == "__main__":
    serve(load)

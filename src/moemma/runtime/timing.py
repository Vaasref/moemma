"""Time repeated expert sweeps for calibration."""
from time import perf_counter_ns


def measure(run, routes, rounds, warmup, cuda=None):
    """Time whole sweeps, keeping tensor preparation and synchronization outside them."""
    def sweep():
        for ids in routes:
            run(ids)

    if cuda is not None:
        start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    for _ in range(warmup):
        sweep()
    samples = []
    for _ in range(rounds):
        if cuda is None:
            t = perf_counter_ns()
            sweep()
            us = (perf_counter_ns() - t) / 1000
        else:
            start.record()
            sweep()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000
        samples.append(us / len(routes))
    return samples

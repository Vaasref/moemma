"""Short diagnostic capture on the main stream, removed after sampling."""
import json
from time import perf_counter_ns

import torch


PHASES = ("route", "publish", "compute", "join", "merge")


class Sample:
    def __init__(self):
        self.events = []
        self.times = []
        for _ in range(len(PHASES) + 1):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.events.append(event)

    def mark(self):
        self.events[len(self.times)].record()
        self.times.append(perf_counter_ns())

    def result(self):
        host = {}
        gpu = {}
        for i, phase in enumerate(PHASES):
            host[phase] = (self.times[i + 1] - self.times[i]) / 1000
            gpu[phase] = 1000 * self.events[i].elapsed_time(self.events[i + 1])
        return dict(required=self.required, host_us=host, stream_us=gpu)


def marker_samples():
    samples = []
    for _ in range(8):
        sample = Sample()
        sample.required = False
        for _ in sample.events:
            sample.mark()
        samples.append(sample)
    samples[-1].events[-1].synchronize()
    result = []
    for sample in samples:
        result.append(sample.result())
    return result


class Capture:
    def __init__(self, runtime, count=16):
        self.runtime = runtime
        self.layer = layer = runtime.layer
        self.route = layer.routing_fn
        self.issue = layer.cpu_split_submit
        self.collect = layer.cpu_split_combine
        self.finish = runtime.finish
        self.active = None
        self.warmup = 4
        self.samples = []
        self.index = 0
        for _ in range(count):
            self.samples.append(Sample())
        layer.routing_fn = self.start
        layer.cpu_split_submit = self.publish
        layer.cpu_split_combine = self.combine
        runtime.finish = self.merge

    def start(self, bsz, cfg, y, params):
        if bsz == 1 and "recurrent_history" in params and cfg is self.layer.routing_cfg:
            if self.warmup:
                self.warmup -= 1
            else:
                self.active = self.samples[self.index]
                self.active.mark()
        result = self.route(bsz, cfg, y, params)
        if self.active:
            self.active.mark()
        return result

    def publish(self, *args, **kwargs):
        result = self.issue(*args, **kwargs)
        if self.active:
            self.active.required = self.runtime.main.required
            self.active.mark()
        return result

    def merge(self, epoch):
        if self.active:
            self.active.mark()
        self.finish(epoch)

    def combine(self, *args, **kwargs):
        if not self.active:
            return self.collect(*args, **kwargs)
        self.active.mark()
        result = self.collect(*args, **kwargs)
        self.active.mark()
        self.active = None
        self.index += 1
        if self.index == len(self.samples):
            self.restore()
        return result

    def restore(self):
        if self.layer.routing_fn == self.start:
            self.layer.routing_fn = self.route
            self.layer.cpu_split_submit = self.issue
            self.layer.cpu_split_combine = self.collect
            self.runtime.finish = self.finish


class Profile:
    def __init__(self, path, batches, data):
        self.path = path
        self.data = data
        self.data["markers"] = marker_samples()
        self.captures = []
        for batch in batches:
            self.captures.append(Capture(batch.runtime))

    def finish(self):
        rows = []
        for capture in self.captures:
            capture.restore()
            for sample in capture.samples[:capture.index]:
                if len(sample.times) != len(sample.events):
                    continue
                sample.events[-1].synchronize()
                row = sample.result()
                row["layer"] = capture.layer.key
                rows.append(row)
        self.data["samples"] = rows
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))
        print(f"Decode timing | {len(rows)} layer samples | {self.path}")

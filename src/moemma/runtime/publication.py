"""One replaceable publication and independent readers."""
from threading import Condition, Thread
from time import sleep
import sys
import warnings

import torch

from .reader_affinity import place_reader, reader_cpus


class Publication:
    def __init__(self, channel, frame, sequence):
        self.channel = channel
        self.frame = frame
        self.first = sequence + 1
        self.last = sequence + len(frame.span)
        self.readers = 0
        self.failure = None


class Exchange:
    def __init__(self, device):
        self.device = device
        self.changed = Condition()
        self.sequence = 0
        self.current = None
        self.failure = None
        self.stopping = False
        self.workers = {}
        self.native = None

    def register(self, name, channel, engine):
        if name not in self.workers:
            self.workers[name] = Reader(self, name)
        reader = self.workers[name]
        if channel in reader.engines:
            raise ValueError(f"Duplicate worker {name} for the same orders")
        reader.engines[channel] = engine
        channel.count += 1
        return reader.stream

    def start(self):
        if self.workers:
            self.native = self.build_native()
            cpus = reader_cpus(len(self.workers))
            if self.native:
                self.native.loop.start(cpus)
                return
            for reader, cpu in zip(self.workers.values(), cpus):
                reader.cpu = cpu
                reader.thread.start()

    def build_native(self):
        if not torch.version.hip or sys.platform != "linux":
            return None
        for reader in self.workers.values():
            for engine in reader.engines.values():
                if not hasattr(engine.worker, "native_bitmap"):
                    return None
        try:
            from .native.readers import NativeReaders
            with torch.cuda.device(self.device):
                return NativeReaders(self)
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            warnings.warn(f"Using Python worker loops because HIP initialization failed. {error}")
            return None

    def close(self, stop_processes=None):
        with self.changed:
            self.stopping = True
            self.changed.notify_all()
        if stop_processes:
            stop_processes()
        if self.native:
            self.native.loop.close()
            self.native = None
        for reader in self.workers.values():
            if reader.thread.ident is not None:
                reader.thread.join()
                reader.stream.synchronize()
        self.workers.clear()
        self.current = None

    def check(self):
        if self.native:
            self.native.loop.check_health()
        if self.failure:
            raise RuntimeError("Expert worker failed") from self.failure
        if self.stopping:
            raise RuntimeError("Worker exchange closed")

    def acquire(self, reader):
        with self.changed:
            while not self.stopping and not self.failure:
                item = self.current
                if item is not None and item.last > reader.sequence:
                    reader.sequence = item.last
                    engine = reader.engines.get(item.channel)
                    if engine is not None:
                        item.readers += 1
                        return item, engine
                self.changed.wait()
        return None

    def release(self, item, stream):
        while not stream.query():
            sleep(0)
        with self.changed:
            item.readers -= 1

    def retire(self, item):
        if self.native:
            return self.native.loop.retire(item.frame.ready)
        with self.changed:
            if self.current is item:
                self.current = None
            return item.readers == 0

    def publish(self, channel, frame):
        with self.changed:
            self.check()
            if not channel.count:
                raise RuntimeError("No active readers for these orders")
            item = Publication(channel, frame, self.sequence)
            self.current = item
            self.sequence = item.last
            self.changed.notify_all()
            return item


class Channel:
    """A fixed layer and execution shape registered once during initialization."""

    def __init__(self, exchange):
        self.exchange = exchange
        self.count = 0

    def publish(self, frame, stream):
        native = self.exchange.native
        if native:
            if frame.ready is None:
                frame.ready = native.module.Span(frame.span, frame.outputs, frame.available)
            item = Publication(self, frame, self.exchange.sequence)
            self.exchange.sequence = item.last
            native.loop.publish(self.key, frame.ready, stream.cuda_stream)
            return item
        if frame.ready is None:
            frame.ready = torch.cuda.Event()
        frame.ready.record(stream)
        return self.exchange.publish(self, frame)


class Reader:
    def __init__(self, exchange, name):
        self.exchange = exchange
        self.engines = {}
        self.sequence = 0
        self.stream = torch.cuda.Stream(device=exchange.device)
        self.thread = Thread(name=f"MoEMMA-{name}", target=self.run, daemon=True)

    @torch.inference_mode()
    def run(self):
        try:
            place_reader(self.cpu)
            with torch.cuda.device(self.exchange.device), torch.cuda.stream(self.stream):
                self.listen()
        except BaseException as error:
            with self.exchange.changed:
                self.exchange.failure = error
                self.exchange.changed.notify_all()

    def listen(self):
        while True:
            acquired = self.exchange.acquire(self)
            if acquired is None:
                return
            item, engine = acquired
            self.stream.wait_event(item.frame.ready)
            try:
                engine.run(item.frame.worker_view, item.first)
            except (ConnectionError, EOFError, TimeoutError) as error:
                item.failure = error
            finally:
                self.exchange.release(item, self.stream)
            del item, acquired

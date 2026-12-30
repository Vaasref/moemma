"""Session-level A/B trials for prefill and decode post-loading."""

from statistics import median


class _PostLoadTrial:
    """Compare equal amounts of live work with placement frozen, then active."""

    def __init__(self, pool, prefill):
        self.pool = pool
        self.prefill = prefill
        self.samples = ([], [])
        self.warmup = 1 if prefill else 4
        self.decision = None
        self.active = False
        self.set_active(False)

    def set_active(self, value):
        self.active = value
        if self.prefill:
            self.pool.pp_enabled = value
        else:
            self.pool.enabled = value

    def observe(self, seconds):
        if self.decision is not None or seconds <= 0:
            return
        if self.warmup:
            self.warmup -= 1
            return
        trial = self.samples[self.active]
        trial.append(seconds)
        if not self.active:
            # Target a second of work after warmup. Keep a single slow
            # sample from terminating the trial early on fast machines.
            low, high = (2, 2) if self.prefill else (8, 64)
            if len(trial) < high and (len(trial) < low or median(trial) * len(trial) < 1.0):
                return
            self.set_active(True)
            self.warmup = 1 if self.prefill else 4
            return
        if len(trial) < len(self.samples[0]):
            return
        off, on = map(median, self.samples)
        counters = self.pool.pp_counters if self.prefill else self.pool.counters
        self.decision = on <= 0.98 * off and counters["landed"] > 0
        self.set_active(self.decision)

    def summary(self):
        phase = "PP" if self.prefill else "TG"
        if self.decision is None:
            return f"{phase} calibration incomplete ({len(self.samples[0])}/{len(self.samples[1])} samples)"
        off, on = map(median, self.samples)
        unit = "chunk" if self.prefill else "round"
        return (
            f"{phase} post-load {'on' if self.decision else 'off'} | "
            f"median ms/{unit} off {off * 1000:.2f}, on {on * 1000:.2f} | "
            f"{len(self.samples[0])} samples each"
        )


class PostLoadCalibration:
    """Independent session decisions for full prefill chunks and decode rounds."""

    def __init__(self, pool, streams, depth):
        self.streams = streams
        self.depth = depth
        self.pp = _PostLoadTrial(pool, True)
        self.tg = _PostLoadTrial(pool, False)

    @property
    def done(self):
        return self.pp.decision is not None and self.tg.decision is not None

    def install(self, generator):
        from time import perf_counter

        iterate = generator.iterate
        chunk = generator.max_chunk_size

        def timed():
            jobs = generator.active_jobs
            job = jobs[0] if len(jobs) == 1 and jobs[0].is_prefill_done() else None
            trial = self.tg if job is not None else self.pp
            if trial.decision is not None:
                return iterate()
            before = job.new_tokens if job is not None else self.streams.prefill_rows
            start = perf_counter()
            events = iterate()
            elapsed = perf_counter() - start
            if job is not None:
                if job.new_tokens > before:
                    self.tg.observe(elapsed)
            elif (
                self.streams.prefill_rows - before == self.depth * chunk
                and len(generator.active_jobs) == 1
                and not generator.active_jobs[0].is_prefill_done()
            ):
                # Exclude short, cached and mixed prefill + first generation rounds.
                self.pp.observe(elapsed)
            if self.done:
                del generator.iterate
            return events

        generator.iterate = timed

    def summary(self):
        return "Auto post-load | " + self.pp.summary() + " | " + self.tg.summary()

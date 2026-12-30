"""Load and manage an ExLlamaV3 generation session with MoEMMA routing."""
import os
from pathlib import Path

import torch
from exllamav3 import Generator, model_init
from .runtime.layers import expert_layers
from .runtime.expert_spec import calibration_path, frequency_counts
from .calibration import local_template
from .runtime.replica_sizing import STAGING_SLOTS
from .providers import resolve
from .runtime.opportunistic import attach, Streams
from .runtime.prefill import limit_prefill
from .runtime.placement import ranked_placement


class Session:
    def __init__(self):
        from moemma.providers.session import WorkerSet
        self.cache_pool = self.calibration = None
        self.workers = WorkerSet()
        self.restore_prefill = None
        self.rank_stats = None
        self.decode_timing = None
        self.model = self.generator = self.ledger = self.streams = None

    def load(self, args):
        root = resolve(args.main)
        root.provider.check(root.device)
        rows = args.num_draft_tokens + 1 if args.mtp else 1
        loaded, order, profile = self.load_weights(args)
        layers = self.routing_layers(args, order)
        self.ledger = torch.zeros(11, dtype=torch.double, device="cuda:0")
        self.streams = Streams(layers[0].device)
        if args.pp_cpu_budget is not None:
            self.restore_prefill = limit_prefill(layers[0].cpu_host, args.pp_cpu_budget)
        capacity = rows
        if args.expert_returns and not args.mtp and args.pp_cpu_budget is None:
            capacity = 8
        peers = self.prepare_workers(args, layers, order, capacity)
        self.prepare_cache(args, layers)
        replicas = self.prepare_preloading(args, profile, layers, peers)
        self.bind_routing(args, layers, rows, peers, replicas)
        self.report(args)
        return loaded

    def load_weights(self, args):
        spares = STAGING_SLOTS + args.replica_target
        os.environ["EXL3_MOE_CPU_PROMOTE"] = str(spares)
        profile = None
        if args.routing_profile:
            from moemma.runtime.prediction_profile import load
            profile = load(args.routing_profile, args.model_dir)
        scores = frequency_counts(args.model_dir, args.expert_spec)
        with ranked_placement(scores, args.worker_plan, args.expert_spec) as order:
            with self.workers.loading(args) as callbacks:
                loaded = model_init.init(args, device=torch.device("cuda:0"))
                self.model = loaded[0]
                self.draft = loaded[4]
                for configure in callbacks:
                    configure(loaded[1])
        if args.mode == "nemo":
            local_template(loaded[3])
        return loaded, order, profile

    def routing_layers(self, args, order):
        spares = STAGING_SLOTS + args.replica_target
        layers = expert_layers(self.model)
        if args.expert_spec:
            if len(layers) != len(order):
                raise ValueError("Routed layers disagree with checkpoint index")
            for layer in layers:
                args.expert_spec.validate(layer)
                if layer._split_perm != order[layer.key] or layer._split_spares != spares:
                    raise ValueError(f"Incorrect expert placement at {layer.key}")
            layers[0]._split_swap_tick = lambda: None
            return layers
        if len(layers) != 28:
            raise ValueError("This runner expects NemoChonk with 28 routed layers.")
        for m in layers:
            expected = args.residency[0] + STAGING_SLOTS
            if (m.cpu_split_first != expected or m._split_spares != spares or
                    m.num_experts != 512 or m.num_experts_per_tok != 10 or m.gated):
                raise ValueError(f"Unsupported NemoChonk split at {m.key}")
            if m._split_perm != order[m.key]:
                raise ValueError(f"Incorrect expert placement at {m.key}")
        layers[0]._split_swap_tick = lambda: None
        return layers

    def prepare_workers(self, args, layers, order, rows):
        if args.routing == "local" and not args.routing_profile:
            from moemma.runtime.replica_sizing import load_workers
            load_workers(self.workers, args, order, rows, layers)
            return None
        from moemma.workers.rocm.executor import make_peers
        return make_peers(layers, weighted=True, direct=True, count=args.residency[1], verify_rows=rows)

    def prepare_cache(self, args, layers):
        if args.post_load_active:
            from moemma.runtime.layer_cache import CachePool
            self.cache_pool = CachePool(args.post_load_mass, admit_nonlocal=args.haste == 0)
            if args.post_load_auto:
                from moemma.runtime.post_load_calibration import PostLoadCalibration
                self.calibration = PostLoadCalibration(self.cache_pool, self.streams, len(layers))
            else:
                self.cache_pool.pp_enabled = args.haste == 0
            mode = "auto" if args.post_load_auto else "on"
            print(f"Post-load {mode} | {args.post_load_slots} dynamic slots per layer, minimum mass {args.post_load_mass:.1%}")

    def prepare_preloading(self, args, profile, layers, peers):
        replicas = {}
        if profile and not args.no_post_load and args.haste > 0:
            from moemma.runtime.preload_calibration import automatic
            from moemma.runtime.preloading import bind_replicas
            choices, cost = automatic(profile, layers, peers, self.streams.policy, args.local_k[0])
            replicas = bind_replicas(layers, peers, choices, self.streams.policy)
            print(f"Auto preload | {len(choices)} target layers | {cost}")
        return replicas

    def bind_routing(self, args, layers, rows, peers, replicas):
        if peers is None:
            from moemma.runtime.compute_map import prepare as prepare_timing
            prepare_timing(layers, self.streams, args)
        if getattr(args, "rank_stats", None):
            from moemma.runtime.rank_stats import RankStats
            self.rank_stats = RankStats(args.rank_stats)
            self.streams.rank_stats = self.rank_stats
        runtimes = []
        for i, layer in enumerate(layers):
            if peers is None:
                from moemma.runtime import partitions
                runtime = partitions.attach(layer, self.ledger, self.streams, self.workers,
                                            args, rows, self.cache_pool)
            else:
                runtime = attach(layer, self.ledger, None, self.streams, args.cpu_budget,
                                 peers[i].variant("bound"), reserve=True, onepass=True,
                                 local_topk=args.routing == "local", haste=args.haste,
                                 precision=args.precision, gpu_k=args.local_k[:2],
                                 cpu_transfer="push" if args.cpu_budget else "copy",
                                 cache_pool=self.cache_pool, replica=replicas.get(i))
            runtime.gpu_only = args.routing_profile is not None or bool(args.worker_plan and not args.cpu_budget)
            runtimes.append(runtime)
        if peers is None and self.cache_pool:
            from moemma.runtime.cache_async import prepare
            caches = []
            for runtime in runtimes:
                caches.append(runtime.cache)
            prepare(self.cache_pool, caches)
        for replica in replicas.values():
            replica.connect(runtimes)
        if peers is None:
            from moemma.runtime.compute_map import start
            self.decode_timing = start(runtimes, self.streams.exchange, getattr(args, "decode_timing", None))
        else:
            self.streams.exchange.start()

    @staticmethod
    def report(args):
        primary = args.residency[0] - args.post_load_slots
        routing = f"local K {tuple(args.local_k)}" if args.routing == "local" else "global"
        nodes = [f"{args.main} {primary}"]
        for name, count, minimum in args.allocations:
            nodes.append(f"{name} {count} (K {minimum})")
        ranking = "balanced coverage"
        frequencies = calibration_path(Path(args.model_dir))
        if not frequencies.is_file():
            ranking = "checkpoint order"
            if not getattr(args, "calibrate", False):
                print("No placement profile. Run ./moemma calibrate with your model and worker options.")
        print(f"MoEMMA {routing} haste {args.haste:g} precision {args.precision} | {ranking} | "
              + " | ".join(nodes) + f" | CPU budget {args.cpu_budget} | "
              f"PP CPU {args.pp_cpu_budget if args.pp_cpu_budget is not None else 'resident'}")

    def create_generator(self, **kwargs):
        self.generator = Generator(max_batch_size=1, **kwargs)
        if self.calibration is not None and not self.calibration.done:
            self.calibration.install(self.generator)
        return self.generator

    def prepare_response(self, count):
        if count != 1:
            return "MoEMMA supports one completion at a time."
        # Completion epochs belong to the layer callbacks and never reset here.
        self.ledger.zero_()

    def close(self):
        if self.streams is not None:
            self.streams.close_lanes(self.workers.stop_processes)
        self.workers.close()
        if self.model is not None:
            if self.restore_prefill is not None:
                self.restore_prefill()
            if self.streams is not None:
                self.streams.drain_slots()
            if self.cache_pool is not None:
                self.cache_pool.drain()
                if self.calibration is not None:
                    print(self.calibration.summary())
                if self.cache_pool.pp_counters:
                    print("Main prefill cache", dict(self.cache_pool.pp_counters))
                print("Main expert cache", dict(self.cache_pool.counters))
            torch.cuda.synchronize(0)
            if self.generator is not None:
                self.generator.close()
            if self.draft is not None:
                self.draft.unload()
            self.model.unload()
        if self.rank_stats:
            self.rank_stats.write()
        if self.decode_timing:
            self.decode_timing.finish()

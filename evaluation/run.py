"""One model load, multiple independent routing policies."""
import gc
import json
import os
import sys

from moemma.runtime.node_inventory import bootstrap

if __name__ == "__main__":
    bootstrap(sys.argv[1:])
    os.environ.update(EXL3_GRAPHS="0", EXL3_MOE_CPU_PROMOTE_BUDGET="0",
                      EXL3_MOE_CPU_PROMOTE="4", EXL3_MOE_CPU_SWAP="1")

import torch
from examples import chat
from exllamav3.modules import block_sparse_mlp_cpu
from moemma.calibration import local_template
from moemma.runtime.bitmap import RollingBanks
from moemma.runtime.layers import restore_layers, snapshot_layers
from moemma.runtime.streams import Streams
from evaluation.jobs import jobs
from evaluation.inference import prompts, replay, speed, warmup


def stage(text):
    print("@stage " + text, flush=True)


class Trial(chat.Session):
    def load_weights(self, args):
        stage("Loading model weights and KV cache")
        parent = super()
        return parent.load_weights(args)

    def prepare_workers(self, args, layers, order, rows):
        stage("Loading worker experts and sizing dynamic slots")
        parent = super()
        return parent.prepare_workers(args, layers, order, rows)

    def prepare_cache(self, args, layers):
        self.layers = layers
        self.original = snapshot_layers(layers)
        self.maps = []
        for layer in layers:
            self.maps.append(layer._split_map.clone())

    def bind_routing(self, args, layers, rows, peers, replicas):
        self.rows = rows
        self.options = args
        self.counters = None

    def begin(self, haste, precision, mode):
        args = self.options
        args.haste, args.precision = haste, precision
        args.late_required, args.late_additional = (0., 0.) if mode == "skip" else (.5, .125)
        args.post_load_auto = args.post_load_active and haste == 0 and not args.expert_cache
        self.streams = Streams(self.layers[0].device)
        if mode == "native":
            return
        if mode == "counts":
            self.counters = torch.zeros(9, device="cuda", dtype=torch.long)
            banks = RollingBanks(self.layers[0].device)
            banks.counters = self.counters
            self.streams.return_banks = banks
        parent = super()
        parent.prepare_cache(args, self.layers)
        parent.bind_routing(args, self.layers, self.rows, None, {})

    def reset(self):
        torch.cuda.synchronize()
        if self.cache_pool:
            self.cache_pool.drain()
        self.streams.close_lanes()
        self.streams.drain_slots()
        pool = self.cache_pool
        if pool and (pool.counters.get("fills") or pool.pp_counters.get("fills")):
            for layer in self.layers:
                cache = layer.routing_fn.__self__.cache
                for pos in range(len(cache.policy.ids)):
                    offset = cache.first - cache.host_first + pos
                    expert = cache.first + pos
                    if expert in cache.unbacked:
                        pool.from_checkpoint(cache, expert, pos)
                    else:
                        cache.host.promote_expert(cache.index, offset, cache.slots[pos])
            if pool.reader:
                pool.drain()
            torch.cuda.synchronize()
        restore_layers(self.layers, self.original)
        for layer, mapping in zip(self.layers, self.maps, strict=True):
            layer._split_map.copy_(mapping)
        self.cache_pool = self.calibration = self.streams = self.counters = None
        gc.collect()


def options(config):
    argv = sys.argv[1:] + ["-cs", str(config["cache_size"]), "-maxr", str(config["tokens"]),
                          "--haste", "0.5", "--precision", "0.5", "--letterboxes", "--expert-returns"]
    if config["drafts"]:
        argv.extend(["--mtp", "-ndt", str(config["drafts"])])
    if config["dynamic_ratio"] is not None:
        argv.extend(["--dynamic-ratio", str(config["dynamic_ratio"])])
    args = chat.parse_args(argv, mtp_reserve_mib=config["mtp_reserve_mib"])
    if not min(args.worker_plan.counts.values()):
        raise ValueError("Placement left an idle worker. Check node limits.")
    return args


@torch.inference_mode()
def measure(session, config):
    args = options(config)
    stage("Checking placement")
    model, _, cache, tok, draft, _, dc = session.load(args)
    if args.mtp and draft is None:
        raise ValueError("This checkpoint has no MTP head. Use --drafts 0.")
    if tok.hf_tokenizer is None:
        local_template(tok)
    session.generator_args = dict(model=model, cache=cache, tokenizer=tok,
                                  max_chunk_size=args.generator_chunk_size)
    if args.mtp:
        session.generator_args.update(draft_model=draft, draft_cache=dc,
                                      num_draft_tokens=config["drafts"], record_draft_stats=True)
    inputs = prompts(tok, config["prompt_tokens"])
    reference = []
    for h, p, mode, repeat in jobs(config):
        label = f"{args.main} + {args.workers} · H{h:g} P{p:g} · {mode}"
        if mode == "speed":
            label += f" {repeat}/{config['passes']}"
        stage(label + " · binding")
        session.begin(h, p, mode)
        stage(label + " · warmup")
        if mode == "speed":
            warmup(session, inputs[0], max(8, 4 * (config["drafts"] + 1)))
        else:
            warmup(session, inputs[2])
        stage(label + " · measuring")
        if mode == "speed":
            result = speed(session, inputs[0], config["tokens"], config["drafts"])
        elif mode == "questions":
            from evaluation.questions import evaluate
            result = evaluate(session, tok, lambda text: stage(label + " · " + text))
        else:
            result = replay(session, inputs, config["tokens"], reference, mode)
            if mode == "native":
                from evaluation.questions import evaluate
                result.update(evaluate(session, tok, lambda text: stage(label + " · " + text)))
        result.update(main=config["main"], workers=config["workers"], cache_tokens=args.cache_size,
                      mtp_reserve_mib=args.mtp_reserve_mib if args.mtp else 0,
                      placement=args.worker_plan.counts, dynamic=args.post_load_slots,
                      haste=h, precision=p, mode=mode, repeat=repeat, drafts=config["drafts"],
                      layers=len(session.layers), k=session.layers[0].num_experts_per_tok)
        stage(label + " · resetting routing")
        session.reset()
        print("@result " + json.dumps(result, allow_nan=False), flush=True)


def main():
    block_sparse_mlp_cpu.EXPERT_STATS_DIR = os.environ["MOEMMA_WORKDIR"]
    session = Trial()
    try:
        measure(session, json.loads(os.environ["MOEMMA_BENCH"]))
    except torch.OutOfMemoryError as exc:
        print(exc)
        raise SystemExit(75) from exc
    finally:
        session.close()


if __name__ == "__main__":
    main()

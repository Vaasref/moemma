"""One placement sample from H0P1 prompt and generation routes."""
import json
from pathlib import Path
import tempfile
import zlib

import torch
from safetensors.torch import save_file

from .runtime.expert_spec import calibration_path, frequency_counts
from .runtime.layers import expert_layers


def local_template(tokenizer):
    from transformers import AutoTokenizer
    tokenizer.hf_tokenizer = AutoTokenizer.from_pretrained(
        tokenizer.config.directory, local_files_only=True, trust_remote_code=False
    )


class LayerSample:
    def __init__(self, layer):
        self.layer = layer
        self.route = layer.routing_fn
        runtime = getattr(self.route, "__self__", None)
        self.batch = getattr(runtime, "batch", None)
        self.prefill = []
        self.decode = []
        self.frequency = torch.zeros(layer.num_experts, dtype=torch.float64)
        self.rows = 0

    def observe(self, rows, cfg, y, params):
        result = self.route(rows, cfg, y, params)
        ids = result[0]
        picks = self.prefill
        if "recurrent_history" in params:
            picks = self.decode
            if self.batch is not None:
                ids = self.batch.top
        flat = ids.flatten()
        picks.append(flat.clone())
        return result

    def finish(self):
        phases = int(bool(self.prefill)) + int(bool(self.decode))
        if not phases:
            raise ValueError(f"No routing samples at {self.layer.key}")
        for picks in (self.prefill, self.decode):
            if not picks:
                continue
            values = torch.cat(picks)
            values = values.cpu()
            picks.clear()
            k = self.layer.num_experts_per_tok
            if values.numel() % k or values.min() < 0 or values.max() >= self.layer.num_experts:
                raise ValueError(f"Invalid routing picks at {self.layer.key}")
            self.rows += values.numel() // k
            counts = torch.bincount(values, minlength=self.layer.num_experts)
            self.frequency += counts.double() / (values.numel() * phases)

    def checkpoint_order(self):
        order = getattr(self.layer, "_split_perm", None)
        if order is None:
            return self.frequency
        scores = torch.empty_like(self.frequency)
        scores[list(order)] = self.frequency
        return scores


def conversation(generator, tokenizer, config, index, text, template, tokens):
    from exllamav3 import Job
    messages = [dict(role="user", content=text)]
    ids = tokenizer.hf_chat_template(messages, add_generation_prompt=True, **template)
    seed = zlib.crc32(f"0|0|{index}|0".encode())
    job = Job(input_ids=ids, max_new_tokens=tokens, seed=seed,
              stop_conditions=config.eos_token_id_list, decode_special_tokens=True)
    generator.enqueue(job)
    while generator.num_remaining_jobs():
        for event in generator.iterate():
            if event["stage"] == "error":
                raise event["error"]


def measure(args, session, loaded):
    from sc_trace import CONVERSATIONS, DEFAULT_TEMPLATE_VARS
    from eval.qbench_prompts import resolve_template_vars

    model, config, cache, tokenizer = loaded[:4]
    if tokenizer.hf_tokenizer is None:
        local_template(tokenizer)
    template = resolve_template_vars(tokenizer, DEFAULT_TEMPLATE_VARS)
    generator = session.create_generator(model=model, cache=cache, tokenizer=tokenizer,
                                         max_chunk_size=args.generator_chunk_size)
    samples = []
    for layer in expert_layers(model):
        samples.append(LayerSample(layer))
    for sample in samples:
        sample.layer.routing_fn = sample.observe
    try:
        for i in range(args.prompts):
            index = i * len(CONVERSATIONS) // args.prompts
            text, _ = CONVERSATIONS[index]
            conversation(generator, tokenizer, config, index, text, template, args.tokens)
            for sample in samples:
                sample.finish()
            print(f"Calibration {i+1}/{args.prompts} | {samples[0].rows} routed tokens", flush=True)
    finally:
        for sample in samples:
            sample.layer.routing_fn = sample.route
    return samples


@torch.inference_mode()
def calibrate(args, session):
    root = Path(args.model_dir)
    target = calibration_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    loaded = session.load(args)
    samples = measure(args, session, loaded)
    names = []
    scores = []
    for sample in samples:
        names.append(sample.layer.key)
        scores.append(sample.checkpoint_order())
    frequency = torch.stack(scores) / args.prompts
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        output = Path(temp) / target.name
        save_file({"frequency": frequency}, output, metadata={"layers": json.dumps(names)})
        frequency_counts(root, args.expert_spec, path=output)
        output.replace(target)
    print(f"Saved placement measurements | {target}")

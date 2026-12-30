"""Fresh prompts, fixed continuation replay and full-vocabulary divergence."""
import argparse
from contextlib import contextmanager

import torch
from exllamav3 import Generator, GreedySampler, Job
from eval import qbench_prompts as corpus


def prompts(tok, length):
    template = corpus.resolve_template_vars(tok, corpus.DEFAULT_TEMPLATE_VARS.copy())
    settings = argparse.Namespace(domain=["general"], lang=["en"], tool_frac=.3, repeats=1)
    samples = []
    for case in corpus.build_conversations(settings, tok, template)[:13]:
        role, content = case["turns"][0]
        options = corpus.conv_template_kwargs(case, template)
        sample = tok.hf_chat_template([dict(role=role, content=content)], add_generation_prompt=True, **options)
        samples.append(sample)
    if length:
        sequence = torch.cat(samples, dim=1)
        if length > sequence.numel():
            sequence = sequence.repeat(1, 1 + length // sequence.numel())
        samples[0] = sequence[:, :length].contiguous()
    return samples


class Capture(GreedySampler):
    def __init__(self, forced):
        parent = super()
        parent.__init__()
        self.forced = forced
        self.rows = []
        self.tokens = []

    def forward(self, logits, *args, **kwargs):
        flat = logits.flatten()
        self.rows.append(flat.clone())
        if self.forced is None:
            parent = super()
            token = parent.forward(logits, *args, **kwargs)
        else:
            index = len(self.tokens)
            token = self.forced[index:index + 1].view(logits.shape[:-1])
        self.tokens.append(token.reshape(1))
        return token


@contextmanager
def generator(session, warm=False):
    session.prepare_response(1)
    if warm:
        gen = Generator(max_batch_size=1, **session.generator_args)
    else:
        gen = session.create_generator(**session.generator_args)
    try:
        yield gen
    finally:
        gen.close()
        session.generator = None


def generate(session, ids, count, sampler, warm=False):
    with generator(session, warm) as gen:
        job = Job(input_ids=ids.clone(), sampler=sampler, seed=42, max_new_tokens=count, stop_conditions=[])
        gen.enqueue(job)
        end = None
        while gen.num_remaining_jobs():
            for event in gen.iterate():
                if event["stage"] == "error":
                    raise event["error"]
                if event.get("eos"):
                    end = event
        if not end or end["cached_tokens"] or end["prompt_tokens"] != ids.numel() or end["new_tokens"] != count:
            raise RuntimeError("Expected uncached input and a full continuation")
        return end


def warmup(session, x, tokens=8):
    pool = session.cache_pool
    if pool:
        enabled = pool.enabled
        pool.enabled = False
    generate(session, x, tokens, GreedySampler(), warm=True)
    if pool:
        pool.enabled = enabled
    if session.counters is not None:
        session.counters.zero_()


def speed(session, x, count, drafts):
    end = generate(session, x, count, GreedySampler())
    accepted = end.get("accepted_draft_tokens", 0) or 0
    proposed = accepted + (end.get("rejected_draft_tokens", 0) or 0)
    if drafts and (not proposed or proposed % drafts):
        raise RuntimeError("Invalid MTP verification counts")
    return dict(prompt=x.numel(), generated=count, pp=x.numel()/end["time_prefill"],
                tg=count/end["time_generate"], accepted=accepted, proposed=proposed,
                rounds=proposed//drafts if drafts else 0)


def divergence(native, measured, vocab):
    values = []
    for start in range(0, len(native), 8):
        end = start + 8
        a = native[start:end, :vocab].double()
        b = measured[start:end, :vocab].double()
        p = a.log_softmax(-1)
        q = b.log_softmax(-1)
        terms = p.exp() * (p - q)
        scores = terms.sum(-1)
        finite = torch.isfinite(scores)
        if not finite.all():
            raise ValueError("Nonfinite KL divergence")
        values.extend(scores.tolist())
    return values


def replay(session, inputs, count, reference, mode):
    pp = tg = tokens = 0
    positions = []
    for i, index in enumerate((0, 1, 3)):
        x = inputs[index]
        forced = None if mode == "native" else reference[i][0]
        sampler = Capture(forced)
        event = generate(session, x, count, sampler)
        pp += event["time_prefill"]
        tg += event["time_generate"]
        tokens += x.numel()
        ids = torch.cat(sampler.tokens)
        if len(ids) != count or (forced is not None and not torch.equal(forced, ids)):
            raise ValueError("Continuation mismatch")
        if mode == "counts":
            continue
        logits = torch.stack(sampler.rows)
        if forced is None:
            reference.append((ids, logits.cpu()))
        else:
            vocab = session.generator_args["tokenizer"].actual_vocab_size
            values = divergence(reference[i][1], logits.cpu(), vocab)
            positions.append(values)
    result = dict(pp=tokens/pp, tg=3*count/tg, prompt=tokens, generated=3*count)
    if mode == "counts":
        _, _, visits, local, canonical, extra, late, remote, received = session.counters.tolist()
        if visits != 3 * count * len(session.layers):
            raise RuntimeError(f"Unexpected decode layer visits: {visits}")
        result.update(layer_visits=visits, main_orders=local, remote_orders=remote,
                      remote_on_time=received, late_merged=late, canonical_merged=canonical,
                      additional_merged=extra, on_time_merged=canonical + extra - late)
    if positions:
        result["positions"] = positions
    return result

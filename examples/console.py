"""Interactive console adapted from ExLlamaV3. See THIRD_PARTY_NOTICES.md."""
import argparse
from functools import partial

import torch
from exllamav3 import Generator, Job, model_init
from exllamav3.constants import PAGE_SIZE
from safetensors.torch import save_file
from chat_console import (
    KeyReader, Streamer_basic, Streamer_harmony, Streamer_rich, col_default,
    col_error, col_sysprompt, print_error, print_info, print_probs, print_tokens, read_input_ptk,
)
from chat_io import load_session, save_session
from chat_templates import PromptFormat_mistral3, prompt_formats
from chat_util import copy_last_codeblock, make_haystack_prompt

from .console_commands import (
    edit_bans, open_response_svg, print_throughput, run_response_code,
    sample_prompt, save_response, show_commands,
)


def stop_tokens(prompt_format, tokenizer, config):
    stops = []
    for token in prompt_format.stop_conditions(tokenizer):
        if token is not None and token != "":
            stops.append(token)
    for token in config.eos_token_id_list:
        if token is not None:
            stops.append(token)
    return stops


def save_rows(target, tensor):
    for row in tensor.split(1, 1):
        flat = row.flatten()
        target.append(flat.tolist())


def fit_prompt(prompt_format, tokenizer, system_prompt, context, think, prefix, add_bos,
               max_response_tokens, context_length):
    def encode_turn():
        if hasattr(prompt_format, "format_ids"):
            encoded = torch.tensor([prompt_format.format_ids(
                tokenizer, system_prompt, context, think,
                prefix = prefix,
                inject_thinktag = not prefix and think and prompt_format.inject_thinktag(),
            )], dtype = torch.long)
        else:
            frm_context = prompt_format.format(system_prompt, context, think)
            if prefix:
                frm_context += prefix
            elif think and prompt_format.thinktag()[0] is not None and prompt_format.inject_thinktag():
                frm_context += prompt_format.thinktag()[0]
            encoded = tokenizer.encode(frm_context, add_bos = add_bos, encode_special_tokens = True)
        required = encoded.shape[-1] + max_response_tokens + 1
        return encoded, required

    def fits(required):
        pages = (required + PAGE_SIZE - 1) // PAGE_SIZE
        return pages * PAGE_SIZE <= context_length

    ids, exp_len = encode_turn()
    if not fits(exp_len):
        # Leave space for follow-up turns when trimming a full cache.
        start_len = ids.shape[-1]
        while len(context) > 1 and start_len - ids.shape[-1] < context_length // 3:
            context = context[1:]
            ids, exp_len = encode_turn()
        while not fits(exp_len) and len(context) > 1:
            context = context[1:]
            ids, exp_len = encode_turn()
        if not fits(exp_len):
            print_error(
                f" !! Prompt needs {exp_len} tokens of cache (including {max_response_tokens} "
                f"reserved for the response) but only {context_length} are available. Increase "
                f"--cache_size or reduce --max_response_tokens."
            )
            return None, context
    return ids, context


class Reply:
    def __init__(self, ids, save_probs):
        self.ids = ids
        self.save_probs = save_probs
        self.topk = []
        self.probabilities = []
        self.samples = []
        self.result = None
        self.failure = None
        self.text = ""

    def record(self, event):
        tokens = event.get("token_ids")
        if self.save_probs and "logits" in event:
            probabilities = event["logits"].softmax(dim=-1)
            top = probabilities.topk(k=self.save_probs)
            save_rows(self.probabilities, top.values)
            save_rows(self.topk, top.indices)
        if tokens is not None:
            if self.save_probs:
                save_rows(self.samples, tokens)
            self.ids = torch.cat((self.ids, tokens), dim=-1)
        if event["eos"]:
            self.result = event

    def stream(self, generator, job, streamer, prefix):
        with KeyReader() as keyreader, streamer as output:
            if prefix:
                output.stream(prefix)
            while generator.num_remaining_jobs():
                for event in generator.iterate():
                    if event.get("stage") == "error":
                        self.failure = event["error"]
                        generator.cancel(job)
                        return
                    if event.get("identifier") != 0:
                        continue
                    output.stream(event.get("text", ""))
                    self.record(event)
                    if event["eos"] and generator.num_remaining_jobs():
                        print_info("Completions pending")
                if keyreader.getkey() == "\x1b":
                    print(f"\n\n{col_error} !! Aborted.{col_default}")
                    generator.cancel(job)
                    self.result = None
                    break
        self.text = output.all_text.strip()


@torch.inference_mode()
def main(args, *, load_model=model_init.init, generator_factory=Generator, prepare_response=None):

    if args.modes or args.mode is None:
        print("Available modes:")
        for k, v in prompt_formats.items():
            print(f" - {k:16} {v.description}")
        return

    user_name = args.user_name
    bot_name = args.bot_name
    max_response_tokens = args.max_response_tokens
    multiline = args.multiline
    show_tps = args.show_tps
    think = args.think
    last_input_ids = None
    assert not (args.think and args.no_think), "Cannot enable think and no_think modes at the same time"
    save_probs = args.probs

    prompt_format = prompt_formats[args.mode](user_name, bot_name)
    spc = {}
    if args.no_think:
        spc["no_think"] = True
    if args.think_budget is not None:
        spc["thinking_budget"] = args.think_budget
    prompt_format.set_special(spc)
    system_prompt = prompt_format.default_system_prompt(think) if not args.system_prompt else args.system_prompt
    add_bos = prompt_format.add_bos()

    read_input_fn = read_input_ptk
    if args.basic_console:
        streamer_cm = Streamer_basic
    elif prompt_format.is_harmony_like():
        streamer_cm = partial(Streamer_harmony, tags = prompt_format.harmony_tags())
    else:
        streamer_cm = Streamer_rich

    sampler = model_init.get_arg_sampler(args)
    if args.daddy:
        from exllamav3 import DADDySampler
        sampler = DADDySampler(sampler, overdraft=args.daddy_overdraft)

    model, config, cache, tokenizer, draft_model, draft_config, draft_cache = load_model(args)
    context_length = cache.max_num_tokens

    if max_response_tokens > context_length // 2:
        max_response_tokens = context_length // 2
        print_error(
            f" !! --max_response_tokens {args.max_response_tokens} leaves no room in the cache "
            f"({context_length} tokens) for the system prompt and user messages. Reducing max response "
            f"tokens to {max_response_tokens}."
        )

    generator = generator_factory(
        model = model,
        cache = cache,
        tokenizer = tokenizer,
        draft_model = draft_model,
        draft_cache = draft_cache,
        num_draft_tokens = args.num_draft_tokens,
        ngram_match_min = args.ngram_match_min,
        hybrid_draft_tokens = args.hybrid_draft_tokens,
        ngram_corpus = args.ngram_corpus,
        dynamic_draft_tokens = args.dynamic_draft,
        sparse_draft_head = args.sparse_draft_head,
        draft_confidence = args.draft_confidence,
        cpu_cache_size = int(args.cpu_cache_size * 1024 ** 3),
        disk_cache_dir = args.disk_cache_dir,
        disk_cache_size = int(args.disk_cache_size * 1024 ** 3),
        recurrent_cache_size = int(args.recurrent_cache_size * 1024 ** 3),
        show_visualizer = args.visualize_cache,
        max_chunk_size = args.generator_chunk_size,
    )
    vra_last = None
    stop_conditions = stop_tokens(prompt_format, tokenizer, config)

    single_prompt = args.prompt

    print("\n" + col_sysprompt + system_prompt.strip() + col_default)
    context = []
    tt = prompt_format.thinktag()
    banned_strings = []
    if args.no_think:
        for tag in tt:
            if tag:
                banned_strings.append(tag)
    response = ""
    last_tokens = None

    while True:

        if args.amnesia:
            context = []

        enable_healing = False
        if single_prompt is not None:
            user_prompt = single_prompt
            prefix = ""
            single_prompt = "/x"
        else:
            try:
                user_prompt = read_input_fn(args, user_name, multiline)
                prefix = ""
            except KeyboardInterrupt:
                user_prompt = "/x"

        previous_context = context

        en_dis = { True: "Enabled", False: "Disabled" }
        if user_prompt.startswith("/"):
            command = user_prompt.strip()
            c = command.split(" ")
            match c[0]:

                case "/h":
                    show_commands()
                    continue

                case "/x":
                    print_info("Exiting")
                    break

                case "/b":
                    user_prompt = sample_prompt(args, c, read_input_fn)
                    if user_prompt is None:
                        continue


                case "/cc":
                    try:
                        b = int(c[1])
                    except (IndexError, ValueError):
                        b = 1
                    snippet = copy_last_codeblock(response, b)
                    if not snippet:
                        print_error("No code block found in last response")
                    else:
                        num_lines = len(snippet.split("\n"))
                        print_info(f"Copied {num_lines} line{'s' if num_lines > 1 else ''} to the clipboard")
                    continue

                case "/mli":
                    multiline = not multiline
                    print_info(f"{en_dis[multiline]} multiline mode")
                    continue

                case "/clear":
                    context = []
                    print_info("Cleared context")
                    continue

                case "/tps":
                    show_tps = not show_tps
                    print_info(f"{en_dis[show_tps]} tokens/second output")
                    continue

                case "/think":
                    think = not think
                    print_info(f"{en_dis[think]} reasoning mode")
                    continue

                case "/r":
                    if len(context) == 0:
                        print_error(f"No last prompt to replay")
                        continue
                    else:
                        user_prompt = context[-1][0]
                        context = context[:-1]

                case "/e":
                    if len(context) == 0:
                        print_error(f"Context is empty, nothing to edit")
                        continue
                    print_info("Press Alt-Enter to submit")
                    user_prompt = context[-1][0]
                    last_reply = context[-1][-1]
                    try:
                        prefix = read_input_fn(args, bot_name, True, last_reply)
                        context = context[:-1]
                        enable_healing = True
                    except KeyboardInterrupt:
                        print_info("Exiting")
                        break

                case "/gm":
                    m = f"Page table: {generator.pagetable.metrics}"
                    if generator.cpu_page_cache is not None:
                        cpc = generator.cpu_page_cache
                        m += f"\nCPU cache: {cpc.metrics}"
                        m += f"\nCPU cache pages: {len(cpc)} / {cpc.max_slots} ({cpc.slot_size / 1024 ** 2:.2f} MB/page)"
                    print_info(m)
                    continue

                case "/ppt":
                    print_info(generator.pagetable.dump_page_list())
                    continue

                case "/vra":
                    from exllamav3.util.memory import vram_accounting, format_vram_report
                    vra_now = vram_accounting(model, cache, generator)
                    print()
                    print(format_vram_report(vra_now, previous = vra_last))
                    vra_last = vra_now
                    continue

                case "/sp":
                    print_info("Press Alt-Enter to submit")
                    try:
                        system_prompt = read_input_fn(args, "System prompt", True, system_prompt)
                        continue
                    except KeyboardInterrupt:
                        print_info("Exiting")
                        break

                case "/ban":
                    print_info("Write each string on a new line and enclose in \"double quotes\", press Alt-Enter to submit")
                    try:
                        bans = edit_bans(read_input_fn, args, banned_strings)
                        d = len(bans) - len(banned_strings)
                        banned_strings = bans
                        if d < 0:
                            print_info(f"{-d} string(s) removed")
                        elif d > 0:
                            print_info(f"{d} string(s) added")
                        else:
                            print_info("Strings updated")
                        continue
                    except KeyboardInterrupt:
                        print_info("Exiting")
                        break

                case "/save":
                    if len(c) == 1:
                        c.append("~/chat_py_session.json")
                    save_session(c[1], system_prompt, banned_strings, context)
                    print_info(f"Saved session to: {c[1]}")
                    continue

                case "/save_ids":
                    if last_input_ids is None:
                        print_error(f"No IDs to save")
                        continue
                    d = {"ids": last_input_ids}
                    save_file(d, "last_ids.safetensors")
                    print_info(f"Saved IDs to last_ids.safetensors")
                    continue

                case "/svg":
                    open_response_svg(context, response)
                    continue

                case "/python":
                    run_response_code(context, response)
                    continue

                case "/load":
                    if len(c) == 1:
                        c.append("~/chat_py_session.json")
                    try:
                        (
                            system_prompt,
                            banned_strings,
                            context
                        ) = load_session(c[1])
                        print_info(f"Loaded session from: {c[1]}")
                    except:
                        print_error(f"Error loading {c[1]}")
                    continue

                case "/t":
                    if last_tokens is None:
                        print_error(f"No previous response to tokenize")
                        continue
                    print_tokens(last_tokens, tokenizer.get_id_to_piece_list())
                    continue

                case "/cat":
                    user_prompt = "Write a python script that draws a cute kitten using matplotlib."

                case "/probs":
                    n = c[1] if len(c) > 1 else "0"
                    if n.isnumeric():
                        save_probs = int(n)
                        if save_probs:
                            print_info(f"Saving top-{save_probs} probs per token.")
                        else:
                            print_info(f"Disabled probs")
                    else:
                        print_error("Invalid argument")
                    continue

                case "/n":
                    print_error("MoEMMA supports one completion at a time.")
                    continue

                case "/nihs":
                    if len(c) != 2 or not c[1].isnumeric() or int(c[1]) < 1:
                        print_error("Usage: /nihs <num tokens>")
                        continue
                    target_tokens = int(c[1])
                    if target_tokens > context_length:
                        print_error(f"Requested length exceeds the {context_length}-token cache size")
                        continue
                    user_prompt, ref_value, best_tokens = make_haystack_prompt(target_tokens, tokenizer)
                    print_info(f"Generated {best_tokens}-token needle-in-haystack prompt, reference answer: {ref_value}")

                case _:
                    print_error(f"Unknown command: {c[0]}")
                    continue

        if prepare_response is not None:
            error = prepare_response(1)
            if error:
                print_error(error)
                continue

        context = [*context, (user_prompt, None)]

        ids, context = fit_prompt(prompt_format, tokenizer, system_prompt, context, think, prefix,
                                  add_bos, max_response_tokens, context_length)
        if ids is None:
            context = previous_context
            continue


        job = Job(
            input_ids = ids,
            max_new_tokens =  max_response_tokens,
            stop_conditions = stop_conditions,
            sampler = sampler,
            banned_strings = banned_strings,
            token_healing = enable_healing,
            return_logits = save_probs > 0,
            stop_on_loop = True,
            decode_special_tokens = prompt_format.decode_special_tokens(),
            identifier = 0,
        )
        generator.enqueue(job)
        streamer = streamer_cm(args, bot_name, tt[0], tt[1], args.updates_per_second, think)
        reply = Reply(ids, save_probs)
        reply.stream(generator, job, streamer, prefix)
        failure = reply.failure

        if failure is not None:
            if args.prompt is not None:
                raise failure
            print_error(f"Generation failed ({type(failure).__name__}) {failure}")
            if isinstance(failure, torch.OutOfMemoryError):
                print_error("Reduce the prefill chunk size or leave more GPU memory free for prefill.")
            context = previous_context
            del reply, failure
            continue

        last_input_ids = ids.clone()
        last_tokens = reply.ids[0].tolist()
        stop_reason = reply.result["eos_reason"] if reply.result else None

        if stop_reason == "max_new_tokens":
            print(f"\n{col_error} !! Response exceeded {max_response_tokens} tokens and was cut short.{col_default}")

        if stop_reason == "loop_detected":
            print(f"\n{col_error} !! Loop detected, generation stopped.{col_default}")

        if show_tps and reply.result:
            print_throughput(reply.result)

        if save_probs:
            print_probs(reply.topk, reply.probabilities, reply.samples, tokenizer.get_id_to_piece_list())

        if args.debug:
            from pprint import pprint
            print()
            pprint(reply.result, compact = True, indent = 4)
            print()

        response = reply.text

        if args.save:
            save_response(args, response)

        context[-1] = (user_prompt, response)


def build_parser():
    parser = argparse.ArgumentParser(allow_abbrev = False)
    model_init.add_args(
        parser,
        cache = True,
        add_sampling_args = True,
        add_draft_model_args = True,
        default_cache_size = 32768,
        default_autosplit_max_batch_size = 1
    )
    parser.add_argument("-mode", "--mode", type = str, help = "Prompt mode", default = None)
    parser.add_argument("-modes", "--modes", action = "store_true", help = "List available prompt modes and exit")
    parser.add_argument("-un", "--user_name", type = str, default = "User", help = "User name (raw mode only)")
    parser.add_argument("-bn", "--bot_name", type = str, default = "Assistant", help = "Bot name (raw mode only)")
    parser.add_argument("-mli", "--multiline", action = "store_true", help = "Enable multi line input (use Alt-Enter to submit input)")
    parser.add_argument("-sp", "--system_prompt", type = str, help = "Use custom system prompt")
    parser.add_argument("-maxr", "--max_response_tokens", type = int, default = 5000, help = "Max tokens per response, default = 5000")
    parser.add_argument("-basic", "--basic_console", action = "store_true", help = "Use plain console output")
    parser.add_argument("-think", "--think", action = "store_true", help = "Use (very simplistic) reasoning template and formatting")
    parser.add_argument("-no_think", "--no_think", action = "store_true", help = "Suppress think tags (won't necessarily stop reasoning model from reasoning anyway)")
    parser.add_argument("-think_budget", "--think_budget", type = int, help = "Thinking budget for supported models", default = None)
    parser.add_argument("-amnesia", "--amnesia", action = "store_true", help = "Forget context with every new prompt")
    parser.add_argument("-tps", "--show_tps", action = "store_true", help = "Show tokens/second after every reply")
    parser.add_argument("-probs", "--probs", type = int, help = "Sample top-K raw probabilities per token, adds overhead", default = 0)
    parser.add_argument("-prompt", "--prompt", type = str, help = "Run single prompt, then exit")
    parser.add_argument("-save", "--save", type = str, help = "Save output to file (use with --prompt)")
    parser.add_argument("-save_svg", "--save_svg", action = "store_true", help = "Extract SVG from response (use with --save)")
    parser.add_argument("-dbg", "--debug", action = "store_true", help = "Print generation diagnostics")
    parser.add_argument("-ups", "--updates-per-second", type = int, help = "Max number of console updates per second (markdown console), default: 30", default = 30)
    parser.add_argument("-vis", "--visualize_cache", action = "store_true", help = "Show cache visualizer (slow)")
    parser.add_argument("-gcs", "--generator_chunk_size", type = int, default = 2048, help = "Maximum prompt-prefill chunk size, default = 2048")
    parser.add_argument("--daddy", action = "store_true", help = "Use stateful DADDy bin sampling with the selected sampling settings")
    parser.add_argument("--daddy-overdraft", "-daddy-o", type=float, default=0.0,
                        help="DADDy overdraft, 0 to 5 including fractions (default: 0); potentially destructive quality/speed tradeoff")
    return parser


def parse_args(parser, argv=None):
    _args = parser.parse_args(argv)
    if not 0 <= _args.daddy_overdraft <= 5:
        parser.error("--daddy-overdraft must be in [0,5]")
    if _args.daddy_overdraft != 0.0 and not _args.daddy:
        parser.error("--daddy-overdraft requires --daddy")
    if _args.lora is not None and _args.tensor_parallel:
        parser.error("--lora requires single-GPU or layer-split loading")
    return _args

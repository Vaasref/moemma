"""Use the ExLlamaV3 example console with MoEMMA expert routing."""
import os
import sys
import tempfile

if __name__ == "__main__":
    from examples.checkpoints import bootstrap_chat
    bootstrap_chat()
    os.environ["EXL3_GRAPHS"] = "0"
    os.environ["EXL3_MOE_CPU_PROMOTE_BUDGET"] = "0"
    os.environ["EXL3_MOE_CPU_PROMOTE"] = "4"
    os.environ["EXL3_MOE_CPU_SWAP"] = "1"

from examples import console
from exllamav3.modules import block_sparse_mlp_cpu
from moemma.runtime.replica_sizing import STAGING_SLOTS
from moemma.session import Session


class NemoFormat(console.PromptFormat_mistral3):
    description = "NemoChonk checkpoint chat template"
    direct = False

    def set_special(self, spc):
        self.direct = spc.get("no_think", False)

    def inject_thinktag(self):
        return False

    def format_ids(self, tokenizer, system_prompt, messages, think, prefix="", inject_thinktag=False):
        turns = []
        # Close the optional reasoning block in the prompt before sampling.
        # Banning its opening token alone can make EOS the only likely token.
        start = "[THINK][/THINK]" if self.direct and not think else ""
        if system_prompt:
            turns.append(dict(role="system", content=system_prompt))
        for user, assistant in messages:
            turns.append(dict(role="user", content=user))
            if assistant is not None:
                turns.append(dict(role="assistant", content=start + assistant))
        formatted = tokenizer.hf_chat_template(turns, add_generation_prompt=True, reasoning_effort='high' if think else 'none')
        ids = formatted[0].tolist()
        prefix = start + prefix
        if prefix:
            encoded = tokenizer.encode(prefix, add_bos=False, encode_special_tokens=True)
            ids.extend(encoded[0].tolist())
        return ids


def parse_args(argv=None, *, calibrate=False, mtp_reserve_mib=1024):
    console.prompt_formats["nemo"] = NemoFormat
    parser = console.build_parser()
    parser.add_argument("--list-models", action="store_true", help="List local checkpoint directories and exit")
    from moemma import chat_options
    chat_options.configure_parser(parser)
    if calibrate:
        parser.description = "Measure expert placement with H0P1 on ExLlamaV3 self-calibration conversations."
        parser.prog = "./moemma calibrate"
        parser.add_argument("--prompts", type=int, default=32, help="Number of seed conversations (default 32)")
        parser.add_argument("--tokens", type=int, default=128, help="Maximum new tokens per conversation (default 128)")
    else:
        parser.epilog = "Measure expert placement with ./moemma calibrate --help."
    args = console.parse_args(parser, argv)
    args.calibrate = calibrate
    args.mtp_reserve_mib = mtp_reserve_mib
    if calibrate:
        from sc_trace import CONVERSATIONS
        if not 1 <= args.prompts <= len(CONVERSATIONS) or args.tokens < 1:
            parser.error(f"Choose 1 to {len(CONVERSATIONS)} prompts and a positive token count")
        if args.mtp or args.daddy or args.routing_profile or args.decode_timing:
            parser.error("Calibration requires direct sampling without MTP, DADDy, prediction profiles or decode timing")
        args.haste, args.precision = 0., 1.
    if args.modes:
        return args
    chat_options.configure_session(parser, args)
    if args.moe_cpu_split or args.moe_cpu_offload:
        parser.error("Use --main and --workers to configure MoEMMA.")
    if args.mode not in console.prompt_formats:
        parser.error("Unknown prompt format. Use --modes to list available formats.")
    total = args.expert_spec.experts if args.expert_spec else 512
    args.moe_cpu_split = total - args.residency[0] - STAGING_SLOTS
    return args


def main():
    argv = sys.argv[1:]
    calibrate = argv[:1] == ["calibrate"]
    args = parse_args(argv[1:] if calibrate else argv, calibrate=calibrate)
    if getattr(args, "worker_plan", None):
        from moemma.runtime.worker_options import show_workers
        show_workers(args)
        if args.show_workers:
            return
    if args.daddy:
        import exllamav3
        if not hasattr(exllamav3, "DADDySampler"):
            raise SystemExit("--daddy needs an engine with DADDySampler support. The pinned engine supports standard sampling.")
    session = Session()
    with tempfile.TemporaryDirectory() as profiles:
        block_sparse_mlp_cpu.EXPERT_STATS_DIR = profiles
        try:
            if calibrate:
                from moemma.calibration import calibrate as measure
                measure(args, session)
            else:
                console.main(args, load_model=session.load, generator_factory=session.create_generator,
                             prepare_response=session.prepare_response)
        except BaseException as exc:
            try:
                session.close()
            except Exception as cleanup:
                exc.add_note(f"Cleanup also failed: {cleanup}")
            raise
        else:
            session.close()


if __name__ == "__main__":
    main()

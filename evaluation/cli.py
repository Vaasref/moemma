"""Inventory first, then one isolated model process per layout."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from examples.checkpoints import checkpoint
from moemma.providers import select_model
from moemma.runtime.expert_spec import describe
from moemma.runtime.node_inventory import list_nodes
from evaluation.jobs import jobs
from evaluation.plans import schedule


def parse():
    report = sys.argv[1]
    parser = argparse.ArgumentParser(prog=f"./moemma {report}", description="Run without node options to list devices.")
    system = report == "full-system"
    parser.set_defaults(report=report)
    parser.add_argument("-m", "--model", default=os.getenv("MOEMMA_MODEL"))
    parser.add_argument("--main", nargs="+", help="Main node IDs with optional limits")
    parser.add_argument("--workers", nargs="+", help="Candidate nodes" if system else "One worker hierarchy")
    parser.add_argument("-cs", "--cache-size", type=int, default=8192, help="Maximum KV context in tokens")
    parser.add_argument("--tokens", type=int, default=128, help="Generated tokens per prompt")
    parser.add_argument("--dynamic-ratio", type=float)
    parser.add_argument("--output", type=Path, default=Path("reports"), help="Directory for CSV and PNG")
    parser.add_argument("--plan", action="store_true", help="Preview layouts without inference")
    if system:
        parser.add_argument("--drafts", type=int, choices=range(8), default=7, help="MTP depth, 0 disables MTP")
        parser.add_argument("--passes", type=int, default=2)
        parser.add_argument("--prompt-tokens", type=int, default=1025)
    else:
        parser.set_defaults(drafts=0, passes=1, prompt_tokens=0)
        parser.add_argument("--haste", type=float, nargs="+", default=[0., .2, .5, 1.])
        parser.add_argument("--precision", type=float, nargs="+", default=[0., .5, 1.])
    args = parser.parse_args(sys.argv[2:])
    if args.model:
        path = checkpoint(args.model)
        args.model = str(path.resolve())
        metadata = path / "config.json"
        if not metadata.is_file():
            parser.error("Choose a checkpoint from ./moemma --list-models")
        select_model(describe(args.model))
    if not args.main and not args.workers:
        if args.model:
            list_nodes(describe(args.model))
        else:
            list_nodes()
        parser.print_help()
        return
    if not args.main or not args.workers or not args.model:
        parser.error("Provide --main and --workers and select a checkpoint with -m or MOEMMA_MODEL")
    if args.dynamic_ratio is not None and (not math.isfinite(args.dynamic_ratio) or args.dynamic_ratio < 0):
        parser.error("--dynamic-ratio must be finite and nonnegative")
    if args.passes < 1 or args.tokens < 1 or (system and args.prompt_tokens < 2):
        parser.error("Use positive pass and token counts with at least two prompt tokens")
    if not system:
        for axis in (args.haste, args.precision):
            if len(set(axis)) != len(axis) or not all_valid(axis):
                parser.error("Use distinct haste and precision values in [0,1]")
    return args


def all_valid(axis):
    for value in axis:
        if not 0 <= value <= 1:
            return False
    return True


def launch(config, folder, progress, save):
    command = [sys.executable, "-P", "-u", "-m", "evaluation.run",
               "--main", config["main"], "--workers", config["workers"], "-m", config["model"]]
    env = dict(os.environ, MOEMMA_BENCH=json.dumps(config), MOEMMA_WORKDIR=folder)
    tail = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env=env) as proc:
        try:
            for line in proc.stdout:
                line = line.rstrip()
                if line.startswith("@stage "):
                    progress.set_description_str(line[7:])
                elif line.startswith("@result "):
                    row = json.loads(line[8:])
                    save(row)
                    progress.update()
                    if "tg" in row:
                        progress.write(f"{row['mode']} H{row['haste']:g} P{row['precision']:g}  "
                                       f"TG {row['tg']:.2f}  PP {row['pp']:.1f} tokens/s")
                elif line:
                    tail.append(line)
                    tail = tail[-16:]
            status = proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
    if status:
        message = "\n".join(tail)
        progress.write(message)
        if status == 2 and "experts per layer unassigned" in message:
            return 75
        if "invalid kernel file" in message or "no kernel image" in message:
            progress.write("Check that the ExLlamaV3 extension was built for every selected GPU architecture.")
    return status


def execute(args, plans):
    from tqdm import tqdm
    from evaluation.report import publish, checkpoint_rows

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args))
    del config["output"]
    per_layout = len(list(jobs(config)))
    rows = []
    errors = []

    def save(row):
        rows.append(row)
        checkpoint_rows(output, args.report, rows)

    with tqdm(total=len(plans) * per_layout, unit="pass", dynamic_ncols=True,
              bar_format="{percentage:3.0f}% |{bar:16}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {desc}") as progress:
        for index, plan in enumerate(plans, 1):
            label = plan["main"] + " + " + plan["workers"]
            start = len(rows)
            config.update(plan)
            for size in plan["sizes"]:
                config["cache_size"] = size
                progress.write(f"Layout {index}/{len(plans)} · {label} · context {size:,}")
                progress.set_description_str("Starting " + label)
                with tempfile.TemporaryDirectory(prefix="moemma-") as folder:
                    status = launch(config, folder, progress, save)
                if status != 75:
                    break
                progress.write(f"Insufficient memory at {size:,} tokens for {label}")
                progress.update(start - len(rows))
                del rows[start:]
            if status or len(rows) - start != per_layout:
                errors.append(label)
                progress.write(f"Incomplete layout · {label}")
                progress.update(per_layout - len(rows) + start)
                del rows[start:]
                if rows:
                    checkpoint_rows(output, args.report, rows)
            if rows:
                progress.set_description_str("Rendering " + args.report)
                publish(args, rows)
    if errors:
        raise SystemExit("Failed layouts: " + ", ".join(errors))
    print(f"Saved {output / args.report}.png and CSV data")


def main():
    try:
        args = parse()
        if not args:
            return
        print("Checking checkpoint compatibility and memory for candidate layouts")
        plans = schedule(args, describe(args.model))
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if not args.plan:
        execute(args, plans)


if __name__ == "__main__":
    main()

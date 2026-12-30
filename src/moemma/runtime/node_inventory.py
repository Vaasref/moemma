"""Fix main device visibility before importing Torch."""
import argparse
import os
import sys

from .hierarchy import parse_worker, parse_workers
from ..providers import preferred, registry, resolve
from .worker_memory import available


def list_nodes(model=...):
    inventory = registry()
    inventory.report()
    print(f"{'Node':12} {'Physical ID':16} {'Role':18} {'Free memory':>12}   Hardware")
    for node in inventory.nodes.values():
        device = node.device
        try:
            free = available(device.name)
        except (OSError, ValueError):
            continue
        role = "main or auxiliary" if node.runtime else "auxiliary"
        details = device.hardware
        manifest = getattr(node.provider, "manifest", None)
        if manifest and model is not ...:
            profile = manifest.select(model)
            details += f"  profile={profile['id']}"
        print(f"{device.name:12} {device.identity:16} {role:18} {free/2**30:8.2f} GiB   {details}")
    print("Matching physical IDs share memory. Discovery does not test compiled kernels.")


def devices(main, tiers):
    root = resolve(main)
    if not root.runtime:
        raise ValueError(f"{main} cannot run the main model")
    names = [main]
    if tiers:
        for tier in tiers:
            for spec in tier:
                if spec.name != main and root.provider.direct(resolve(spec.name)):
                    names.append(spec.name)
    else:
        try:
            peer = preferred(main)
        except ValueError:
            return names
        if root.provider.direct(resolve(peer)):
            names.append(peer)
    return names


def configure_environment(tiers, main):
    if not tiers:
        from .worker_options import default_workers
        tiers = parse_workers(default_workers(main))
    for tier in tiers:
        for spec in tier:
            node = resolve(spec.name)
            node.provider.configure_environment()


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("-m", "--model_dir")
    parser.add_argument("--main")
    parser.add_argument("--workers", "--nodes")
    parser.add_argument("--list-nodes", action="store_true")
    args, _ = parser.parse_known_args(argv)
    model = ...
    if args.model_dir and os.path.isfile(os.path.join(args.model_dir, "config.json")):
        from ..providers import select_model
        from .expert_spec import describe
        try:
            model = describe(args.model_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        select_model(model)
    if args.list_nodes:
        list_nodes(model)
        raise SystemExit(0)
    if "--help" in argv or "-h" in argv:
        return
    try:
        tiers = parse_workers(args.workers) if args.workers else ()
        if args.main:
            main = parse_worker(args.main).name
        else:
            main = tiers[0][0].name if tiers else preferred()
        configure_environment(tiers, main)
        names = devices(main, tiers)
        root = resolve(main)
        python = os.environ.get(f"MOEMMA_{root.runtime.upper()}_PYTHON")
        if python and os.path.abspath(python) != os.path.abspath(sys.executable):
            if os.environ.get("MOEMMA_REEXEC"):
                raise ValueError("Main Python interpreter does not match the selected environment")
            os.environ["MOEMMA_REEXEC"] = "1"
            os.environ.setdefault("MOEMMA_HOST_PYTHON", sys.executable)
            os.execv(python, [python, sys.argv[0], *argv])
        root.provider.activate(names)
    except ValueError as exc:
        parser.error(str(exc))

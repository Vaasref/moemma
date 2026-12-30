"""Probe a third-party Python worker in a short-lived interpreter."""
from contextlib import redirect_stdout
from dataclasses import asdict
import json
from pathlib import Path
import sys

from . import Device
from .catalog import read_manifest


def probe(path):
    manifest = read_manifest(path)
    worker = manifest.load_backend()
    records = []
    for instance in worker.discover():
        if isinstance(instance, Device):
            instance = asdict(instance)
        records.append(instance)
    return records


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        devices = probe(Path(sys.argv[1]))
    print(json.dumps(devices))

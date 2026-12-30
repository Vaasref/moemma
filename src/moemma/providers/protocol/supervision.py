"""Own only children launched by this host. Retain handles until reaped."""
import atexit
import subprocess
from threading import Lock
from time import monotonic

_lock = Lock()
_children = {}


def register(channel):
    with _lock:
        _children[channel.process.pid] = channel


def active():
    with _lock:
        return dict(_children)


def stop(channels, grace=5.):
    deadline = monotonic() + grace
    for channel in channels:
        channel.request_stop()
    for channel in channels:
        child = channel.process
        try:
            child.wait(timeout=max(0., deadline - monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        with _lock:
            if _children.get(child.pid) is channel:
                del _children[child.pid]


@atexit.register
def shutdown():
    children = active()
    stop(list(children.values()))

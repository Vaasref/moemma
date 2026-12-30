"""Use spare logical processors when the CPU pool reserves the host core."""
import os
import sys


def reader_cpus(count):
    cpus = [-1] * count
    explicit = os.getenv("EXL3_MOE_HOST_LPS", "")
    if not count or sys.platform != "linux" or explicit.strip():
        return cpus
    if os.getenv("EXL3_MOE_CPU_PIN") == "0":
        return cpus
    from exllamav3.model import moe_cpu_host as host

    original = host._HOST_ORIG_CPUS
    threads = host._HOST_AFFINITY_THREADS
    if not original or not threads:
        return cpus
    try:
        reserved = os.sched_getaffinity(0)
        order, physical = host.ext.exl3_moe_cpu_core_order()
        if not physical:
            return cpus
        used = set()
        index = 0
        for cpu in order[threads:]:
            if cpu not in original or cpu in reserved:
                continue
            path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            with open(path) as topology:
                core = topology.read()
            if core in used:
                continue
            used.add(core)
            cpus[index] = cpu
            index += 1
            if index == count:
                break
    except OSError:
        pass
    return cpus


def place_reader(cpu):
    if cpu >= 0:
        try:
            os.sched_setaffinity(0, {cpu})
        except OSError:
            pass

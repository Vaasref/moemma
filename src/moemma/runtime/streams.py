import torch


def _bind(kernel, *args, grid=1, warps=1, tickets=()):
    # Raw launches bypass Triton's default argument handling. Bind every
    # parameter, including the optional worker sequence, before compiling.
    if len(args) != len(kernel.arg_names):
        raise ValueError("Incomplete Triton launch arguments")
    dynamic = []
    raw = []
    for index, value in enumerate(args):
        if value is None:
            dynamic.append(index)
        if isinstance(value, tuple) and value and torch.is_tensor(value[0]):
            addresses = []
            for item in value:
                addresses.append(item.data_ptr() if torch.is_tensor(item) else item)
            raw.append(tuple(addresses))
        else:
            raw.append(value.data_ptr() if torch.is_tensor(value) else value)
    pos, second = (dynamic + [-1, -1])[:2]
    example = list(args)
    if pos >= 0:
        example[pos] = 3  # int32 epoch, no alignment specialization
    if second >= 0:
        example[second] = (1 << 33) + 3  # HIP worker sequence is int64
    for index, position, mailbox in tickets:
        group = list(example[index])
        group[position] = (1 << 35, 1 << 36, (1 << 33) + 3)
        example[index] = tuple(group)
        raw[index] = list(raw[index])
    launch = kernel.warmup(*example, grid=(grid,), num_warps=warps)[(grid, 1, 1)]

    def run(epoch=0, stream=None, seq=0):
        nonlocal args  # hold owners of raw pointers
        if pos >= 0:
            raw[pos] = epoch
        if second >= 0:
            raw[second] = seq
        for index, position, mailbox in tickets:
            raw[index][position] = mailbox.take()
        launch(*raw, stream=stream)

    return run


def bind_buffers(kernel, *args, grid, warps=4, pointers=()):
    """Bind the static arguments once. Only buffer addresses change per dispatch."""
    raw = []
    for arg in args:
        if isinstance(arg, tuple):
            group = []
            for item in arg:
                group.append(item.data_ptr() if torch.is_tensor(item) else item)
            raw.append(tuple(group))
        else:
            raw.append(arg.data_ptr() if torch.is_tensor(arg) else arg)
    program = kernel.warmup(*args, grid=(grid,), num_warps=warps)
    launch = program[(grid, 1, 1)]
    # Retain fixed storage only. The caller owns each changing buffer.
    owners = list(args)
    for position in pointers:
        owners[position] = None

    def run(*values, stream=None):
        nonlocal owners
        for position, address in zip(pointers, values, strict=True):
            raw[position] = address
        launch(*raw, stream=stream)

    return run


class Streams:
    def __init__(self, dev):
        self.lanes = {}
        from .publication import Exchange
        self.exchange = Exchange(dev)
        self.return_banks = None
        self.wait_feedback = {}
        self.policy = torch.cuda.Stream(device=dev)
        self.worker = torch.cuda.Stream(device=dev)
        self.slots = {}
        self.trace = None
        self.pending = {}
        self.verification_ledger = None
        self.verify_rows = 0
        self.prefill_rows = 0
        self.host = None

    def map_slots(self, host, dev):
        import ctypes

        if host.gpu_base_ptr != host.base_ptr or not torch.version.hip:
            raise ValueError("Mapped slots require identical HIP addresses")
        if self.host is None:
            self.host = host
            self.decode_stream = torch.cuda.current_stream(dev).cuda_stream
            # Non-owning views of the registered 64-bit HIP completion words.
            self.done = []
            flag_type = ctypes.c_int64 * 1
            for slot in host.slots:
                self.done.append(flag_type.from_address(slot["done"]))
        elif self.host is not host:
            raise ValueError("Expected one shared CPU worker")

    def close_lanes(self, stop_processes=None):
        self.exchange.close(stop_processes)
        for lane in self.lanes.values():
            lane.close()
        self.lanes.clear()

    def drain_slots(self):
        """Return ownership to the native slot protocol before prefill or teardown."""
        for lane in self.lanes.values():
            lane.drain()
        if self.pending:
            from exllamav3.ext import exllamav3_ext as ext

            host = self.host
            for slot, seq in self.pending.items():
                src = host.slots[slot]
                ext.exl3_moe_flag_wait(src["done"], seq, host.gpu_base_ptr + 128)
                ext.exl3_moe_flag_write(src["consumed"], seq)
            self.pending.clear()

    def timing(self):
        # Warmup only. Elapsed intervals include launch gaps.
        overlap = duration = 0.0
        intersecting = 0
        for start, end, policy_start, policy_end in self.trace:
            compute_ms = start.elapsed_time(end)
            begin = start.elapsed_time(policy_start)
            finish = start.elapsed_time(policy_end)
            shared = max(0.0, min(compute_ms, finish) - max(0.0, begin))
            overlap += shared
            duration += finish - begin
            intersecting += shared > 0
        rows = len(self.trace)
        self.trace = None
        return dict(rows=rows, intersecting=intersecting, fraction=overlap / duration)

"""One unweighted vector per selected expert, with two main-side coefficients."""

import triton
import triton.language as tl

from .partition_kernels import MIN_EXTRA_SHARE, _contribution


@triton.jit
def _additional_scale(target, canonical, additional, P: tl.constexpr):
    missing = tl.maximum(target - canonical, 0.)
    if P == 1.:
        missing = tl.where(missing > target * MIN_EXTRA_SHARE, missing, 0.)
    fraction = tl.minimum(1., missing / tl.maximum(additional, 1.e-20))
    return (1. - P) + P * fraction


@triton.jit
def _weighted_rows(vectors, flag, coeff, row, stride, H: tl.constexpr):
    col = tl.arange(0, triton.next_power_of_2(H))
    lane = tl.arange(0, coeff.shape[0])
    count = tl.max(tl.where(coeff != 0., lane + 1, 0), 0)
    result = tl.full((triton.next_power_of_2(H),), 0., tl.float32)
    for start in tl.range(0, count, 4):
        pick = start + tl.arange(0, 4)
        weight = tl.gather(coeff, pick, axis=0)
        offset = (row * stride + pick[:, None]) * H + col[None, :]
        active = (col[None, :] < H) & (weight[:, None] != 0.)
        rows = _contribution(vectors, flag, offset, active, weight[:, None])
        result += tl.sum(rows, 0)
    return result


def extra_threshold(haste):
    return 1.e-6 + haste * (.01 - 1.e-6)


def _bind_orders(batch, mapping, report):
    r = batch.runtime

    def selector(wait, level=0):
        request = batch.minimum if wait else batch.main_request(level)
        policy = (request, 0.)
        if r.precision == 1:
            policy = (request, extra_threshold(r.haste), wait and r.covered)
        return batch.bind_selector(mapping, report, 0., 0, policy, wait, level)

    route = selector(True) if r.wait_all else batch.optional_routes(selector)
    if not batch.feedback:
        return route

    required = selector(True) if batch.limits is not None or (r.precision == 1 and r.covered) else route

    def schedule():
        if batch.should_wait():
            required()
        else:
            route()

    return schedule


def bind(batch):
    r = batch.runtime
    mapping = batch.cache.plan if batch.cache else batch.plans
    report = batch.cache.pool.bind_reports(batch.cache, batch.rows, batch.main_width) if batch.cache else batch.plans
    batch.scores = batch.channels
    if batch.partials is None:
        batch.scores += (float(r.precision),)
    batch.rank = _bind_orders(batch, mapping, report)
    batch.order.bind_merge(batch, mapping, report)
    batch.finish = batch.order.finish
    batch.sum_on_join = False
    batch.select = batch.pack = None

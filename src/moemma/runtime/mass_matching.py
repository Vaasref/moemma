"""Interpolation between all available router mass and top-K mass replacement."""
import torch
import triton
import triton.language as tl


# Per-row dispatch metadata followed by two partial-arrival plans.
PLAN_WIDTH = 656
PLAN_STRIDE = tl.constexpr(PLAN_WIDTH)
PEER_ONLY = tl.constexpr(608)
CPU_ONLY = tl.constexpr(629)


def matched_weights(scores, kept, target, precision):
    """Blend over a fixed set of available experts, in the input slot order."""
    total = scores.sum(-1, keepdim=True)
    mass = scores / total.clamp_min(1.e-20)
    if precision == 0:
        return mass
    original = torch.where(kept, scores, 0.)
    retained = original.sum(-1, keepdim=True)
    deficit = (target - retained).clamp_min(0.)
    alternatives = torch.where(kept, 0., scores)
    ranked, order = alternatives.sort(dim=-1, descending=True, stable=True)
    before = ranked.cumsum(-1) - ranked
    available = ranked.sum(-1, keepdim=True)
    # If all substitutes together fall short, preserve their relative weights.
    budget = torch.minimum(deficit, available)
    covered = torch.minimum(ranked, (budget-before).clamp_min(0.))
    scale = deficit / budget.clamp_min(1.e-20)
    replacement = torch.zeros_like(scores)
    replacement.scatter_(1, order, covered * scale)
    total = torch.where(available > 0, target, retained)
    matched = (original + replacement) / total.clamp_min(1.e-20)
    return torch.lerp(mass, matched, precision)


@triton.jit
def _blend(raw, original, target, PRECISION: tl.constexpr):
    # Inputs are sorted by descending score. Only alternatives consume the deficit.
    kept = tl.where(original, raw, 0.)
    retained = tl.sum(kept, 0)
    missing = tl.maximum(target-retained, 0.)
    alt = tl.where(original, 0., raw)
    available = tl.sum(alt, 0)
    before = tl.cumsum(alt, 0)-alt
    fill = tl.minimum(alt, tl.maximum(missing-before, 0.))
    fill = tl.where(available < missing, alt*missing/tl.maximum(available, 1.e-20), fill)
    total = tl.where(available > 0., target, retained)
    match = (kept+fill)/tl.maximum(total, 1.e-20)
    mass = raw/tl.maximum(retained+available, 1.e-20)
    return (1.-PRECISION)*mass + PRECISION*match

"""Training-only supervision from paired changes in encoded olfactory and wind inputs.

The two trajectories use the same full central graph. A perturbation replaces
the stimulus at the biological input projection. The formulas below produce
training labels only. No such computation is part of the actor.
"""

import torch
from flytrack_v2.eval.runner import rotate_wind
from flytrack_v2.world.wind import upwind_angle


def contrast(response, hill):
    """Infer the side contrast from a Hill response with a common per-channel half-point.

    One-sided zeros give +/-1. Require at least one unsaturated channel
    on both sides to recover a finite interior contrast.
    """
    left, right = response.unbind(-2)
    raw = torch.logit(response, eps=1e-7)
    log_l, log_r = raw.unbind(-2)
    pair = torch.tanh((log_l - log_r) / (2 * hill))
    ok = ((response >= 1e-7) & (response <= 1 - 1e-7)).all(-2)
    estimate = (pair * ok).sum(-1) / ok.sum(-1).clamp_min(1)
    present_l = left.amax(-1) > 1e-7
    present_r = right.amax(-1) > 1e-7
    one_side = present_l ^ present_r
    estimate = torch.where(one_side, present_l.float() - present_r.float(), estimate)
    return estimate, ok.any(-1) | one_side


@torch.no_grad()
def alternatives(code, hidden, live, sensor, cfg, swap_rows):
    """Keep vision, wind magnitude, receptor adaptation and valid flags unchanged."""
    layout = sensor.layout
    n = layout.odor_channels
    if not sensor.shared_adaptation or code.size(-1) != layout.code_size:
        raise ValueError("paired supervision requires the original shared K")
    angle = sensor.contract.antenna_angle_deg
    orn = slice(2 * layout.features_per_eye, 2 * (layout.features_per_eye + n))
    response = code[..., orn].unflatten(-1, (2, n))
    bilateral, reliable = contrast(response, sensor.hill_n)
    wind = code[..., -6:-4]
    turned = rotate_wind(90.0, angle)({"wind": wind})["wind"]
    present = (code[..., -2] > 0) & reliable
    wind_ok = code[..., -1] > 0
    swap = swap_rows[:, None]
    mask = live & hidden & present & (swap | wind_ok)
    counter = code.clone()
    counter[..., orn] = torch.where(
        (hidden & swap)[..., None], response.flip(-2).flatten(-2), code[..., orn]
    )
    counter[..., -6:-4] = torch.where((hidden & ~swap & wind_ok)[..., None], turned, wind)
    main = cfg.odor_turn * bilateral
    upwind = cfg.wind_turn * upwind_angle(wind, angle) * wind_ok
    alt = torch.where(
        swap,
        -main + upwind,
        main + cfg.wind_turn * upwind_angle(turned, angle) * wind_ok,
    )
    desired = alt.clamp(-1.5, 1.5) - (main + upwind).clamp(-1.5, 1.5)
    return counter, desired, mask


def pair_cost(actions, alternative, desired, mask):
    """Measure only within-pair differences. Swapping sides should preserve speed."""
    dv, dw = (alternative - actions).unbind(-1)
    cost = (dv / 0.25).square() + ((dw - desired) / 1.5).square()
    return (cost * mask).sum() / mask.sum().clamp_min(1)

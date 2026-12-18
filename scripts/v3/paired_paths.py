"""A signed decomposition of the two recorded paths. Never builds a policy.

The direction term is separated by the *time of the applied turn*. Earlier
heading changes can still affect both translational components much later.
All partitions are accounting identities on recorded closed-loop paths,
not rolled-out interventions. Only the archive of old motions is read.
"""

from __future__ import annotations

import math

import numpy as np

DT = 0.05
END = 760
EPS = 0.00020
STAT = (
    "old",
    "new",
    "increase",
    "speed",
    "heading",
    "heading_minus_speed",
    "speed_pre",
    "speed_hide",
    "speed_return",
    "turn_pre",
    "turn_hide",
    "turn_return",
    "speed_original",
    "speed_alternative",
    "heading_minus_speed_old",
    "heading_minus_speed_new",
    "reconstruction",
)


def check(flag, msg):
    if not flag:
        raise ValueError(msg)


def phase(x):
    return np.exp(1j * x)


def indexing(z):
    a = np.arange(z)
    return np.stack([a < 160, (a >= 160) & (a < END), a >= END], 0)


def add_leading(x):
    return np.concatenate([np.zeros_like(x[..., :1]), x.cumsum(-1)], axis=-1)


def paths(a, mask):
    """Return the distance hinge and its two-axis, three-phase decomposition.

    Components 0..2 contain the effects of speed changes in each time period.
    Components 3..5 use the time of each angular change, preserving its effect
    on subsequent travel. Components 6 and 7 are alternative speed allocations
    using all-original and all-new headings. No position is advanced past the
    common prefix for any reported quantity.
    """
    # n denotes the number of states. The final interval ending in
    # contact (if any) is excluded; it need not have duration DT.
    speed = a[:, :, :-1, 2]
    spin = a[:, :, :-1, 3]
    d = a[..., 0]
    b = a[..., 1]
    check(
        (abs(spin) <= 1.50001).all() and (speed >= -1.0e-7).all() and (speed <= 0.50001).all(),
        "velocity range",
    )
    check((abs(b) <= math.pi + 0.0001).all(), "bearing range")
    change = spin * DT
    theta = add_leading(change)
    middle = theta[..., :-1] + 0.5 * change
    u = phase(middle)
    radius = np.sinc(change / (2.0 * np.pi))
    arc = radius * u
    pos = add_leading(speed * arc * DT)
    r = d * phase(theta + b)
    target = pos + r
    err = abs(target[1] - target[0])
    peak = np.max(np.where(mask, err, 0.0), axis=-1)
    check(float(peak.max()) <= EPS, "target path mismatch " + str(peak.max()))
    # Symmetric product splitting, done on each interval. Let delta be
    # new minus old and H the unit-speed arc. Then
    #   delta(v H) = delta(v)*mean(H) + mean(v)*delta(H).
    shift = speed[1] - speed[0]
    mean = 0.5 * (speed[0] + speed[1])
    dv = shift * 0.5 * (arc[0] + arc[1])
    turn = mean * (arc[1] - arc[0])
    # Split the orientation history without wrapping. The real sinc
    # factor deals with nearly equal angles and multiple revolutions.
    dyaw = change[1] - change[0]
    phase_diff = middle[1] - middle[0]
    ray = 1j * phase(0.5 * (middle[0] + middle[1])) * np.sinc(phase_diff / (2.0 * np.pi))
    coef = mean * 0.5 * (radius[0] + radius[1]) * ray
    residual = mean * (radius[1] - radius[0]) * 0.5 * (u[0] + u[1])
    flags = indexing(arc.shape[-1])[:, None, :]
    dv_phase = flags * dv
    theta_inc = flags * dyaw
    spin_phase = coef * (theta_inc.cumsum(-1) - 0.5 * theta_inc) + flags * residual
    check(np.max(abs(spin_phase.sum(0) - turn)) < 2.0e-11, "turn attribution")
    pieces = np.concatenate([dv_phase, spin_phase, arc * shift], axis=0)
    prefix = add_leading(DT * pieces)
    check(np.max(abs(prefix[:6].sum(0) - (pos[1] - pos[0]))) < 1.0e-10, "planar displacement")
    check(np.max(abs(0.5 * (prefix[6] + prefix[7]) - prefix[:3].sum(0))) < 1.0e-10, "pace split")
    # The target is common: (d_new - d_old) = -(r1+r0) dot dz/(d1+d0).
    # Charge finite source precision to the residual. No force fit.
    direction = np.divide(r.sum(0), d.sum(0), out=np.zeros_like(r[0]), where=d.sum(0) > 0.0)
    radial = -np.real(prefix * np.conj(direction))
    distance = d[1] - d[0]
    closure = np.where(mask, radial[:6].sum(0) - distance, 0.0)
    check(np.max(abs(closure)) <= EPS, "distance closure")
    check((abs(closure) <= err + 1.0e-9).all(), "residual exceeds independent target residual")
    h = np.maximum(d - 2.0, 0.0)
    diff = h[1] - h[0]
    slope = np.divide(diff, distance, out=(d[0] > 2.0).astype(float), where=distance != 0.0)
    check(np.min(slope) >= 0.0 and np.max(slope) <= 1.0 + 1.0e-13, "positive part secant")
    linear = radial * slope
    return h, linear, peak, np.max(abs(closure), axis=-1)


def metric(h, part, mask, limit):
    valid = mask & (np.arange(mask.shape[1])[None, :] <= limit)
    valid[:, 0] = False
    integrals = (part * valid).sum(-1) * DT
    old, new = (h * valid).sum(-1) * DT
    total = new - old
    v = integrals[:3].sum(0)
    w = integrals[3:6].sum(0)
    a, b = integrals[6:]
    residual = total - v - w
    check(np.max(abs(residual) - valid.sum(1) * DT * EPS) < 1.0e-8, "excess area closure")
    result = np.stack(
        [old, new, total, v, w, w - v, *integrals, w + v - 2 * a, w + v - 2 * b, residual], axis=1
    )
    assert result.shape == (len(v), len(STAT)) and np.isfinite(result).all()
    return result


def analyse(a):
    """Compare a batch with shape (2, n_pairs, n_states, 4).

    In order, each row stores pre-action distance in metres, pre-action
    bearing in radians, and actual forward and angular velocities during
    that interval (m/s, rad/s). The first axis orders the reference before
    the changed policy. Padding after the first end must be all zeros.
    Inputs are float64 and use 50 ms steps. Neither the final action nor
    any position after termination contributes to the integrals.
    """
    check(isinstance(a, np.ndarray), "numpy arrays only")
    check(
        a.dtype == np.float64 and a.ndim == 4 and a.shape[0] == 2 and a.shape[3] == 4, "pairs shape"
    )
    check(a.shape[1] > 0 and a.shape[2] >= 2 and np.isfinite(a).all(), "no movement")
    alive = a[..., 0] > 0.0
    check(((a == 0.0) | alive[..., None]).all(), "use after terminal")
    counts = alive.sum(-1)
    check(
        (counts >= 1).all() and np.array_equal(alive, np.arange(a.shape[2]) < counts[..., None]),
        "prefix",
    )
    mask = alive.all(0)
    h, linear, x, y = paths(a, mask)
    full = metric(h, linear, mask, mask.shape[1] - 1)
    early = metric(h, linear, mask, END)
    return dict(length=mask.sum(-1) - 1, primary=full, through760=early, position=x, distance=y)

"""Necessary geometric tests on pairs of complete recorded courses.

The hypothetical variations are bounds, never controller commands. They do
not ask to reproduce any physical-measurement term in an actor. The integral
uses the maximum possible *change* of speed at each sample, not the signed sum.
"""

import math

import numpy as np

from scripts.v3.paired_paths import DT, EPS

PERMITTED = 240
GRID = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 180.0)
SLACK = (0.005, 0.010, 0.020)


def check(x, why):
    if not x:
        raise ValueError(why)


def sector(distance, bearing, half):
    """Distance to a disk truncated by a sector of half-angle half."""
    d, b, h = np.broadcast_arrays(distance, bearing, half)
    check(np.isfinite(d).all() and np.isfinite(b).all() and np.isfinite(h).all(), "not finite")
    check((d >= 0).all() and (h >= 0).all(), "negative sector input")
    diff = np.maximum(0.0, abs(np.arctan2(np.sin(b), np.cos(b))) - h)
    projection = d * np.cos(diff)
    return np.hypot(d * np.sin(diff), np.clip(projection, 0.0, 2.0) - projection)


def excluded(distance, bearing, envelope, length, radians):
    """Minimal missed observations for a supplied heading discrepancy cap."""
    check(
        distance.ndim == 2 and distance.shape == bearing.shape == envelope.shape == length.shape,
        "course shape",
    )
    check(
        np.isfinite(envelope).all()
        and np.isfinite(length).all()
        and (envelope >= 0.0).all()
        and (length >= 0.0).all(),
        "displacement",
    )
    cap = np.broadcast_to(np.asarray(radians, dtype=float), (len(distance),))[:, None]
    check(np.isfinite(cap).all() and (cap >= 0.0).all() and (cap <= math.pi).all(), "angle range")
    budget = envelope + 2.0 * length * np.sin(0.5 * cap) + EPS
    radius = (distance - 2.0 > budget).sum(1)
    loss = (sector(distance, bearing, math.pi / 4 + cap) > budget).sum(1)
    check((loss >= radius).all(), "sector cannot exclude fewer than distance")
    return np.stack([radius, loss], axis=-1)


def lower_cap(d, b, e, length):
    """Greatest tested failing end of a 27-step bisection (degrees).

    Zero means that the bound fails to exclude zero. If an entire half-circle
    fails to yield a nonexcluded cap, report that separately.
    """
    low = np.zeros(len(d))
    high = np.full(len(d), math.pi)
    none = excluded(d, b, e, length, high)[:, 1] > PERMITTED
    for _ in range(27):
        m = 0.5 * (low + high)
        fails = excluded(d, b, e, length, m)[:, 1] > PERMITTED
        low = np.where(fails, m, low)
        high = np.where(fails, high, m)
    assert (high - low <= math.pi * 2.0**-27 + 2.0e-15).all()
    assert ((excluded(d, b, e, length, high)[:, 1] > PERMITTED) == none).all()
    assert ((excluded(d, b, e, length, low)[:, 1] > PERMITTED) | (low == 0.0)).all()
    return np.maximum(0.0, np.nextafter(np.rad2deg(low), -np.inf)), none


def compute(failure, other):
    """Compare complete 20 Hz histories before the last unobserved position.

    Both inputs store pre-action range and bearing, followed by the applied
    forward and angular velocity for each interval.
    """
    check(isinstance(failure, np.ndarray) and isinstance(other, np.ndarray), "array required")
    check(
        failure.ndim == 3
        and len(failure) > 0
        and failure.shape[1:] == (1200, 4)
        and failure.shape == other.shape,
        "full 1200-step courses only",
    )
    for a in (failure, other):
        check(
            a.dtype == np.float64 and np.isfinite(a).all() and (a[:, :, 0] > 0.0).all(),
            "invalid trajectory",
        )
        check(
            (a[:, :, 2] >= 0.0).all()
            and (a[:, :, 2] <= 0.500001).all()
            and (abs(a[:, :, 3]) <= 1.500001).all(),
            "actuator range",
        )
        check((abs(a[:, :, 1]) <= math.pi + 1.0e-5).all(), "invalid angle")
    d = failure[:, 1:, 0]
    b = failure[:, 1:, 1]
    err = np.abs(failure[:, :-1, 2] - other[:, :-1, 2])
    length = DT * np.cumsum(failure[:, :-1, 2], axis=1)
    envelope = DT * np.cumsum(err, axis=1)
    radii = [excluded(d, b, envelope, length, math.radians(z)) for z in GRID]
    ranks = np.stack(radii, axis=1)
    lower, none = lower_cap(d, b, envelope, length)
    t = DT * np.arange(1, 1200, dtype=float)[None, :]

    def uniform(q):
        return excluded(d, b, np.broadcast_to(t * q, d.shape), length, 0.0)

    speed = np.stack([uniform(e) for e in SLACK], axis=1)
    zero = uniform(0.0)
    assert (np.diff(ranks, axis=1) <= 0).all() and (np.diff(speed, axis=1) <= 0).all()
    assert (ranks[:, 0] <= zero).all() and (speed[:, 0] <= zero).all()
    assert np.array_equal(none, ranks[:, -1, 1] > PERMITTED)
    theta = DT * np.cumsum(failure[:, :-1, 3] - other[:, :-1, 3], axis=1)
    max_heading = np.minimum(np.max(abs(theta), axis=1), math.pi)
    other_count = excluded(d, b, envelope, length, max_heading)
    return dict(
        length=length[:, -1],
        envelope=envelope[:, -1],
        zero=zero,
        grid=ranks,
        uniform=speed,
        minimal=lower,
        none=none,
        effective=np.degrees(max_heading),
        opposite=other_count,
    )

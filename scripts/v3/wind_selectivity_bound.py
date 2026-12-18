"""Check a necessary condition on the sensory gains of a local training model.

Read only the saved offline Jacobian. Every bound in the separation check
uses the dyadic values stored in the arrays. This is not a global certificate
for the nonlinear circuit or a prediction of whole-episode success.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

INPUT_SHA = "d2fa9f792b3472e148147ab600ecee63baab8b4cf4b54376cfa3007325033610"
LEVELS = (0, 2, 3)
INTERVALS = ((0, 29295), (29295, 29347), (29347, 31194))
DIRECTIONS = {
    "change_006": (0, 1, 0),
    "change_024": (0, 0, 1),
    "contrast_006": (-1, 1, 0),
    "contrast_024": (-1, 0, 1),
    "shape": (-3, 4, -1),
}
# The in-phase target in the registered loss at zero and 0.25 Hz.
REQUESTS = ("0x1.60fcda3ef40b5p-3", "0x1.0f0ef89ab789ep-3")


def integers(a):
    """Scale the binary64 array by a common power of two, exactly."""
    a = np.asarray(a)
    if a.ndim != 1 or a.size == 0 or a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError("finite float64 vectors required")
    ratios = [float(v).as_integer_ratio() for v in a]
    unit = max(b for _, b in ratios)
    return [n * (unit // d) for n, d in ratios], unit


def support(matrix, weights, lo, hi):
    """Exact maximum of weights @ matrix @ dx over the specified box."""
    m = np.asarray(matrix)
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    if (
        m.ndim != 2
        or m.shape != (len(weights), len(lo))
        or lo.shape != hi.shape
        or np.any(lo > hi)
        or len(weights) == 0
        or not all(type(x) is int for x in weights)
    ):
        raise ValueError("invalid box support problem")
    low, ld = integers(lo)
    high, hd = integers(hi)
    scale = max(ld, hd)
    low = [x * (scale // ld) for x in low]
    high = [x * (scale // hd) for x in high]
    values = [integers(row) for row in m]
    den = max(t[1] for t in values)
    normal = [0] * m.shape[1]
    for (row, d), a in zip(values, weights, strict=True):
        f = a * (den // d)
        if f:
            normal = [v + f * w for v, w in zip(normal, row, strict=True)]
    top = sum(v * (u if v >= 0 else lower) for v, lower, u in zip(normal, low, high, strict=True))
    return Fraction(top, scale * den)


def margin(values, wanted, scale, direction, bound):
    """Return a certified lower bound on the worst scaled response error."""
    if not (
        len(direction) == len(scale) == len(values) == len(wanted)
        and any(direction)
        and all(type(w) is int for w in direction)
        and all(s > 0 for s in scale)
        and isinstance(bound, Fraction)
    ):
        raise ValueError("invalid separation")
    v = [Fraction(float(t)) for t in values]
    target = [Fraction(float(t)) for t in wanted]
    weight = [Fraction(float(s)) for s in scale]
    delta = sum(c * (t - old) for c, t, old in zip(direction, target, v, strict=True))
    gap = max(Fraction(0), delta - bound)
    l1 = sum(abs(c) * s for c, s in zip(direction, weight, strict=True))
    l2 = sum((c * s) ** 2 for c, s in zip(direction, weight, strict=True))
    return dict(
        support=float(bound),
        requested_shift=float(delta),
        gain_shortfall=float(gap),
        min_peak_error_in_units=float(gap / l1),
        min_half_squared_error=float(gap**2 / (2 * l2)),
        incompatible_within_one_scale=bool(gap > l1),
        exact_gap_less_allowance=str(delta - bound - l1),
    )


def inspect(path):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != INPUT_SHA:
        raise ValueError("gradient file hash mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        index = f["tasks"]
        grads = f["gradient"]
        values = f["values"]
        lo, hi = f["low"], f["high"]
    if (
        grads.shape != (14, 31194)
        or values.shape != (14,)
        or index.shape != (14, 4)
        or lo.shape != (31194,)
        or hi.shape != lo.shape
        or np.any(lo > 0)
        or np.any(hi < 0)
        or not all(np.isfinite(x).all() for x in (grads, values, lo, hi))
    ):
        raise ValueError("unexpected response arrays")
    wide = np.repeat([1.501, 40.001, 20.001], [b - a for a, b in INTERVALS])
    if not (np.all(-wide <= lo) and np.all(hi <= wide)):
        raise ValueError("invalid outer box")
    comparison = []
    for k, (freq, task) in enumerate(((0.0, 0), (0.25, 2))):
        rows = []
        for level in LEVELS:
            (i,) = np.flatnonzero(np.all(index == [level, task, 1, 1], axis=1))
            rows.append(i)
        val = values[rows].real
        J = grads[rows].real
        desired = float.fromhex(REQUESTS[k])
        report = dict(hz=freq, present=val.tolist(), requested=desired, limits={})
        for name, (lower, upper) in (("fit", (lo, hi)), ("expanded", (-wide, wide))):
            out = {}
            for label, weights in DIRECTIONS.items():
                parts = [support(J[:, a:b], weights, lower[a:b], upper[a:b]) for a, b in INTERVALS]
                out[label] = margin(
                    val, [val[0], desired, desired], [0.0055, 0.009, 0.009], weights, sum(parts)
                )
                out[label]["by_parameter"] = [float(x) for x in parts]
            report["limits"][name] = out
        comparison.append(report)
    return dict(
        sha256=digest,
        system="conflict local wind Jacobian",
        directions=DIRECTIONS,
        concentrations=[0.0, 0.06, 0.24],
        scales=[0.0055, 0.009, 0.009],
        groups=["gain", "chemical", "time"],
        frequency=comparison,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gradient", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = inspect(a.gradient)
    with a.out.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

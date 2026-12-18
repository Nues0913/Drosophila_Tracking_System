"""Verify a bound on the attainable speed contrast at two fixed input currents.

The ten DN rates are free. One weight matrix, chosen anywhere in the supplied
intervals, is used at both equilibria. This has no implication for a time-varying
trajectory, changed upstream synapses or the full task. No optimizer, policy
or GPU is needed. After input validation the proof uses integer arithmetic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

UNIT = 1 << 92


def ceildiv(n, d):
    if d <= 0:
        raise ValueError("positive divisor required")
    return -((-n) // d)


def lower(x):
    """Round the exact binary value down in units of 2**-92."""
    n, d = float(x).as_integer_ratio()
    return (n * UNIT) // d


def upper(x):
    return -lower(-x)


def negative_exp(x):
    """Contain exp(-x/UNIT) in fixed point for any nonnegative integer x."""
    if type(x) is not int or x < 0:
        raise ValueError("nonnegative integer required")
    # exp(-x) < 2^-92 when x >= 92. Avoid creating huge integers.
    if x >= 92 * UNIT:
        return 0, 1
    halves = max(0, x.bit_length() - 91)
    den = 1 << halves
    if x > den * (UNIT // 2):
        raise ArithmeticError("argument reduction failed")
    # Series for exp(t), 0 <= t <= 1/2. The tail after term 24 is
    # bounded by twice term 25, since successive ratios are below 1/2.
    a = b = p = q = UNIT
    for n in range(1, 25):
        d = den * UNIT * n
        p = (p * x) // d
        q = ceildiv(q * x, d)
        a += p
        b += q
    b += 2 * ceildiv(q * x, den * UNIT * 25)
    for _ in range(halves):
        a = (a * a) // UNIT
        b = ceildiv(b * b, UNIT)
    return (UNIT * UNIT) // b, ceildiv(UNIT * UNIT, a)


def activation(point):
    """Return (rate lower, rate upper, slope lower, slope upper) at a dyadic."""
    # softplus(10v)/10 = max(v,0) + log(1+exp(-10|v|))/10.
    # Write log(1+z) = 2 atanh(z/(2+z)), with 0 <= z/(2+z) <= 1/3.
    a, b = negative_exp(10 * abs(point))
    t = (UNIT * a) // (2 * UNIT + a)
    u = ceildiv(UNIT * b, 2 * UNIT + b)
    p = t
    q = u
    lo = hi = 0
    for n in range(1, 56, 2):
        lo += (2 * p) // n
        hi += ceildiv(2 * q, n)
        p = (p * t * t) // (UNIT * UNIT)
        q = ceildiv(q * u * u, UNIT * UNIT)
    # Twice the remaining odd powers sum to at most 9/4 times the
    # first omitted power. Omitting the denominators only increases it.
    hi += 3 * q
    left = (UNIT * UNIT) // (UNIT + b)
    right = ceildiv(UNIT * UNIT, UNIT + a)
    if point < 0:
        left, right = UNIT - right, UNIT - left
    return max(point, 0) + lo // 10, max(point, 0) + ceildiv(hi, 10), left, right


def product(a, b, c, d):
    values = (a * c, a * d, b * c, b * d)
    return min(values), max(values)


def array(data, name, shape, integer=False):
    x = np.asarray(data[name])
    valid_type = x.dtype.kind in "iu" if integer else x.dtype == np.float64
    if x.shape != shape or not valid_type or not np.isfinite(x).all():
        raise ValueError(f"invalid {name}")
    return x


def read_inputs(a, p):
    u = np.asarray(a["current"])
    if u.ndim != 2 or 0 in u.shape:
        raise ValueError("expected nonempty currents")
    rows, n = u.shape
    m = np.size(a["low"])
    d = np.size(a["cells"])
    if not 0 < d <= n or m == 0:
        raise ValueError("invalid system dimensions")
    ids = array(p, "ids", (2,), True).tolist()
    if ids[0] == ids[1] or min(ids) < 0 or max(ids) >= rows:
        raise ValueError("two distinct input rows required")
    cells = array(a, "cells", (d,), True).tolist()
    if min(cells) < 0 or max(cells) >= n or len(set(cells)) != d:
        raise ValueError("invalid readout cells")
    scale = array(a, "scale", (d,))
    coeff = array(a, "B", (d, 2))
    if not (scale > 0).all():
        raise ValueError("nonpositive rate scale")
    pre = array(a, "pre", (m,), True)
    post = array(a, "post", (m,), True)
    if min(pre.min(), post.min()) < 0 or max(pre.max(), post.max()) >= n:
        raise ValueError("edge outside graph")
    low = array(a, "low", (m,))
    high = array(a, "high", (m,))
    old = array(a, "old", (m,))
    if np.any(low > old) or np.any(old > high):
        raise ValueError("reference outside edge box")
    u = array(a, "current", (rows, n))
    req = array(a, "request", (rows, 2))
    if np.any(req[:, 0] <= 0.0) or np.any(req[:, 0] >= 0.5):
        raise ValueError("speed outside actuator range")
    pos = array(p, "positive", (n,))
    vl = array(p, "voltage_lower", (n,))
    vh = array(p, "voltage_upper", (n,))
    dl = array(p, "dual_lower", (n,))
    dh = array(p, "dual_upper", (n,))
    if np.any(vl > vh) or np.any(dl > dh) or np.any(pos <= 0.0):
        raise ValueError("invalid witness interval")
    return n, ids, cells, scale, coeff, pre, post, low, high, u, req, pos, vl, vh, dl, dh


def verify(system, proof):
    n, ids, cells, scale, B, pre, post, low, high, u, request, pos, vl, vh, dl, dh = read_inputs(
        system, proof
    )
    z = [lower(v) for v in pos]
    if min(z) <= 0:
        raise ValueError("positive direction too small")
    a, b = [lower(v) for v in vl], [upper(v) for v in vh]
    x, y = [lower(v) for v in dl], [upper(v) for v in dh]
    left = []
    right = []
    dmin = []
    dmax = []
    for i in range(n):
        lower_term, _, d, _ = activation(a[i])
        _, h, _, e = activation(b[i])
        left.append(lower_term)
        right.append(h)
        dmin.append(d)
        dmax.append(e)
    r0, r1 = ids
    # Enclose all real affine systems in the given edge box, even ones
    # that would violate the shared-gain constraint. Column j is presynaptic.
    f = [min(lower(s), lower(t)) * UNIT for s, t in zip(u[r0], u[r1], strict=True)]
    g = [max(upper(s), upper(t)) * UNIT for s, t in zip(u[r0], u[r1], strict=True)]
    h = [0] * n
    k = [0] * n
    drain = [0] * n
    for row, j in enumerate(cells):
        beta = Fraction(float(B[row, 0])) / Fraction(float(scale[row]))
        h[j] = (beta.numerator * UNIT**2) // beta.denominator
        k[j] = ceildiv(beta.numerator * UNIT**2, beta.denominator)
    for i, j, s, t in zip(post.tolist(), pre.tolist(), low, high, strict=True):
        w0, w1 = lower(s), upper(t)
        drain[j] += max(abs(w0), abs(w1)) * z[i]
        lower_term, upper_term = product(w0, w1, left[j], right[j])
        f[i] += lower_term
        g[i] += upper_term
        lower_term, upper_term = product(w0, w1, x[i], y[i])
        h[j] += lower_term
        k[j] += upper_term
    # Every term below is a product of integers. Never round a residual
    # to nearest or accept a tolerance instead of the indicated inequality.
    for j in range(n):
        if drain[j] >= z[j] * UNIT:
            raise ValueError("weighted contraction failed")
        if f[j] < a[j] * UNIT or g[j] > b[j] * UNIT:
            raise ValueError("voltage interval not invariant")
        lower_image, upper_image = product(dmin[j], dmax[j], h[j], k[j])
        if lower_image < x[j] * UNIT**2 or upper_image > y[j] * UNIT**2:
            raise ValueError("adjoint interval not invariant")
    low_total = high_total = 0
    for i in range(n):
        lower_term = lower(u[r0, i]) - upper(u[r1, i])
        upper_term = upper(u[r0, i]) - lower(u[r1, i])
        ll, rr = product(x[i], y[i], lower_term, upper_term)
        low_total += ll
        high_total += rr
    lo = Fraction(low_total, UNIT**2)
    hi = Fraction(high_total, UNIT**2)
    # The fixed speed readout is 0.5 logistic(.) with derivative at most 1/8.
    needed = Fraction(float(request[r0, 0])) - Fraction(float(request[r1, 0]))
    if needed <= 0:
        raise ValueError("the first requested speed must be larger")
    cap = max(Fraction(), hi) / 8
    gap = max(Fraction(), needed - cap) / 2
    return dict(
        rows=ids,
        neurons=n,
        edges=len(pre),
        speed_contrast=str(needed),
        latent_lower=str(lo),
        latent_upper=str(hi),
        speed_upper=str(cap),
        minimum_worst_error=str(gap),
        separated=bool(gap),
        fraction_bits=UNIT.bit_length() - 1,
    )


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(system, checksum, proof):
    if sha256(system) != checksum:
        raise ValueError("system checksum mismatch")
    with np.load(system, allow_pickle=False) as s, np.load(proof, allow_pickle=False) as p:
        result = verify(s, p)
    return dict(**result, source=checksum, witness=sha256(proof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--proof", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.system, args.sha256, args.proof)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
    for key in ("speed_contrast", "speed_upper", "minimum_worst_error"):
        print(key, float(Fraction(result[key])))

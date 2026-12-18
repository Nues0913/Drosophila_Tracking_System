"""Bounds for fitting prescribed steady DN potentials with fixed gain ranges.

This module only checks a finite set of linear equalities saved by a training
pilot. It cannot bound the best policy, recurrent memory or episode success.
Verification uses exact rational values of the stored binary64 coefficients,
both witness vectors, and all box bounds. It needs no solver or model weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

# DN order from the fixed seed-1 entry. Keep left and right in the same subproblem.
PAIRS = {"DNa01": (3, 4), "DNa02": (9, 2), "DNa03": (8, 6), "DNb05": (1, 0), "DNp09": (5, 7)}


def digest(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def inputs(matrix, target, lower, upper):
    a, b, lo, hi = (np.asarray(x) for x in (matrix, target, lower, upper))
    if (
        a.ndim != 2
        or 0 in a.shape
        or b.shape != (a.shape[0],)
        or lo.shape != hi.shape
        or lo.shape != (a.shape[1],)
        or not all(x.dtype == np.float64 and np.isfinite(x).all() for x in (a, b, lo, hi))
        or np.any(lo > hi)
    ):
        raise ValueError("invalid bounded system")
    return a, b, lo, hi


def bounds(matrix, target, lower, upper, point, witness):
    """Enclose min ||b-Aq||_infinity without trusting floating-point arithmetic.

    For nonzero w the lower bound is max(0, w b - h_box(A' w)) / ||w||_1.
    A feasible point gives an upper bound by evaluating the actual residual.
    """
    a, b, lo, hi = inputs(matrix, target, lower, upper)
    q, w = (np.asarray(x) for x in (point, witness))
    if (
        q.shape != lo.shape
        or w.shape != b.shape
        or not all(x.dtype == np.float64 and np.isfinite(x).all() for x in (q, w))
        or np.any(q < lo)
        or np.any(q > hi)
    ):
        raise ValueError("invalid certificate")

    def rational(x):
        return [Fraction(float(i)) for i in x]

    x, z = rational(q), rational(w)
    left, right = rational(lo), rational(hi)
    norm = sum(map(abs, z), Fraction())
    coef = [Fraction() for _ in x]
    dot = Fraction()
    maximum = Fraction()
    for row, v, t in zip(a, rational(b), z, strict=True):
        diff = v
        dot += t * v
        for j in np.flatnonzero(row):
            c = Fraction(float(row[j]))
            if x[j]:
                diff -= c * x[j]
            if t:
                coef[j] += c * t
        maximum = max(maximum, abs(diff))
    support = sum(
        (
            max(coeff * low, coeff * high)
            for coeff, low, high in zip(coef, left, right, strict=True)
        ),
        Fraction(),
    )
    minimum = max(Fraction(), (dot - support) / norm) if norm else Fraction()
    if minimum > maximum:
        raise ArithmeticError("contradictory bounds")
    return minimum, maximum


def propose(matrix, target, lower, upper):
    """Use an LP only to suggest a feasible box point and a separating vector."""
    from scipy.optimize import linprog

    a, b, lo, hi = inputs(matrix, target, lower, upper)
    n, m = a.shape
    scale = 1 / max(1.0e-7, float(np.max(np.abs(b))))
    t = np.vstack([a, -a]) * scale
    opt = linprog(
        np.r_[np.zeros(m), 1.0],
        A_ub=np.c_[t, -np.ones(2 * n)],
        b_ub=np.r_[b, -b] * scale,
        bounds=[*zip(lo, hi, strict=True), (0.0, None)],
        method="highs",
        options={"primal_feasibility_tolerance": 1.0e-8, "dual_feasibility_tolerance": 1.0e-8},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    dual = opt.ineqlin.marginals
    return np.clip(opt.x[:-1], lo, hi), dual[:n] - dual[n:]


def blocks(C, b, lo, hi):
    """Partition by destination without allowing shared labels to be fit twice."""
    if (
        C.shape != (360, 10, 415)
        or b.shape != (360, 10)
        or lo.shape != (415,)
        or hi.shape != lo.shape
    ):
        raise ValueError("unexpected collection dimensions")
    used = np.zeros(len(lo), dtype=bool)
    for name, pair in PAIRS.items():
        local = C[:, pair].reshape(-1, C.shape[-1])
        keep = (local != 0).any(0)
        if not keep.any() or used[keep].any():
            raise ValueError("absent or cross-pair labels")
        used |= keep
        yield name, inputs(local[:, keep], b[:, pair].ravel(), lo[keep], hi[keep])
    if not used.all():
        raise ValueError("unaccounted columns")


def read(path):
    with np.load(path, allow_pickle=False) as d:
        return {name: d[name] for name in ("C", "raw", "lo", "hi")}


def directions(system):
    result = {}
    for name, data in blocks(*system):
        q, w = propose(*data)
        result[name + "_point"] = q
        result[name + "_dual"] = w
    return result


def verify(system, witness):
    if set(witness) != {k + t for k in PAIRS for t in ("_point", "_dual")}:
        raise ValueError("incomplete witnesses")
    result = {}
    for name, data in blocks(*system):
        q, w = witness[name + "_point"], witness[name + "_dual"]
        lower, upper = bounds(*data, q, w)
        result[name] = dict(
            size=list(data[0].shape),
            lower=str(lower),
            upper=str(upper),
            lower_floor=max(0.0, math.nextafter(float(lower), -math.inf)),
            upper_ceiling=math.nextafter(float(upper), math.inf) if upper else 0.0,
            positive=bool(lower),
        )
    return result


def verify_null(matrix, target, rows, integers, primal):
    """Check a left null vector over Q and a primal bound with unrestricted gains.

    Every binary64 coefficient defines an exact dyadic rational. A witness
    defines a lower bound even for real-valued gains of arbitrarily large size.
    The upper bound only concerns the relaxed problem.
    """
    a, b, q = (np.asarray(x) for x in (matrix, target, primal))
    inputs(a, b, q, q)
    if (
        type(rows) is not list
        or not rows
        or type(integers) is not list
        or len(rows) != len(integers)
        or not all(type(i) is int and 0 <= i < len(b) for i in rows)
        or len(set(rows)) != len(rows)
        or not all(type(i) is str and i == str(int(i)) and int(i) != 0 for i in integers)
    ):
        raise ValueError("invalid sparse integer witness")
    z = list(map(int, integers))
    for column in a[rows].T:
        if sum(Fraction(float(c)) * t for c, t in zip(column, z, strict=True)):
            raise ValueError("not an exact left null vector")
    dot = sum(Fraction(float(b[i])) * t for i, t in zip(rows, z, strict=True))
    if dot <= 0:
        raise ValueError("not a positive separation")
    lo = dot / sum(map(abs, z))
    _, hi = bounds(a, b, q, q, q, np.zeros_like(b))
    if lo > hi:
        raise ArithmeticError("contradictory null bounds")
    return lo, hi


def unrestricted(system, checksum, path):
    evidence = json.loads(path.read_text(encoding="utf-8"))
    if (
        type(evidence) is not dict
        or set(evidence) != {"pair", "system", "rows", "integers", "primal", "lower", "upper"}
        or evidence["system"] != checksum
    ):
        raise ValueError("invalid unrestricted record")
    pair = evidence["pair"]
    if type(pair) is not str or pair not in PAIRS:
        raise ValueError("unknown DN pair")
    a, b, _, _ = dict(blocks(*system))[pair]
    lo, hi = verify_null(a, b, evidence["rows"], evidence["integers"], evidence["primal"])
    if (evidence["lower"], evidence["upper"]) != (str(lo), str(hi)):
        raise ValueError("null witness output mismatch")
    return dict(
        proof=digest(path),
        pair=pair,
        size=list(a.shape),
        support=len(evidence["rows"]),
        lower=str(lo),
        upper=str(hi),
        lower_floor=max(0.0, math.nextafter(float(lo), -math.inf)),
        upper_ceiling=math.nextafter(float(hi), math.inf),
    )


def run(path, checksum, proof, suggest, free=()):
    if digest(path) != checksum:
        raise ValueError("system checksum mismatch")
    x = read(path)
    system = x["C"], x["raw"], x["lo"], x["hi"]
    if suggest:
        proposed = directions(system)
        with proof.open("xb") as f:
            np.savez_compressed(f, **proposed)
    with np.load(proof, allow_pickle=False) as stored:
        records = verify(system, stored)
    for name, z in records.items():
        print(name, z["size"], z["lower_floor"], z["upper_ceiling"], flush=True)
    result = {"system": checksum, "proof": digest(proof), "pairs": records}
    if free:
        reports = {}
        for file in free:
            item = unrestricted(system, checksum, file)
            pair = item["pair"]
            if pair in reports:
                raise ValueError("duplicate unrestricted witness")
            if Fraction(item["lower"]) > Fraction(records[pair]["upper"]):
                raise ArithmeticError("inconsistent certificates")
            print(
                "relaxed",
                pair,
                item["support"],
                item["lower_floor"],
                item["upper_ceiling"],
                flush=True,
            )
            reports[pair] = item
        result["unrestricted"] = reports
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suggest", action="store_true")
    parser.add_argument(
        "--free",
        action="append",
        type=Path,
        default=[],
        help="also verify an integer witness in JSON",
    )
    args = parser.parse_args()
    output = run(args.system, args.sha256, args.proof, args.suggest, args.free)
    with args.out.open("x", encoding="utf-8") as h:
        json.dump(output, h, indent=2, sort_keys=True, allow_nan=False)
        h.write("\n")

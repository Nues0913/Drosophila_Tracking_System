"""Verify support limits for the fixed offline steering Jacobian.

This program consumes *only* the sealed finite matrices, aggregate bounds
and witnesses for an offline question. It cannot create or load a controller.
Numbers read from the archives are treated as exact dyadic rationals.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

SEALED = {
    "guard-space": "916045661f8db416a010976aeee0ac81116140f11aac51cacb245e1a0714f939",
    "steer-coordinate-proof": "e3a585698915b3b049edc28b8e1075627fbfc80b12fdf9f99868b502067146d0",
    "limits-single": "e68050c68122b00ea37f312eeedff3ec8e4527a9f94bf06a97c50861a74e01a9",
    "limits-sets-margin": "e2d3c27e7d1378cc3702f68db591c03d0f429260993d9a3ef80fa6ce189d709d",
    "limits-sets-sign": "29fdcb0e8091decd737b2c0f35dc932d56df6bc8a32724b1ab377899f954f0b0",
}
BITS = 192
S = 1 << BITS


def require(ok, why):
    if not ok:
        raise ValueError(why)


def load(path, sig):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == sig, "archive differs")
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        require(len(f.files) == len(set(f.files)), "duplicate field")
        return {k: f[k] for k in f.files}


def scaled(x):
    """Lift a binary64 array to Python integers. Reject unsupported values."""
    require(
        isinstance(x, np.ndarray)
        and x.dtype == np.float64
        and 0 < x.size
        and np.isfinite(x).all()
        and np.max(abs(x)) <= 1.0e9,
        "bad real data",
    )
    a = np.ldexp(x, BITS)
    require(np.array_equal(a, np.trunc(a)), "inexact dyadic conversion")
    v = np.frompyfunc(int, 1, 1)(a)
    require(v.dtype == object and type(v.flat[0]) is int, "arbitrary precision required")
    return v


def ceilnorm(v):
    value = sum(u * u for u in v)
    require(type(value) is int, "integer norm")
    root = math.isqrt(value)
    return root + int(root**2 < value)


def radius(v, lo, hi, rows, q):
    """Bound ||w||_inf whenever lo <= v w <= hi. All reals scaled by S."""
    m, n = v.shape
    require(
        q.shape == (n, n)
        and rows.shape == (n,)
        and rows.dtype == np.int64
        and len(set(rows)) == n
        and np.min(rows) >= 0
        and np.max(rows) < m,
        "coordinate witness",
    )
    error = S**2 * np.eye(n, dtype=object) - q @ v[rows]
    remainder = max(abs(error).sum(axis=1))
    require(remainder < S**2, "singular coordinate bound")
    extent = max(abs(q) @ np.maximum(-lo[rows], hi[rows]))
    require(type(remainder) is int and type(extent) is int, "integer product")
    return Fraction(extent, S**2 - remainder)


def admit(values, plume, margin):
    """Count the signed responses at a feasible point, without rounding."""
    require(len(values) == len(plume), "group length")
    use = [
        i
        for i, v in enumerate(values)
        if v > 0 and (not margin or v >= Fraction(6 if plume[i] else 3, 100))
    ]
    n = sum(int(plume[i]) for i in use)
    return dict(
        rows=use, plume=n, lost=len(use) - n, ten=len(use) >= 10 and n >= 6 and len(use) - n >= 2
    )


@dataclass
class LinearResponse:
    a: np.ndarray
    b: np.ndarray
    v: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    u: np.ndarray
    groups: list
    f: np.ndarray
    baseline: np.ndarray
    bound: Fraction

    @classmethod
    def build(cls, d, proof):
        require(
            set(d) == {"A", "b", "V", "lo", "hi", "U", "groups", "F", "baseline", "odor", "ids"}
            and set(proof) == {"ids", "test"},
            "system fields",
        )
        v = scaled(d["V"])
        m, n = v.shape
        t = d["groups"]
        p = d["odor"]
        require(
            t.ndim == 1
            and t.dtype == np.int64
            and len(t) >= 2
            and t[0] == 0
            and np.all(np.diff(t) > 0)
            and t[-1] == len(d["U"]),
            "invalid groups",
        )
        require(
            p.ndim == 1
            and p.dtype == np.bool_
            and d["ids"].shape == p.shape
            and d["ids"].dtype == np.int64
            and np.all(np.diff(d["ids"]) > 0),
            "window labels",
        )
        z = {k: scaled(d[k]) for k in ("A", "b", "lo", "hi", "U", "F", "baseline")}
        require(
            z["lo"].shape == z["hi"].shape == (m,)
            and np.all(z["lo"] <= 0)
            and np.all(z["hi"] >= 0),
            "box",
        )
        require(
            z["A"].shape == (len(z["b"]), n)
            and z["b"].ndim == 1
            and np.all(z["b"] >= 0)
            and z["U"].shape == (int(t[-1]), n),
            "constraint dimensions",
        )
        require(
            z["F"].shape == (len(p), n)
            and z["baseline"].shape == p.shape
            and np.all(z["baseline"] <= 0),
            "target data",
        )
        bound = radius(v, z["lo"], z["hi"], proof["ids"], scaled(proof["test"]))
        blocks = [slice(i, j) for i, j in zip(t[:-1], t[1:], strict=True)]
        return cls(
            z["A"], z["b"], v, z["lo"], z["hi"], z["U"], blocks, z["F"], z["baseline"], bound
        )

    def feasible(self, x):
        require(x.shape == (self.v.shape[1],), "point dimensions")
        y = self.v @ x
        require(
            np.all(self.a @ x <= self.b * S)
            and np.all(y >= self.lo * S)
            and np.all(y <= self.hi * S),
            "invalid linear witness",
        )
        z = self.u @ x
        require(all(sum(v * v for v in z[j]) <= S**4 for j in self.groups), "invalid norm witness")
        return [Fraction(v, S**2) for v in (self.f @ x + self.baseline * S)]

    def upper(self, coeff, dual, box, cone):
        """Upper bound on the weighted mean of the signed responses."""
        require(
            coeff.shape == self.baseline.shape
            and dual.shape == self.b.shape
            and box.shape == self.lo.shape
            and cone.shape == (len(self.u),),
            "dual dimensions",
        )
        require(min(coeff) >= 0 and sum(coeff) > 0 and min(dual) >= 0, "dual signs")
        r = coeff @ self.f - dual @ self.a - box @ self.v - cone @ self.u
        total = (
            coeff @ self.baseline + dual @ self.b + sum(np.maximum(self.hi * box, self.lo * box))
        )
        total += sum(ceilnorm(cone[j]) for j in self.groups) * S
        return (total + self.bound * sum(abs(r))) / (sum(coeff) * S)


def sweep(system, d, p, margin):
    require(set(d) == {"point", "coeff", "dual", "box", "cone"}, "missing witness field")
    n = len(d["point"])
    require(n > 0 and all(t.ndim == 2 and len(t) == n for t in d.values()), "inconsistent evidence")
    result = []
    for i in range(n):
        vals = {k: scaled(v[i]) for k, v in d.items()}
        point = vals.pop("point")
        coeff = vals["coeff"]
        upper = system.upper(**vals)
        observed = system.feasible(point)
        total = sum(coeff)
        lower = sum(a * b for a, b in zip(coeff, observed, strict=True)) / total
        require(lower <= upper, "unverified upper bound")
        threshold = (
            Fraction(sum(a * (6 if b else 3) for a, b in zip(coeff, p, strict=True)), 100 * total)
            if margin
            else Fraction(0)
        )
        use = admit(observed, p, margin)
        rows = [j for j, a in enumerate(coeff) if a > 0]
        result.append(
            dict(
                rows=rows,
                weighted_upper=float(upper),
                weighted_lower=float(lower),
                gap=float(upper - threshold),
                excluded=bool(upper < threshold if margin else upper <= 0),
                hit=use,
                minimum=float(min(observed[j] for j in rows)),
                gap_exact=str(upper - threshold),
            )
        )
    return result


def classify(available, p, cuts, attained):
    """Enumerate every ten-window subset consistent with the group quotas."""
    require(
        len(available) == len(set(available)) and all(0 <= i < len(p) for i in available),
        "available windows",
    )
    plume = [i for i in available if p[i]]
    absent = [i for i in available if not p[i]]
    planned = sum(math.comb(len(plume), k) * math.comb(len(absent), 10 - k) for k in range(6, 9))
    require(planned <= 1000000, "search space larger than registered")
    require(all(a and all(0 <= i < len(p) for i in a) for a in cuts), "cut rows")
    masks = [sum(1 << i for i in set(a)) for a in cuts]
    covered = 0
    for k in range(6, 9):
        latter = [sum(1 << i for i in b) for b in itertools.combinations(absent, 10 - k)]
        for a in itertools.combinations(plume, k):
            lead = sum(1 << i for i in a)
            for b in latter:
                target = lead | b
                covered += int(any((m & target) == m for m in masks))
    require(covered <= planned and not (attained and covered == planned), "contradictory evidence")
    decision = "feasible" if attained else "impossible" if covered == planned else "undecided"
    return dict(
        available=available,
        plume=len(plume),
        lost=len(absent),
        combinations=planned,
        covered=covered,
        decision=decision,
    )


def evaluate(root):
    raw = {name: load(root / (name + ".npz"), sig) for name, sig in SEALED.items()}
    m = raw["guard-space"]
    kin = LinearResponse.build(m, raw["steer-coordinate-proof"])
    p = m["odor"].tolist()
    require(len(p) == 36 and sum(p) == 25 and kin.f.shape == (36, 71), "unexpected training system")
    single = sweep(kin, raw["limits-single"], p, False)
    require(
        [row["rows"] for row in single] == [[k] for k in range(len(p))],
        "expected all individual bounds",
    )
    out = {
        "source": SEALED,
        "radius": str(kin.bound),
        "windows": m["ids"].tolist(),
        "plume": p,
        "individual": single,
    }
    for label in ("margin", "sign"):
        margin = label == "margin"
        singles = sweep(kin, raw["limits-single"], p, True) if margin else single
        answers = sweep(kin, raw["limits-sets-" + label], p, margin)
        possible = [i for i, r in enumerate(singles) if not r["excluded"]]
        cuts = [r["rows"] for r in answers if r["excluded"]]
        examples = [r["hit"] for r in answers + singles if r["hit"]["ten"]]
        out[label] = dict(
            classify(possible, p, cuts, bool(examples)), examples=examples, sets=answers
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.raw)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, indent=1, sort_keys=True)
    for k in ("margin", "sign"):
        r = result[k]
        print(k, r["decision"], r["combinations"], r["covered"], len(r["examples"]))


if __name__ == "__main__":
    main()

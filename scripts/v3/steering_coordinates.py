"""Independent arithmetic for specific full-coordinate steering feasibility tests.

Use physical units throughout and consume sealed numerical directions.
Rounding any derivative towards zero is charged against every feasibility claim.
No policy libraries or numerical optimizers are imported.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from scripts.v3.steering_limit import BITS, S, load, require, scaled

SOURCE = {
    "full-problem": "894d817476a215b20687c63d8d15460e8ee1bda302a6adab0746004ef52ae323",
    "full-cases": "ab48fe06371b697a86a3785db29ce20f7443e95659eac96179acb0148355301e",
}
SUBSETS = ((192, 201), (201, 234), (234, 277), (192, 197, 221, 234, 277, 283, 288, 304, 344, 348))


def ceiling(value):
    require(type(value) is int and value >= 0, "expected a nonnegative integer")
    r = math.isqrt(value)
    return r + int(r * r < value)


def interval_product(a, p, z):
    """Compute M p and z.T M and bound accumulated rounding componentwise.

    Factors p, z use units of 1/S and are exact. Derivatives use 1/S
    truncation error at worst. Both output arrays use units of 1/S^2.
    """
    rows, n = a.shape
    t = p.shape[0]
    require(
        a.dtype == np.float64 and p.shape == (t, n) and z.shape == (t, rows) and t > 0,
        "product dimensions",
    )
    require(np.isfinite(a).all() and np.max(abs(a)) < 1.0e9, "bad matrix")
    y = np.zeros((t, rows), dtype=object)
    v = np.zeros((t, n), dtype=object)
    for i in range(0, rows, 16):
        sl = slice(i, i + 16)
        block = np.frompyfunc(int, 1, 1)(np.ldexp(a[sl], BITS))
        y[:, sl] = p @ block.T
        v += z[:, sl] @ block
    require(type(y[0, 0]) is int and type(v[0, 0]) is int, "integer arithmetic")
    return y, v, np.sum(abs(p), axis=1), np.sum(abs(z), axis=1)


def ranges(d, goal):
    """Intervals for angular commands and four additional latent differences."""
    floor = {}
    ceiling_bound = {}
    for k in d["aux"]:
        floor[int(k)] = F(d["extraL"][k])
        ceiling_bound[int(k)] = F(d["extraH"][k])
    used = set()
    fields = zip(d["target"], d["windows"], d["side"], d["base"], d["odor"], strict=True)
    for k, idx, side, prior, odor in fields:
        k = int(k)
        require(k not in floor and side in (1.0, -1.0), "reused or invalid steering row")
        b = F(prior)
        limit = F(-3, 2)
        if b > 0:
            limit = b / 2
        if idx in goal:
            require(b <= 0 and int(idx) not in used, "wrong target")
            used.add(int(idx))
            limit = F(6 if odor else 3, 100)
        if side > 0:
            floor[k], ceiling_bound[k] = limit - b, F(3, 2) - b
        else:
            floor[k], ceiling_bound[k] = b - F(3, 2), b - limit
    require(used == set(goal) and len(used) == len(goal), "missing targets")
    return floor, ceiling_bound


def groups(d):
    offsets = d["offset"]
    require(
        offsets[0] == 0 and offsets[-1] == len(d["nrow"]) and np.all(np.diff(offsets) > 0),
        "group shape",
    )
    seq = []
    for start, end, r, m in zip(offsets[:-1], offsets[1:], d["radius"], d["mean"], strict=True):
        ii = d["nrow"][start:end]
        require(r > 0 and (m == -1 or m >= 0), "invalid protection")
        seq.append((ii, F(r), None if m == -1 else F(m)))
    return seq


def cone_score(neg, mu, r, m):
    # Columns are exact integers at scale S. Shifting by mu costs the
    # absolute mean bound, leaving a Euclidean norm with outward rounding.
    require(m is not None or mu == 0, "unprotected mean")
    n = len(neg)
    nrm = ceiling(n * sum((x - mu) ** 2 for x in neg))
    return r * F(nrm, S) + (F(0) if m is None else n * m * F(abs(mu), S))


def compare(d, w, goal, p, z, mu, y, v, pe, ze):
    floor, ceiling_bound = ranges(d, goal)
    G = groups(d)
    require(
        sorted(list(floor) + [int(i) for ii, _, _ in G for i in ii]) == list(range(len(z))),
        "incomplete partition",
    )
    require(len(mu) == len(G), "missing separating means")
    inside = bool(np.all(p >= w["lo"]) and np.all(p <= w["hi"]))
    lower = F(0)
    for k in floor:
        inside = (
            inside and F(y[k] - pe, S * S) >= floor[k] and F(y[k] + pe, S * S) <= ceiling_bound[k]
        )
        lower += min(F(z[k], S) * floor[k], F(z[k], S) * ceiling_bound[k])
    for (ii, r, m), shift in zip(G, mu, strict=True):
        n = len(ii)
        inside = inside and sum((abs(t) + pe) ** 2 for t in y[ii]) <= n * (S * S * r) ** 2
        if m is not None:
            inside = inside and abs(sum(y[ii])) + n * pe <= n * S * S * m
        lower -= cone_score(-z[ii], shift, r, m)
    top = sum(np.maximum(w["lo"] * v, w["hi"] * v))
    pad = ze * sum(np.maximum(-w["lo"], w["hi"]))
    upper = F(top + pad, S**3)
    gap = lower - upper
    require(not (inside and gap > 0), "inconsistent point and separation")
    kind = "point" if inside else "separation" if gap > 0 else "undetermined"
    return dict(
        windows=list(goal),
        result=kind,
        inside=bool(inside),
        response_min=float(lower),
        box_max=float(upper),
        gap=float(gap),
        exact=str(gap),
    )


INDIVIDUAL = "2ca8c1ad224d67ddd6ea06c8aef3fd4291eebe696cd43784c33cc3f6d5d36215"


JOINT = "033332759951ceb45cd3e9b18a642a4f2f41aaf75371b7708a04c756be94b898"
REPLACEMENT = (197, 221, 277, 283, 288, 304, 338, 340, 344, 348)


def composition(windows, odor, prior, subset):
    require(len(subset) == len(set(subset)) == 10, "ten distinct windows")
    selected = np.isin(windows, subset)
    require(
        selected.sum() == 10 and np.all(prior[selected] <= 0.0), "target originally on wrong side"
    )
    plume = int(np.sum(odor[selected]))
    require(6 <= plume <= 8, "ten-window composition")
    return {"plume": plume, "loss": 10 - plume}


def verify(root, which="specified"):
    require(which in ("specified", "individual", "joint"), "unsupported check")
    d = load(root / "full-problem.npz", SOURCE["full-problem"])
    if which == "specified":
        hashes = SOURCE
        proof = load(root / "full-cases.npz", SOURCE["full-cases"])
        roster = SUBSETS
    elif which == "joint":
        hashes = {"full-problem": SOURCE["full-problem"], "full-search": JOINT}
        proof = load(root / "full-search.npz", JOINT)
        roster = (REPLACEMENT,)
    else:
        hashes = {"full-problem": SOURCE["full-problem"], "full-individual": INDIVIDUAL}
        proof = load(root / "full-individual.npz", INDIVIDUAL)
        roster = tuple((int(i),) for i in d["windows"][d["base"] <= 0])
        require(len(roster) == len(set(roster)) == 36, "incomplete individual study")
    cases = check_block(d, proof, roster)
    out = dict(sources=hashes, cases=cases)
    if which == "joint":
        out["composition"] = composition(d["windows"], d["odor"], d["base"], REPLACEMENT)
        require(cases[0]["result"] == "point", "joint point rejected")
    if which == "individual":
        plume = set(d["windows"][d["odor"]].tolist())
        possible = [r["windows"][0] for r in cases if r["result"] == "point"]
        out["verified"] = dict(
            plume=sum(int(k in plume) for k in possible),
            loss=sum(int(k not in plume) for k in possible),
            unknown=sum(r["result"] == "undetermined" for r in cases),
        )
    return out


def check_block(d, proof, roster):
    require(
        set(proof) == {"primal", "normal", "centers"} and len(roster) > 0, "invalid witness bundle"
    )
    p = scaled(proof["primal"])
    z = scaled(proof["normal"])
    mu = scaled(proof["centers"])
    require(
        d["M"].shape == (814, 3581) and len(p) == len(roster) and mu.shape == (len(p), 12),
        "wrong dimensions",
    )
    w = {s: scaled(d[s]) for s in ["lo", "hi"]}
    require(
        w["lo"].shape == w["hi"].shape == (3581,) and max(w["lo"]) < 0.0 < min(w["hi"]),
        "invalid displacement",
    )
    y, v, pe, ze = interval_product(d["M"], p, z)
    cases = []
    for i, goal in enumerate(roster):
        result = compare(d, w, goal, p[i], z[i], mu[i], y[i], v[i], pe[i], ze[i])
        if goal == REPLACEMENT:
            value = {}
            minimum = None
            for k in goal:
                index = int(np.flatnonzero(d["windows"] == k).item())
                signed = F(d["base"][index]) + F(
                    int(d["side"][index]) * y[i, d["target"][index]] - pe[i], S * S
                )
                needed = F(6 if d["odor"][index] else 3, 100)
                minimum = signed - needed if minimum is None else min(minimum, signed - needed)
                value[str(k)] = dict(floor=float(signed), need=float(needed))
            require(minimum is not None and minimum >= 0, "turn margin")
            result.update(turns=value, smallest_slack=str(minimum))
        cases.append(result)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--question", choices=["specified", "individual", "joint"], default="specified"
    )
    args = parser.parse_args()
    result = verify(args.raw, args.question)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=1, sort_keys=True, allow_nan=False)
    for k in result["cases"]:
        print(k["windows"], k["result"], k["gap"])


if __name__ == "__main__":
    main()

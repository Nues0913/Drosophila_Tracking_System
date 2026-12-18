"""Independent interval verification of the twelve-pair velocity support.

All derivatives are archived D3 training responses. No network is loaded.
A normal to the protected output set supplies an upper bound over every
permitted displacement in the physical coordinate box. Feasible examples
are checked independently of those normals or the method used to find them.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from scripts.v3.steering_coordinates import SOURCE, cone_score, interval_product
from scripts.v3.steering_limit import S, load, require, scaled

PAIR = "d6ee00c742f1b7b0234254a13d9d01bb33f9babf96237652fd28912e0857d6f8"


def check_rows(h, k):
    require(h.shape == k.shape == (12,) and h.dtype == k.dtype == np.int64, "pair shape")
    ids = np.r_[h, k]
    require(
        len(set(ids)) == 24 and min(ids) >= 384 and max(ids) < 720 and not np.any(ids % 2),
        "pair assignment",
    )


def coefficient(h, k, d, target):
    """A numerator for 12 times the objective minus a dual response term."""
    check_rows(h, k)
    r = np.zeros(720, dtype=object)
    r[k] = 1000 * S
    r[h] = -1000 * S
    require(d.shape in ((0,), (384,), (756,)), "output dimension")
    count = min(720, len(d))
    r[:count] -= 12 * d[:count]
    if len(d) == 756:
        require(target.shape == (35,) and len(set(target)) == 35, "reserved positive signs")
        r[k] -= d[720]
        r[target] -= 12 * d[721:]
    return r


def box_upper(c, error, lo, hi):
    require(c.shape == lo.shape == hi.shape and max(lo) <= 0 and min(hi) >= 0 and error >= 0, "box")
    center = sum(np.maximum(c * hi, c * lo))
    radius = error * sum(np.maximum(-lo, hi))
    return F(center + radius, 12 * S**3)


def intervals(system, witness, mode):
    h = witness["high"]
    k = witness["low"]
    check_rows(h, k)
    rows = system["nrow"]
    off = system["offset"]
    cones = []
    segments = {}
    for i in range(8):
        j = rows[off[i] : off[i + 1]]
        require(np.all(j % 2 == i % 2) and len(j) > 0, "mismatched visible groups")
        speed = i % 2 == 0
        r = F(2 if speed else [20, 20, 25, 35][i // 2], 1000)
        cones.append((j, r, None if speed else F(1, 250)))
    require(
        sorted(np.concatenate([x[0] for x in cones]).tolist()) == list(range(384)),
        "incomplete protected rows",
    )
    if mode == "outer":
        return cones, segments
    require(mode == "paired", "unknown comparison")
    for i in (8, 10):
        j = np.setdiff1d(rows[off[i] : off[i + 1]], np.r_[h, k])
        cones.append((j, F(1, 500), None))
    cones.append((np.arange(385, 720, 2), F(35, 1000), F(4, 1000)))
    for j, s in zip(h, witness["requested"], strict=True):
        require(-0.040 < s < 0.0, "braking target")
        segments[int(j)] = (F(s), F(0))
    for j in k:
        segments[int(j)] = (F(-1, 1000), F(1, 1000))
    segments[720] = (F(-1, 2000), F(1, 2000))
    positive = system["base"] > 0.0
    for n, (a, v) in enumerate(
        zip(system["base"][positive], system["side"][positive], strict=True), 721
    ):
        b = F(a)
        require(0.0 < b < F(3, 2) and v in (-1.0, 1.0), "sign protection")
        segments[n] = (-b / 2, F(3, 2) - b) if v > 0 else (b - F(3, 2), b / 2)
    partition = list(segments) + [int(i) for rows, _, _ in cones for i in rows]
    require(sorted(partition) == list(range(756)), "invalid output partition")
    return cones, segments


def certify_cones(data, err, d, mu, cones):
    require(len(mu) == len(cones), "wrong shift count")
    value = F(0)
    for (rows, r, m), a in zip(cones, mu, strict=True):
        n = len(rows)
        r2 = sum((abs(x) + err) ** 2 for x in data[rows])
        require(r2 <= n * (S**2 * r) ** 2, "RMS overrun")
        if m is not None:
            require(abs(sum(data[rows])) + n * err <= n * S**2 * m, "mean overrun")
        value += cone_score(d[rows], a, r, m)
    return value


def certify_segments(data, err, d, seg, ctrl, k):
    val = F(0)
    for i, (a, b) in seg.items():
        if i == 720:
            nominal = F(sum(data[k]), 12 * S**2)
        elif i > 720:
            nominal = F(data[ctrl[i - 721]], S**2)
        else:
            nominal = F(data[i], S**2)
        pad = F(err, S**2)
        require(a <= nominal - pad and nominal + pad <= b, "interval overrun")
        w = F(d[i], S)
        val += max(a * w, b * w)
    return val


def verify(root):
    m = load(root / "full-problem.npz", SOURCE["full-problem"])
    w = load(root / "refined-limit.npz", PAIR)
    h = w["high"]
    k = w["low"]
    check_rows(h, k)
    keep = m["target"][m["base"] > 0.0]
    lower = scaled(m["lo"])
    upper = scaled(m["hi"])
    p, q, c = {}, {}, {}
    for mode in ["outer", "paired"]:
        p[mode] = scaled(w[mode + "_q"])
        q[mode] = scaled(w[mode + "_v"])
        c[mode] = scaled(w[mode + "_mu"])
        require(np.all(lower <= p[mode]) and np.all(upper >= p[mode]), "parameter bound")
    p["box"] = np.zeros_like(p["paired"])
    q["box"] = np.zeros(0, dtype=object)
    cases = ["box", "outer", "paired"]
    param = np.stack([p[a] for a in cases])
    D = np.stack([coefficient(h, k, q[a], keep) for a in cases])
    y, v, pe, ve = interval_product(m["M"][:720], param, D)
    results = {}
    for j, name in enumerate(cases):
        b = box_upper(v[j], ve[j], lower, upper)
        if name == "box":
            results[name] = dict(upper=float(b), exact=str(b))
            continue
        cones, segments = intervals(m, w, name)
        top = certify_cones(y[j], pe[j], q[name], c[name], cones)
        top += certify_segments(y[j], pe[j], q[name], segments, keep, k)
        hi = b + top
        diff = y[j, k] - y[j, h]
        lo = F(1000 * (sum(diff) - 24 * pe[j]), 12 * S**2)
        require(lo <= hi, "conflicting certificates")
        right = sum(int(val > 2 * pe[j]) for val in diff)
        results[name] = dict(
            upper=float(hi),
            lower=float(lo),
            exact=str(hi),
            min_good=right,
            enough=bool(lo >= 5 and right >= 8),
            below_five=bool(hi < 5),
        )
    # Dropping the extra Wind constraints enlarges the feasible set. The
    # outer certificate therefore also bounds the fully protected problem.
    bound = min(F(results[key]["exact"]) for key in cases)
    require(results["paired"]["lower"] <= float(bound), "inconsistent nested bounds")
    return dict(
        matrix=SOURCE["full-problem"],
        witness=PAIR,
        results=results,
        nested_upper=float(bound),
        complete_upper=str(bound),
        ruled_out=bool(bound < 5),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    findings = verify(args.raw)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(findings, f, indent=1, sort_keys=True, allow_nan=False)
    for key, row in findings["results"].items():
        print(key, row.get("lower"), row["upper"])


if __name__ == "__main__":
    main()

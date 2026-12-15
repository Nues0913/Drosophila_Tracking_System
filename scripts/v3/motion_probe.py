"""Offline, fixed-split diagnostics on archived traces. No estimator is saved or deployed."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from scripts.v3.motion_archive import PAST
from scripts.v3.step2_report import require

LABELS = ("outward", "separation")
DEADBAND = 0.03
MIN_BLOCKS = 12
REPS = 10_000
SEED = 20261215
BANDS = ("near", "middle", "far")
TOLERANCE = np.array([0.08, np.deg2rad(10.0), 0.25, 0.25])
DELTA = ("dn10", "speed4", "sum2", "odor_history", "dn_history", "speed")


def regions(d):
    require((d > 0).all() and (d <= 2).all(), "sample outside analysis range")
    return {
        "all": np.ones(len(d), bool),
        "near": d <= 0.65,
        "middle": (d > 0.65) & (d < 1.2),
        "far": d >= 1.2,
    }


def episode_weights(motion, seed):
    """One unit per represented trajectory and episode seed within this stratum."""
    _, ix, n = np.unique(
        np.stack((motion, seed), 1), axis=0, return_inverse=True, return_counts=True
    )
    return 1.0 / n[ix.ravel()]


def ridge(design, label, weight, test):
    """Training-only centering, scaling and penalization. Return predictions, not coefficients."""
    x, y, w, q = [np.asarray(z, float) for z in (design, label, weight, test)]
    require(
        x.ndim == q.ndim == y.ndim == 2
        and len(x) == len(y) == len(w) > 0
        and x.shape[1] == q.shape[1]
        and w.ndim == 1
        and (w > 0).all()
        and all(np.isfinite(z).all() for z in (x, y, w, q)),
        "invalid probe data",
    )
    w = w / w.sum()
    mu = w @ x
    std = np.sqrt(w @ ((x - mu) ** 2)).clip(1e-6)
    a = (x - mu) / std
    b = w @ y
    left = a.T * w
    gram = left @ a
    gram.flat[:: len(gram) + 1] += 0.01
    return (q - mu) / std @ np.linalg.solve(gram, left @ (y - b)) + b


def basic(data, motor):
    dn = data["dn"]
    idx = motor.speed_idx
    return dict(
        odor=data["odor"],
        odor_history=np.column_stack((data["odor"], data["odor_past"])),
        dn10=dn,
        speed4=dn[:, idx],
        sum2=motor.sums(dn),
        other6=np.delete(dn, idx, axis=1),
        dn_history=np.column_stack((dn, data["dn_past"])),
        speed=data["command"][:, None],
    )


def features(data, motor):
    """Keep geometry, time and ego covariates confined to explicitly conditional baselines."""
    f = basic(data, motor)
    ctx = np.column_stack(
        (data["odor"], data["d"], np.cos(data["b"]), np.sin(data["b"]), data["tick"])
    )
    for prefix, base in (("context", ctx), ("ego", np.column_stack((ctx, data["prior"])))):
        f[prefix] = base
        for name in DELTA:
            f[prefix + "+" + name] = np.column_stack((base, f[name]))
    return f


def predict(train, test, motor):
    require(not np.intersect1d(train["seed"], test["seed"]).size, "overlapping episode seeds")
    w = episode_weights(train["motion"], train["seed"])
    y = np.column_stack([train[k] for k in LABELS])
    query = features(test, motor)
    return {k: ridge(x, y, w, query[k]) for k, x in features(train, motor).items()}


@lru_cache(maxsize=4)
def draws(n):
    """Paired multinomial counts; a resampled block keeps both motions together."""
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=REPS).astype(float)


def group_totals(block, matrix):
    keys, idx = np.unique(block, return_inverse=True)
    grouped = np.zeros((len(keys), matrix.shape[1]))
    np.add.at(grouped, idx.ravel(), matrix)
    return grouped


def estimate(value, sim):
    if not np.isfinite(value):
        return {"value": None, "ci": None}
    ci = None
    if len(sim) == REPS and np.isfinite(sim).all():
        ci = np.quantile(sim, [0.025, 0.975]).tolist()
    return {"value": float(value), "ci": ci}


def paired_stats(block, columns):
    """One vote per pair, preserving the dependence of pairs with common seed blocks."""
    if not len(block):
        return {}
    x = np.column_stack([np.ones(len(block)), *columns.values()])
    require(np.isfinite(x).all(), "nonfinite pair")
    table = group_totals(block, x)
    totals = table.sum(0)
    sim = draws(len(table)) @ table if len(table) >= MIN_BLOCKS else table[:0]
    return {
        k: estimate(totals[i] / totals[0], sim[:, i] / sim[:, 0]) for i, k in enumerate(columns, 1)
    }


def r2_stats(data, mask, pred, target):
    n = int(mask.sum())
    key = LABELS[target]
    y = data[key][mask]
    blocks = data["block"][mask]
    weight = episode_weights(data["motion"][mask], data["seed"][mask])
    counts = dict(
        n=n,
        episodes=int(round(weight.sum())),
        blocks=len(np.unique(blocks)),
        positive=int((y >= DEADBAND).sum()),
        negative=int((y <= -DEADBAND).sum()),
    )
    if n == 0:
        return dict(**counts, r2={}, increment={})
    err = np.column_stack([(y - p[mask, target]) ** 2 for p in pred.values()])
    stats = np.column_stack([np.ones(n), y, y * y, err]) * weight[:, None]
    table = group_totals(blocks, stats)
    sampled = draws(len(table)) @ table if len(table) >= MIN_BLOCKS else table[:0]
    totals = np.vstack([table.sum(0), sampled])
    var = totals[:, 2] - totals[:, 1] ** 2 / totals[:, 0]
    scores = 1 - np.divide(
        totals[:, 3:],
        var[:, None],
        out=np.full_like(totals[:, 3:], np.nan),
        where=var[:, None] > 1e-14,
    )
    out = dict(zip(pred, scores.T, strict=True))
    increments = {k: v - out[k.split("+")[0]] for k, v in out.items() if "+" in k}
    return dict(
        **counts,
        r2={k: estimate(v[0], v[1:]) for k, v in out.items()},
        increment={k: estimate(v[0], v[1:]) for k, v in increments.items()},
    )


def match(data, mask, label):
    """Deterministic closest pair per adjacent-seed block and motion. No motor variable enters."""
    n = len(mask)
    geom = np.column_stack((data["d"], data["b"], data["odor"][:, :2]))
    order = np.lexsort((data["tick"], data["seed"]))
    require(n == len(geom) and label in LABELS, "unknown matching cohort")
    direction = data[label]
    detect = data["odor"][:, 2]
    pairs = []
    for motion in (0, 1):
        for block in np.unique(data["block"]):
            group = mask & (data["motion"] == motion) & (data["block"] == block)
            rows = order[group[order]]
            up = rows[direction[rows] >= DEADBAND]
            down = rows[direction[rows] <= -DEADBAND]
            if not len(up) or not len(down):
                continue
            a = up[:, None]
            ok = (data["seed"][a] != data["seed"][down]) | (
                abs(data["tick"][a] - data["tick"][down]) > max(PAST)
            )
            ok &= detect[a] == detect[down]
            dx = (geom[a] - geom[down]) / TOLERANCE
            ok &= (np.abs(dx) <= 1 + 1e-12).all(2)
            if ok.any():
                cost = np.where(ok, (dx**2).sum(2), np.inf)
                i, j = np.unravel_index(np.argmin(cost), cost.shape)
                pairs.append((up[i], down[j]))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def decompose(motor, up, down):
    """Two possible term-replacement orders for the existing nonlinear speed mapping."""
    a, b = (motor.sums(up) * motor.speed_w).T
    c, d = (motor.sums(down) * motor.speed_w).T

    def speed(x, y):
        return 0.5 / (1 + np.exp(-(x + y + motor.bias[0])))

    u0, u1, u2, u3 = speed(a, b), speed(a, d), speed(c, b), speed(c, d)
    p09 = ((u0 - u2) + (u1 - u3)) / 2
    b05 = ((u0 - u1) + (u2 - u3)) / 2
    np.testing.assert_allclose(p09 + b05, u0 - u3, atol=1e-14, rtol=0)
    return p09, b05


def concordance(diff):
    return ((diff > 0).astype(float) + (diff >= 0).astype(float)) * 0.5


def pair_measures(data, motor, pair, pred, target):
    if not len(pair):
        return dict(n=0, blocks=0, same_episode=0, effects={}, balance={}, rank={}), []
    up, down = pair.T
    block = data["block"][up]
    same = data["seed"][up] == data["seed"][down]

    def delta(x):
        return x[up] - x[down]

    p09, b05 = decompose(motor, data["dn"][up], data["dn"][down])
    cmd = delta(data["command"])
    np.testing.assert_allclose(p09 + b05, cmd, atol=4e-6, rtol=0)
    prior = delta(data["prior"][:, 0])
    changed = delta(data["applied"])
    diff = dict(
        speed=cmd * 1000,
        prior=prior * 1000,
        applied=changed * 1000,
        change=(cmd - prior) * 1000,
        p09=p09 * 1000,
        b05=b05 * 1000,
        outward=delta(data["outward"]) * 1000,
        separation=delta(data["separation"]) * 1000,
    )
    rank = {k: concordance(delta(v[:, target])) for k, v in pred.items()}
    rank["fixed"] = concordance(cmd)
    err = dict(
        distance_m=delta(data["d"]),
        bearing_deg=np.degrees(delta(data["b"])),
        odor_left=delta(data["odor"][:, 0]),
        odor_right=delta(data["odor"][:, 1]),
    )
    balance = {
        k: dict(mean=float(v.mean()), mae=float(np.mean(abs(v))), worst=float(np.max(abs(v))))
        for k, v in err.items()
    }
    effects = paired_stats(block, diff)
    order = paired_stats(block, rank)
    rows = []
    for i, (a, b) in enumerate(pair):
        rows.append(
            dict(
                motion=int(data["motion"][a]),
                block=int(block[i]),
                seed_pos=int(data["seed"][a]),
                tick_pos=int(data["tick"][a]),
                seed_neg=int(data["seed"][b]),
                tick_neg=int(data["tick"][b]),
                **{k: float(v[i]) for k, v in {**err, **diff}.items()},
                **{"rank_" + k: float(v[i]) for k, v in rank.items()},
            )
        )
    return dict(
        n=len(pair),
        blocks=len(np.unique(block)),
        same_episode=int(same.sum()),
        effects=effects,
        balance=balance,
        rank=order,
    ), rows


def summarize_closed(train, test, motor):
    pred = predict(train, test, motor)
    records = []
    stats = {}
    for j, label in enumerate(LABELS):
        by_distance = {}
        for band, mask in regions(test["d"]).items():
            report = r2_stats(test, mask, pred, j)
            if band != "all":
                pair = match(test, mask, label)
                report["matched"], rows = pair_measures(test, motor, pair, pred, j)
                records.extend([dict(label=label, band=band, **r) for r in rows])
            by_distance[band] = report
        stats[label] = by_distance
    return stats, records

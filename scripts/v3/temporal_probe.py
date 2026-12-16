"""Offline probes. Only scalar scores leave this process. No training target for an actor."""

import argparse
from pathlib import Path

import numpy as np
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import read, write_new
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import ARCHIVES, CANDIDATES

SEED = 20261216
REPS = 10_000
RIDGE = 0.1


def observations(raw, encoded):
    """Only current unadapted odor, wind and their validity. No scene identifiers."""
    ok = encoded[..., 8:10] > 0.5
    odor = np.where(ok[..., :1], raw.clip(0), 0)
    wind = np.where(ok[..., 1:], encoded[..., 4:6], 0)
    present = odor.max(-1) > 1e-3
    diff = np.where(present, (odor[..., 0] - odor[..., 1]) / odor.sum(-1).clip(1e-12), 0.0)
    strength = np.log1p(odor / 1e-3)
    return np.concatenate([strength, wind, ok, present[..., None], diff[..., None]], axis=-1)


def orderless(x):
    return np.column_stack([x[:, -1], x.mean(1), x.std(1)])


def ordered(x):
    """Fixed time contrasts plus antisymmetric, bilateral lead/lag components."""
    changes = [np.mean(v, 1) - x.mean(1) for v in np.array_split(x, 4, axis=1)]
    lr = x[:, :, :2] - x[:, :, :2].mean(1, keepdims=True)
    lag = []
    for j in (1, 2, 4):
        lag.append((lr[:, :-j, 0] * lr[:, j:, 1] - lr[:, :-j, 1] * lr[:, j:, 0]).mean(1))
    return np.column_stack([orderless(x), *changes, *lag])


def shuffled(x, seed):
    """Preserve the actual final frame and the joint left/right/odor/wind tuple."""
    rng = np.random.default_rng(seed)
    indices = np.argsort(rng.random((len(x), x.shape[1] - 1)), axis=1)
    out = x.copy()
    out[:, :-1] = x[np.arange(len(x))[:, None], indices]
    return out


def sample(archive, stride, names):
    mask = (archive["live"] & archive["occluded"]).copy()
    valid = archive["sensor"][..., 8] > 0.5
    # Puff has no wind by construction. Retain its missing-wind flag.
    ok = np.lib.stride_tricks.sliding_window_view(mask & valid, 40, axis=0).all(-1)
    row, col = np.nonzero(ok[::stride])
    row = row * stride + 39
    index = row[:, None] + np.arange(-39, 1)
    x = observations(archive["raw_odor"].astype(float), archive["sensor"].astype(float))
    dn = archive["dn"][row, col].astype(float)
    item = dict(
        sensor=x[index, col[:, None]],
        ep=archive["seed"][col],
        time=row,
        movement=archive["kinematics"][row, col].astype(float),
        code=archive["sensor"][row, col, :6].astype(float),
        action=archive["action"][row, col].astype(float),
        dn=dn,
        speed_pair=np.column_stack(
            [dn[:, np.array(names) == k].sum(1) for k in ("DNp09", "DNb05")]
        ),
    )
    item.update({name: archive[name][row, col].astype(float) for name in CANDIDATES})
    return item


def inputs(folder, world, stride):
    m = read(folder / "source.json")
    require(
        m["archives"] == ARCHIVES and all(m["types"].count(t) == 2 for t in ("DNb05", "DNp09")),
        "unregistered source or DN subset",
    )
    data = []
    for n in range(1, 5):
        name = f"c{n}{world}"
        path = folder / (name + ".npz")
        require(file_sha256(path) == m["files"][name], "replay changed")
        with np.load(path, allow_pickle=False) as z:
            data.append(sample(z, stride, m["types"]))
    seeds = [set(x["ep"].tolist()) for x in data]
    require(sum(map(len, seeds)) == len(set.union(*seeds)), "overlap across diagnostic rounds")
    train = {k: np.concatenate([x[k] for x in data[:3]]) for k in data[0]}
    return train, data[3]


def feature_sets(a, seed):
    x = a["sensor"]
    feats = dict(now=x[:, -1])
    for n in (5, 20, 40):
        segment = x[:, -n:]
        feats["bag" + str(n)] = orderless(segment)
        feats["ordered" + str(n)] = ordered(segment)
    feats.update(
        shuffle40=ordered(shuffled(x, seed)),
        adapted=a["code"],
        dn=a["dn"],
        speed_pair=a["speed_pair"],
        command=a["action"],
    )
    feats.update({k: a[k] for k in CANDIDATES})
    return feats


def target(a, kind):
    _, b, c, o = a["movement"].T
    if kind in ("side", "moderate", "early"):
        keep = abs(b) > np.pi / 4
        if kind == "moderate":
            keep &= abs(b) <= np.pi / 2
        if kind == "early":
            keep &= a["time"] < 160
        return keep, np.sign(b)
    require(kind in ("outward", "gap"), "unknown question")
    velocity = o if kind == "outward" else -c
    return np.abs(velocity) > 0.03, np.sign(velocity)


def weights(y, ep):
    """Each sign gets 1/2, then each contributing episode gets the same mass."""
    w = np.zeros(len(y))
    for sign in (-1, 1):
        keep = y == sign
        _, index, n = np.unique(ep[keep], return_counts=True, return_inverse=True)
        require(len(n) > 0, "missing sign in fit set")
        w[keep] = 0.5 / len(n) / n[index]
    require(np.isclose(w.sum(), 1) and np.all(w > 0), "invalid sign labels")
    return w


def fit_score(x, y, w, z):
    """No use of held-out moments, including for dropping constant channels."""
    mean = w @ x
    scale = np.sqrt(w @ np.square(x - mean))
    keep = scale > 1e-7
    a = (x[:, keep] - mean[keep]) / scale[keep]
    b = (z[:, keep] - mean[keep]) / scale[keep]
    regular = RIDGE * np.eye(a.shape[1])
    beta = np.linalg.solve(a.T @ (w[:, None] * a) + regular, a.T @ (w * y))
    return b @ beta


def aggregate(values, y, episodes):
    available, index = np.unique(episodes, return_inverse=True)
    counts = np.zeros((len(available), 2))
    totals = np.zeros((*counts.shape, values.shape[1]))
    pair = (index, (y > 0).astype(int))
    np.add.at(counts, pair, 1)
    np.add.at(totals, pair, values)
    return totals / np.maximum(1, counts[..., None]), (counts > 0).astype(float)


def interval(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def assess(a, b, train, test, kind):
    sel, t = target(a, kind)
    eval_mask, u = target(b, kind)
    y = t[sel]
    z = u[eval_mask]
    ep = b["ep"][eval_mask]

    def support(out, ids):
        return {
            str(s): dict(steps=int((out == s).sum()), episodes=int(len(np.unique(ids[out == s]))))
            for s in (-1, 1)
        }

    result = dict(
        train=support(y, a["ep"][sel]), test=support(z, ep), episodes=int(len(np.unique(ep)))
    )
    if len(np.unique(z)) < 2 or len(np.unique(y)) < 2:
        result.update(qualified=False, reason="no two-sided support")
        return result
    w = weights(y, a["ep"][sel])
    keys = list(train)
    scores = [fit_score(train[k][sel], y, w, test[k][eval_mask]) for k in keys]
    directions = kind in ("side", "moderate", "early")
    if directions:
        keys += ["native_turn"]
        scores.append(b["action"][eval_mask, 1])
    signed = np.column_stack(scores) * z[:, None]
    correct = 0.5 + np.sign(signed) / 2
    action = b["action"][eval_mask, 1 if directions else 0]
    values, present = aggregate(np.column_stack([correct, action]), z, ep)
    point = values.sum(0) / present.sum(0)[:, None]
    rng = np.random.default_rng(SEED)
    n = len(present)
    plan = rng.multinomial(n, np.full(n, 1 / n), size=REPS)
    denominator = plan @ present
    usable = (denominator > 0).all(1)
    reps = (
        np.einsum("rn,nsk->rsk", plan[usable], values, optimize=True) / denominator[usable, :, None]
    )
    require(len(reps) > 0, "no defined resample")
    rates = point.mean(0)
    draws = reps.mean(1)
    result.update(
        bootstrap_usable=int(len(reps)),
        action_difference=float(point[1, -1] - point[0, -1]),
        action_interval=interval(reps[:, 1, -1] - reps[:, 0, -1]),
        accuracy={
            k: dict(
                value=float(rates[i]),
                ci=interval(draws[:, i]),
                negative=float(point[0, i]),
                positive=float(point[1, i]),
            )
            for i, k in enumerate(keys)
        },
    )
    pairs = [(f"ordered{n}", f"bag{n}") for n in (5, 20, 40)]
    pairs += [("ordered40", k) for k in ("now", "shuffle40", "adapted", "dn")]
    pairs += [("dn", "adapted"), ("dn", "now"), ("adapted", "now")]
    result["differences"] = {}
    for first, second in pairs:
        i, j = keys.index(first), keys.index(second)
        result["differences"][first + "-" + second] = dict(
            value=float(rates[i] - rates[j]), ci=interval(draws[:, i] - draws[:, j])
        )
    gain = result["differences"]["ordered40-bag40"]
    result["qualified"] = bool(
        min(x["episodes"] for x in result["test"].values()) >= 6
        and gain["value"] >= 0.05
        and gain["ci"][0] > 0
        and all(
            result["differences"]["ordered40-" + name]["value"] > 0 for name in ("now", "shuffle40")
        )
    )
    return result


def analyze(folder):
    output = {}
    for world in ("wind", "puff"):
        for stride in (5, 40):
            a, b = inputs(folder, world, stride)
            train = feature_sets(a, SEED)
            test = feature_sets(b, SEED + 1)
            group = {
                k: assess(a, b, train, test, k)
                for k in ("gap", "outward", "side", "moderate", "early")
            }
            output[world + str(stride)] = group
            for k, m in group.items():
                if "accuracy" not in m:
                    print(world, stride, k, m["reason"])
                    continue
                acc = m["accuracy"]
                print(
                    world,
                    stride,
                    k,
                    m["episodes"],
                    m["qualified"],
                    " ".join(
                        f"{acc[key]['value']:.3f}"
                        for key in (
                            "now",
                            "bag40",
                            "ordered40",
                            "shuffle40",
                            "adapted",
                            "dn",
                            "command",
                        )
                    ),
                )
    return dict(source=file_sha256(folder / "source.json"), results=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write_new(args.out, analyze(args.replay))

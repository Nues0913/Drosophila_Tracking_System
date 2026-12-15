"""Endpoint, equal-input and placebo comparisons from the sealed 3-second stimulus pairs."""

import numpy as np

from scripts.v3.motion_archive import causal_means, odor_features
from scripts.v3.motion_probe import TOLERANCE, basic, concordance, decompose, paired_stats, ridge
from scripts.v3.phase_probe import PAIRS
from scripts.v3.step2_report import require


def validate_pair(a):
    n = len(a["fixture_gap"]) // 2
    side = PAIRS.index("motion")
    levels = a["fixture_plume"]
    winds = a["fixture_antennae"]
    require(levels.shape == (60, 2 * n, 2) and winds.shape == levels.shape, "invalid antenna trace")
    for k, expected in (("fixture_gap", 0.64), ("fixture_bearing", None)):
        mat = a[k] if expected is None else a[k][:, -1]
        np.testing.assert_allclose(mat[:n], mat[n:], atol=1e-12, rtol=0)
        if expected is not None:
            np.testing.assert_allclose(mat, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(winds[:, :n], winds[:, n:])
    c = a["fixture_closing"]
    last = np.diff(a["fixture_gap"][:, -2:], axis=1).ravel() / 0.05
    require(
        np.all(c[:n] > 0.03)
        and np.all(c[n:] < -0.03)
        and (last[:n] < 0).all()
        and (last[n:] > 0).all(),
        "reversed motion labels",
    )
    sensors = np.concatenate((levels, winds), axis=-1).reshape(60, 2, n, 4).transpose(2, 0, 1, 3)
    np.testing.assert_array_equal(sensors, a["sensors"][side])
    for key in ("sensors", "receptors", "dn", "latent", "command"):
        p = a[key][PAIRS.index("placebo")]
        np.testing.assert_array_equal(p[:, :, 0], p[:, :, 1])
    trend = a["sensors"][PAIRS.index("trend")]
    np.testing.assert_array_equal(trend[:, 19:, 0], trend[:, 19:, 1])
    require(not np.array_equal(trend[:, 0, 0], trend[:, 0, 1]), "missing ramp")
    return n


def endpoint_features(a, motor):
    j = PAIRS.index("motion")
    n = len(a["dn"][j])
    row = np.repeat(np.arange(n), 2)
    side = np.tile(np.arange(2), n)
    last = np.full(2 * n, 59, dtype=int)

    def past(x):
        ordered = x.transpose(0, 2, 1, 3).reshape(2 * n, 60, -1)
        return causal_means(ordered, np.arange(n * 2), last)

    dn = a["dn"][j]
    odor = odor_features(a["sensors"][j, :, :, :, :2])
    data = dict(
        dn=dn[row, last, side],
        dn_past=past(dn),
        odor=odor[row, last, side],
        odor_past=past(odor),
        command=a["command"][j, row, last, side, 0],
    )
    values = basic(data, motor)
    values["receptor"] = a["receptors"][j, row, last, side]
    return values


def open_ranks(features):
    """Both sides of a pair always stay in one fold. The physical command is never reoriented."""
    n = len(features["dn10"]) // 2
    require(n % 2 == 0 and n >= 4, "incomplete split")
    fit = np.repeat(np.arange(n) % 2 == 0, 2)
    y = np.tile([-1.0, 1.0], n)[:, None]
    ranks = {}
    for k, x in features.items():
        scores = ridge(x[fit], y[fit], np.ones(fit.sum()), x[~fit]).reshape(-1, 2)
        ranks[k] = concordance(scores[:, 1] - scores[:, 0])
    cmd = features["speed"][~fit].reshape(-1, 2)
    ranks["fixed"] = concordance(cmd[:, 1] - cmd[:, 0])
    return ranks


def rms(side):
    return np.sqrt(
        np.mean((side[..., 1, :].astype(float) - side[..., 0, :].astype(float)) ** 2, axis=-1)
    )


def dynamics(a):
    j = PAIRS.index("trend")
    cmd = a["command"][j, :, :, :, 0].astype(float)
    return {
        k: np.column_stack([v[:, 19 + i] for i in (0, 5, 10, 20, 40)])
        for k, v in dict(
            receptor=rms(a["receptors"][j]),
            dn=rms(a["dn"][j]),
            speed=np.abs(cmd[:, :, 1] - cmd[:, :, 0]) * 1000,
        ).items()
    }


def controlled(a, seeds, motor):
    n = validate_pair(a)
    j = PAIRS.index("motion")
    require(n == len(seeds) and len(set(seeds)) == n, "repeated stimulus pair")
    features = endpoint_features(a, motor)
    ranks = open_ranks(features)
    dn = a["dn"][j]
    cmd = a["command"][j, :, :, :, 0].astype(float)
    delta = 1000 * (cmd[:, :, 1] - cmd[:, :, 0])
    p09, b05 = decompose(motor, dn[:, -1, 1], dn[:, -1, 0])
    np.testing.assert_allclose((p09 + b05) * 1000, delta[:, -1], atol=0.004, rtol=0)
    raw = a["sensors"][j, :, -1, :, :2]
    odor = odor_features(raw)
    matched = np.all(np.abs(odor[:, 0, :2] - odor[:, 1, :2]) <= TOLERANCE[2], axis=1)
    matched &= odor[:, 0, 2] == odor[:, 1, 2]
    absent = ~odor[:, :, 2].astype(bool).any(axis=1)
    fields = dict(
        mean=delta.mean(1),
        last=delta[:, -1],
        final_quarter=delta[:, -5:].mean(1),
        final_second=delta[:, -20:].mean(1),
        p09=p09 * 1000,
        b05=b05 * 1000,
        higher=concordance(delta[:, -1]),
        positive=(delta[:, -1] > 0).astype(float),
        negative=(delta[:, -1] < 0).astype(float),
        dn_rms=rms(dn)[:, -1],
        detectable_up=odor[:, 1, 2],
        detectable_down=odor[:, 0, 2],
        odor_now_matched=matched.astype(float),
        both_absent=absent.astype(float),
    )
    for name in ("dn", "receptors", "sensors"):
        mat = a[name][j, :, -1].astype(float)
        for col in range(mat.shape[-1]):
            channel = motor.ids[col] if name == "dn" else col
            fields[f"{name}_{channel}"] = mat[:, 1, col] - mat[:, 0, col]
    return dict(
        seed=np.asarray(seeds),
        even=np.arange(n) % 2 == 0,
        matched=matched,
        absent=absent,
        fields=fields,
        rank=ranks,
        curve=delta,
        trend=dynamics(a),
    )


def open_summary(groups):
    def combine(k):
        return {name: np.concatenate([part[k][name] for part in groups]) for name in groups[0][k]}

    def cat(k):
        return np.concatenate([part[k] for part in groups])

    blocks = cat("seed")
    require(len(set(blocks)) == len(blocks), "reused stimulus seed")
    test = ~cat("even")
    effects = combine("fields")
    rank = combine("rank")

    def summarize(mask):
        return dict(
            n=int(mask.sum()),
            test=int((mask & test).sum()),
            effects=paired_stats(blocks[mask], {k: v[mask] for k, v in effects.items()}),
            rank=paired_stats(blocks[test & mask], {k: v[mask[test]] for k, v in rank.items()}),
        )

    trend = combine("trend")
    return dict(
        all=summarize(np.ones(len(blocks), bool)),
        matched=summarize(cat("matched")),
        curve=cat("curve").mean(0).tolist(),
        trend={k: x.mean(0, dtype=float).tolist() for k, x in trend.items()},
    )

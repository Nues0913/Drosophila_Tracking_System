"""Paired responses and decisions conditional on fixed training endpoints."""

import numpy as np

from scripts.v3.phase_common import N

BOOTSTRAPS = 20000
BOOT_SEED = 3152026
ALPHA = 0.05 / 4
DT = 0.05
CUTOFF = 0.05
HOLD = 5


def first_run(mask):
    if mask.ndim != 2 or mask.shape[1] < HOLD:
        raise ValueError("need full time course")
    hits = np.lib.stride_tricks.sliding_window_view(mask, HOLD, axis=1).all(axis=-1)
    return np.where(hits.any(axis=1), hits.argmax(axis=1), mask.shape[1])


def duration(signal, peak):
    """Capped at 4 s. No new onset after loss. Early points must carry the intended sign."""
    if (
        signal.ndim != 2
        or signal.shape[1] != 80
        or peak.shape != (len(signal),)
        or not np.isfinite(signal).all()
        or not np.isfinite(peak).all()
    ):
        raise ValueError("wrong signed retention history")
    threshold = np.maximum(CUTOFF, 0.1 * peak)
    active = signal >= threshold[:, None]
    onset = active[:, :5].any(1) & (peak >= CUTOFF)
    return np.where(onset, first_run(~active) * DT, 0.0)


def resistance(commands, sign):
    """Average successes over the two mirror directions before comparing independent scenes."""
    if commands.ndim != 3 or commands.shape[1:] != (2, 20) or not np.isfinite(commands).all():
        raise ValueError("expected one second after the distractor")
    correct = commands * np.array([sign, -sign])[None, :, None] > 0
    return (first_run(correct.reshape(-1, 20)) < 20).reshape(-1, 2).mean(1) * 100


def measure(hold, short, long, peak):
    if hold.ndim != 3 or hold.shape[1:] != (2, 80) or peak.shape != (len(hold), 2, 5):
        raise ValueError("history dimensions")
    if len({len(x) for x in (hold, short, long, peak)}) != 1:
        raise ValueError("history length mismatch")
    signed = (hold[:, 0] - hold[:, 1]) * 0.5
    recent = ((peak[:, 0] - peak[:, 1]) * 0.5).max(1)
    return dict(
        seconds=duration(signed, recent), brief=resistance(short, 1), reverse=resistance(long, -1)
    )


def interval(x, *, bootstrap=BOOTSTRAPS):
    """Separate independent seeds per stratum, coupled within every intervention contrast."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (4, N) or not np.isfinite(x).all():
        raise ValueError("require a complete four-stratum mechanism panel")
    rng = np.random.default_rng(BOOT_SEED)
    values = []
    for i in range(0, bootstrap, 500):
        draw = rng.integers(0, N, size=(min(500, bootstrap - i), 4, N))
        values.append(x[np.arange(4)[:, None], draw].mean((1, 2)))
    low, mid, high = np.quantile(np.concatenate(values), [ALPHA, 0.5, 1 - ALPHA])
    return dict(
        mean=float(x.mean()),
        lower=float(low),
        median=float(mid),
        upper=float(high),
        by_world=x.reshape(2, -1).mean(1).tolist(),
        by_cell=x.mean(1).tolist(),
    )


def main_effect(x, threshold):
    result = interval(x)
    result["target"] = threshold
    result["pass"] = (
        result["mean"] >= threshold and result["lower"] > 0 and min(result["by_world"]) > 0
    )
    return result


def memory_gate(a, b):
    if any(k not in a or k not in b for k in ("seconds", "brief", "reverse")):
        raise ValueError("missing direction or reversal data")
    b3 = main_effect(b["seconds"] - a["seconds"], 0.5)
    b4 = main_effect(b["brief"] - a["brief"], 5.0)
    reversal = interval(b["reverse"] - a["reverse"])
    reversal["pass"] = reversal["mean"] >= -5.0
    return dict(
        b3=b3,
        b4=b4,
        reversal=reversal,
        eligible=bool(b3["pass"] and b4["pass"] and reversal["pass"]),
    )


def causal_gate(times, scores, gain):
    """Treatment and 3 matched controls. Scores are tracked steps out of 600."""
    if (
        times.shape != (4, 4, N)
        or scores.shape != (4, 4, 2, N)
        or np.any((scores < 0) | (scores > 600))
    ):
        raise ValueError("invalid paired intervention grid")
    # First axis = treatment, then each of the three distinct matched groups.
    drop = (scores[1:].mean(0) - scores[0]) / 6.0
    did = main_effect(drop[:, 0] - drop[:, 1], 5.0)
    seconds = interval(times[1:].mean(0) - times[0])
    erased = bool(gain > 0 and seconds["mean"] >= 0.5 * gain)
    return dict(
        difference=did,
        hidden=interval(drop[:, 0]),
        visible=interval(drop[:, 1]),
        seconds_lost=seconds,
        half_gain_lost=erased,
        eligible=bool(did["pass"] and erased),
    )

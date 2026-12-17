"""Algebraic effect of one bilateral ORN pulse on a fixed circuit, without a world.

This script encloses a pair of ideal real-number trajectories. It solves no
control task. All eligibility checks are on the frozen reference, never a new
policy, alternative controller or selection criterion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from scripts.v3.step2_report import require

DIGITS = 19
Q = 10**DIGITS
UNIT = 10**12
DOWN = Context(prec=39, rounding=ROUND_FLOOR)
UP = Context(prec=39, rounding=ROUND_CEILING)
ONE = Decimal(1)
SAMPLES = (3, 5, 10, 25, 50, 100)


def enc(x):
    """A rational interval of width at most one integer on the Q grid."""
    n = x.numerator * Q
    return n // x.denominator, -(-n // x.denominator)


def fraction(value):
    return F(float(value))


def exp_enclosure(x):
    """Correct rounding to nearest + adjacent numbers gives an enclosure."""
    lo = DOWN.divide(Decimal(x.numerator), Decimal(x.denominator))
    hi = UP.divide(Decimal(x.numerator), Decimal(x.denominator))
    return DOWN.next_minus(DOWN.exp(lo)), UP.next_plus(UP.exp(hi))


def decay(tau):
    require(F(1, 100) <= tau <= 10, "unexpected neural time constant")
    x, y = exp_enclosure(-F(1, 100) / tau)
    return enc(F(x))[0], enc(F(y))[1]


@lru_cache(maxsize=150000)
def rate(x, upper):
    """Outward softplus with beta=10 at an exact lattice point."""
    require(abs(x) < 1000 * Q, "voltage out of diagnostic range")
    ctx = UP if upper else DOWN
    outward = ctx.next_plus if upper else ctx.next_minus
    arg = ctx.scaleb(Decimal(x), 1 - DIGITS)
    # exp and ln in Python's decimal module are correctly rounded to
    # nearest. Take one adjacent representable number outwards each time.
    ex = outward(ctx.exp(arg))
    val = outward(ctx.ln(ctx.add(ONE, ex)))
    return max(0, int(ctx.to_integral_value(ctx.scaleb(val, DIGITS - 1))))


def sigmoid(x):
    a, b = exp_enclosure(-x)
    return 1 / (1 + F(b)), 1 / (1 + F(a))


def synaptic_rows(rows, cols, weights, n):
    """Separate by sign once. Each synapse keeps its original sign."""
    out = [([], []) for _ in range(n)]
    for i, j, w in zip(rows, cols, weights, strict=True):
        lo, hi = enc(fraction(w))
        out[int(i)][int(w < 0)].append((int(j), lo, hi))
    return out


def advance(u, firing, external, edges, retention):
    """Exact integer interval arithmetic. All coefficients use Q units."""
    lo_rates, hi_rates = firing
    result = []
    for (vmin, vmax), (pl, ph), (pos, neg), (al, ah) in zip(
        u, external, edges, retention, strict=True
    ):
        lower, upper = pl * Q, ph * Q
        for j, a, b in pos:
            lower += a * lo_rates[j]
            upper += b * hi_rates[j]
        for j, a, b in neg:
            lower += a * hi_rates[j]
            upper += b * lo_rates[j]
        low = lower // Q
        high = -(-upper // Q)
        # The affine combination is monotone in both inputs. Test the
        # appropriate extreme of the uncertain decay, preserving 1-alpha.
        dl, dh = vmin - low, vmax - high
        a = al if dl >= 0 else ah
        b = ah if dh >= 0 else al
        left = low + a * dl // Q
        right = high - (-b * dh // Q)
        require(left <= right, "reversed voltage interval")
        result.append((left, right))
    return result


def firing(u):
    return [rate(i, False) for i, _ in u], [rate(j, True) for _, j in u]


def output(readout, rates, channel):
    weights = getattr(readout, channel + "_weight").tolist()
    means = getattr(readout, channel + "_means").tolist()
    bias = readout.speed_bias if channel == "speed" else readout.turn_bias
    a = b = fraction(bias.item())
    for idx, coef, mu, std in zip(
        readout.node_indices.tolist(),
        means,
        readout.rate_mean.tolist(),
        readout.rate_scale.tolist(),
        strict=True,
    ):
        s = sum(fraction(x) * fraction(y) for x, y in zip(coef, weights, strict=True)) / fraction(
            std
        )
        lower = (F(rates[0][idx], Q) - fraction(mu)) * s
        upper = (F(rates[1][idx], Q) - fraction(mu)) * s
        a += min(lower, upper)
        b += max(lower, upper)
    if channel == "speed":
        return sigmoid(a)[0] / 2, sigmoid(b)[1] / 2
    # tanh(x)=2*sigmoid(2x)-1
    return 3 * sigmoid(2 * a)[0] - F(3, 2), 3 * sigmoid(2 * b)[1] - F(3, 2)


def compare(a, b):
    low = (b[0] - a[1]) * UNIT
    high = (b[1] - a[0]) * UNIT
    require(low <= high, "invalid readout enclosure")
    return [low.numerator // low.denominator, -(-high.numerator // high.denominator)]


def inputs(policy, pulse):
    p = policy.projection
    # The other two named channels are at their normalized neutral value.
    # Both eyes are valid. Their normalized code is zero, so only the
    # frozen visual offset remains. No receptor or visual bypass is added.
    from flytrack_v2.model.sensory import InputNorm

    require(type(policy.input_norm) is InputNorm, "changed input normalization")
    sensor = policy.encoder
    require(
        sensor.odor_baseline.numel() == 2
        and sensor.odor_baseline[0] == sensor.odor_baseline[1]
        and sensor.odor_baseline[0] > 1e-4
        and sensor.hill_n > 0
        and sensor.enabled.all(),
        "not two matched live receptor channels",
    )
    norm = policy.input_norm
    require(norm.layout.widths == (144, 144, 4, 2) and norm.layout == p.layout, "wrong code")
    mu = norm.mean[288:292].tolist()
    scale = norm.std[288:292].clamp_min(norm.std_floor).tolist()
    value = F(1, 2) if pulse else F(0)
    odor = [(value - fraction(v)) / fraction(d) for v, d in zip(mu, scale, strict=True)]
    odor += [(odor[0] + odor[2]) / 2, (odor[1] + odor[3]) / 2]
    current = [fraction(v) for v in policy.core.bias[policy.core.node_type].tolist()]
    groups = len(p.rf_eye)
    visual = (
        [fraction(v) for v in p.visual_offset[p.rf_type].tolist()]
        if p.visual_offset is not None
        else [F(0)] * groups
    )
    require(len(visual) == groups and p.enable_vision, "visual projection mismatch")
    sources = visual + odor + [F(0)] * 3
    for node, source in zip(p.seed_indices.tolist(), p.source_index.tolist(), strict=True):
        current[node] += sources[source]
    return [enc(v) for v in current]


def routes(core, p, r):
    """Signed walks through real edges. A node step occupies one neural substep."""
    x = [0] * core.n_nodes
    y = x.copy()
    for i in p.seed_indices[p.seed_validity == 2].tolist():
        x[i] = 1
    totals = []
    nodes = r.node_indices.tolist()
    edges = list(
        zip(
            core.csr.rows.tolist(),
            core.csr.columns.tolist(),
            core.signed_fraction.sign().tolist(),
            strict=True,
        )
    )
    require(
        sum(x) == 148 and len(edges) == 185261 and not any(x[i] for i in nodes), "unexpected input"
    )
    for _ in range(4):
        pos = [0] * core.n_nodes
        neg = pos.copy()
        for i, j, sign in edges:
            require(sign in (-1, 1), "unsigned edge")
            if sign == 1:
                pos[i] += x[j]
                neg[i] += y[j]
            else:
                pos[i] += y[j]
                neg[i] += x[j]
        x, y = pos, neg
        totals.append([(x[k], y[k]) for k in nodes])
    return totals


@torch.no_grad()
def witness(p):
    from flytrack_v3.circuit import changes, check_anatomy, fingerprint, frozen_fingerprint

    check_anatomy(p)
    dynamics = fingerprint(changes(p))
    frozen = frozen_fingerprint(p)
    core = p.core
    r = p.readout
    require(
        core.config.activation_beta == 10
        and core.substeps == 5
        and core.neural_dt == 0.01
        and p.contract.v_max == 0.5
        and p.contract.omega_max == 1.5,
        "wrong model",
    )
    actual = core.weight_values().cpu().numpy()
    tau = core.time_constants().cpu().numpy()
    require(actual.dtype == tau.dtype == np.float32, "altered parameter precision")
    require(
        np.isfinite(actual).all() and np.isfinite(tau).all(), "invalid materialized coefficients"
    )
    require(
        np.array_equal(np.sign(actual), core.signed_fraction.sign().numpy())
        and np.all(actual != 0),
        "non-finite, zero or flipped synapse",
    )
    order = core.csr.order
    require(
        np.array_equal(core.csr.rows.numpy(), p.graph.post[order])
        and np.array_equal(core.csr.columns.numpy(), p.graph.pre[order])
        and np.array_equal(np.bincount(p.graph.post, minlength=8792), core.csr.crow.diff().numpy()),
        "wrong pre/post coordinates",
    )
    top = routes(core, p.projection, r)
    bodies = [int(v) for v in p.graph.node_ids[r.node_indices.numpy()]]
    require(not any(a or b for a, b in top[0]), "unexpected ORN to DN shortcut")
    require(
        {body: (a, b) for body, (a, b) in zip(bodies, top[1], strict=True) if a or b}
        == {10065: (254, 0), 10118: (269, 0)}
        and float(r.speed_weight[1]) < 0,
        "changed sensory paths or DNb05 coefficient",
    )
    start = p.rest_state().cpu().contiguous()
    require(
        start.shape == (1, 8792) and start.dtype == torch.float32 and torch.isfinite(start).all(),
        "wrong initial voltage",
    )
    edges = synaptic_rows(
        core.csr.rows.tolist(), core.csr.columns.tolist(), actual.tolist(), core.n_nodes
    )
    by_type = [decay(fraction(x)) for x in tau]
    decay_terms = [by_type[k] for k in core.node_type.tolist()]
    raw = [inputs(p, x) for x in [False, True]]
    require(
        sum(a != b for a, b in zip(*raw, strict=True)) == 148, "unexpected number of driven inputs"
    )
    expected = set(p.projection.seed_indices[p.projection.seed_validity == 2].tolist())
    require(
        {i for i, (a, b) in enumerate(zip(*raw, strict=True)) if b[0] > a[1]} == expected,
        "drive must increase at all and only the ORN seeds",
    )
    values = [enc(fraction(x)) for x in start[0].tolist()]
    current = [values, values]
    signals = [firing(values)] * 2
    summaries = {}
    for k in range(1, max(SAMPLES) + 1):
        for mode in range(2):
            inj = raw[int(mode == 1 and k <= 5)]
            current[mode] = advance(current[mode], signals[mode], inj, edges, decay_terms)
            signals[mode] = firing(current[mode])
        if k not in SAMPLES:
            continue
        speed = compare(*(output(r, v, "speed") for v in signals))
        turn = compare(*(output(r, v, "steer") for v in signals))

        def differences(idx):
            return [
                current[1][idx][0] - current[0][idx][1],
                current[1][idx][1] - current[0][idx][0],
            ]

        dn = [differences(idx) for idx in r.node_indices.tolist()]
        summaries[str(k)] = dict(
            speed=speed, turn=turn, dn_1e19=dn, max_width=max(b - a for q in current for a, b in q)
        )
        print("INTERVAL", k, speed, turn, summaries[str(k)]["max_width"], flush=True)
    require(
        dynamics == fingerprint(changes(p)) and frozen == frozen_fingerprint(p), "mutated model"
    )
    for body, (lo, hi) in zip(bodies, summaries["3"]["dn_1e19"], strict=True):
        positive = body in (10065, 10118)
        require(lo > 0 if positive else lo <= 0 <= hi, "unexpected first DN response")
    require(summaries["3"]["speed"][1] < 0, "first DNb05 response has wrong sign")
    return dict(
        model="conflict",
        dynamics=dynamics,
        frozen=frozen,
        kernel=hashlib.sha256(actual.tobytes() + tau.tobytes()).hexdigest(),
        initial_voltage_sha256=hashlib.sha256(start.numpy().tobytes()).hexdigest(),
        initial_voltage_name="CPU eight-second neutral reset, then interpreted as real constants",
        substeps_per_command=5,
        concentration=float(p.encoder.odor_baseline[0]),
        effect="bilateral one-code pulse minus no odor. Other normalized inputs zero; all valid",
        equation="10 ms exponential Euler in real arithmetic, beta=10 softplus",
        walks_by_length=top,
        node_indices=r.node_indices.tolist(),
        body_ids=bodies,
        speed_types=list(r.speed_types),
        speed_means=r.speed_means.tolist(),
        speed_weights=r.speed_weight.tolist(),
        units="speed in 1e-12 m/s, steering in 1e-12 rad/s, substep 3 is internal",
        intervals=summaries,
    )


def run(root):
    from scripts.v3.recovery_eval import restore
    from scripts.v3.recovery_report import revision
    from scripts.v3.step2_report import model_for

    torch.set_num_threads(1)
    policy = model_for(root)
    rev = revision(root)
    with tempfile.TemporaryDirectory(dir=root / "tmp") as td:
        d = Path(td)
        for file in ("model_card.json", "vectors.pt"):
            (d / file).write_bytes((root / "inputs" / ("conflict-" + file)).read_bytes())
        restore(policy, "conflict", d, rev)
    result = witness(policy.policy)
    require(
        result["intervals"]["10"]["speed"][1] < 0,
        "could not certify a negative effect at the next common code",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    data = run(options.root)
    with options.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")

"""Constrained, paired policy search in a fixed biological response space.

A block starts with four independent sets of common random numbers (three
Wind, one Puff). Three mirrored directions per set span all twelve response
coordinates. The second half only compares update proposals on fresh scenes.
The incumbent after the last block is the sole endpoint. All data are from
the collection partition, never the development or mechanism panels.
"""

from dataclasses import dataclass, field

import numpy as np

DIM = 12
POP = 8
N = 64
LABELS = ("occlusion",) * 40 + ("normal",) * 8 + ("noise",) * 12 + ("conflict",) * 4
STEPS = 96
SNAPSHOTS = (20, 48, 72, STEPS)
HORIZON = 1200
START = 34000
ALGORITHM = "paired-circuit-search-v1"
SEARCH_SEED = 618317


def plan(t):
    if type(t) is not int or not 1 <= t <= STEPS:
        raise ValueError("unregistered generation")
    # Disjoint 64-row collections. The same seeds are repeated within each paired group.
    return ("v1compat" if t % 4 == 0 else "wind"), START + N * (t - 1)


def validate_rows(motion, rows):
    """Reject impossible score ledgers before the optimizer sees them."""
    if (
        motion.shape != (N,)
        or rows.shape != (POP, N, 5)
        or rows.dtype.kind not in "iu"
        or motion.dtype.kind not in "iu"
        or not np.isin(motion, (0, 1)).all()
    ):
        raise ValueError("invalid population observations")
    steps, hits, contact, ok, near = rows.astype(np.int64).transpose(2, 0, 1)
    if (
        (steps < 1).any()
        or (steps > HORIZON).any()
        or (hits < 0).any()
        or (hits > near).any()
        or (near > steps).any()
        or (contact < 0).any()
        or (contact > 3).any()
        or ((contact == 0) & (steps != HORIZON)).any()
        or not np.array_equal(ok, (contact == 0) & (hits >= 960))
        or set(motion[:40]) != {0, 1}
    ):
        raise ValueError("inconsistent post-step accounting")


def score(motion, rows):
    """Paired change vs the unchanged conflict policy. Separate each motion."""
    validate_rows(motion, rows)
    _, hits, code, success, _ = rows.astype(float).transpose(2, 0, 1)
    lost = success[:1] * (1.0 - success)
    net = success - success[:1]
    contact = (code > 0).astype(float)
    dc = contact - contact[:1]
    # A near miss is a search signal only. It can never count as a success.
    smooth = np.clip((hits - 720) / 360, 0.0, 1.0)
    progress = 0.25 * (smooth - smooth[:1]) + 0.08 * (hits - hits[:1]) / HORIZON
    delta = net - 0.25 * lost - 0.48 * dc + progress
    hidden = np.arange(N) < 40
    moves = np.array([delta[:, hidden & (motion == j)].mean(1) for j in (0, 1)])
    visible = net - 0.2 * lost - 1.25 * dc
    reward = (
        0.8 * moves.mean(0)
        + 0.2 * moves.min(0)
        + 0.38 * visible[:, 40:48].mean(1)
        + 0.55 * visible[:, 48:60].mean(1)
        + 0.17 * visible[:, 60:].mean(1)
    )
    return reward.round(12)


def _clamp(x):
    """Apply the same trust region to the two signs, without altering the actor."""
    return np.clip(x, -2.5, 2.5).round(11)


def _directions(block):
    # Orthogonal Hadamard rows of order 12 (Paley construction, q=11).
    cols = np.arange(11)
    residues = set((cols[1:] ** 2 % 11).tolist())
    h = np.ones((DIM, DIM), dtype=float)
    for i in cols:
        for j in cols:
            h[i + 1, j + 1] = 1.0 if ((j - i) % 11) in residues else -1.0
    rng = np.random.Generator(np.random.PCG64(SEARCH_SEED + block))
    h = h[rng.permutation(DIM)][:, rng.permutation(DIM)] * rng.choice([-1.0, 1.0], DIM)
    return h / np.sqrt(float(DIM))


def _radius(block):
    return (1.0, 1.35, 0.85, 0.70, 1.1, 0.8, 0.65, 0.90, 0.55, 0.40, 0.60, 0.32)[block]


def compare_proposals(evidence):
    """Decide one actual optimizer update from unused collection rows.

    Gate counts here use only the training comparison, and do not replace
    development thresholds. Ties keep the current weights.
    """
    if len(evidence) != 4:
        raise ValueError("expected three Wind and one Puff batch")
    q = np.stack([score(m, r) for m, r in evidence])
    values = (0.8 * q[:3].mean(0) + 0.2 * q[3]).round(10)
    wind = np.concatenate([r for _, r in evidence[:3]], axis=1).reshape(POP, 3, N, 5)
    ok = wind[..., 3].astype(int)
    contact = wind[..., 2] > 0
    success = ok[:, :, :40].sum((1, 2))
    collisions = contact[:, :, :40].sum((1, 2))
    visible = ok[:, :, 40:60].sum((1, 2))
    visible_hits = contact[:, :, 40:].sum((1, 2))
    # Prevent large regressions in the primary world; compare the safety
    # limits to a fixed anchor to avoid slow drift from repeated updates.
    allowed = (
        (success >= success[1] - 2)
        & (collisions <= collisions[0] + 3)
        & (visible >= visible[0] - 2)
        & (visible_hits <= visible_hits[0] + 1)
    )
    # Column 0 is always the historical control, never a restart candidate.
    allowed[:2] = False
    eligible = np.flatnonzero(allowed & (values > values[1] + 0.002))
    winner = int(eligible[values[eligible].argmax()]) if len(eligible) else 1
    return winner, dict(
        value=values.tolist(),
        eligible=eligible.tolist(),
        wind_success=success.tolist(),
        wind_contact=collisions.tolist(),
        visible=visible.tolist(),
        visible_contacts=visible_hits.tolist(),
    )


@dataclass
class Search:
    """Pure ask/tell interface. Snapshots replay from the score ledger alone."""

    generation: int = 0
    center: np.ndarray = field(default_factory=lambda: np.zeros(DIM))
    probes: list = field(default_factory=list)
    comparison: list = field(default_factory=list)
    decisions: list = field(default_factory=list)

    def _finalists(self):
        if len(self.probes) != 4:
            raise ValueError("incomplete search block")
        dx = np.zeros(DIM)
        trials = []
        for j, (points, values) in enumerate(self.probes):
            w = 0.8 / 3 if j < 3 else 0.2
            for k in (2, 4, 6):
                delta = points[k] - points[k + 1]
                direction = delta / max(1e-12, np.linalg.norm(delta))
                dx += w * np.clip((values[k] - values[k + 1]) / 0.10, -1, 1) * direction
            for k in range(2, POP):
                trials.append(((values[k] - values[1]) * w, points[k]))
        trials.sort(key=lambda e: -round(e[0], 11))
        winner = trials[0][1]
        elite = np.mean([x for _, x in trials[:4]], axis=0)
        jump = dx / max(0.05, float(np.linalg.norm(dx))) * _radius(self.generation // 8)
        return np.stack(
            (
                self.center + 0.5 * jump,
                self.center + jump,
                self.center + 1.5 * jump,
                winner,
                elite,
                0.5 * (winner + self.center),
            )
        )

    def ask(self):
        t = self.generation
        if t >= STEPS:
            raise ValueError("finished")
        block, i = divmod(t, 8)
        if i < 4:
            d = _directions(block)[3 * i : 3 * i + 3] * _radius(block)
            x = self.center + np.stack((d, -d), axis=1).reshape(6, DIM)
        else:
            x = self._finalists()
        return _clamp(np.concatenate((np.zeros((1, DIM)), self.center[None], x)))

    def tell(self, motion, rows):
        points = self.ask()
        values = score(motion, rows)
        i = self.generation % 8
        if i < 4:
            self.probes.append((points, values))
        else:
            self.comparison.append((motion.copy(), rows.copy()))
            if i == 7:
                k, report = compare_proposals(self.comparison)
                self.center = points[k].copy()
                self.decisions.append(
                    dict(step=self.generation + 1, winner=k, center=self.center.tolist(), **report)
                )
                self.probes.clear()
                self.comparison.clear()
        self.generation += 1
        return values

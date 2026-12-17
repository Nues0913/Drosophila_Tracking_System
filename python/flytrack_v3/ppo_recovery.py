"""Registered pursuit trials, limited to the training reward and the loss.

The original four-world collector, teacher labels, PPO distribution, DN
projection and controller state are common to the three treatments.
"""

import math

import torch
from flytrack_v2.train.config import SCENARIO_NAMES, WORLD_NAMES
from torch.nn import functional as F

from . import ppo_barrier, ppo_pathwise, ppo_wave2

ARMS = ("barrier", "pathwise", "impulse")
ALGORITHM = "circuit-recovery-development"
REGISTRATION = "eef735d"
HOLDOUT = 98300
TICKS = 8
DT = 0.05
SCALE = 0.20
EARLY_WEIGHT = 4.0
COEFFICIENT = {"pathwise": 2.0, "impulse": 0.20}
PATH_COUNTS = tuple("recovery_" + k for k in ppo_pathwise.COUNTS)
TURN_COUNTS = ("recovery_windows", "recovery_early")
BASE_TEACHER = "conflict"


def recipe(arm):
    if arm == "barrier":
        change = ppo_barrier.recipe()
    elif arm == "pathwise":
        change = dict(ppo_pathwise.recipe(), coefficient=COEFFICIENT[arm])
    elif arm == "impulse":
        change = dict(
            name="integrated-wind-turn-v1",
            coefficient=COEFFICIENT[arm],
            duration_steps=TICKS,
            scale_rad=SCALE,
            dt_s=DT,
            early_interval=[160, 240],
            early_weight=EARLY_WEIGHT,
            stride=1,
            cases=[1],
            groups=[1, 2],
            world="wind",
        )
    else:
        raise ValueError("unregistered pursuit intervention")
    return dict(
        arm=arm,
        registration=REGISTRATION,
        start=ppo_wave2.START,
        checkpoint_units=96,
        base=ppo_wave2.recipe(BASE_TEACHER),
        change=change,
    )


def configure(base, arm):
    # Preserve the existing Wave 2 envelope and its stricter provenance checks.
    return dict(ppo_wave2.configure(base, BASE_TEACHER), wave2=recipe(arm))


def check_worlds(collector):
    """The short-window surrogate is defined for exactly this geometry."""
    if len(collector.worlds) != 4:
        raise ValueError("expected four matched worlds")
    for w in collector.worlds:
        lim = w.limits
        actual = (
            w.contract.control_dt,
            w.episode_seconds,
            w.agent_radius,
            w.target_radius,
            w.trajectory.speed_m_s,
            lim.v_max,
            lim.omega_max,
            lim.linear_accel_max,
            lim.angular_accel_max,
        )
        if (
            tuple(w.walls) != tuple(collector.walls)
            or w.reward_kind != "track_v2"
            or not all(
                math.isclose(x, y, rel_tol=1e-7)
                for x, y in zip(
                    actual, (DT, 60.0, 0.18, 0.15, 0.2, 0.5, 1.5, 1.0, 3.0), strict=True
                )
            )
        ):
            raise ValueError("pursuit task or physical limits changed")


@torch.no_grad()
def impulse_windows(batch, tags):
    """Select label-side windows only, independently of the target's pose.

    Include *all* sustained detections meeting the rule, not only those
    where the teacher and true target would have agreed.
    """
    code, group, labels = batch.code, batch.speed_group, batch.turn_label
    stop, cut = batch.terminated, batch.truncated
    if (
        group.ndim != 2
        or group.shape[0] != 32
        or code.shape != (*group.shape, 298)
        or tags.shape != (group.shape[1], 3)
        or labels.shape != group.shape
        or batch.features.shape != (*group.shape, 24)
        or any(t.shape != group.shape or t.dtype != torch.bool for t in (stop, cut))
        or any(t.requires_grad for t in (batch.features, group, labels, code, tags))
        or any(t.device != code.device for t in (batch.features, labels, group, stop, cut))
    ):
        raise ValueError("incompatible impulse replay")
    wind = tags[:, 0].to(code.device) == WORLD_NAMES.index("wind")
    occ = tags[:, 2].to(code.device) == SCENARIO_NAMES.index("occlusion")
    present = (group == 1) | (group == 2)
    times = batch.features[..., 23] * (60.0 / DT)
    tick = times.round().long()
    if not (
        torch.isfinite(times).all()
        & torch.isfinite(labels).all()
        & ((times - tick).abs() < 0.001).all()
        & (~present | (occ & (tick >= 160) & (tick < 760) & (batch.features[..., 16] == 1))).all()
        & (labels.abs() <= 1.50001).all()
    ):
        raise ValueError("misaligned pupil and observation teacher")
    valid = present & wind & (code[..., 296] > 0.5) & (code[..., 297] > 0.5) & ~stop & ~cut
    window = valid.unfold(0, TICKS, 1).all(-1)
    start = tick[: len(window)]
    aligned = (
        tick.unfold(0, TICKS, 1) == start[..., None] + torch.arange(TICKS, device=code.device)
    ).all(-1)
    if (window & ~aligned).any():
        raise ValueError("window crosses an episode boundary")
    early = window & (start >= 160) & (start + TICKS <= 240)
    return window.to(code) + (EARLY_WEIGHT - 1.0) * early.to(code)


def angular_cost(turn, labels, weights):
    if (
        labels.shape != turn.shape
        or turn.ndim != 2
        or labels.requires_grad
        or weights.requires_grad
        or weights.shape != (len(turn) - TICKS + 1, turn.shape[1])
    ):
        raise ValueError("malformed integrated steering supervision")
    impulse = (turn - labels).unfold(0, TICKS, 1).sum(-1) * DT
    cost = F.huber_loss(impulse / SCALE, torch.zeros_like(impulse), reduction="none")
    return (cost * weights).sum() / weights.sum().clamp_min(1)


class Auxiliary:
    """Per-update data only. No state is carried into the next collection."""

    def __init__(self, arm, batch, tags, walls):
        self.arm = arm
        if arm == "pathwise":
            self.data = ppo_pathwise.prepare(batch, tags, walls)
            self.counts = torch.zeros(len(PATH_COUNTS), device=batch.code.device, dtype=torch.int64)
        elif arm == "impulse":
            self.windows = impulse_windows(batch, tags)
        else:
            raise ValueError("only pathwise and impulse add an actor loss")
        self.loss_sum = batch.code.new_zeros(())
        self.minibatches = 0

    def loss(self, mode, labels, rows):
        if self.arm == "pathwise":
            raw, counts = ppo_pathwise.loss(mode, self.data, rows)
            self.counts += counts.detach()
        else:
            raw = angular_cost(mode[..., 1], labels, self.windows[:, rows])
        added = COEFFICIENT[self.arm] * raw
        self.loss_sum += added.detach()
        self.minibatches += 1
        return added

    def metrics(self):
        if not self.minibatches:
            raise ValueError("no training minibatches")
        out = {"recovery_loss": self.loss_sum / self.minibatches}
        if self.arm == "pathwise":
            out.update(zip(PATH_COUNTS, self.counts, strict=True))
        else:
            out.update(
                zip(TURN_COUNTS, ((self.windows > 0).sum(), (self.windows > 1).sum()), strict=True)
            )
        return out


def check_metrics(row, arm, actor_on, cfg):
    ppo_barrier.check_metrics(row, arm == "barrier")
    keys = {k for k in row if k.startswith("recovery_")}
    if not actor_on or arm not in COEFFICIENT:
        if keys:
            raise ValueError("unexpected recovery metrics")
        return
    names = PATH_COUNTS if arm == "pathwise" else TURN_COUNTS
    if keys != {"recovery_loss", *names} or any(
        not math.isfinite(row[k]) or row[k] < 0 or int(row[k]) != row[k] for k in names
    ):
        raise ValueError("missing or invalid recovery counts")
    loss = row["recovery_loss"]
    if not math.isfinite(loss) or not 0 <= loss <= COEFFICIENT[arm] * (
        1.00001 if arm == "pathwise" else 5.5001
    ):
        raise ValueError("invalid recovery cost")
    if arm == "pathwise":
        total, active, starts, first, absorbed = (row[k] for k in names)
        epochs = row["epochs_run"]
        if not (
            epochs >= 1
            and total == active + absorbed
            and first <= starts <= active <= total
            and total <= cfg["rows"] * 32 * epochs
            and total % epochs == 0
            and starts % epochs == 0
            and total <= 16 * starts
            and absorbed <= 15 * first
        ):
            raise ValueError("inconsistent short-window accounting")
    else:
        total, early = (row[k] for k in names)
        if not (early <= total <= cfg["rows"] * (32 - TICKS + 1)):
            raise ValueError("inconsistent impulse accounting")
    if not total and loss != 0:
        raise ValueError("loss without selected windows")

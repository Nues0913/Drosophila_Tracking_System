"""Registered development-only PPO treatments. No policy or inference entry point."""

import math
import time

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.interfaces import reset_rows
from torch.nn import functional as F

from . import ppo_wave2
from .circuit import PLASTIC, changes, fingerprint, frozen_fingerprint, install

REGISTRATION = "1e7ecac"
ALGORITHM = "circuit-bias3-development"
ARMS = ("split", "protect", "combine")
HOLDOUT = 96700
REFERENCE = "92a7c8003622323421625ae872082573d0db965634704d49af9937f00389cf0c"
REF_DYNAMICS = "54a9648a3f7fea47a862dc7be7ebd887f566bc6461eeb9b49cd29c6b0e75d55c"
WIDTH = 10
CLIP = 0.5
MIN_SPEED = 0.232
MAX_TURN = 0.20
MARGIN = 0.002
SCALE = 0.020
WEIGHT = 0.020
FLOOR = 0.05
VECTORS = (*PLASTIC, ppo_wave2.BIAS)
GROUPS = ("core", "bias")
FIELDS = tuple(f"{group}_{stage}" for stage in ("pre", "post") for group in GROUPS) + tuple(
    f"{name}_{suffix}"
    for suffix in ("pre", "post", "step_l2", "from_start_rms", "from_start_max")
    for name in VECTORS
)
COUNTS = ("b3_selected", "b3_reference", "b3_excess", "b3_hinge", "b3_loss")


def recipe(arm):
    if arm not in ARMS:
        raise ValueError("unknown final bias arm")
    guide = arm != "split"
    return dict(
        arm=arm,
        registration=REGISTRATION,
        clip=[CLIP, CLIP],
        guard=dict(
            reference=REFERENCE,
            dynamics=REF_DYNAMICS,
            consecutive_weak=WIDTH,
            min_speed=MIN_SPEED,
            max_turn=MAX_TURN,
            margin=MARGIN,
            scale=SCALE,
            weight=WEIGHT,
            denominator_floor=FLOOR,
        )
        if guide
        else None,
        conflict=ppo_wave2.recipe("conflict") if arm == "combine" else None,
    )


def configure(base, arm):
    if base["grad_clip"] != CLIP:
        raise ValueError("different PPO norm bound")
    return dict(ppo_wave2.configure(base, "bias"), bias3=recipe(arm))


def eligible_group(group, valid, end, tail):
    """A terminal action counts, but its weak history cannot enter another episode."""
    if (
        group.ndim != 2
        or group.shape != valid.shape
        or group.shape != end.shape
        or valid.dtype != torch.bool
        or end.dtype != torch.bool
        or tail.shape != (WIDTH - 1, group.shape[1])
        or tail.dtype != torch.bool
    ):
        raise ValueError("invalid chase window")
    weak = (group == 2) & valid
    joined = torch.cat((tail, weak & ~end))
    preceding = joined[:-1].unfold(0, WIDTH - 1, 1).all(-1)
    return weak & preceding, joined[-(WIDTH - 1) :].clone()


def selection(eligible, mode):
    if mode.requires_grad or mode.shape != (*eligible.shape, 2) or eligible.dtype != torch.bool:
        raise ValueError("expected detached reference actions")
    return eligible & (mode[..., 0] >= MIN_SPEED) & (mode[..., 1].abs() <= MAX_TURN)


def penalty(speed, ref, active):
    if (
        ref.requires_grad
        or speed.shape != ref.shape
        or speed.shape != active.shape
        or active.dtype != torch.bool
    ):
        raise ValueError("invalid one-sided reference")
    x = (ref - speed - MARGIN).clamp_min(0).masked_fill(~active, 0)
    count = active.sum().clamp_min(FLOOR * active.numel())
    term = F.huber_loss(x / SCALE, torch.zeros_like(speed), reduction="sum")
    return WEIGHT * term / count, x.detach().sum(), (x > 0).sum()


@torch.no_grad()
def split_step(optimizer, params, origins):
    """Two independent projections of raw gradients and exactly one Adam step."""
    if (
        len(params) != 4
        or len(origins) != 4
        or len(optimizer.param_groups) != 4
        or any(
            len(g["params"]) != 1 or x is not g["params"][0] or x.grad is None
            for g, x in zip(optimizer.param_groups, params, strict=True)
        )
        or len(set(map(id, params))) != 4
    ):
        raise ValueError("expected three core vectors and a distinct bias")
    old = [p.detach().clone() for p in params]

    def lengths():
        ns = torch.stack([p.grad.norm() for p in params])
        return torch.stack([ns[:3].norm(), ns[3]]), ns

    pre, u = lengths()
    if not bool(torch.isfinite(pre).all()):
        raise ValueError("nonfinite bias study gradients")
    torch.nn.utils.clip_grads_with_norm_(params[:3], CLIP, pre[0])
    torch.nn.utils.clip_grads_with_norm_(params[3:], CLIP, pre[1])
    post, v = lengths()
    optimizer.step()  # includes registered post-step physiological projection
    steps = torch.stack([(p - a).norm() for p, a in zip(params, old, strict=True)])
    shifted = [p - b for p, b in zip(params, origins, strict=True)]
    rms = torch.stack([d.square().mean().sqrt() for d in shifted])
    peaks = torch.stack([d.abs().max() for d in shifted])
    # Joint length here is strictly diagnostic. Never clip the union.
    return pre.norm(), torch.cat([pre, post, u, v, steps, rms, peaks])


def checked_policy(build, source, student):
    if not source or file_sha256(source) != REFERENCE:
        raise ValueError("expected verified A-3 reference")
    actor = build().policy.eval().requires_grad_(False)
    if (
        actor.variant != "VO2"
        or actor.config.init_seed != 1
        or frozen_fingerprint(actor) != frozen_fingerprint(student)
        or {id(p) for p in actor.parameters()} & {id(p) for p in student.parameters()}
    ):
        raise ValueError("unmatched or aliased reference")
    install(actor, torch.load(source, weights_only=True, map_location="cpu"))
    if fingerprint(changes(actor)) != REF_DYNAMICS:
        raise ValueError("reference dynamics mismatch")
    actor.refresh_rest_state(full=True)
    return actor


@torch.no_grad()
def follow(reference, code, end, state, initial):
    """Only frozen sensory codes reach this circuit. Reset after the final action."""
    if (
        code.requires_grad
        or code.shape[:2] != end.shape
        or end.dtype != torch.bool
        or code.shape[-1] != 298
    ):
        raise ValueError("invalid reference replay")
    outputs = []
    for x, reset in zip(code, end, strict=True):
        step = reference.forward_code(x, state)
        outputs.append(step.dist.mode())
        state = reset_rows(step.central_state, initial, reset)
    return torch.stack(outputs), state


class Training:
    """Collector-side state with explicit checkpointing, never attached to an actor."""

    def __init__(self, cfg, student, reference):
        self.arm = cfg["bias3"]["arm"]
        if (reference is None) != (self.arm == "split"):
            raise ValueError("wrong reference for this arm")
        self.reference = reference
        self.rows = cfg["rows"]
        self.device = student.core.bias.device
        self.params = [dict(student.named_parameters())[k] for k in VECTORS]
        self.origins = [p.detach().clone() for p in self.params]
        self.log = []
        if reference is not None:
            self.frozen = frozen_fingerprint(reference)
            self.initial = reference.initial_central_state(self.rows, self.device)
            self.central = self.initial.clone()
            self.tail = torch.zeros((WIDTH - 1, self.rows), dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def observe(self, rollout):
        self.records = []
        self.reference_seconds = 0.0
        if self.reference is None:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        end = rollout.terminated | rollout.truncated
        mode, self.central = follow(self.reference, rollout.code, end, self.central, self.initial)
        valid = rollout.code[..., 296] > 0.5
        eligible, self.tail = eligible_group(rollout.speed_group, valid, end, self.tail)
        self.select = selection(eligible, mode)
        self.speed = mode[..., 0].contiguous()
        self.costs = []
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.reference_seconds = time.perf_counter() - start

    def loss(self, speed, rows):
        if self.reference is None:
            return speed.new_zeros(())
        term, excess, active = penalty(speed, self.speed[:, rows], self.select[:, rows])
        self.costs.append(torch.stack([term.detach(), excess, active]))
        return term

    def step(self, optimizer):
        norm, record = split_step(optimizer, self.params, self.origins)
        self.records.append(record)
        return norm

    def metrics(self):
        trace = torch.stack(self.records)
        self.log.append(trace.cpu())
        z = {f"b3_{name}": x for name, x in zip(FIELDS[:4], trace[:, :4].mean(0), strict=True)}
        if self.reference is not None:
            costs = torch.stack(self.costs)
            z.update(
                b3_selected=self.select.sum(),
                b3_reference=self.speed.masked_fill(~self.select, 0).sum(),
                b3_excess=costs[:, 1].sum(),
                b3_hinge=costs[:, 2].sum(),
                b3_loss=costs[:, 0].mean(),
            )
        return z

    def checkpoint(self):
        sample = torch.cat(self.log, 0) if self.log else torch.empty((0, len(FIELDS)))
        packet = dict(columns=list(FIELDS), trace=sample)
        if self.reference is not None:
            if (
                fingerprint(changes(self.reference)) != REF_DYNAMICS
                or frozen_fingerprint(self.reference) != self.frozen
                or any(x.requires_grad for x in self.reference.parameters())
            ):
                raise ValueError("changed frozen reference")
            packet.update(
                central=self.central.detach().cpu(), weak=self.tail.cpu(), reference=REFERENCE
            )
        return packet

    def restore(self, saved):
        self.log = [saved["trace"]]
        if self.reference is not None:
            self.central = saved["central"].to(self.device).clone()
            self.tail = saved["weak"].to(self.device).clone()


def validate_metrics(row, arm, on, cfg):
    keys = {k for k in row if k.startswith("b3_")}
    expected = {f"b3_{k}" for k in FIELDS[:4]} if arm and on else set()
    if arm in ("protect", "combine") and on:
        expected.update(COUNTS)
    if keys != expected or any(not math.isfinite(row[k]) or row[k] < 0 for k in keys):
        raise ValueError("unregistered bias measurements")
    if not keys:
        return
    if max(row["b3_core_post"], row["b3_bias_post"]) > CLIP + 1e-5:
        raise ValueError("invalid clip record")
    if arm != "split":
        n, v, e, h, loss = (row[k] for k in COUNTS)
        if (
            int(n) != n
            or n > cfg["rows"] * cfg["rollout_steps"]
            or int(h) != h
            or h > n * row["epochs_run"]
            or not MIN_SPEED * n - 0.01 <= v <= 0.5 * n + 0.01
            or e > 0.5 * h + 0.01
            or (not h and (loss or e))
            or loss > WEIGHT * 0.5 / SCALE
        ):
            raise ValueError("invalid chase coverage")


def validate(saved, cfg, actor_steps):
    spec = cfg.get("bias3")
    if spec is None:
        if "bias3" in saved:
            raise ValueError("unexpected training reference")
        return
    packet = saved.get("bias3", {})
    guided = spec["arm"] != "split"
    expected = {"columns", "trace"} | ({"central", "weak", "reference"} if guided else set())
    if set(packet) != expected or packet["columns"] != list(FIELDS):
        raise ValueError("invalid bias attribution checkpoint")
    q = packet["trace"]
    if (
        q.shape != (actor_steps, len(FIELDS))
        or q.dtype != torch.float32
        or not torch.isfinite(q).all()
        or (q < 0).any()
    ):
        raise ValueError("incomplete gradient trace")
    if actor_steps:
        for x, ind in ((q[:, 4:8], 0), (q[:, 8:12], 2)):
            lengths = torch.stack((x[:, :3].norm(dim=1), x[:, 3]), dim=1)
            if not torch.allclose(lengths, q[:, ind : ind + 2], rtol=3e-5, atol=1e-6):
                raise ValueError("gradient grouping mismatch")
        scales = (CLIP / (q[:, :2] + 1e-6)).clamp_max(1)
        if (
            not torch.allclose(
                q[:, 4:8] * scales[:, [0, 0, 0, 1]], q[:, 8:12], rtol=3e-5, atol=2e-6
            )
            or (q[:, -1] > ppo_wave2.BIAS_RADIUS + 1e-6).any()
        ):
            raise ValueError("wrong gradient projection")
    if guided:
        central, tail = packet["central"], packet["weak"]
        if (
            packet["reference"] != REFERENCE
            or central.shape != (cfg["rows"], 8792)
            or central.dtype != torch.float32
            or central.requires_grad
            or not central.isfinite().all()
            or tail.dtype != torch.bool
            or tail.shape != (WIDTH - 1, cfg["rows"])
        ):
            raise ValueError("invalid frozen-reference history")

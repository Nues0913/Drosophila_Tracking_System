"""Two disjoint training comparisons. Neither has a deployment pathway.

All three biological vectors are optimized as in the frozen-readout control.
Add either the two original speed scalars or the original cell-type bias.
Capture the four swaps and a rescue without changing stored actor histories.
"""

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    PLASTIC,
    changes,
    check_anatomy,
    fingerprint,
    frozen_fingerprint,
    install,
    load_circuit,
)
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.ordered import OrderedInference
from flytrack_v3.plasticity import Fit, Plasticity
from flytrack_v3.stability import quiet
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import target, training_set
from scripts.v3.circuit_fit import METRICS, objective, refresh_starts, restore_vectors, stratified
from scripts.v3.circuit_history import reference
from scripts.v3.circuit_io import read, save_state, write_new
from scripts.v3.circuit_world import DEV

STUDY = "circuit-single-factor"
# Parameter count, LR relative to the ordinary gain, allowed absolute movement.
EXTRAS = {"readout.speed_weight": (2, 1.0, 0.05), "core.bias": (1847, 0.1, 0.01)}
FIELDS = (*METRICS, "factor_grad_norm_after_clip")
CONDITIONS = ("parent", "extra", "three", "joint")


def parameter(p, name):
    if name not in EXTRAS:
        raise ValueError("only one registered extra group is allowed")
    value = dict(p.named_parameters())[name]
    if value.shape != (EXTRAS[name][0],):
        raise ValueError("unexpected anatomical group size")
    return value


def values(p, name):
    return {**changes(p), name: parameter(p, name).detach().cpu().clone()}


@torch.no_grad()
def apply_arm(p, name, original, updated, arm):
    if arm not in CONDITIONS:
        raise ValueError("unknown factor arm")
    x = parameter(p, name)
    for state in (original, updated):
        if (
            set(state) != {*PLASTIC, name}
            or state[name].shape != x.shape
            or state[name].dtype != x.dtype
            or not state[name].isfinite().all()
        ):
            raise ValueError("unregistered experimental coordinates")
    if (updated[name] - original[name]).abs().max() > EXTRAS[name][2] + 1e-6:
        raise ValueError("extra group outside comparison radius")
    core = updated if arm in ("three", "joint") else original
    extra = updated if arm in ("extra", "joint") else original
    install(p, {k: core[k] for k in PLASTIC})
    x.copy_(extra[name])


class AdditionalGroup(Plasticity):
    def __init__(self, circuit, cfg, name):
        super().__init__(circuit, cfg)
        self.name = name
        x = parameter(self.p, name)
        _, rate, radius = EXTRAS[name]
        if name == "core.bias" and rate != self.p.config.bias_lr_scale:
            raise ValueError("unexpected V2 bias rate")
        self.origin[name] = x.detach().clone()
        self.radii[name] = radius
        # The existing clip and project loops include all entries in self.params.
        self.params[name] = x.requires_grad_()
        self.optimizer.add_param_group(dict(params=[x], lr=cfg.lr * rate))

    def update(self, data, labels, weights):
        row = super().update(data, labels, weights)
        grad = self.params[self.name].grad
        if grad is None:
            raise ValueError("disconnected experimental group")
        return torch.cat((row, grad.norm().detach().view(1)))

    @torch.no_grad()
    def audit(self):
        check_anatomy(self.p)
        x = self.params[self.name]
        saved = x.detach().clone()
        initial = self.origin[self.name]
        delta = (saved - initial).abs()
        if (
            not saved.isfinite().all()
            or delta.max() > self.radii[self.name] + 1e-6
            or not delta.count_nonzero()
            or {k for k, t in self.p.named_parameters() if t.requires_grad} != {*PLASTIC, self.name}
        ):
            raise ValueError("unexpected set of changed parameters")
        # Check every other frozen byte with the primary audit after restoring
        # only the registered extra group, then put the actual factor back.
        current = frozen_fingerprint(self.p)
        grad = x.grad
        try:
            x.copy_(initial)
            x.grad = None
            x.requires_grad_(False)
            summary = super().audit()
        finally:
            x.copy_(saved)
            x.requires_grad_(True)
            x.grad = grad
        if frozen_fingerprint(self.p) != current or current == self.frozen:
            raise ValueError("inexact factor restoration")
        summary["frozen_after_factor_removal"] = summary.pop("frozen")
        summary["actual_nonvector_hash"] = current
        summary["effective_coordinates"] += x.numel()
        summary["updates"][self.name] = dict(
            changed=int(delta.count_nonzero()), max_abs=float(delta.max())
        )
        return summary


@torch.no_grad()
def replay_arms(learner, data, labels, parent):
    p, name, burn = learner.p, learner.name, learner.cfg.burn
    fitted = values(p, name)
    idx, masks = stratified(data, burn)
    scores, actions = {}, {}
    with OrderedInference(16) as order:
        try:
            for arm in ("joint", "parent", "extra", "three"):
                apply_arm(p, name, parent, fitted, arm)
                prediction, stats = objective(p, data, labels, idx, masks, burn)
                scores[arm] = stats
                actions[arm] = prediction
        finally:
            apply_arm(p, name, parent, fitted, "joint")
        rescue, restored = objective(p, data, labels, idx, masks, burn)
    if (
        order.calls != 5 * data["code"].shape[1] * p.core.substeps
        or scores["joint"] != restored
        or fingerprint(values(p, name)) != fingerprint(fitted)
    ):
        raise ValueError("failed joint restoration")
    torch.testing.assert_close(rescue, actions["joint"], atol=0, rtol=0)
    deltas = {
        arm: {
            k: (actions["joint"] - actions[arm])[valid].abs().mean(0).tolist()
            for k, valid in masks.items()
        }
        for arm in ("parent", "extra", "three")
    }
    return dict(
        arms=scores,
        rescued=restored,
        restoration_error=0.0,
        sequence_indices=idx.tolist(),
        action_mae_to_joint=deltas,
        burn=burn,
        multiplications=order.calls,
    )


def checkpoint(folder, card):
    path = folder / "checkpoint.pt"
    if file_sha256(path) != card["checkpoint"]:
        raise ValueError("wrong checkpoint hash")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["identity"] != card["identity"]
        or state["step"] != card["step"]
        or len(state["history"]) != card["step"]
        or fingerprint(state["weights"]) != card["dynamics"]
    ):
        raise ValueError("inconsistent checkpoint")
    return state


def load_study(circuit, folder):
    """Verify the full set before any coefficient or bias enters a research replay."""
    p = circuit.policy
    card = read(folder / "model_card.json")
    info = card["identity"]
    name = info["extra"]
    if (
        info.get("world_version") != WORLD_VERSION
        or info.get("frozen_version") != FROZEN_VERSION
        or info["study"] != STUDY
        or info["protocol"] != file_sha256(DEV)
        or info["seed"] != p.config.init_seed
        or info["variant"] != p.variant
        or info["parent"] != circuit.parent_digest
        or info["frozen"] != frozen_fingerprint(p)
        or info["initial"] != circuit.initial_dynamics
        or fingerprint(changes(p)) != circuit.initial_dynamics
        or file_sha256(folder / "vectors.pt") != card["vectors"]
        or card["step"] != card["audit"]["step"]
        or not card["audit"]["neutral"]["eligible"]
        or card["replay"]["restoration_error"] != 0
    ):
        raise ValueError("inconsistent research artifact")
    original = values(p, name)
    updated = torch.load(folder / "vectors.pt", map_location="cpu", weights_only=True)
    if fingerprint(updated) != card["dynamics"]:
        raise ValueError("unverified extra parameter")
    apply_arm(p, name, original, updated, "joint")
    check_anatomy(p)
    if card["audit"]["actual_nonvector_hash"] != frozen_fingerprint(p) or card["audit"]["neutral"][
        "dynamics"
    ] != fingerprint(changes(p)):
        raise ValueError("changed parameters")
    return card, original, updated


def setup(circuit, args):
    p = circuit.policy
    data, inputs = training_set(circuit, args.data, p.log_std.device)
    control = restore_vectors(circuit, args.control)
    baseline = checkpoint(args.control, control)
    info = control["identity"]
    options = Fit(**info["fit"])
    if (
        info.get("algorithm")
        or not control["audit"]["neutral"]["eligible"]
        or control["step"] != 96
        or info["refresh_every"] != 48
        or options != Fit(lr=0.0001, chemical_factor=10, visible_kl=32)
        or info["data"] != [m["sha256"] for m in inputs]
        or len(inputs) != 8
        or any(m["chunk"] != 80 for m in inputs)
        or [m["world"] for m in inputs] != ["wind", "v1compat"] * 4
    ):
        raise ValueError("require the registered fourth-round control")
    # Derive the original parent and reconstruction from a fresh, untouched circuit.
    parent = load_circuit(args.models, REGISTRY, "VO2", args.seed, p.log_std.device)
    policy = parent.policy
    original = values(policy, args.extra)
    learner = AdditionalGroup(parent, options, args.extra)
    ref, peak = reference(policy, data)
    data["reference"] = ref["mean"]
    source = restore_vectors(parent, args.start)
    if (
        source["vectors"] != info["warm_start"]
        or source["dynamics"] != info["original"]
        or not source["audit"]["neutral"]["eligible"]
        or any(m["source"] != source["dynamics"] for m in inputs[-2:])
    ):
        raise ValueError("unmatched warm start or student data")
    use = data["live"][:, options.burn]
    data = {k: x[use] for k, x in data.items()}
    identity = dict(
        world_version=WORLD_VERSION,
        frozen_version=FROZEN_VERSION,
        study=STUDY,
        revision=args.revision,
        protocol=file_sha256(DEV),
        seed=args.seed,
        variant=policy.variant,
        parent=parent.parent_digest,
        frozen=learner.frozen,
        initial=parent.initial_dynamics,
        extra=args.extra,
        extra_lr=options.lr * EXTRAS[args.extra][1],
        radius=EXTRAS[args.extra][2],
        control=control["vectors"],
        control_checkpoint=control["checkpoint"],
        warm_start=source["vectors"],
        fit=asdict(options),
        data=info["data"],
        samples=info["samples"],
        every=48,
        device=policy.log_std.device.type,
        torch=str(torch.__version__),
    )
    return parent, learner, original, data, peak, identity, baseline["sampler"]


def train(args):
    disable_tf32()
    torch.set_num_threads(1)
    control = load_circuit(args.models, REGISTRY, "VO2", args.seed, args.device)
    c, learner, original, data, peak, identity, sampler = setup(control, args)
    del control
    p = c.policy
    labels, weights = target(data, teacher="paper")
    history, elapsed = [], 0.0
    if args.resume:
        card, _, _ = load_study_from_start(c, original, args.resume)
        saved = checkpoint(args.resume, card)
        if saved["identity"] != identity or saved["step"] != 48:
            raise ValueError("incompatible intermediate fit")
        learner.optimizer.load_state_dict(saved["optimizer"])
        learner.generator.set_state(saved["sampler"])
        if len(learner.optimizer.state) != 4 or any(
            int(v["step"]) != 48 for v in learner.optimizer.state.values()
        ):
            raise ValueError("wrong optimizer state")
        history, learner.step, elapsed = saved["history"], saved["step"], card["fit_seconds"]
        if any(
            len(row) != len(FIELDS) or not all(map(math.isfinite, row)) for row in history
        ) or learner.audit() != {k: v for k, v in card["audit"].items() if k != "neutral"}:
            raise ValueError("inconsistent model progress")
    if learner.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while learner.step < 96:
        start = time.monotonic()
        high = refresh_starts(p, data)
        batch = torch.stack([learner.update(data, labels, weights) for _ in range(48)]).cpu()
        elapsed += time.monotonic() - start
        if not batch.isfinite().all():
            raise ValueError("nonfinite training objective")
        history.extend(batch.tolist())
        step = learner.step
        state = learner.generator.get_state()
        if step == 96 and not torch.equal(state, sampler):
            raise ValueError("unmatched minibatch generator")
        audit = learner.audit()
        audit["neutral"] = quiet(c)
        if not audit["neutral"]["eligible"]:
            write_new(args.out / f"unstable-{step}.json", dict(identity=identity, audit=audit))
            raise ValueError("failed neutral-state test")
        test = replay_arms(learner, data, labels, original)
        weights_now = values(p, args.extra)
        folder = args.out / str(step)
        folder.mkdir(parents=True, exist_ok=False)
        sha = save_state(folder / "vectors.pt", weights_now)
        digest = save_state(
            folder / "checkpoint.pt",
            dict(
                identity=identity,
                step=step,
                weights=weights_now,
                optimizer=learner.optimizer.state_dict(),
                sampler=state,
                history=history,
            ),
        )
        card = dict(
            identity=identity,
            step=step,
            audit=audit,
            replay=test,
            vectors=sha,
            checkpoint=digest,
            dynamics=fingerprint(weights_now),
            fit_seconds=elapsed,
            history_fields=list(FIELDS),
            last_block=dict(zip(FIELDS, batch.mean(0).tolist(), strict=True)),
            training_history_peak=high,
            reference_history_peak=peak,
            sampler_matched=step == 96,
            peak_allocated_mib=(
                torch.cuda.max_memory_allocated() / 2**20 if learner.device.type == "cuda" else None
            ),
        )
        h = write_new(folder / "model_card.json", card)
        print("CHECKPOINT", step, digest, h, sha, round(elapsed, 2), flush=True)


def load_study_from_start(circuit, original, folder):
    install(circuit.policy, {k: original[k] for k in PLASTIC})
    return load_study(circuit, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "control", "start", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--extra", choices=list(EXTRAS), required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, choices=[1], default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--resume", type=Path)
    train(parser.parse_args())

"""Fit and checkpoint just the biological parameters on recorded sensor sequences."""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import latents
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    PLASTIC,
    changes,
    fingerprint,
    frozen_fingerprint,
    install,
)
from flytrack_v3.control_modalities import restrictions
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.ordered import OrderedInference
from flytrack_v3.plasticity import Plasticity
from flytrack_v3.stability import quiet
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_data import join_history, target, training_set
from scripts.v3.circuit_history import reference
from scripts.v3.circuit_io import read, save_state, write_new
from scripts.v3.circuit_windows import D3, overlap_windows
from scripts.v3.circuit_world import DEV

METRICS = (
    "loss",
    "nll",
    "activity_penalty",
    "grad_norm",
    *PLASTIC,
    "pair",
    "pair_steps",
    "visible_kl",
    "supervised_cost",
)


def restore_vectors(circuit, folder):
    """Load the frozen parent's matching three-vector update, excluding optimizer state."""
    folder = Path(folder)
    card = read(folder / "model_card.json")
    ident = card["identity"]
    policy = circuit.policy
    if (
        ident.get("world_version") != WORLD_VERSION
        or ident.get("frozen_version") != FROZEN_VERSION
        or ident["study"] != "circuit-development"
        or ident["protocol"] != file_sha256(DEV)
        or ident["variant"] != policy.variant
        or ident["seed"] != policy.config.init_seed
        or ident["parent"] != circuit.parent_digest
        or ident["frozen"] != frozen_fingerprint(policy)
        or file_sha256(folder / "vectors.pt") != card["vectors"]
        or card["step"] != card["audit"]["step"]
    ):
        raise ValueError("mismatched circuit artifact")
    tensors = torch.load(folder / "vectors.pt", map_location="cpu", weights_only=True)
    if fingerprint(tensors) != card["dynamics"]:
        raise ValueError("wrong dynamics hash")
    install(policy, tensors)
    return card


def require_refresh_boundary(step, interval):
    """A partial final block did not refresh its sequence starts at that step."""
    if (
        type(step) is not int
        or type(interval) is not int
        or step < 1
        or interval < 1
        or step % interval
    ):
        raise ValueError("resume DAgger only at a refresh_every boundary")


def resume_fit(circuit, learner, folder, identity):
    card = restore_vectors(circuit, folder)
    require_refresh_boundary(card["step"], identity["refresh_every"])
    path = Path(folder) / "checkpoint.pt"
    if card["identity"] != identity or file_sha256(path) != card["checkpoint"]:
        raise ValueError("checkpoint provenance changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["identity"] != identity
        or state["step"] != card["step"]
        or fingerprint(state["weights"]) != card["dynamics"]
        or len(state["history"]) != state["step"]
        or state["step"] < 1
        or any(len(v) != len(METRICS) or not all(map(math.isfinite, v)) for v in state["history"])
    ):
        raise ValueError("inconsistent training progress")
    learner.optimizer.load_state_dict(state["optimizer"])
    learner.generator.set_state(state["sampler"])
    learner.step = state["step"]
    if (
        not learner.optimizer.state
        or any(int(item["step"]) != learner.step for item in learner.optimizer.state.values())
        or learner.audit() != {k: v for k, v in card["audit"].items() if k != "neutral"}
        or not card["audit"]["neutral"]["eligible"]
    ):
        raise ValueError("inconsistent optimizer state")
    return state["history"], card["fit_seconds"]


def stratified(data, burn, n=16):
    """Sample disjoint windows across the trace. Never silently omit occlusion."""
    if not 2 <= n <= 16 or n % 2 or burn < 0:
        raise ValueError("require an even number of stratified probes")
    visible = data["live"][:, burn:] & ~data["occluded"][:, burn:]
    hidden = data["live"][:, burn:] & data["occluded"][:, burn:]
    hidden_rows = hidden.sum(1) > visible.sum(1)
    pools = [(visible.any(1) & ~hidden_rows), hidden_rows]
    chosen = []
    for available in pools:
        ids = available.nonzero().flatten()
        if not len(ids):
            raise ValueError("rollback requires live visible and occluded windows")
        count = min(n // 2, len(ids))
        positions = (torch.arange(count, device=ids.device) * 2 + 1) * len(ids) // (2 * count)
        chosen.append(ids[positions])
    idx = torch.cat(chosen)
    return idx, {"visible": visible[idx], "occluded": hidden[idx]}


@torch.no_grad()
def objective(policy, data, labels, idx, strata, burn):
    state = data["initial"][idx]
    means, commands = [], []
    for code in data["code"][idx].unbind(1):
        step = policy.forward_code(code, state)
        state = step.central_state
        means.append(step.dist.mean)
        commands.append(step.dist.mode())
    mu = torch.stack(means, 1)[:, burn:]
    pred = torch.stack(commands, 1)[:, burn:]
    expected = labels[idx, burn:]
    z = (mu - latents(expected, policy.contract)) * (-policy.log_std).exp()
    nll = (0.5 * z.square() + policy.log_std + 0.5 * math.log(2 * math.pi)).sum(-1)
    report = {}
    for name, valid in strata.items():
        delta = (pred[valid] - expected[valid]).abs().mean(0)
        report[name] = dict(
            steps=int(valid.sum()),
            sequences=int(valid.any(1).sum()),
            nll=float(nll[valid].mean()),
            speed_mae=float(delta[0]),
            turn_mae=float(delta[1]),
        )
    return pred, report


@torch.no_grad()
def rollback(circuit, origin, data, cfg, labels, weights, *, bias_origin=None):
    """Swap only the core on fixed inputs. Report both strata and require exact rescue."""
    p = circuit.policy
    updated = changes(p)
    bias = None
    if bias_origin is not None:
        bias = p.core.bias.detach().clone()
        if (
            bias_origin.shape != bias.shape
            or bias_origin.dtype != bias.dtype
            or not torch.isfinite(bias_origin).all()
        ):
            raise ValueError("invalid bias rollback")
    burn = cfg.burn
    idx, strata = stratified(data, burn)
    if not torch.equal(weights > 0, data["live"]):
        raise ValueError("invalid live weights")
    with OrderedInference(16) as mode:
        current, after = objective(p, data, labels, idx, strata, burn)
        try:
            install(p, origin)
            if bias is not None:
                p.core.bias.copy_(bias_origin)
            original, before = objective(p, data, labels, idx, strata, burn)
        finally:
            install(p, updated)
            if bias is not None:
                p.core.bias.copy_(bias)
        rescued, restored = objective(p, data, labels, idx, strata, burn)
    if mode.calls != 3 * data["code"].shape[1] * p.core.substeps:
        raise ValueError("incomplete recurrent replay audit")
    torch.testing.assert_close(rescued, current, atol=0, rtol=0)
    if (
        after != restored
        or fingerprint(changes(p)) != fingerprint(updated)
        or (bias is not None and not torch.equal(bias, p.core.bias))
    ):
        raise ValueError("inexact rescue")
    delta = (current - original).abs()
    by = {}
    for key, valid in strata.items():
        peak = delta[valid].amax(0)
        by[key] = dict(
            before=before[key],
            after=after[key],
            rescued=restored[key],
            peak_speed_delta=float(peak[0]),
            peak_turn_delta=float(peak[1]),
            restoration_error=float((rescued - current)[valid].abs().max()),
        )
    return dict(
        reduction="ordered CSR",
        objective="teacher latent NLL, equal stratum weights, fixed stored starts",
        multiplications=mode.calls,
        sequences=len(idx),
        sequence_indices=idx.tolist(),
        burn=burn,
        strata=by,
        before=sum(x["nll"] for x in before.values()) / 2,
        after=sum(x["nll"] for x in after.values()) / 2,
        rescued=sum(x["nll"] for x in restored.values()) / 2,
        restoration_error=float((rescued - current).abs().max()),
    )


@torch.no_grad()
def refresh_starts(p, data, *, stride=None):
    """Rebuild stored starts along each episode from its current 8-second rest."""
    p.refresh_rest_state(full=True)
    # Advance to the next start, never through the same context twice.
    length = data["live"].size(1)
    if stride is None:
        stride = length
    if not 0 < stride <= length:
        raise ValueError("invalid replay stride")
    size = int(data["row"].max()) + 1
    full = p.initial_central_state(size, p.log_std.device).clone()
    active = torch.ones(size, dtype=torch.bool, device=full.device)
    peak = []
    for block in range(int(data["block"].max()) + 1):
        ids = (data["block"] == block).nonzero().flatten()
        rows = data["row"][ids]
        if len(rows.unique()) != len(rows) or not active[rows].all():
            raise ValueError("discontinuous replay history")
        state = full[rows]
        data["initial"][ids] = state
        for code in data["code"][ids, :stride].unbind(1):
            state = p.forward_code(code, state).central_state
            peak.append(state.abs().max())
        full[rows] = state
        active.fill_(False)
        active[rows] = data["live"][ids, stride - 1]
    maximum = torch.stack(peak).max()
    if not maximum.isfinite():
        raise ValueError("non-finite recurrent history")
    return float(maximum)


def fit(
    circuit,
    folders,
    out,
    config,
    updates,
    save_every,
    revision,
    *,
    resume=None,
    start=None,
    overlap=False,
):
    disable_tf32()
    if updates < 1 or save_every < 1:
        raise ValueError("positive update counts required")
    torch.set_num_threads(1)
    learner = Plasticity(circuit, config)
    policy = learner.p
    device = learner.device
    data, inputs = training_set(circuit, folders, device)
    if config.coordinates == "tau" and start is not None:
        raise ValueError("time-constant study requires the original frozen gains")
    data = join_history(data, config.join_blocks)
    initial_peak = None
    if config.visible_kl:
        # The parent must run its own full history before loading any student.
        if fingerprint(changes(policy)) != circuit.initial_dynamics:
            raise ValueError("need the untouched V2 reference")
        teacher, initial_peak = reference(policy, data)
        data["reference"] = teacher["mean"]
        del teacher
    source = None
    if start:
        source = restore_vectors(circuit, start)
        if not source["audit"].get("neutral", {}).get("eligible"):
            raise ValueError("unverified warm start")
    if (
        set(m["world"] for m in inputs) != {"wind", "v1compat"}
        or data["live"].shape[1] - config.burn < 64
        or config.burn % 16
        or any(m["chunk"] % 16 for m in inputs)
    ):
        raise ValueError("require both worlds and aligned 16+64 or longer sequences")
    if not any(m["source"] == fingerprint(changes(policy)) for m in inputs):
        raise ValueError("missing current student observations")
    order = windows = stride = None
    if overlap:
        if (
            config.burn != D3["burn"]
            or config.join_blocks != 1
            or config.batch != D3["batch"]
            or updates > D3["updates"]
            or save_every != 48
        ):
            raise ValueError("unexpected D3 budget or burn-in")
        data, order, windows = overlap_windows(data, inputs, config.seed)
        stride = D3["stride"]
    else:
        use = data["live"][:, config.burn]
        data = {k: x[use] for k, x in data.items()}
    labels, weights = target(data, config.gap, config.risk, config.teacher)
    identity = dict(
        world_version=WORLD_VERSION,
        frozen_version=FROZEN_VERSION,
        study="circuit-development",
        protocol=file_sha256(DEV),
        revision=revision,
        variant=policy.variant,
        **restrictions(policy.variant),
        seed=policy.config.init_seed,
        parent=circuit.parent_digest,
        warm_start=source["vectors"] if source else None,
        refresh_every=save_every,
        windows=windows,
        original=fingerprint(changes(policy)),
        reference=circuit.initial_dynamics if config.visible_kl else None,
        frozen=learner.frozen,
        data=[m["sha256"] for m in inputs],
        chunk=data["live"].shape[1],
        samples=sum(m["samples"] for m in inputs),
        fit=asdict(config),
        device=device.type,
        torch=str(torch.__version__),
    )
    old, elapsed = [], 0.0
    if resume is not None:
        old, elapsed = resume_fit(circuit, learner, resume, identity)
        if learner.step >= updates:
            raise ValueError("no additional updates scheduled")
    origin = {k: x.detach().cpu().clone() for k, x in learner.origin.items()}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while learner.step < updates:
        block = []
        until = min(updates, (learner.step // save_every + 1) * save_every)
        start = time.monotonic()
        history_peak = refresh_starts(policy, data, stride=stride)
        while learner.step < until:
            indices = None if order is None else order[learner.step]
            block.append(learner.update(data, labels, weights, indices=indices))
        values = torch.stack(block).cpu()
        elapsed += time.monotonic() - start
        if not torch.isfinite(values).all():
            raise ValueError("non-finite loss or gradients")
        old.extend(values.tolist())
        summary = learner.audit()
        summary["neutral"] = quiet(circuit)
        if not summary["neutral"]["eligible"]:
            write_new(Path(out) / f"unstable-{until}.json", dict(identity=identity, audit=summary))
            raise ValueError("signed quiet-state audit failed")
        if not any(item["changed"] for item in summary["updates"].values()):
            raise ValueError("no neural parameter learned")
        test = rollback(circuit, origin, data, config, labels, weights)
        update = changes(policy)
        folder = Path(out) / str(until)
        folder.mkdir(parents=True, exist_ok=False)
        checkpoint = dict(
            identity=identity,
            step=until,
            weights=update,
            optimizer=learner.optimizer.state_dict(),
            sampler=learner.generator.get_state(),
            history=old,
        )
        vector_sha = save_state(folder / "vectors.pt", update)
        digest = save_state(folder / "checkpoint.pt", checkpoint)
        peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
        card = dict(
            identity=identity,
            step=until,
            audit=summary,
            training_history_peak=history_peak,
            reference_history_peak=initial_peak,
            replay=test,
            fit_seconds=elapsed,
            peak_allocated_mib=peak,
            dynamics=fingerprint(update),
            vectors=vector_sha,
            checkpoint=digest,
            history_fields=list(METRICS),
            last_block=dict(zip(METRICS, values.mean(0).tolist(), strict=True)),
        )
        write_new(folder / "model_card.json", card)
        print(
            "CHECKPOINT",
            until,
            digest,
            file_sha256(folder / "model_card.json"),
            vector_sha,
            round(elapsed, 2),
            round(test["before"], 6),
            round(test["after"], 6),
            flush=True,
        )
    return card

"""Fit and checkpoint just the biological parameters on recorded sensor sequences."""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import PLASTIC, changes, fingerprint, frozen_fingerprint, install
from flytrack_v3.ordered import OrderedInference
from flytrack_v3.plasticity import Plasticity, imitation, sequence

from scripts.v3.circuit_data import target, training_set
from scripts.v3.circuit_io import read, save_state, write_new
from scripts.v3.circuit_world import DEV

METRICS = ("loss", "imitation", "retention", "grad_norm", *PLASTIC, "pair")


def restore_vectors(circuit, folder):
    """Load the frozen parent's matching three-vector update, excluding optimizer state."""
    folder = Path(folder)
    card = read(folder / "model_card.json")
    ident = card["identity"]
    policy = circuit.policy
    if (
        ident["study"] != "circuit-development"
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


def resume_fit(circuit, learner, folder, identity):
    card = restore_vectors(circuit, folder)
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
        or learner.audit() != card["audit"]
    ):
        raise ValueError("inconsistent optimizer state")
    return state["history"], card["fit_seconds"]


@torch.no_grad()
def objective(policy, data, labels, weights, cfg, n=16):
    selected = slice(0, min(n, len(labels)))
    predicted = sequence(policy, data["code"][selected], data["initial"][selected])
    loss = imitation(
        predicted, labels[selected], data["original"][selected], weights[selected], cfg
    )[0]
    return predicted, float(loss)


@torch.no_grad()
def rollback(circuit, origin, data, cfg, labels, weights):
    """Hold all other parameters and sequences fixed, restore the original core, then rescue."""
    p = circuit.policy
    updated = changes(p)
    # Native CUDA CSR can accumulate the same row in different orders even
    # with deterministic algorithms enabled. Require *exact* rescue under
    # fixed-order CSR. Do not change the forward or backward used for training.
    with OrderedInference(16) as mode:
        current, after = objective(p, data, labels, weights, cfg)
        try:
            install(p, origin)
            original, before = objective(p, data, labels, weights, cfg)
        finally:
            install(p, updated)
        rescued, restored = objective(p, data, labels, weights, cfg)
    if mode.calls != 3 * current.shape[1] * p.core.substeps:
        raise ValueError("incomplete recurrent replay audit")
    delta = (current - original).abs().amax((0, 1))
    error = float((rescued - current).abs().max())
    torch.testing.assert_close(rescued, current, atol=0, rtol=0)
    if after != restored or fingerprint(changes(p)) != fingerprint(updated):
        raise ValueError("inexact rescue")
    return dict(
        reduction="ordered CSR",
        objective="imitation and retention only",
        multiplications=mode.calls,
        sequences=len(current),
        before=before,
        after=after,
        rescued=restored,
        peak_speed_delta=float(delta[0]),
        peak_turn_delta=float(delta[1]),
        restoration_error=error,
    )


def fit(circuit, folders, out, config, updates, save_every, revision, *, resume=None):
    if updates < 1 or save_every < 1:
        raise ValueError("positive update counts required")
    torch.set_num_threads(1)
    learner = Plasticity(circuit, config)
    policy = learner.p
    device = learner.device
    data, inputs = training_set(circuit, folders, device)
    labels, weights = target(data, config.gap, config.risk, config.teacher)
    identity = dict(
        study="circuit-development",
        protocol=file_sha256(DEV),
        revision=revision,
        variant=policy.variant,
        seed=policy.config.init_seed,
        parent=circuit.parent_digest,
        original=fingerprint(changes(policy)),
        frozen=learner.frozen,
        data=[m["sha256"] for m in inputs],
        chunk=inputs[0]["chunk"],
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
        while learner.step < until:
            block.append(learner.update(data, labels, weights))
        values = torch.stack(block).cpu()
        elapsed += time.monotonic() - start
        if not torch.isfinite(values).all():
            raise ValueError("non-finite loss or gradients")
        old.extend(values.tolist())
        summary = learner.audit()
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

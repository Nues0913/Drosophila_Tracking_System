"""Decompose the imitation likelihood with identical sensory histories and fixed actions.

This diagnostic never changes an actor's variance. Gradients below are derivatives
of per-step losses with respect to the two means, before averaging across time.
"""

import argparse
import math
import time
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import latents
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, install, load_circuit
from flytrack_v3.ordered import OrderedInference

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import training_set
from scripts.v3.circuit_fit import refresh_starts, restore_vectors, stratified
from scripts.v3.circuit_history import reference
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV


def decomposition(mu, truth, log_std, initial):
    if (
        mu.ndim != 2
        or mu.shape[1] != 2
        or not len(mu)
        or mu.shape != truth.shape
        or log_std.shape != (2,)
        or not all(t.isfinite().all() for t in (mu, truth, log_std))
    ):
        raise ValueError("expected finite live speed and turn pairs")
    error = mu.double() - truth.double()
    square = error.square()
    mse = square.mean(0)
    clipped = truth.abs() >= 3.0 - 1e-5
    inherited = log_std.double()
    results = {}
    for name, scale in (
        ("inherited", inherited),
        ("initial", torch.full_like(inherited, initial)),
        ("unit", torch.zeros_like(inherited)),
    ):
        precision = (-2 * scale).exp()
        loss = 0.5 * mse * precision + scale + 0.5 * math.log(2 * math.pi)
        derivative = error * precision
        results[name] = dict(
            nll_terms=loss.tolist(),
            nll=float(loss.sum()),
            precision=precision.tolist(),
            grad_mean=derivative.mean(0).tolist(),
            grad_rms=derivative.square().mean(0).sqrt().tolist(),
        )
    return dict(
        steps=len(mu),
        residual_mean=error.mean(0).tolist(),
        rmse=mse.sqrt().tolist(),
        label_at_bound=clipped.sum(0).tolist(),
        prediction_outside_bound=(mu.abs() > 3).sum(0).tolist(),
        bound_share_square_error=(
            (clipped * square).sum(0) / square.sum(0).clamp_min(1e-30)
        ).tolist(),
        scales=results,
    )


def summarize(policy, means, labels, keep):
    return decomposition(means[keep], labels[keep], policy.log_std, policy.config.log_std_init)


def probe(policy, data, idx, burn, strata, expected):
    state = data["initial"][idx]
    means = []
    with OrderedInference(16) as mode:
        for signal in data["code"][idx].unbind(1):
            step = policy.forward_code(signal, state)
            state = step.central_state
            means.append(step.dist.mean)
    if mode.calls != len(means) * policy.core.substeps:
        raise ValueError("incomplete probe")
    pred = torch.stack(means, 1)[:, burn:]
    truth = latents(data["teacher"][idx, burn:], policy.contract)
    out = {}
    for name, keep in strata.items():
        entry = summarize(policy, pred, truth, keep)
        target = expected[name]
        entry["recorded"] = target["nll"]
        entry["difference"] = entry["scales"]["inherited"]["nll"] - target["nll"]
        if entry["steps"] != target["steps"] or abs(entry["difference"]) > 0.001:
            raise ValueError(f"probe failed to reproduce archived {name} NLL: {entry}")
        out[name] = entry
    return out


def histories(policy, data, inputs):
    result, peak = reference(policy, data)
    pred = result["mean"]
    truth = latents(data["teacher"], policy.contract)
    cmd = policy._distribution(pred).mode()
    cells = {}
    masks = {"all": data["live"]}
    start = 0
    for m in inputs:
        end = start + len(m["episodes"])
        cohort = data["live"] & ((data["row"] >= start) & (data["row"] < end))[:, None]
        if int(cohort.sum()) != m["samples"]:
            raise ValueError("wrong episode order")
        masks[f"{m['world']}-{m['offset']}"] = cohort
        start = end
    if len(masks) != 1 + len(inputs):
        raise ValueError("repeated cohort")
    for name, cohort in masks.items():
        for label, flag in (("visible", False), ("occluded", True)):
            keep = cohort & (data["occluded"] == flag)
            entry = summarize(policy, pred, truth, keep)
            entry["action_mean"] = cmd[keep].mean(0).tolist()
            entry["teacher_mae"] = (cmd[keep] - data["teacher"][keep]).abs().mean(0).tolist()
            cells[f"{name}/{label}"] = entry
    return dict(peak=peak, cells=cells)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    c = load_circuit(args.models, REGISTRY, "VO2", args.seed, args.device)
    p = c.policy
    original = changes(p)
    frozen = frozen_fingerprint(p)
    data, inputs = training_set(c, args.data, args.device)
    if {m["world"] for m in inputs} != {"wind", "v1compat"}:
        raise ValueError("need both worlds")
    init = restore_vectors(c, args.starts)
    final = restore_vectors(c, args.vectors)
    ident = final["identity"]
    if (
        init["identity"] != ident
        or init["step"] + ident["refresh_every"] != final["step"]
        or ident["data"] != [m["sha256"] for m in inputs]
        or ident["fit"]["teacher"] != "paper"
    ):
        raise ValueError("need the preceding refresh and identical data")
    burn = ident["fit"]["burn"]
    use = data["live"][:, burn]
    subset = {
        k: x[use]
        for k, x in data.items()
        if k in {"initial", "row", "block", "live", "code", "teacher", "occluded"}
    }
    restore_vectors(c, args.starts)
    initial_peak = refresh_starts(p, subset)
    idx, strata = stratified(subset, burn)
    if idx.tolist() != final["replay"]["sequence_indices"]:
        raise ValueError("changed replay indices")
    probes, full = {}, {}
    for when in ("before", "after"):
        if when == "before":
            install(p, original)
        else:
            restore_vectors(c, args.vectors)
        recorded = {k: item[when] for k, item in final["replay"]["strata"].items()}
        probes[when] = probe(p, subset, idx, burn, strata, recorded)
        full[when] = histories(p, data, inputs)
        print(
            "NLL",
            when,
            probes[when]["visible"]["scales"]["inherited"],
            full[when]["cells"]["all/visible"]["scales"]["inherited"],
            flush=True,
        )
        if frozen_fingerprint(p) != frozen:
            raise ValueError("changed readout or uncertainty")
    install(p, original)
    if fingerprint(changes(p)) != c.initial_dynamics:
        raise ValueError("failed to restore dynamics")
    return dict(
        split="collect",
        revision=args.revision,
        seed=args.seed,
        parent=c.parent_digest,
        frozen=frozen,
        protocol=file_sha256(DEV),
        vector=final["vectors"],
        starts=init["vectors"],
        data=ident["data"],
        steps=sum(m["samples"] for m in inputs),
        log_std=p.log_std.tolist(),
        sigma=p.log_std.exp().tolist(),
        initial_log_std=p.config.log_std_init,
        initial_peak=initial_peak,
        burn=burn,
        sequence_indices=idx.tolist(),
        probes=probes,
        full=full,
        seconds=time.monotonic() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "starts", "vectors", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print("SCALE", write_new(args.out / "scale.json", run(args)))

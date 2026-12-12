"""Training-only ceiling test for Eq. 10. Does DNb05 carry usable speed variation?

Never edit the actor. Diagnose the existing two linear coefficients with
their original fixed normalizer and bias on the original versus fitted
cores. The resulting tables are not policy or export artifacts.
"""

import argparse
import time
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import latents
from flytrack_v3.circuit import (
    SPEED,
    changes,
    fingerprint,
    frozen_fingerprint,
    install,
    load_circuit,
)

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import training_set
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_history import reference
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV, settings


def design(policy, data):
    result, peak = reference(policy, data, diagnostics=True)
    d = policy.readout
    if tuple(d.speed_types) != SPEED or d.speed_weight.shape != (2,):
        raise ValueError("only the two Eq. 10 coefficients")
    x = d.normalize_rates(result["dn"]) @ d.speed_means
    original = x @ d.speed_weight + d.speed_bias
    torch.testing.assert_close(original, result["mean"][..., 0], atol=1e-5, rtol=1e-5)
    return x.double(), peak


def estimate(x, y, visible, occluded, base, bias, indices, weight=1.0):
    """Least squares in speed-logit units. Keep visible behavior near this core's own."""
    if (
        x.shape != (*y.shape, 2)
        or base.shape != (2,)
        or bias.numel() != 1
        or list(indices) not in ([1], [0, 1])
        or weight != 1.0
        or (visible & occluded).any()
        or not visible.any()
        or not occluded.any()
    ):
        raise ValueError("unexpected speed diagnostic")
    a = x[occluded][:, indices]
    z = x[visible][:, indices]
    residual = y[occluded] - (x[occluded] @ base + bias)
    gram = a.T @ a / len(a) + weight * (z.T @ z) / len(z)
    step = torch.linalg.pinv(gram, hermitian=True) @ (a.T @ residual / len(a))
    result = base.clone()
    result[list(indices)] += step
    if not result.isfinite().all():
        raise ValueError("nonfinite coefficient")
    return result


def stats(x, weight, bias, baseline, teacher, keep, vmax):
    speed = vmax * torch.sigmoid(x[keep] @ weight + bias)
    return dict(
        n=len(speed),
        speed=float(speed.mean()),
        sd=float(speed.std(unbiased=False)),
        teacher_mae=float((speed - teacher[keep]).abs().mean()),
        parent_mae=float((speed - baseline[keep]).abs().mean()),
    )


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    t = time.monotonic()
    c = load_circuit(args.models, REGISTRY, "VO2", args.seed, "cuda")
    p = c.policy
    frozen = frozen_fingerprint(p)
    original = changes(p)
    data, inputs = training_set(c, args.train + args.test, torch.device("cuda"))
    if len(inputs) != 4 or any(
        {m["world"] for m in group} != {"v1compat", "wind"} for group in (inputs[:2], inputs[2:])
    ):
        raise ValueError("require two distinct two-world cohorts")
    train = data["row"][:, None] < sum(len(m["episodes"]) for m in inputs[:2])
    visible = data["live"] & ~data["occluded"]
    hidden = data["live"] & data["occluded"]
    y = latents(data["teacher"], p.contract)[..., 0].double()
    v = p.contract.v_max
    base = p.readout.speed_weight.double().clone()
    bias = p.readout.speed_bias.double().clone()
    parent, peak = design(p, data)
    baseline = v * torch.sigmoid(parent @ base + bias)
    reports = {}
    for folder in (None, *args.vectors):
        if folder:
            restore_vectors(c, folder)
        key = folder.parent.name + "-" + folder.name if folder else "VO2"
        if key in reports:
            raise ValueError("repeated condition")
        x, high = design(p, data) if folder else (parent, peak)
        fits = {}
        for label, choices in (("original", None), ("DNb05", [1]), ("both", [0, 1])):
            w = (
                estimate(x, y, train & visible, train & hidden, base, bias, choices)
                if choices
                else base
            )
            cells = {}
            for i, world in enumerate(settings()[0]["worlds"]):
                use = ~train & (data["world"][:, None] == i)
                for kind, mask in (("visible", visible), ("occluded", hidden)):
                    for core, features in (("current", x), ("rollback", parent)):
                        cells[f"{world}/{kind}/{core}"] = stats(
                            features, w, bias, baseline, data["teacher"][..., 0], use & mask, v
                        )
            fits[label] = dict(coefficient=w.tolist(), cells=cells)
        reports[key] = dict(peak=high, dynamics=fingerprint(changes(p)), fits=fits)
        print(
            "PROBE",
            key,
            [
                (k, round(entry["cells"]["wind/occluded/current"]["teacher_mae"], 6))
                for k, entry in fits.items()
            ],
            flush=True,
        )
        if frozen_fingerprint(p) != frozen:
            raise ValueError("diagnostic altered a readout")
    install(p, original)
    if frozen_fingerprint(p) != frozen or fingerprint(changes(p)) != c.initial_dynamics:
        raise ValueError("parent restoration failed")
    return dict(
        split="collect",
        purpose="training-only Eq. 10 capacity",
        seed=args.seed,
        revision=args.revision,
        protocol=file_sha256(DEV),
        parent=c.parent_digest,
        frozen=frozen,
        readout_names=list(SPEED),
        train_data=[m["sha256"] for m in inputs[:2]],
        test_data=[m["sha256"] for m in inputs[2:]],
        reports=reports,
        seconds=time.monotonic() - t,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("train", "test"):
        parser.add_argument("--" + name, type=Path, nargs=2, required=True)
    parser.add_argument("--vectors", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print("CAPACITY", write_new(args.out / "capacity.json", run(args)))

"""Recheck every exported actor with paired causal inputs, resets and masked perturbations."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from flytrack_v3.deployment import load_bundle
from flytrack_v3.narrow import NarrowInference
from flytrack_v3.train import sha256

from scripts.v3.bundles import check_manifest
from scripts.v3.checks import protocol_files
from scripts.v3.registry import write_new

CHANNELS = ("left", "right", "odor", "wind")


def enabled(variant):
    if variant not in {"VO3", "V3", "O3", "RW3", "ER3", "GRU3"}:
        raise ValueError("unregistered variant")
    return (variant != "O3", variant != "O3", variant != "V3", variant != "V3")


def inputs(n, variant, seed):
    """Same valid data. Perturb disabled channels, missing channels and their histories."""
    rng = torch.Generator().manual_seed(seed)
    mask = enabled(variant)
    for i in range(10):
        base = dict(
            vision=torch.rand(1, 2, n, generator=rng),
            odor=torch.rand(1, 2, generator=rng),
            wind=torch.randn(1, 2, generator=rng),
            valid=torch.ones(1, 4),
        )
        other = {k: t.clone() for k, t in base.items()}
        for j in range(4):
            if i in (j + 1, j + 5):
                base["valid"][0, j] = 0
                other["valid"][0, j] = 0
            if mask[j] and base["valid"][0, j].item():
                continue
            if not mask[j]:
                other["valid"][0, j] = 1 - base["valid"][0, j]
            # Both a finite change and a non-finite update on a missing
            # channel should have identical effects on future recurrent state.
            value = 1e3 if i < 5 else float("nan")
            if j < 2:
                other["vision"][0, j] = value
            else:
                other[CHANNELS[j]][0] = value
        yield base, other


def identical(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0, equal_nan=False)


@torch.no_grad()
def inspect(policy, n, variant, seed):
    if tuple(policy.policy.encoder.enabled.tolist()) != enabled(variant):
        raise ValueError("incorrect effective modality")

    def fresh():
        return policy.initial_state(1, "cpu")

    a, b = fresh(), fresh()
    identical(a, b)
    samples = list(inputs(n, variant, seed))
    first = None
    for i, (original, changed) in enumerate(samples):
        left = policy(original, a)
        right = policy(changed, b)
        identical(left, right)
        if i == 0:
            first = left
        command, a, _ = left
        b = right[1]
        if not command.isfinite().all():
            raise ValueError("invalid action")
    original = samples[0][0]
    identical(policy(original, fresh()), first)
    try:
        policy(dict(original, agent_pose=torch.zeros(1, 3)), fresh())
    except ValueError as exc:
        if "contracted observations" not in str(exc):
            raise
    else:
        raise ValueError("actor accepted privileged observation")
    # v1compat's 3 sensor flags and no wind must equal an explicit missing 4th channel.
    no_wind = dict(vision=original["vision"], odor=original["odor"], valid=torch.ones(1, 3))
    padded = dict(original, wind=torch.zeros(1, 2), valid=torch.tensor([[1.0, 1.0, 1.0, 0.0]]))
    identical(policy(no_wind, fresh()), policy(padded, fresh()))
    return dict(
        variant=variant,
        rng=seed,
        enabled=list(enabled(variant)),
        paired_steps=len(samples),
        equal_after_reset=True,
        privileged_key_rejected=True,
        absent_wind_equal=True,
    )


def run(actors, narrow, expected, output):
    cfg, _ = protocol_files(expected)
    table = check_manifest(actors, cfg, expected)
    if sha256(narrow) != table["narrow"]:
        raise ValueError("unexpected reference CSR kernel")
    torch.set_num_threads(1)
    rows = []
    with torch.no_grad(), NarrowInference(narrow):
        for item in table["actors"]:
            v, s = item["variant"], item["seed"]
            policy, contract, _ = load_bundle(actors / v / f"s{s}")
            result = inspect(policy, contract.n_ommatidia, v, 34000 + s)
            rows.append(dict(result, train_seed=s, card=item["files"]["model_card.json"]))
            print("AUDITED", v, s, flush=True)
            del policy
            gc.collect()
    write_new(
        output,
        dict(
            actors=sha256(actors / "actors.json"),
            protocol=expected,
            torch=str(torch.__version__),
            rows=rows,
        ),
    )
    print("VERIFIED", len(rows), sha256(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("actors", "narrow", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--expected", required=True)
    run(**vars(p.parse_args()))

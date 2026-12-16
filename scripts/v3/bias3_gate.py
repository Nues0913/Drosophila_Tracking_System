"""Reconstruct the registered gate using training observations before scoring against truth."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_bias3 as recipe

from scripts.v3.bias3_precheck import OFFSETS, N
from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_world import episode_numbers, settings
from scripts.v3.step2_report import require

WORLDS = ("wind", "v1compat")


def load(root, world, motion):
    p = root / world / motion
    note = read(p.with_suffix(".json"))
    f = p.with_suffix(".npz")
    require(
        file_sha256(f) == note["sha256"]
        and note["split"] == "collect"
        and note["world"] == world
        and note["motion"] == motion
        and note["reference"] == recipe.REFERENCE
        and note["bias"] == "0461d88c6a41adb800fdf7a6796ab68bc0b9da029aa58f863a6897bc4cb1f8b9",
        "wrong qualification set",
    )
    expected = episode_numbers(settings()[0], "collect", 1, OFFSETS[motion], N)
    with np.load(f, allow_pickle=False) as z:
        require(z["seed"].tolist() == expected == note["seeds"], "unregistered collect rows")
        return {k: torch.from_numpy(z[k]) for k in z.files if k != "seed"}, note["sha256"]


def features(z):
    # Recompute the raw threshold and compare the collector's group. No kinematics.
    odor = z["odor"]
    valid = z["sensory"][..., 8] > 0.5
    live = z["live"]
    group = z["group"].masked_fill(~live, 0)
    g = (
        (z["case"] == 1)
        & live
        & valid
        & (odor.amax(-1) > 1e-3)
        & (odor.clamp_min(0).mean(-1) < 0.2)
    )
    require(torch.equal(g, group == 2), "weak case disagreement")
    h = torch.zeros(recipe.WIDTH - 1, live.size(1), dtype=torch.bool)
    start = h.clone()
    seq = []
    for t in range(0, len(g), 32):
        sl = slice(t, t + 32)
        x, h = recipe.eligible_group(group[sl], valid[sl], ~live[sl], h)
        seq.append(x)
    full, c = recipe.eligible_group(group, valid, ~live, start)
    require(torch.equal(full, torch.cat(seq)) and torch.equal(h, c), "bad rollout boundary")
    ref = z["reference"]
    select = recipe.selection(full, ref)
    reference = ref[..., 0]
    simple = torch.zeros_like(g)
    simple[9:] = g.unfold(0, 10, 1).all(-1)
    require(
        torch.equal(select, simple & (reference >= 0.232) & (ref[..., 1].abs() <= 0.2)),
        "gate mismatch",
    )
    return g, select


def stats(z):
    g, sel = features(z)
    live = z["live"]
    d, bearing, closing, _ = z["audit"].unbind(-1)
    far = live & (d > 1)
    front = far & (bearing.abs() <= np.pi / 4)
    near = live & (d <= 0.6)
    v = z["reference"][..., 0]
    other = z["student"][..., 0]
    contact = live & ((z["contact"] == 1) | (z["contact"] == 3))
    before = torch.nn.functional.pad(contact.T, (0, 19)).unfold(1, 20, 1).any(-1).T & live

    def frac(a, b):
        return float((a & b).sum() / b.sum().clamp_min(1))

    def mean(x, mask):
        return float(x[mask].double().mean()) if mask.any() else None

    def eq(values, mask):
        count = mask.sum(0)
        return mean((values.double() * mask).sum(0) / count.clamp_min(1), count > 0)

    result = {}
    for name, m in (("all", live), ("weak", g), ("eligible", sel)):
        chase = m & front
        result[name] = dict(
            steps=int(m.sum()),
            episodes=int(m.any(0).sum()),
            far=frac(far, m),
            aligned_far=frac(front, m),
            near=frac(near, m),
            opening_far=frac((closing < 0) & front, m),
            near_coverage=frac(m, near),
            near_steps=int(near.sum()),
            contact_steps=int(before.sum()),
            before=int((m & before).sum()),
            chase=int(chase.sum()),
            chase_gap=mean(v - other, chase),
            a3=mean(v, chase),
            bias=mean(other, chase),
            hinge=frac(v - other > recipe.MARGIN, chase),
            episode_far=eq(far, m),
            episode_aligned=eq(front, m),
            episode_near=eq(near, m),
            episode_gap=eq(v - other, chase),
        )
    return result


def eligible(worlds):
    checks = {}
    records = [worlds[w]["total"]["eligible"] for w in WORLDS]
    for w, x in zip(WORLDS, records, strict=True):
        checks[w] = dict(
            size=x["episodes"] >= 8 and x["steps"] >= 200,
            represented=all(worlds[w][m]["eligible"]["episodes"] > 0 for m in OFFSETS),
            far=x["far"] >= 0.60,
            aligned=x["aligned_far"] >= 0.45,
            near=x["near_steps"] > 0 and x["near"] <= 0.05 and x["near_coverage"] <= 0.05,
            contrast=x["chase"] > 0 and x["chase_gap"] > 0,
        )
    denom = sum(x["chase"] for x in records)
    gap = sum((x["chase_gap"] or 0) * x["chase"] for x in records) / max(denom, 1)
    at_risk = sum(x["contact_steps"] for x in records)
    prior = sum(x["before"] for x in records)
    checks["combined"] = dict(speed=gap > 0.002, contact=at_risk > 0 and prior / at_risk <= 0.05)
    ok = all(all(v.values()) for v in checks.values())
    return dict(
        pass_all=ok,
        checks=checks,
        pooled_delta=gap,
        contact=[prior, at_risk],
        selection=list(recipe.ARMS) if ok else ["split"],
    )


def run(root, out):
    torch.set_num_threads(1)
    worlds = {}
    digests = {}
    for w in WORLDS:
        parts = []
        by_motion = worlds[w] = {}
        for m in OFFSETS:
            z, digest = load(root, w, m)
            digests[w + "/" + m] = digest
            by_motion[m] = stats(z)
            parts.append(z)
        by_motion["total"] = stats({k: torch.cat([z[k] for z in parts], 1) for k in parts[0]})
    decision = eligible(worlds)
    print(decision, flush=True)
    return write_new(
        out,
        dict(registration=recipe.REGISTRATION, sources=digests, worlds=worlds, decision=decision),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.root, args.out)

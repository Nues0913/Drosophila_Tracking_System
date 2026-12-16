"""Blind endpoint recomputation and paired performance contrasts on all registered panels."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_bias3 as b
from flytrack_v3 import ppo_wave2 as prior
from flytrack_v3.circuit import fingerprint, install

from scripts.v3.bias3_eval import CONTROLS, PANELS, PINS, verify_card
from scripts.v3.bias3_verify import selected
from scripts.v3.circuit_gate import retention
from scripts.v3.circuit_io import read, write_new
from scripts.v3.odor_timing import START, STOP
from scripts.v3.step2_report import (
    LABELS,
    compare_models,
    measure_packet,
    model_for,
    require,
    sealed_read,
    verify_receipt,
)
from scripts.v3.wave1_report import common_support
from scripts.v3.wave2_bias import evaluation_key, install_bias
from scripts.v3.wave2_report import SEED, contact_metrics, paired_outcomes, saturation


def detail(rows, t):
    """Geometry is read only after all actions. Compare both high-risk ranges explicitly."""
    contact_metrics(rows, t)
    for i, row in enumerate(rows):
        if row["scenario"] != "occlusion":
            continue

        def section(name, row_index=i):
            return t[name][row_index, START:STOP]

        d, angle, ok = section("d"), section("bearing"), section("live")
        v = section("applied")[:, 0].astype(float)
        u = section("command")[:, 0].astype(float)
        radial = v * np.cos(angle) - section("outward")
        masks = {"chase": ok & (d > 1) & (np.abs(angle) <= np.pi / 4), "near": ok & (d <= 0.6)}
        for key, m in masks.items():
            row[key] = dict(
                steps=int(m.sum()),
                command=float(u[m].sum()),
                applied=float(v[m].sum()),
                closing=float(radial[m].sum()),
                gaining=int((radial[m] > 0).sum()),
            )


@torch.no_grad()
def report(root, arm, out):
    torch.set_num_threads(1)
    arms, rev = selected(root)
    require(arm in (*CONTROLS, *arms), "unapproved evaluation")
    c = model_for(root)
    audit = None
    verified = (c.initial_dynamics, None, None)
    if arm != "vo2":
        if arm in PINS:
            pin = root / "inputs" / (arm + "-model_card.json")
            require(file_sha256(pin) == PINS[arm][0], "wrong control card")
            card = read(pin)
            source = (root / "inputs" / (arm + "-vectors.pt")).read_bytes()
        else:
            packet, receipt = verify_receipt(root, arm + "-306")
            with zipfile.ZipFile(packet) as z:
                card = json.loads(sealed_read(z, receipt, "model_card.json"))
                source = sealed_read(z, receipt, "vectors.pt")
            require(card["checkpoint"] == receipt["inner"]["checkpoint.pt"], "wrong PPO endpoint")
        verify_card(card, arm, rev)
        meta = card["identity"]
        weights = torch.load(io.BytesIO(source), map_location="cpu", weights_only=True)
        require(
            meta["parent"] == c.parent_digest
            and meta["frozen"] == c.initial_frozen
            and meta["kl_reference"]["dynamics"] == c.initial_dynamics
            and card["vectors"] == hashlib.sha256(source).hexdigest()
            and card["dynamics"] == fingerprint(weights),
            "unmatched model",
        )
        verified = (card["dynamics"], card["checkpoint"], card["vectors"])
        sat = {"gain_theta": saturation(weights["core.gain_theta"], c.policy.core.gain_theta, 0.25)}
        if arm == "a3":
            install(c.policy, weights)
        else:
            sat["bias"] = saturation(weights[prior.BIAS], c.policy.core.bias, prior.BIAS_RADIUS)
            install_bias(c, card, weights)
            audit = evaluation_key(c, card)["bias_audit"]
    digest = measure_packet(
        root,
        out,
        arm,
        rev,
        c,
        verified,
        PANELS,
        bias_audit=audit,
        details=detail,
        performance_only=True,
    )
    if arm != "vo2":
        write_new(out / arm / "projection.json", sat)
    return digest


def kinematics(rows, key):
    active = [r[key] for r in rows if r[key]["steps"]]
    steps = sum(r["steps"] for r in active)
    result = dict(rows=len(active), steps=steps)
    for k in ("command", "applied", "closing", "gaining"):
        result[k] = sum(r[k] for r in active) / steps if steps else None
        result["episode_" + k] = (
            sum(r[k] / r["steps"] for r in active) / len(active) if active else None
        )
    return result


def transition(before, after, world):
    def index(rows):
        items = [r for r in rows if r["world"] == world and r["scenario"] == "occlusion"]
        by = {(r["motion"], r["seed"]): r for r in items}
        require(len(items) == len(by) == 128, "duplicate, missing or unpaired outcomes")
        return by

    old, new = index(before), index(after)
    require(old.keys() == new.keys(), "mismatched episodes")
    table = Counter((r["outcome"], new[k]["outcome"]) for k, r in old.items())
    require(all(x in LABELS and y in LABELS for x, y in table), "unexpected outcome")
    gained = sum(n for (x, y), n in table.items() if y == "success" and x != y)
    lost = sum(n for (x, y), n in table.items() if x == "success" and x != y)
    result = dict(
        n=len(old),
        gained=gained,
        lost=lost,
        matrix={x: {y: table[x, y] for y in LABELS} for x in LABELS},
    )
    if world == "wind":
        other = paired_outcomes(before, after)
        require((gained, lost) == (other["gained"], other["lost"]), "transition mismatch")
        result.update(other)
    return result


def decision(root, out):
    arms, rev = selected(root)
    models = (*CONTROLS, *arms)
    index = read(out / "comparisons.json")
    require(index["intervals"]["seed"] == SEED, "changed pairing plan")

    def match(left, right):
        k = left + "-to-" + right
        path = out / "pairs" / (k + ".json")
        require(index["comparisons"][k]["sha256"] == file_sha256(path), "unbound contrast")
        return read(path)

    def source(a):
        path = out / a / "model.json"
        require(index["models"][a] == file_sha256(path), "changed summary")
        return read(path)["episodes"]

    result = {}
    for i, arm in enumerate(models):
        rows = source(arm)
        entry = result[arm] = dict(kinematics={}, transitions={})
        for off, panel in PANELS.items():
            table = entry["kinematics"][str(off)] = {}
            for world in sorted({w for w, _ in panel}):
                r = [
                    r
                    for r in rows[str(off)]
                    if r["world"] == world and r["scenario"] == "occlusion"
                ]
                require(len(r) == 128, "incomplete performance panel")
                table[world] = {key: kinematics(r, key) for key in ("chase", "near")}
        if arm == "vo2":
            continue
        ref = match("vo2", arm)
        checks = ref["six"]["checks"]
        require(len(checks) == 6, "missing primary criteria")
        entry.update(
            six=checks,
            passed=all(checks.values()),
            retention=retention(ref["comparisons"]["1000"]),
            projection=read(out / arm / "projection.json"),
        )
        for left in models[:i]:
            base = source(left)
            entry["transitions"][left] = {
                str(off): {
                    w: transition(base[str(off)], rows[str(off)], w)
                    for w in sorted({w for w, _ in panel})
                }
                for off, panel in PANELS.items()
            }
        if arm in arms:
            a = match("a3", arm)["comparisons"]
            effects = [
                a[str(k)]["worlds"]["wind"]["paired"]["occlusion"] for k in (1000, b.HOLDOUT)
            ]
            entry["replicated"] = all(
                d["success_pp"] > 0 and d["collision_pp"] <= 0 for d in effects
            )
    return write_new(
        out / "decision.json",
        dict(
            registration=b.REGISTRATION,
            revision=rev,
            holdout=b.HOLDOUT,
            models=result,
            six_pass=[a for a in arms if result[a]["passed"]],
            confirmed=[a for a in arms if result[a]["passed"] and result[a]["replicated"]],
        ),
    )


def run(root, out, arm):
    arms, _ = selected(root)
    models = (*CONTROLS, *arms)
    if arm == "compare":
        pairs = tuple((left, models[i + 1 :]) for i, left in enumerate(models[:-1]))
        return compare_models(root, out, models, PANELS, pairs, seed=SEED)
    if arm == "decision":
        return decision(root, out)
    if arm == "common":
        return common_support(root, out, models=models, panels=PANELS)
    return report(root, arm, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--arm", choices=(*CONTROLS, *b.ARMS, "compare", "common", "decision"), required=True
    )
    args = parser.parse_args()
    print("VERIFIED", args.arm, run(**vars(args)), flush=True)

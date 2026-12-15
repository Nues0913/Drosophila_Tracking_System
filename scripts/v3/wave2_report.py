"""Recompute Wave 2 from immutable checkpoints and closed-loop evaluation packets."""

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
from flytrack_v3 import ppo_wave2 as wave
from flytrack_v3.circuit import fingerprint, install

from scripts.v3 import wave1_report
from scripts.v3.circuit_gate import retention
from scripts.v3.circuit_io import read, write_new
from scripts.v3.step2_report import (
    compare_models,
    measure_packet,
    model_for,
    require,
    sealed_read,
    verify_receipt,
)
from scripts.v3.wave2_bias import evaluation_key, install_bias
from scripts.v3.wave2_eval import MODELS, PANELS, check_arm

SEED = 20261216


def saturation(x, origin, bound):
    """Use the projection's VO2 origin, not the D3 point where PPO began."""
    delta = (x - origin).abs()
    require(
        torch.isfinite(delta).all() and delta.max() <= bound + 1e-6, "invalid projected parameter"
    )
    return dict(
        n=x.numel(),
        at_limit=int((delta >= bound - 1e-6).sum()),
        median_abs=float(delta.median()),
        max_abs=float(delta.max()),
        bound=bound,
    )


def contact_metrics(rows, trace):
    """Use the pre-contact prefix for all models, independent of the last-step score."""
    for i, r in enumerate(rows):
        if r["scenario"] != "occlusion":
            continue
        n = r["steps"]
        last = n - int(r["collision"])
        r["untracked_before_end"] = int(last - trace["tracked"][i, :last].sum())
        if r["outcome"] == "target" and r["contact_phase"] == "during" and 180 <= n <= 760:
            r["last_second_m_s"] = float(
                np.mean(trace["command"][i, n - 20 : n, 0], dtype=np.float64)
            )


@torch.no_grad()
def report(root, arm, out):
    torch.set_num_threads(1)
    require(arm in MODELS, "unknown treatment")
    rev = (root / "revision").read_text().strip()
    c = model_for(root)
    audit = None
    if arm == "vo2":
        verified = (c.initial_dynamics, None, None)
    else:
        if arm == "a3":
            card = read(root / "inputs/a3-model_card.json")
            require(
                file_sha256(root / "inputs/a3-model_card.json")
                == "e52d92eb9c27313c21c4f14cba3bc1101b2ba1f4645a658b2f53d5227c9caf52",
                "wrong A-3 card",
            )
            source = (root / "inputs/a3-vectors.pt").read_bytes()
        else:
            packet, receipt = verify_receipt(root, arm + "-306")
            with zipfile.ZipFile(packet) as z:
                card = json.loads(sealed_read(z, receipt, "model_card.json"))
                source = sealed_read(z, receipt, "vectors.pt")
            require(card["checkpoint"] == receipt["inner"]["checkpoint.pt"], "wrong PPO endpoint")
        check_arm(card, arm, rev)

        meta = card["identity"]
        weights = torch.load(io.BytesIO(source), map_location="cpu", weights_only=True)
        require(
            meta["parent"] == c.parent_digest
            and meta["frozen"] == c.initial_frozen
            and meta["kl_reference"]["dynamics"] == c.initial_dynamics
            and card["vectors"] == hashlib.sha256(source).hexdigest()
            and card["dynamics"] == fingerprint(weights),
            "inconsistent model provenance",
        )
        verified = (card["dynamics"], card["checkpoint"], card["vectors"])
        sat = {"gain_theta": saturation(weights["core.gain_theta"], c.policy.core.gain_theta, 0.25)}
        if arm == "bias":
            sat["bias"] = saturation(weights[wave.BIAS], c.policy.core.bias, wave.BIAS_RADIUS)
            install_bias(c, card, weights)
            audit = evaluation_key(c, card)["bias_audit"]
        else:
            install(c.policy, weights)
    digest = measure_packet(
        root, out, arm, rev, c, verified, PANELS, bias_audit=audit, details=contact_metrics
    )
    if arm != "vo2":
        write_new(out / arm / "projection.json", sat)
    return digest


def paired_outcomes(before, after):
    def key(rows):
        index = {
            (v["seed"], v["motion"]): v
            for v in rows
            if v["world"] == "wind" and v["scenario"] == "occlusion"
        }
        require(len(index) == 128, "missing Wind occlusions")
        return index

    old, new = key(before), key(after)
    require(old.keys() == new.keys(), "different paired scenes")
    baseline = [k for k, r in old.items() if r["outcome"] == "success"]
    good = [
        k
        for k, r in old.items()
        if r["outcome"] == "target"
        and r["contact_phase"] == "during"
        and r["untracked_before_end"] <= 20
    ]
    speeds = [r["last_second_m_s"] for r in new.values() if "last_second_m_s" in r]
    return dict(
        contact_last_second_m_s=float(np.mean(speeds)) if speeds else None,
        contact_last_second_n=len(speeds),
        gained=sum(
            v["outcome"] == "success" and old[k]["outcome"] != "success" for k, v in new.items()
        ),
        lost=sum(new[k]["outcome"] != "success" for k in baseline),
        success_to=dict(Counter(new[k]["outcome"] for k in baseline)),
        well_tracked_contacts=len(good),
        well_tracked_to=dict(Counter(new[k]["outcome"] for k in good)),
    )


def judge(checks, changes):
    require(
        len(checks) == 6 and set(changes) == {"1000", str(wave.HOLDOUT)}, "missing decision panels"
    )
    return all(checks.values()) and all(
        d["success_pp"] > 0 and d["collision_pp"] <= 0 for d in changes.values()
    )


def selection(out):
    comparison = read(out / "comparisons.json")
    require(comparison["intervals"]["seed"] == SEED, "incorrect resampling plan")
    reports = {}
    base = read(out / "a3/model.json")
    for arm in wave.ARMS:

        def matched(start, candidate):
            k = start + "-to-" + candidate
            f = out / "pairs" / (k + ".json")
            require(comparison["comparisons"][k]["sha256"] == file_sha256(f), "changed paired data")
            return read(f)

        model = read(out / arm / "model.json")
        v = matched("vo2", arm)
        a = matched("a3", arm)
        checks = v["six"]["checks"]
        changes = {
            off: a["comparisons"][off]["worlds"]["wind"]["paired"]["occlusion"]
            for off in ("1000", str(wave.HOLDOUT))
        }
        reports[arm] = dict(
            six=checks,
            effective=judge(checks, changes),
            retention=retention(v["comparisons"]["1000"]),
            paired={
                str(off): paired_outcomes(base["episodes"][str(off)], model["episodes"][str(off)])
                for off in PANELS
            },
            projection=read(out / arm / "projection.json"),
        )
    return write_new(
        out / "decision.json",
        dict(
            models=reports,
            effective=[a for a in wave.ARMS if reports[a]["effective"]],
            holdout=wave.HOLDOUT,
            seed=SEED,
            registration=wave.REGISTRATION,
        ),
    )


def compare(root, out):
    pairs = (("vo2", MODELS[1:]), ("a3", MODELS[2:]))
    compare_models(root, out, MODELS, PANELS, pairs, seed=SEED)
    return selection(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arm", required=True, choices=(*MODELS, "compare", "drift", "common"))
    ap.add_argument("--previous", type=Path)
    args = ap.parse_args()
    if args.arm == "compare":
        result = compare(args.root, args.out)
    elif args.arm == "drift":
        if args.previous is None:
            ap.error("supply the previous Step 2 root")
        result = write_new(
            args.out / "drift.json",
            {a: wave1_report.drift(args.root, args.previous, a) for a in MODELS[:2]},
        )
    elif args.arm == "common":
        result = wave1_report.common_support(args.root, args.out, models=MODELS, panels=PANELS)
    else:
        result = report(args.root, args.arm, args.out)
    print("VERIFIED", args.arm, result, flush=True)

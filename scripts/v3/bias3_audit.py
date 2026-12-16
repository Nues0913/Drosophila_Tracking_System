"""Recheck the previous bias trial before changing the training objective."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import PLASTIC, fingerprint
from flytrack_v3.ppo_wave2 import BIAS, DYNAMICS

from scripts.v3.circuit_io import read, write_new
from scripts.v3.step2_report import label, require, sealed_read, verify_receipt
from scripts.v3.temporal_events import ARCHIVES
from scripts.v3.wave2_eval import PANELS


def previous(w, arm):
    path, note = verify_receipt(w, arm + "-eval")
    require(note["sha256"] == ARCHIVES[arm], "wrong prior arm")
    rows = {}
    with zipfile.ZipFile(path) as archive:
        for offset, cells in PANELS.items():
            for world, motion in cells:
                key = f"{offset}-{world}-{motion}/episodes.jsonl"
                for r in map(json.loads, sealed_read(archive, note, key).splitlines()):
                    if r["scenario"] != "occlusion":
                        continue
                    idx = (world, motion, r["episode_seed"])
                    require(idx not in rows, "seed collision")
                    rows[idx] = label(r)
    return rows


def totals(w):
    a, b = (previous(w, k) for k in ("a3", "bias"))
    require(a.keys() == b.keys() and len(a) == 896, "incomplete prior comparison")
    summaries = {}
    for world in ("wind", "v1compat"):
        pairs = [(x, b[k]) for k, x in a.items() if k[0] == world]
        result = dict(
            n=len(pairs),
            new=sum(x != "success" and y == "success" for x, y in pairs),
            lost=sum(x == "success" and y != "success" for x, y in pairs),
        )
        for i, name in enumerate(("a3", "bias")):
            counts = Counter(t[i] for t in pairs)
            result[name] = dict(
                counts, collisions=sum(counts[k] for k in ("target", "wall", "both"))
            )
        summaries[world] = result
    return summaries


def load(folder, filename, expected):
    src = folder / filename
    require(file_sha256(src) == expected, "wrong vector hash")
    return torch.load(src, map_location="cpu", weights_only=True)


def audit(w):
    torch.set_num_threads(1)
    result = dict(prior=totals(w), checkpoints={})
    start = w / "stage/data/dag4/96"
    start_card = read(start / "model_card.json")
    origin = load(start, "vectors.pt", start_card["vectors"])
    ref_card = read(w / "inputs/a3-model_card.json")
    a3 = load(w / "inputs", "a3-vectors.pt", ref_card["vectors"])
    require(
        fingerprint(origin) == DYNAMICS == ref_card["identity"]["original"]
        and fingerprint(a3) == ref_card["dynamics"],
        "different A-3 or D3",
    )
    history = []
    for step in (96, 192, 288, 306):
        path, note = verify_receipt(w, f"bias-{step}")
        require(file_sha256(path) == note["remote_sha256"] == note["sha256"], "checkpoint hash")
        with zipfile.ZipFile(path) as archive:
            data = sealed_read(archive, note, "checkpoint.pt")
            card = json.loads(sealed_read(archive, note, "model_card.json"))
        require(hashlib.sha256(data).hexdigest() == card["checkpoint"], "checkpoint payload")
        s = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        del data
        require(
            s["step"] == step
            and s["history"][: len(history)] == history
            and s["identity"] == card["identity"]
            and card["dynamics"] == fingerprint(s["weights"])
            and card["identity"]["config"]["wave2"]["arm"] == "bias"
            and card["identity"]["original"] == DYNAMICS,
            "wrong treatment",
        )
        history = s["history"]
        opt = s["optimizer"]
        require(
            [g["params"] for g in opt["param_groups"]] == [[i] for i in range(4)]
            and [g["relative_rate"] for g in opt["param_groups"]] == [1.0, 1.0, 1.0, 0.1],
            "unexpected parameter order",
        )
        masses = {}
        for i, key in enumerate((*PLASTIC, BIAS)):
            v = opt["state"][i]
            m = v["exp_avg_sq"]
            require(
                m.shape == s["weights"][key].shape
                and int(v["step"]) == card["actor_steps"]
                and torch.isfinite(m).all()
                and (m >= 0).all(),
                "invalid Adam mass",
            )
            masses[key] = float(m.double().sum())
        result["checkpoints"][step] = dict(
            sha256=note["sha256"],
            squares=masses,
            steps=card["actor_steps"],
            fraction=masses[BIAS] / sum(masses.values()),
        )
        print(step, result["checkpoints"][step]["fraction"], flush=True)
        if step == 306:

            def rms(x):
                return float(x.double().square().mean().sqrt())

            result["displacement"] = {}
            for k in PLASTIC:
                ref = rms(a3[k] - origin[k])
                actual = rms(s["weights"][k] - origin[k])
                result["displacement"][k] = dict(a3=ref, bias=actual, ratio=actual / ref)
        del opt, s, v, m
    norms = [r["actor_grad_norm"] for r in history[20:]]
    require(
        len(history) == 306 and all(x["update"] == i + 1 for i, x in enumerate(history)), "history"
    )
    result["last_epoch_means"] = dict(
        n=len(norms), minimum=min(norms), maximum=max(norms), above=sum(x > 0.5 for x in norms)
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write_new(args.out, audit(args.previous))

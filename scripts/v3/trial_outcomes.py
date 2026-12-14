"""Summarize verified development traces, including censored 4 s returns and collision types."""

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

from scripts.v3.b_foundation import B_SOURCE
from scripts.v3.circuit_compare import load_grid, paired
from scripts.v3.circuit_io import ROOT, read, write_new
from scripts.v3.heading_braking import evaluate, summarize


def rates(rows):
    counts = Counter(r["contact"] for r in rows)
    if set(counts) - {"none", "target", "wall", "both"} or any(
        r["collision"] != (r["contact"] != "none") for r in rows
    ):
        raise ValueError("inconsistent contacts")
    return dict(
        n=len(rows),
        success=sum(r["success"] for r in rows),
        contact=len(rows) - counts["none"],
        target=counts["target"],
        wall=counts["wall"],
        both=counts["both"],
        fixed=float(np.mean([r["fixed_window_tracking"] for r in rows]))
        if all(r["scenario"] == "occlusion" for r in rows)
        else None,
    )


def outcome(rows, events):
    if len(events) * 4 != len(rows):
        raise ValueError("missing occlusion traces")
    groups = {
        s: rates([row for row in rows if row["scenario"] == s])
        for s in ("normal", "noise", "conflict", "occlusion")
    }
    stats = summarize(events)
    if (
        sum(stats["counts"].values()) != len(events)
        or groups["occlusion"]["success"] != stats["counts"]["success"]
    ):
        raise ValueError("unclassified outcome")
    starts = [r["event"] for r in events if r["event"]["deviation"] is not None]
    visible = [r for r in starts if r["recovered4"] is not None]
    return dict(
        scenarios=groups,
        occlusion=stats,
        return4=dict(
            deviated=len(starts),
            observed=len(visible),
            censored=len(starts) - len(visible),
            returned=sum(r["recovered4"] for r in visible),
        ),
    )


def verified_path(root, rel):
    r = json.loads((root / "receipts" / (rel + ".json")).read_text())
    if not r["colab"] == r["sha256"] == r["drive_readback"] == file_sha256(root / rel):
        raise ValueError("missing three-way trace confirmation")
    return root / rel


def verified(root, name):
    return verified_path(root, "evidence/" + name + ".zip")


def family(gpu):
    label = gpu.upper()
    if "A100" in label:
        return "A100"
    if "RTX PRO 6000" in label and "BLACKWELL" in label or label == "G4":
        return "G4"
    if "RTX 3090" in label and "3090 TI" not in label:
        return "RTX 3090"
    raise ValueError("not an approved GPU family")


def check_l4(speed, status, sessions):
    """Only the two trials on the same, benchmarked L4 qualify for the exception."""
    rows = speed["rows"]
    single = rows["single0"]
    left, right = rows["dual0"], rows["dual1"]
    if (
        len(sessions) != 3
        or not sessions[0]
        or len(set(sessions)) != 1
        or speed["gpu"] != status["gpu"]
        or speed["cuda"]["gpu"] != status["gpu"]
        or speed["revision"] != speed["cuda"]["revision"]
        or speed["tf32"] is not False
        or speed["envs"] != 256
        or speed["pass_gate"] is not True
        or not 0 < speed["single_seconds"] == single["seconds"] <= 15
        or not 0 < speed["dual_peak"]
        or not 0 < speed["dual_steps_s"]
        or max(left["started"], right["started"]) >= min(left["finished"], right["finished"])
        or single["started"] <= max(left["finished"], right["finished"])
        or any(
            r["steps"] != [32, 32]
            or r["env_steps"] != 32768
            or not 0 < r["seconds"] == r["finished"] - r["started"]
            for r in (single, left, right)
        )
    ):
        raise ValueError("incomplete L4 speed or session evidence")


def runtime(root, identity, reference):
    path = verified_path(root, "cuda/report.zip")
    with zipfile.ZipFile(path) as report:
        status = json.loads(report.read("preflight/verified.json"))
        xml = report.read("preflight/cuda.xml")
    if (
        status["revision"] != identity["revision"]
        or identity["torch"] not in status["version"]
        or status["skipped"]
        or status["errors"]
        or len(set(status["passed"])) != 9
        or hashlib.sha256(xml).hexdigest() != status["xml_sha256"]
    ):
        raise ValueError("invalid paired hardware evidence")
    gpu = status["gpu"].split(",")[0].strip()
    if gpu == "NVIDIA L4":
        speed = read(verified_path(reference, "speed-test.json"))
        if root == reference and speed["cuda"] != status:
            raise ValueError("L4 benchmark does not match the reference preflight")
        check_l4(
            speed,
            status,
            [
                read(reference / "receipts/speed-test.json.json")["session"],
                read(reference / "receipts/cuda/report.zip.json")["session"],
                read(root / "receipts/cuda/report.zip.json")["session"],
            ],
        )
        return "L4"
    return family(gpu)


def block(root, arm, offset):
    name = arm if offset == 1000 else "repeat-" + arm
    g = verified(root, name + ("-grid" if offset == 1000 else ""))
    t = verified(root, name + "-traces")
    rows, meta, refs = load_grid([g])
    worlds = ["wind", "v1compat"] if offset == 1000 else ["wind"]
    motions = ["curved", "wander"]
    if set(rows) != {(a, b) for a in worlds for b in motions} or (
        meta["seed"],
        meta["n"],
        meta["offset"],
    ) != (1, 64, offset):
        raise ValueError("incomplete seed-1 block")
    report = dict(source=file_sha256(g), trace=file_sha256(t), identity=meta, worlds={})
    events = {}
    with zipfile.ZipFile(g) as grid, zipfile.ZipFile(t) as traces:
        if len(traces.namelist()) != len(refs) or len(set(traces.namelist())) != len(refs):
            raise ValueError("duplicate or missing trace")
        for ref in refs:
            k = ref["manifest"]
            info = json.loads(grid.read(k))
            cell = (info["world"], info["motion"])
            raw = traces.read(k.replace("manifest.json", "trace.pt"))
            if hashlib.sha256(raw).hexdigest() != info["trace"]:
                raise ValueError("wrong trace bytes")
            trace = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            x = {k: v.numpy() for k, v in trace.items()}
            np.testing.assert_array_equal(x["live"].sum(1), [r["steps"] for r in rows[cell]])
            events[cell] = evaluate(rows[cell], x)
    for world in worlds:
        r = [row for m in motions for row in rows[world, m]]
        a = [row for m in motions for row in events[world, m]]
        report["worlds"][world] = dict(
            pooled=outcome(r, a),
            motions={m: outcome(rows[world, m], events[world, m]) for m in motions},
            episodes=a,
        )
    return report, rows


def across_graphs(a, b, rows_a, rows_b, parent_a, parent_b, hardware):
    """Join independent graphs by exact episode keys. Never relax the ordinary PPO gate."""
    left, right = a["identity"], b["identity"]
    if (
        left["parent"] != parent_a
        or right["parent"] != parent_b
        or parent_a == parent_b
        or left["frozen"] == right["frozen"]
        or left["variant"] != right["variant"]
        or left["variant"] not in ("VO3", "VO2")
        or left["parent_variant"] != "VO2"
        or right["parent_variant"] != "VO2"
        or left["seed"] != 1
        or left["n"] != 64
        or left["offset"] not in (1000, 25000)
        or not rows_a
        or set(rows_a) != set(rows_b)
        or any(
            left[k] != right[k]
            for k in (
                "offset",
                "seed",
                "n",
                "backend",
                "world_version",
                "frozen_version",
                "torch",
                "device",
            )
        )
        or not hardware
        or len(hardware) != 2
        or not hardware[0]
        or hardware[0] != hardware[1]
    ):
        raise ValueError("expected matched devices and distinct verified A and B parents")
    results = {}
    for world, motion in sorted(rows_a):
        ra, rb = rows_a[world, motion], rows_b[world, motion]
        group = results.setdefault(world, {})
        group[motion] = {
            k: paired(
                [z for z in ra if z["scenario"] == k],
                [z for z in rb if z["scenario"] == k],
                range_audit=True,
            )
            for k in ("normal", "noise", "conflict", "occlusion")
        }
    return dict(
        scope="isolated seed 1 cross-graph development only",
        hardware=hardware,
        before=left,
        after=right,
        worlds=results,
    )


def cross_trial(root, reference, arm):
    if arm not in ("base", "bppo"):
        raise ValueError("B comparison requires a base or bppo endpoint")
    parent = read(ROOT / "configs/v3/backbones.json")["VO2"]["1"]
    receipt = read(verified_path(root, "b-trial/b-only.json"))
    registered = read(verified_path(root, "b-trial/configs/v3/backbones.json"))
    if (
        registered != {"VO2": {"1": receipt["stage2"]}}
        or receipt["graph"] != B_SOURCE
        or file_sha256(root / "b-trial/configs/v3/backbones.json") != receipt["registry"]
        or file_sha256(verified_path(root, "b-foundation/VO2/seed_1/stage2/final/SHA256SUMS"))
        != receipt["stage2"]
    ):
        raise ValueError("unbound B registration")
    result = {}
    for offset in (1000, 25000):
        a, ra = block(reference, "ref" if arm == "base" else "original", offset)
        b, rb = block(root, arm, offset)
        hardware = [
            runtime(reference, a["identity"], reference),
            runtime(root, b["identity"], reference),
        ]
        if arm == "bppo":
            for trial, name, info in ((root, "bppo", b), (reference, "original", a)):
                card = read(verified_path(trial, f"data/{name}/306/model_card.json"))
                if (
                    card["dynamics"] != info["identity"]["dynamics"]
                    or card["vectors"] != info["identity"]["vectors"]
                    or card["step"] != 306
                    or card["replay"]["restoration_error"] != 0
                    or card["stage1_replay"]["restoration_error"] != 0
                ):
                    raise ValueError("missing endpoint or restoration")
        result[str(offset)] = dict(
            a=a, b=b, comparison=across_graphs(a, b, ra, rb, parent, receipt["stage2"], hardware)
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--reference-root", type=Path, help="Verified A experiment for isolated B comparison"
    )
    a = p.parse_args()
    if not a.arm.isalnum():
        p.error("use one study name")
    if a.reference_root:
        print(write_new(a.out, cross_trial(a.root, a.reference_root, a.arm)))
        return
    blocks = {str(k): block(a.root, a.arm, k)[0] for k in (1000, 25000)}
    for key, v in blocks["1000"]["identity"].items():
        if key != "offset" and blocks["25000"]["identity"][key] != v:
            raise ValueError("different identities across offsets")
    print(write_new(a.out, blocks))


if __name__ == "__main__":
    main()

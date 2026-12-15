"""Run the preregistered Wave 1 trace audit and paired development comparisons."""

import argparse
import json
import zipfile
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import read, write_new
from scripts.v3.step2_eval import PANELS as OLD
from scripts.v3.step2_report import (
    compare_models,
    label,
    measure_packet,
    model_for,
    require,
    sealed_read,
    verify_receipt,
)
from scripts.v3.wave1_eval import MODELS, PANELS, PARENT_REVISION, check_arm


def identity(root, arm, rev, c):
    if arm == "vo2":
        return c.initial_dynamics, None, None
    if arm == "a3":
        card = read(root / "inputs/a3-model_card.json")
        require(
            file_sha256(root / "inputs/a3-model_card.json")
            == "e52d92eb9c27313c21c4f14cba3bc1101b2ba1f4645a658b2f53d5227c9caf52",
            "changed A-3 source card",
        )
    else:
        packet, receipt = verify_receipt(root, arm + "-306", full=False)
        with zipfile.ZipFile(packet) as z:
            card = json.loads(sealed_read(z, receipt, "model_card.json"))
        require(
            card["checkpoint"] == receipt["inner"]["checkpoint.pt"]
            and card["vectors"] == receipt["inner"]["vectors.pt"],
            "wrong Wave 1 endpoint",
        )
    check_arm(card, arm, rev)
    meta = card["identity"]
    require(
        meta["frozen"] == c.initial_frozen
        and meta["kl_reference"]["dynamics"] == c.initial_dynamics
        and meta["parent"] == c.parent_digest,
        "different circuit or readout",
    )
    return card["dynamics"], card["checkpoint"], card["vectors"]


@torch.no_grad()
def report(root, arm, out):
    require(arm in MODELS, "unregistered arm")
    torch.set_num_threads(1)
    rev = (root / "revision").read_text().strip()
    c = model_for(root)
    return measure_packet(root, out, arm, rev, c, identity(root, arm, rev, c), PANELS)


def drift(root, previous, arm):
    """Compare the same frozen actor under the old and current evaluation commits."""
    require(arm in MODELS[:2], "only existing controls")
    key = arm + "-eval"
    sources = read(root / "inputs/proof.json")["verified"]
    before, old = verify_receipt(previous, key)
    after, new = verify_receipt(root, key)
    require(old["sha256"] == sources["raw/" + key + ".zip"], "unexpected archived control")
    rev = (root / "revision").read_text().strip()
    rows = {}
    with zipfile.ZipFile(before) as a, zipfile.ZipFile(after) as b:
        first, second = [
            json.loads(sealed_read(z, r, "summary.json")) for z, r in [(a, old), (b, new)]
        ]
        require(
            first["revision"] == PARENT_REVISION and second["revision"] == rev,
            "wrong evaluation revision",
        )
        require(
            first["arm"] == second["arm"] == arm
            and all(
                first[k] == second[k] for k in ("inputs", "checkpoint", "torch", "device", "tf32")
            ),
            "different reference endpoint or hardware",
        )
        for off, panel in OLD.items():
            for world, motion in panel:
                cell = f"{off}-{world}-{motion}"
                x, y = [
                    list(map(json.loads, sealed_read(z, r, cell + "/episodes.jsonl").splitlines()))
                    for z, r in [(a, old), (b, new)]
                ]
                require(len(x) == len(y) == 256, "incomplete paired rerun")
                require(
                    all(
                        all(
                            u[k] == v[k]
                            for k in (
                                "world",
                                "motion",
                                "episode_seed",
                                "scenario",
                                "artifact_sha256",
                            )
                        )
                        for u, v in zip(x, y, strict=True)
                    ),
                    "different development episodes",
                )
                rows[cell] = dict(
                    n=len(x),
                    changed_episodes=sum(
                        dict(u, commit=rev) != v for u, v in zip(x, y, strict=True)
                    ),
                    changed_outcomes=sum(label(u) != label(v) for u, v in zip(x, y, strict=True)),
                    changed_success=sum(
                        u["success"] != v["success"] for u, v in zip(x, y, strict=True)
                    ),
                    changed_collision=sum(
                        u["collision"] != v["collision"] for u, v in zip(x, y, strict=True)
                    ),
                    same_odor=old["inner"][cell + "/odor.npy"] == new["inner"][cell + "/odor.npy"],
                )
    return dict(archived=old["sha256"], rerun=new["sha256"], cells=rows)


def compare_all(root, out):
    return compare_models(root, out, MODELS, PANELS, (("vo2", MODELS[1:]), ("a3", MODELS[2:])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm", required=True, choices=(*MODELS, "compare", "drift"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--previous", type=Path)
    args = ap.parse_args()
    if args.arm == "compare":
        result = compare_all(args.root, args.out)
    elif args.arm == "drift":
        if args.previous is None:
            ap.error("provide --previous with the archived Step 2 root")
        result = write_new(
            args.out / "drift.json", {a: drift(args.root, args.previous, a) for a in MODELS[:2]}
        )
    else:
        result = report(args.root, args.arm, args.out)
    print("VERIFIED", args.arm, result)

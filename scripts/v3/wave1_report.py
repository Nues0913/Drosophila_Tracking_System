"""Run the preregistered Wave 1 trace audit and paired development comparisons."""

import argparse
import io
import json
import zipfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import read, write_new
from scripts.v3.odor_timing import START, STOP
from scripts.v3.phase_pairs import radial_parts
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


def common_deltas(a, b):
    """Step-weighted descriptive contrasts, limited to the shared live decision window."""
    require(
        a["live"].shape == b["live"].shape and a["live"].dtype == b["live"].dtype == np.bool_,
        "misaligned window",
    )
    joint = a["live"] & b["live"]
    require(joint.ndim == 2 and joint.dtype == np.bool_ and joint.any(), "no common window")
    # No post-contact zero padding. The next decision's angle is not available
    # at every termination, so compare the recorded pre-action bearings only.
    x, y = [{k: v[joint] for k, v in r.items()} for r in (a, b)]
    parts = radial_parts(x, y)

    def quantities(r):
        angle = np.abs(r["bearing"].astype(float))
        return dict(
            abs_deg=np.rad2deg(angle),
            outside15=(angle > np.pi / 12).astype(float),
            outside45=(angle > np.pi / 4).astype(float),
            command=r["command"][:, 0].astype(float),
            applied=r["applied"][:, 0].astype(float),
        )

    base, after = quantities(x), quantities(y)
    delta = {k: float(np.mean(after[k] - v)) for k, v in base.items()}
    radial = {k: float(v.mean()) for k, v in parts.items()}
    return dict(
        steps=int(joint.sum()),
        episodes=int(joint.any(1).sum()),
        reference_steps=int(a["live"].sum()),
        candidate_steps=int(b["live"].sum()),
        delta=delta,
        closing=radial,
    )


def _window(z, receipt, key):
    def payload(name):
        return sealed_read(z, receipt, key + "/" + name)

    rows = list(map(json.loads, payload("episodes.jsonl").splitlines()))
    t = torch.load(io.BytesIO(payload("trace.pt")), map_location="cpu", weights_only=True)
    ids = [i for i, r in enumerate(rows) if r["scenario"] == "occlusion"]
    keys = [(rows[i]["world"], rows[i]["motion"], rows[i]["episode_seed"]) for i in ids]
    require(len(keys) == len(set(keys)) == 64 and len(rows) == 256, "unpaired occlusions")
    fields = ("live", "applied", "command", "bearing", "outward")
    trace = {k: t[k].numpy()[ids, START:STOP] for k in fields}
    expected = np.arange(START, STOP)[None, :] < np.array([rows[i]["steps"] for i in ids])[:, None]
    require(
        np.array_equal(trace["live"], expected)
        and all(np.isfinite(v).all() for v in trace.values()),
        "invalid live prefix",
    )
    return keys, trace


def _motions(source, off, world, panel):
    data = [_window(*source, f"{off}-{world}-{m}") for w, m in panel if w == world]
    keys = [k for ids, _ in data for k in ids]
    require(len(set(keys)) == len(keys) == 128, "motion grid changed")
    return keys, {k: np.concatenate([trace[k] for _, trace in data]) for k in data[0][1]}


def common_support(root, out, *, models=MODELS, panels=PANELS):
    """Use only completed, already checked trajectories. No effect on qualification."""
    torch.set_num_threads(1)
    evidence = read(out / "comparisons.json")
    pairs = {}
    with ExitStack() as stack:
        sources = {}
        for arm in models[1:]:
            path, receipt = verify_receipt(root, arm + "-eval")
            model = out / arm / "model.json"
            require(
                evidence["models"][arm] == file_sha256(model)
                and read(model)["archive"] == receipt["sha256"],
                "wrong trace source",
            )
            sources[arm] = (stack.enter_context(zipfile.ZipFile(path)), receipt)
        for off, panel in panels.items():
            for world in sorted({w for w, _ in panel}):
                order, base = _motions(sources["a3"], off, world, panel)
                for arm in models[2:]:
                    keys, trace = _motions(sources[arm], off, world, panel)
                    require(keys == order, "paired order changed")
                    pairs.setdefault(arm, {}).setdefault(str(off), {})[world] = common_deltas(
                        base, trace
                    )
    return write_new(out / "common.json", dict(before="a3", after=pairs))


def compare_all(root, out):
    return compare_models(root, out, MODELS, PANELS, (("vo2", MODELS[1:]), ("a3", MODELS[2:])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--arm", required=True, choices=(*MODELS, "compare", "drift", "common"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--previous", type=Path)
    args = ap.parse_args()
    if args.arm == "compare":
        result = compare_all(args.root, args.out)
    elif args.arm == "common":
        result = common_support(args.root, args.out)
    elif args.arm == "drift":
        if args.previous is None:
            ap.error("provide --previous with the archived Step 2 root")
        result = write_new(
            args.out / "drift.json", {a: drift(args.root, args.previous, a) for a in MODELS[:2]}
        )
    else:
        result = report(args.root, args.arm, args.out)
    print("VERIFIED", args.arm, result)

"""Training-only eye geometry and label saturation, never an input to the policy.

The center bearing and sensor validity at command time are only a proxy.
This cannot establish that an image contains a recognizable target.
"""

import argparse
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import latents
from flytrack_v3.circuit import load_circuit

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import training_set
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_noise import group_labels
from scripts.v3.circuit_world import DEV, settings

BOUNDARY = 1e-5


def classify(bearing, valid, hidden, contract):
    """Reconstruct the two horizontal center tests using the stored float32 bearing."""
    if (
        valid.shape != (*bearing.shape, 2)
        or hidden.shape != bearing.shape
        or not bearing.isfinite().all()
        or hidden.dtype != torch.bool
        or not ((valid == 0) | (valid == 1)).all()
    ):
        raise ValueError("invalid bearing, eye flags or occlusion mask")
    yaw = math.radians(contract.eye_yaw_deg)
    half = math.radians(contract.horizontal_fov_deg) / 2
    delta = bearing.double()[..., None] - bearing.new_tensor([yaw, -yaw], dtype=torch.float64)
    margin = half - ((delta + math.pi) % (2 * math.pi) - math.pi).abs()
    in_eye = margin >= 0
    supported = (in_eye & valid.bool()).any(-1)
    either = in_eye.any(-1)
    result = dict(
        supported=~hidden & supported,
        unavailable=~hidden & either & ~supported,
        outside=~hidden & ~either,
        hidden=hidden,
    )
    return result, ~hidden & (margin.abs() <= BOUNDARY).any(-1)


def counts(data, meta, cfg, contract, burn):
    d, b = data["kinematics"][..., :2].unbind(-1)
    valid = data["code"][..., -4:-2]
    masks, boundary = classify(b, valid, data["occluded"], contract)
    truth = latents(data["teacher"], contract)
    limited = truth.abs() >= 3 - 1e-5
    tracked = (d <= 2) & (b.abs() <= math.pi / 4)
    live = data["live"]
    used = live & (torch.arange(live.shape[1])[None, :] >= burn)
    _, scenario, _ = group_labels([meta], cfg, live.device)
    field = {}
    for j, name in enumerate(cfg["scenarios"]):
        cohort = (scenario[data["row"]] == j)[:, None]
        for key, cond in masks.items():
            real = cohort & cond & live
            actual = real & used
            if name != "occlusion" and key == "hidden" and real.any():
                raise ValueError("invalid hidden label")
            stop = actual & limited[..., 1]
            field[f"{name}/{key}"] = dict(
                live=int(real.sum()),
                eligible=int(actual.sum()),
                near_boundary=int((actual & boundary).sum()),
                untracked=int((actual & ~tracked).sum()),
                far=int((actual & (d > 2)).sum()),
                speed_limit=int((actual & limited[..., 0]).sum()),
                turn_limit=int(stop.sum()),
                turn_limit_tracked=int((stop & tracked).sum()),
                turn_limit_near_boundary=int((stop & boundary).sum()),
                both_eyes_invalid=int((actual & ~valid.bool().any(-1)).sum()),
                demonstrated=int((actual & data["demonstrated"].bool()).sum()),
            )
    if (
        sum(x["live"] for x in field.values()) != meta["samples"]
        or sum(x["eligible"] for x in field.values()) != int(used.sum())
        or sum(x["demonstrated"] for x in field.values())
        != int((used & data["demonstrated"]).sum())
    ):
        raise ValueError("missing or repeated samples")
    return field


def unpack(circuit, path):
    """Read only the two named files into a disposable directory, reusing all tensor checks."""
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        (meta,) = [k for k in z.namelist() if k.endswith("/manifest.json")]
        prefix = meta.removesuffix("manifest.json")
        for name in ("manifest.json", "data.pt"):
            if z.namelist().count(prefix + name) != 1:
                raise ValueError("missing or repeated training payload")
            with z.open(prefix + name) as src, (Path(tmp) / name).open("xb") as out:
                shutil.copyfileobj(src, out, 1024**2)
        data, (manifest,) = training_set(circuit, [tmp], "cpu")
    return data, manifest


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    cfg, _ = settings()
    circuit = load_circuit(args.models, REGISTRY, "VO2", 1)
    source, previous = circuit.initial_dynamics, None
    reports, inputs = [], []
    for i, folder in enumerate(args.chain):
        card = restore_vectors(circuit, folder)
        info = card["identity"]
        if (
            info["original"] != source
            or info["warm_start"] != previous
            or info["fit"]["burn"] != 16
            or info["chunk"] != 80
            or card["step"] != 96
            or not card["audit"]["neutral"]["eligible"]
        ):
            raise ValueError("unexpected history or budget")
        for j, expected in enumerate(("wind", "v1compat")):
            path = args.archives[2 * i + j]
            data, meta = unpack(circuit, path)
            if (
                meta["source"] != source
                or meta["counts"] != [32, 20, 16, 12]
                or meta["offset"] != 11000 + 1000 * i
                or meta["world"] != expected
                or meta["chunk"] != 80
                or meta["steps"] != 1200
                or meta["demo"] != (1, 0.5, 0.25, 0)[i]
            ):
                raise ValueError("expected a paired collection from the previous student")
            inputs.append(meta["sha256"])
            record = counts(data, meta, cfg, circuit.contract, 16)
            del data
            reports.append(
                dict(
                    round=i + 1,
                    world=expected,
                    archive=file_sha256(path),
                    student=source,
                    checkpoint=card["checkpoint"],
                    payload=meta["sha256"],
                    samples=meta["samples"],
                    field=record,
                )
            )
            print("FIELD", expected, i + 1, sum(x["eligible"] for x in record.values()), flush=True)
        if inputs != info["data"] or sum(x["samples"] for x in reports) != info["samples"]:
            raise ValueError("wrong training inputs or sample counts")
        source, previous = card["dynamics"], card["vectors"]
    return dict(
        split="collect",
        seed=1,
        revision=args.revision,
        protocol=file_sha256(DEV),
        parent=circuit.parent_digest,
        field_of_view_deg=circuit.contract.horizontal_fov_deg,
        left_yaw_deg=circuit.contract.eye_yaw_deg,
        boundary_rad=BOUNDARY,
        burn=16,
        reports=reports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, nargs=8, required=True)
    parser.add_argument("--chain", type=Path, nargs=4, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print("FIELD_AUDIT", write_new(args.out, run(args)))

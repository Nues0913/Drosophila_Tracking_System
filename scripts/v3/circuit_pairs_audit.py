"""Count hindsight false positives on *new* DAgger data. This is not a fit8 replay."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import pair_mask, present

from scripts.v3.circuit_data import validate_pairs
from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_world import DEV


def old_indicator(response):
    """Exact old response reliability check, for diagnosis only."""
    left, right = (response.amax(-1) > 1e-7).unbind(-1)
    interior = ((response >= 1e-7) & (response <= 1 - 1e-7)).all(-2)
    return (left ^ right) | interior.any(-1)


def counts(data, burn=16):
    live = data["live"]
    case = data["case"]
    raw = present(data["raw_odor"], data["odor_valid"])
    code = data["code"]
    # Two eyes x 144 features, then left/right x two Hill channels, wind, flags.
    if code.size(-1) != 298:
        raise ValueError("unexpected code layout")
    hill = code[..., 288:292].unflatten(-1, (2, 2))
    old = old_indicator(hill) & (code[..., -2] > 0) & live & data["occluded"]
    new = pair_mask(data, slice(288, 294), burn=burn)
    case_after = case[:, burn:]
    if (new & ((case_after != 1) | ~raw[:, burn:] | ~live[:, burn:])).any():
        raise ValueError("ineligible paired supervision")
    return dict(
        live=int(live.sum()),
        cases=torch.bincount(case[live].long(), minlength=4).tolist(),
        old_response_positive=int(old.sum()),
        old_lost=int((old & (case == 2)).sum()),
        old_wall=int((old & (case == 3)).sum()),
        old_lost_response_at_least_half=int(
            (old & (case == 2) & (hill[..., 0].amax(-1) >= 0.5)).sum()
        ),
        after_delay=int(new.sum()),
        eligible_by_kind={
            name: int((new & (data["kind"][:, burn:] == i)).sum())
            for i, name in enumerate(("swap", "rotate", "intensity"), 1)
        },
        invalid_paired=int((new & (case_after != 1)).sum()),
    )


def review(folder):
    if folder.is_dir():
        meta = read(folder / "manifest.json")
        blob = (folder / "data.pt").read_bytes()
    else:
        with zipfile.ZipFile(folder) as z:
            (name,) = [k for k in z.namelist() if k.endswith("/manifest.json")]
            meta = json.loads(z.read(name))
            blob = z.read(name.removesuffix("manifest.json") + "data.pt")
    import hashlib

    if (
        meta["protocol"] != file_sha256(DEV)
        or meta["collection"] != "observation-dagger-v1"
        or meta["sha256"] != hashlib.sha256(blob).hexdigest()
    ):
        raise ValueError("unregistered training sample")
    data = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    validate_pairs(data, meta)
    return dict(
        world=meta["world"],
        source=meta["sha256"],
        seed=meta["seed"],
        revision=meta["revision"],
        **counts(data),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("paths", nargs="+", type=Path)
    args = cli.parse_args()
    report = [review(p) for p in args.paths]
    print(write_new(args.out, report))
    print(json.dumps(report))

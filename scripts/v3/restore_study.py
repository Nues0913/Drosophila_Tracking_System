"""Rebuild a self-contained offline study from the files originally verified on Drive.

The catalogue binds log files, receipt archives and the verified checkpoint paths.
Recovery never creates a new verified marker on faith. It reuses the original
proof from the pinned catalogue and checks every byte before exposing a result.
"""

from __future__ import annotations

import argparse
import re
import shutil
import tempfile
from itertools import product
from pathlib import Path

from flytrack_v3.train import sha256

from scripts.v3.provenance import Evidence, checkpoint_path
from scripts.v3.registry import read, write_new
from scripts.v3.sync_results import identifier, published, safe_name, verify_archive
from scripts.v3.training_review import reference_rates

REF_STEPS = ("ref1/4096", "ref1/12288", "ref2/32768", "ref2/131072")


def rel(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+", name):
        raise ValueError("invalid file name")
    return safe_name(name)


def inventory_file(root, name):
    path = root / rel(name)
    if not path.is_file() or path.is_symlink() or path.resolve() != path:
        raise ValueError(f"missing or redirected input: {name}")
    return path


def required_units(cfg):
    """All R1 publications including the registered single-world late control."""
    keys = {"audit", "seal"}
    for v in cfg["variants"]:
        keys.add(f"choice-{v}")
        for s, stage in product(cfg["train_seeds"], (1, 2)):
            keys.add(f"fit-{v}-s{s}-stage{stage}")
    for v, s, w, motion in product(
        cfg["variants"] + cfg["references"], cfg["train_seeds"], cfg["worlds"], cfg["motions"]
    ):
        suffix = f"{v}-s{s}-{w}-{motion}"
        if v in cfg["variants"]:
            keys.add("selection-" + suffix)
        if v != "VO-late" or (w, motion) == ("v1compat", "curved"):
            keys.add("formal-" + suffix)
    return keys


def catalogue(base, study, expected, *, complete=True):
    base = Path(base).resolve(strict=True)
    root = base / identifier(study)
    db = Evidence(root, expected)
    files = {}
    markers = {}
    proofs = {}
    jobs = {}
    logs = sorted((root / "jobs").glob("*.log"))
    if not logs:
        raise ValueError("missing study logs")
    for p in logs:
        log = p.read_text()
        # A stopped worker can have valid published units and no FINISHED line.
        # Keep the interruption visible. Coverage is verified independently below.
        finished = any(line.startswith("FINISHED ") for line in log.splitlines())
        jobs[p.name] = dict(finished=finished, units=list(published(log)))
        files[p.relative_to(base).as_posix()] = sha256(p)
    for key in sorted(db.events):
        folder, receipt = db.check(key)
        marker = read(root / "verified" / (key + ".json"))
        markers[key] = marker
        files[f"{study}/receipts/{key}.json"] = marker["receipt"]
        for name, digest in marker["stored"].items():
            dest = f"{study}/{rel(name)}"
            if dest in files:
                raise ValueError("duplicate Drive path")
            files[dest] = digest
        if receipt["kind"] == "fit":
            proof = read(root / "readbacks" / (key + ".json"))
            if proof["remote"] != checkpoint_path(folder, receipt["progress"]):
                raise ValueError("checkpoint path disagreement")
            proofs[key] = proof
    events = db.complete()
    if complete:
        if set(events) != required_units(db.cfg):
            raise ValueError("incomplete formal study")
        reference_rates(base, db.cfg)
        refs = ["evidence/ref1.zip", "evidence/ref1.zip.sha256"]
        for d in REF_STEPS:
            names = [s.split("  ")[1] for s in (base / d / "SHA256SUMS").read_text().splitlines()]
            refs.extend(f"{d}/{rel(name)}" for name in ["SHA256SUMS", *names])
        for name in refs:
            files[name] = sha256(inventory_file(base, name))
    return dict(
        protocol=expected,
        study=study,
        complete=complete,
        jobs=jobs,
        files=files,
        receipts=events,
        verified=markers,
        readbacks=proofs,
    )


def publish(data, path):
    path.mkdir(parents=True, exist_ok=False)
    for name in data["files"]:
        rel(name)
    (path / "files.txt").write_text("".join(name + "\n" for name in sorted(data["files"])))
    write_new(path / "catalogue.json", data)
    return sha256(path / "catalogue.json")


def copy_verified(source, target, expected):
    if not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("invalid SHA-256")
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with source.open("rb") as src, target.open("xb") as dest:
        shutil.copyfileobj(src, dest, 1024**2)
    if sha256(target) != expected:
        raise ValueError(f"Drive copy differs from catalogue: {target.name}")


def materialize(mirror, out, table):
    """Copy from an immutable download and expand small results in a separate tree."""
    study = identifier(table["study"])
    root = out / study
    direct = {}
    for key, proof in table["readbacks"].items():
        name = f"{study}/{rel(proof['remote'])}"
        p = rel(proof["remote"])
        if (
            p.parts[0] != "fit"
            or len(p.parts) != 6
            or p.name != "checkpoint.pt"
            or not p.parts[-2].isdigit()
            or "-".join(p.parts[:-2]) != key
            or name in direct
            or table["files"].get(name) != proof["checkpoint"]
        ):
            raise ValueError("ambiguous direct checkpoint")
        direct[name] = root / p.parent.parent / "head/checkpoint.pt.readback"
    for name, digest in table["files"].items():
        src = inventory_file(mirror, name)
        copy_verified(src, direct.get(name, out / name), digest)
    for key, digest in table["receipts"].items():
        identifier(key)
        f = root / "receipts" / (key + ".json")
        if sha256(f) != digest:
            raise ValueError("receipt changed")
        receipt = read(f)
        if receipt["id"] != key or receipt["protocol"] != table["protocol"]:
            raise ValueError("different receipt")
        for archive in receipt["archives"]:
            verify_archive(root / "receipts" / rel(archive["name"]), archive, root)
        if key in table["readbacks"]:
            write_new(root / "readbacks" / (key + ".json"), table["readbacks"][key])
        write_new(root / "verified" / (key + ".json"), table["verified"][key])
    if table["complete"]:
        for ref in REF_STEPS:
            # Both files in the original evidence were SHA-256 checked. Recheck
            # the downloaded checkpoint against the original receipt before copying.
            name = ref + "/checkpoint.pt"
            copy_verified(out / name, out / (name + ".readback"), table["files"][name])


def restore(downloads, output, path, checksum):
    if sha256(path) != checksum:
        raise ValueError("catalogue digest mismatch")
    data = read(path)
    mirror = downloads.resolve(strict=True)
    output = output.absolute()
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        tmp = Path(td) / "study"
        tmp.mkdir()
        materialize(mirror, tmp, data)
        rebuilt = catalogue(tmp, data["study"], data["protocol"], complete=data["complete"])
        if rebuilt != data:
            raise ValueError("restored study differs from the published catalogue")
        tmp.rename(output)
    return len(data["receipts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    index = commands.add_parser("index")
    index.add_argument("--base", type=Path, required=True)
    index.add_argument("--study", default="flight1")
    index.add_argument("--expected", required=True)
    index.add_argument("--out", type=Path, required=True)
    recover = commands.add_parser("restore")
    recover.add_argument("--downloads", type=Path, required=True)
    recover.add_argument("--out", type=Path, required=True)
    recover.add_argument("--index", type=Path, required=True)
    recover.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.mode == "index":
        print("INDEX", publish(catalogue(args.base, args.study, args.expected), args.out))
    else:
        print("RESTORED", restore(args.downloads, args.out, args.index, args.sha256))

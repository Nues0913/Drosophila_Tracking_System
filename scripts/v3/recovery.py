"""Prepare a verified study continuation on a fresh T4.

This is a local-only operation. Transfer the resulting parts to a new session,
upload the generated rehydrate.py, and run it once in an empty destination.
The script never includes a Drive configuration or invokes a Drive client.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from flytrack_v3.train import sha256

from scripts.v3.provenance import Evidence, checkpoint_path
from scripts.v3.registry import ROOT, read, write_new
from scripts.v3.sync_results import Transfer, command, identifier, safe_name, verify_checkpoint

PART = 40 * 1024**2


def restore_plan(db):
    """Choose the minimal complete inputs without changing experiment units."""
    cfg = db.cfg
    variants = cfg["variants"]
    keys = set(db.events)
    chosen = {}
    for variant in variants:
        if f"choice-{variant}" in keys:
            path = db.require(f"choice/{variant}", "choice.json")
            decision = read(path / "choice.json")
            if (
                decision["protocol"] != db.expected
                or decision["selected"] not in (1, 2)
                or decision["variant"] != variant
                or decision["source"] != cfg["source"]["commit"]
            ):
                raise ValueError("missing or inconsistent choice")
            chosen[variant] = decision["selected"]
    sealed = "seal" in keys
    if sealed:
        seal = read(db.require("seal", "seal.json") / "seal.json")
        if (
            set(chosen) != set(variants)
            or seal["source"] != cfg["source"]["commit"]
            or seal["protocol"] != db.expected
            or seal["choices"]
            != {v: sha256(db.root / "choice" / v / "choice.json") for v in variants}
        ):
            raise ValueError("wrong selection seal")
    elif any(k.startswith("formal-") for k in keys):
        raise ValueError("formal data without selection seal")
    remaining = [v for v in variants if v not in chosen]
    needed = {}
    checkpoints = {}
    for key in sorted(keys):
        folder, receipt = db.check(key)
        kind = receipt["kind"]
        if kind == "audit" or (sealed and kind == "selection"):
            continue
        large = False
        if kind == "fit":
            p = receipt["progress"]
            v = p["variant"]
            if sealed and p["stage"] != chosen[v]:
                continue
            large = v in remaining
            if p["stage"] == 2 and f"fit-{v}-s{p['seed']}-stage1" not in keys:
                raise ValueError("second stage without first")
            dest = checkpoint_path(folder, p)
            checkpoints[dest] = p["checkpoint"]
        needed[key] = large
    if not needed:
        raise ValueError("no completed transfer to restore")
    for v in chosen:
        for s in cfg["train_seeds"]:
            stages = (chosen[v],) if sealed else (1, 2)
            for n in stages:
                if f"fit-{v}-s{s}-stage{n}" not in needed:
                    raise ValueError("required head missing from study")
    return dict(
        protocol=db.expected,
        sealed=sealed,
        remaining=remaining,
        units=needed,
        checkpoints=checkpoints,
    )


def pending_fits(plan, seeds):
    """Keep trajectories only for a first stage still needed by the second.

    Completed pairs keep both heads and Drive checkpoints for selection. The
    local database has already checked both original trajectory archives.
    """
    units = plan["units"].copy()
    todo = {}
    for variant in plan["remaining"]:
        todo[variant] = []
        for seed in seeds:
            prefix = f"fit-{variant}-s{seed}-stage"
            if prefix + "2" not in units:
                todo[variant].append(seed)
                if prefix + "1" in units and not units[prefix + "1"]:
                    raise ValueError("missing first-stage trajectories")
                continue
            if prefix + "1" not in units:
                raise ValueError("missing first-stage head")
            for stage in ("1", "2"):
                units[prefix + stage] = False
    return {**plan, "units": units, "todo": todo}


def continue_transfer(study_name, expected, todo):
    """Remote entry point for compact input. Reuse complete pairs without refitting."""
    raise RuntimeError("R1 is permanently withdrawn. The R4 external GRU is ineligible.")
    from pathlib import Path

    import torch
    from flytrack_v3.train import sha256

    from scripts.v3.study import Study, validate_stage

    torch.set_num_threads(1)
    study = Study(
        Path("/content") / study_name,
        Path("/content/flytrack-r3/models"),
        Path("/content/src-legacy1"),
        expected,
    )
    order = [v for v in study.cfg["variants"] if v in todo]
    if not order or set(order) != set(todo):
        raise ValueError("wrong transfer variants")
    for variant in order:
        seeds = study.cfg["train_seeds"]
        if todo[variant] != [s for s in seeds if s in todo[variant]]:
            raise ValueError("wrong continuation seeds")
        for seed in seeds:
            if seed in todo[variant]:
                study.fit(variant, seed)
                continue
            parent = sha256(study.parent(variant, seed) / "SHA256SUMS")
            for stage in (1, 2):
                folder = study.stage_folder(variant, seed, stage)
                validate_stage(folder, study.cfg, expected, variant, seed, stage, parent)
            print("REUSED", variant, seed, flush=True)
        study.choose(variant)
    print("FINISHED transfer", order, flush=True)


def readback(remote, dest, checksums):
    if not checksums:
        return
    dest.mkdir(parents=True, exist_ok=True)
    names = dest.parent / "files.txt"
    names.write_text("".join(str(safe_name(p)) + "\n" for p in sorted(checksums)))
    command(
        [
            "rclone",
            "copy",
            remote,
            str(dest),
            "--files-from-raw",
            str(names),
            "--tpslimit",
            "4",
            "--low-level-retries",
            "8",
            "--retries",
            "4",
            "--retries-sleep",
            "20s",
            "--transfers",
            "2",
            "--checkers",
            "2",
        ],
        timeout=900,
    )
    for rel, digest in checksums.items():
        if sha256(dest / rel) != digest:
            raise ValueError("restored checkpoint differs from publication")


def build(db, plan, dest, fresh):
    """Recheck optimizer, data, seed, steps, and the exact bytes read from Drive."""
    members = {}
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for key, large in plan["units"].items():
            folder, receipt = db.check(key)
            marker = f"receipts/{key}.json"
            if sha256(db.root / marker) != db.events[key][0]:
                raise ValueError("changed publication")
            members[marker] = db.events[key][0]
            z.write(db.root / marker, marker)
            if receipt["kind"] == "fit":
                p = receipt["progress"]
                verify_checkpoint(db.root / folder, p, db.cfg)
                actual = fresh / checkpoint_path(folder, p)
                if sha256(actual) != p["checkpoint"]:
                    raise ValueError("wrong remote checkpoint")
            for index, unit in enumerate(receipt["archives"]):
                if index and not large:
                    continue
                with zipfile.ZipFile(db.root / "receipts" / unit["name"]) as source:
                    for rel, digest in unit["files"].items():
                        if rel in members:
                            raise ValueError("duplicate result")
                        members[rel] = digest
                        if safe_name(rel).name == "checkpoint.pt":
                            if (
                                receipt["kind"] != "fit"
                                or digest != receipt["progress"]["checkpoint"]
                            ):
                                raise ValueError("unexpected checkpoint")
                            z.write(actual, rel)
                        else:
                            with source.open(rel) as f, z.open(rel, "w") as g:
                                shutil.copyfileobj(f, g)
    return members


def chunks(file, directory, label, size=PART):
    identifier(label)
    parts = {}
    with file.open("rb") as f:
        while block := f.read(size):
            path = directory / f"{label}-{len(parts):04d}.part"
            with path.open("xb") as out:
                out.write(block)
            parts[path.name] = sha256(path)
    return parts


def rehydrate(base, name, parts, digest, members):
    """Remote worker. Its only inputs are the dedicated local session files."""
    import hashlib
    import shutil
    import tempfile
    import zipfile
    from pathlib import Path

    def hash_file(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    base = Path(base)
    dest = base / name
    if dest.exists() or dest.is_symlink() or dest.parent != base:
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=base) as td:
        archive = Path(td) / "recovery.zip"
        with archive.open("xb") as f:
            for part, checksum in parts.items():
                path = base / part
                if path.parent != base or hash_file(path) != checksum:
                    raise ValueError("upload mismatch")
                with path.open("rb") as src:
                    shutil.copyfileobj(src, f)
        if hash_file(archive) != digest:
            raise ValueError("damaged upload")
        folder = Path(td) / "payload"
        with zipfile.ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(members):
                raise ValueError("incorrect entries")
            for rel, checksum in members.items():
                path = folder / rel
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("out of bounds")
                path.parent.mkdir(exist_ok=True, parents=True)
                with z.open(rel) as src, path.open("xb") as out:
                    shutil.copyfileobj(src, out)
                if hash_file(path) != checksum:
                    raise ValueError(f"incorrect result: {rel}")
        folder.rename(dest)
    print("RESTORED", dest.name, len(members), digest, flush=True)


def prepare(args):
    import inspect

    client = Transfer(args)
    db = Evidence(client.local, args.expected)
    plan = restore_plan(db)
    if args.with_replay:
        from scripts.v3.worker_replay import with_replay

        plan = with_replay(db, plan)
    db.complete()
    if args.compact:
        plan = pending_fits(plan, db.cfg["train_seeds"])
    out = ROOT / "runs/v3" / client.run / "recovery" / client.job
    out.mkdir(parents=True, exist_ok=False)
    plan.update(run=client.run, study=client.study, destination=client.session)
    write_new(out / "plan.json", plan)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)
        readback(client.drive, temp / "fresh", plan["checkpoints"])
        zip_path = temp / "restore.zip"
        members = build(db, plan, zip_path, temp / "fresh")
        parts = chunks(zip_path, out, client.job)
        digest = sha256(zip_path)
    payload = dict(name=client.study, parts=parts, digest=digest, members=members)
    write_new(out / "manifest.json", payload)
    worker = out / "rehydrate.py"
    worker.write_text(inspect.getsource(rehydrate) + f"\nrehydrate('/content', **{payload!r})\n")
    replay = None
    if args.with_replay:
        from scripts.v3.worker_replay import write_script

        replay = write_script(out / "replay.py", client.study, client.job, args.expected)
    continuation = None
    if plan.get("todo"):
        script = out / "continue_transfer.py"
        inputs = client.study, args.expected, plan["todo"]
        script.write_text(
            inspect.getsource(continue_transfer) + f"\ncontinue_transfer(*{inputs!r})\n"
        )
        continuation = sha256(script)
    print(
        json.dumps(
            dict(
                sha256=digest,
                script=sha256(worker),
                transfer=continuation,
                replay=replay,
                parts=len(parts),
                remaining=plan["remaining"],
                sealed=plan["sealed"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument(
        "--compact",
        action="store_true",
        help="omit traces of completed pairs and emit a resume script",
    )
    parser.add_argument(
        "--with-replay",
        action="store_true",
        help="retain both heads and emit a separate VO3 selection replay on worker change",
    )
    prepare(parser.parse_args())

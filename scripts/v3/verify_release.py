"""Verify FlyTrack v3.0.0-research without network access, GPUs or model deserialization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath

TAG = "v3.0.0-research"
URL = f"https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/{TAG}"
BUNDLE = "verification.zip"
DIGEST = "7dbcf3d71b6d5d54ded51a3e1ed6f698fe4f321c7d124851b05095570c639968"
PARENTS = ("VO2", "V2", "O2", "RW2", "ER2")


def check(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(what)


def safe_name(name: str) -> None:
    p = PurePosixPath(name)
    check(
        bool(name)
        and p.as_posix() == name
        and name != "."
        and not p.is_absolute()
        and ".." not in p.parts
        and not any(k in name for k in ("\\", ":", "\0", "\n", "\r")),
        f"unsafe member {name!r}",
    )


def verify_file(path: Path, expected: str) -> None:
    check(path.is_file() and not path.is_symlink(), f"expected regular file {path.name}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    check(digest == expected, f"SHA-256 mismatch for {path.name}")


def index(z: zipfile.ZipFile) -> dict[str, dict[str, str]]:
    data = z.read("endpoints.csv").decode("utf-8-sig")
    rows = {}
    expected = {(p, i) for p in PARENTS for i in range(1, 6)}
    for r in csv.DictReader(io.StringIO(data)):
        parent, seed = r["parent"], int(r["train_seed"])
        check((parent, seed) in expected, "duplicate or unexpected model")
        expected.remove((parent, seed))
        name = "conflict-306.zip" if (parent, seed) == ("VO2", 1) else f"{parent}-{seed}-u306.zip"
        check(
            r["variant"] == parent[:-1] + "3"
            and r["role"] == ("main" if parent == "VO2" else "control")
            and r["ppo_update"] == "306"
            and r["ppo_env_steps"] == "10027008"
            and r["drive_object"].endswith("/" + name),
            f"invalid endpoint record {name}",
        )
        rows[name] = r
    check(not expected and len(rows) == 25, "expected 25 endpoints")
    return rows


def verify_evidence(folder: Path, extract: Path | None) -> dict[str, dict[str, str]]:
    archive = folder / BUNDLE
    verify_file(archive, DIGEST)
    with zipfile.ZipFile(archive) as z:
        inv = json.loads(z.read("inventory.json"))
        items = inv["files"]
        check(
            inv["complete"] is True
            and len(items) == 3872
            and len(z.namelist()) == len(items) + 1
            and set(z.namelist()) == set(items) | {"inventory.json"},
            "incomplete or duplicate archive entries",
        )
        rows = index(z)
        for info in z.infolist():
            k = info.filename
            safe_name(k)
            check(not stat.S_ISLNK(info.external_attr >> 16), f"symbolic link {k}")
            if k != "inventory.json":
                with z.open(info) as f:
                    h = hashlib.file_digest(f, "sha256").hexdigest()
                check(items[k] == {"bytes": info.file_size, "sha256": h}, f"bad evidence {k}")
        if extract is not None:
            extract.mkdir(exist_ok=False)
            z.extractall(extract)
    print("VERIFIED", BUNDLE, len(items), "files,", len(rows), "endpoint records")
    return rows


def verify_endpoint(path: Path, r: dict[str, str]) -> None:
    check(path.stat().st_size == int(r["archive_bytes"]), f"wrong size {path.name}")
    verify_file(path, r["archive_sha256"])
    expected = {r[k + "_member"]: r[k + "_sha256"] for k in ("checkpoint", "vectors", "model_card")}
    with zipfile.ZipFile(path) as z:
        check(
            len(z.namelist()) == 4 and set(z.namelist()) == set(expected) | {"HASHES.sha256"},
            f"bad members {path.name}",
        )
        lines = [line.split() for line in z.read("HASHES.sha256").decode().splitlines()]
        check(
            len(lines) == 3 and {name: h for h, name in lines} == expected,
            f"bad internal manifest {path.name}",
        )
        for name, token in expected.items():
            with z.open(name) as f:
                check(
                    hashlib.file_digest(f, "sha256").hexdigest() == token,
                    f"bad inner hash {path.name}/{name}",
                )
    print("VERIFIED", r["variant"], r["train_seed"], path.name)


def endpoint_csv(rows: dict[str, dict[str, str]]) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    keys = [key for key in next(iter(rows.values())) if key != "drive_object"]
    writer.writerow(["asset", "url"] + keys)
    for name, row in rows.items():
        writer.writerow([name, f"{URL}/{name}"] + [row[key] for key in keys])
    return out.getvalue().encode("utf-8-sig")


def verify_all(folder: Path, endpoints: dict[str, dict[str, str]]) -> None:
    manifest = folder / "SHA256SUMS"
    check(manifest.is_file() and not manifest.is_symlink(), "SHA256SUMS required")
    item_hashes = {}
    for row in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9][A-Za-z0-9_.-]+)", row)
        check(match is not None, "invalid SHA256SUMS entry")
        h, name = match.groups()
        check(name not in item_hashes, f"duplicate name {name}")
        item_hashes[name] = h
    names = set(endpoints) | {
        BUNDLE,
        "verification.sha256",
        "release-endpoints.csv",
        "validation.html",
        "research-source.zip",
        "verify_release.py",
        "replay-linux-arm64.lock",
        "README.md",
        "NOTICE.md",
    }
    groups = ("early", "sensing", "mechanism", "trials", "extension", "equilibrium")
    names.update(f"history-{g}.zip" for g in groups)
    check(set(item_hashes) == names, "wrong release file set")
    check(item_hashes[BUNDLE] == DIGEST, "bad evidence digest in SHA256SUMS")
    for name, token in item_hashes.items():
        if name in endpoints:
            check(token == endpoints[name]["archive_sha256"], f"bad endpoint hash {name}")
        elif name != BUNDLE:
            verify_file(folder / name, token)
    print("VERIFIED", len(item_hashes), "release assets against SHA256SUMS")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=Path("."),
        help="downloads directory containing verification.zip",
    )
    ap.add_argument("--extract", type=Path, help="new directory for verified evidence")
    ap.add_argument("--all", action="store_true", help="require every published asset")
    args = ap.parse_args()
    folder = args.folder
    if args.extract is not None:
        check(not args.extract.exists() and not args.extract.is_symlink(), "new directory required")
    rows = verify_evidence(folder, args.extract)
    csv_file = folder / "release-endpoints.csv"
    if csv_file.exists() or args.all:
        check(
            not csv_file.is_symlink() and csv_file.read_bytes() == endpoint_csv(rows),
            "endpoint table differs from the verified index",
        )
    complete = 0
    for name, row in rows.items():
        f = folder / name
        if f.exists() or f.is_symlink() or args.all:
            verify_endpoint(f, row)
            complete += 1
    print("VERIFIED_ENDPOINT_ARCHIVES", complete, "of 25")
    if args.all:
        verify_all(folder, rows)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        sys.exit(f"Verification failed: {error}")

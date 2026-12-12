"""Move the two sealed deployment actors to a different CPU architecture.

The export's model cards, inputs, stages and weight bytes cannot change. Only
the CPU kernels and the evidence comparing them to the native and ordered
implementations are replaced, in a separate directory.
"""

from __future__ import annotations

import argparse
import math
import platform
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch
from flytrack_v3.train import sha256

from scripts.v3.bundles import check_manifest, parity
from scripts.v3.checks import matches, protocol_files
from scripts.v3.registry import write_new


def pack(source, dest, expected):
    """Restrict troubleshooting and deployment copies to the registered two actors."""
    cfg, _ = protocol_files(expected)
    manifest = check_manifest(source, cfg, expected, True)
    files = {"deployment.json": sha256(source / "deployment.json")}
    for item in manifest["actors"]:
        path = f"{item['variant']}/s{item['seed']}"
        files.update({f"{path}/{name}": digest for name, digest in item["files"].items()})
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel, digest in sorted(files.items()):
            if sha256(source / rel) != digest:
                raise ValueError("actor changed during export")
            archive.write(source / rel, rel)
    return files["deployment.json"], sha256(dest)


def evidence(row, worlds):
    for name, n, atol, rtol in (("parity", 80, 0, 0), ("native_parity", 30, 1e-6, 1e-5)):
        table = row[name]
        if set(table) != set(worlds):
            raise ValueError("missing portability comparison")
        for result in table.values():
            matches(result, steps=n, atol=atol, rtol=rtol)
            for field in ("max_error", "max_central_error"):
                x = result[field]
                if not math.isfinite(x) or x < 0 or (not atol and x != 0):
                    raise ValueError("invalid parity result")


def link_origin(original, ported, cfg, expected):
    source = check_manifest(original, cfg, expected, True)
    target = check_manifest(ported, cfg, expected, True)
    matches(target, origin_sha256=sha256(original / "deployment.json"), seal=source["seal"])
    for a, b in zip(source["actors"], target["actors"], strict=True):
        matches(b, **{k: a[k] for k in ("variant", "seed", "stage", "models", "files")})
        evidence(a, cfg["worlds"])
        evidence(b, cfg["worlds"])
    return target


def port(source, out, expected, origin, compact, narrow):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if sha256(source / "deployment.json") != origin:
        raise ValueError("unexpected original actor manifest")
    cfg, _ = protocol_files(expected)
    src = check_manifest(source, cfg, expected, True)
    if "origin_sha256" in src:
        raise ValueError("expected original deployment export")
    torch.set_num_threads(1)
    target = dict(
        src,
        origin_sha256=origin,
        compact=sha256(compact),
        narrow=sha256(narrow),
        processor=platform.machine(),
        torch=str(torch.__version__),
        actors=[],
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        tmp = Path(td) / "actors"
        for item in src["actors"]:
            evidence(item, cfg["worlds"])
            rel = Path(item["variant"], f"s{item['seed']}")
            folder = tmp / rel
            shutil.copytree(source / rel, folder)
            ordered = parity(folder, compact, narrow, steps=80)
            native = parity(folder, compact, steps=30)
            target["actors"].append(dict(item, parity=ordered, native_parity=native))
        if sha256(compact) != target["compact"] or sha256(narrow) != target["narrow"]:
            raise ValueError("kernel changed during verification")
        write_new(tmp / "deployment.json", target)
        link_origin(source, tmp, cfg, expected)
        tmp.rename(out)
    return sha256(out / "deployment.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("pack")
    copy = commands.add_parser("port")
    for parser in (archive, copy):
        parser.add_argument("--source", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--expected", required=True)
    copy.add_argument("--origin", required=True)
    copy.add_argument("--compact", type=Path, required=True)
    copy.add_argument("--narrow", type=Path, required=True)
    args = p.parse_args()
    if args.command == "pack":
        print("ORIGIN, ZIP", *pack(args.source, args.out, args.expected))
    else:
        print(
            "PORTED",
            port(args.source, args.out, args.expected, args.origin, args.compact, args.narrow),
        )

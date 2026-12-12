"""Validate the experiment inputs and publish completed, immutable units.

Archives are ordinary ZIPs. The local operator can transfer each training
checkpoint immediately, independently of the much larger trajectories.
"""

import json
import os
import tempfile
import zipfile
from pathlib import Path

from flytrack_v3.train import sha256

ROOT = Path(__file__).resolve().parents[2]
BACKBONES = ROOT / "configs/v3/backbones.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new(path, data):
    """Write a single JSON document without replacing any completed record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        tmp = Path(td) / "file"
        tmp.write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.link(tmp, path)


def sources():
    """Research implementation and all configs, excluding the self-referencing protocol."""
    inputs = {BACKBONES, ROOT / "requirements/ml-cu126-py312.lock"}
    for name, pattern in (
        ("python", "*.py"),
        ("scripts/v2", "*.py"),
        ("scripts/v3", "*.py"),
        ("configs", "*"),
    ):
        for p in (ROOT / name).rglob(pattern):
            if p.parent == BACKBONES.parent:
                continue
            if p.is_file() and "tests" not in p.parts and "__pycache__" not in p.parts:
                inputs.add(p)
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(inputs)}


def verify_sources(cfg):
    info = cfg["source"]
    if sha256(BACKBONES) != info["backbones_sha256"]:
        raise ValueError("unregistered backbone manifest")
    ref = ROOT / info["files"]
    if sha256(ref) != info["files_sha256"]:
        raise ValueError("unregistered implementation manifest")
    frozen = read(ref)
    for rel, digest in frozen.items():
        if sha256(ROOT / rel) != digest:
            raise ValueError(f"changed implementation: {rel}")
    if not {
        "scripts/v3/study.py",
        "scripts/v3/registry.py",
        "scripts/v3/selection.py",
        "python/flytrack_v3/memory.py",
    } <= set(frozen):
        raise ValueError("incomplete source registry")
    return read(BACKBONES)


def artifact(models, legacy, protocol, registry, variant, seed):
    if seed not in protocol["train_seeds"]:
        raise ValueError("seed is not registered")
    if variant == "VO-late":
        v1seed = protocol["reference_v1"][seed]
        path = Path(legacy) / f"VO-late/seed_{v1seed}/actor"
        if any(
            sha256(path / name) != digest for name, digest in registry[variant][str(v1seed)].items()
        ):
            raise ValueError("unregistered V1 reference")
    else:
        name = variant[:-1] + "2" if variant in protocol["variants"] else variant
        if name not in registry:
            raise ValueError("unknown variant")
        path = Path(models) / f"{name}/seed_{seed}/stage2/final"
        if sha256(path / "SHA256SUMS") != registry[name][str(seed)]:
            raise ValueError("unregistered V2 reference")
    return path


class Publisher:
    """Append-only records. The .json receipt becomes visible after the archive closes."""

    def __init__(self, root, expected):
        self.root = Path(root).resolve()
        self.out = self.root / "receipts"
        self.out.mkdir(exist_ok=True, parents=True)
        self.expected = expected

    def key(self, folder):
        return str(Path(folder).resolve().relative_to(self.root)).replace("/", "-")

    def check(self, folder):
        key = self.key(folder)
        marker = self.out / (key + ".json")
        if not marker.exists():
            if Path(folder).exists():
                raise ValueError(f"incomplete output, inspect and quarantine: {key}")
            return False
        data = read(marker)
        if data["id"] != key or data["protocol"] != self.expected:
            raise ValueError("different experiment")
        for unit in data["archives"]:
            for rel, digest in unit["files"].items():
                if not (self.root / rel).is_file() or sha256(self.root / rel) != digest:
                    raise ValueError(f"changed result: {rel}")
        return True

    def publish(self, folder, kind, progress=None):
        folder = Path(folder).resolve()
        key = self.key(folder)
        marker = self.out / (key + ".json")
        if marker.exists():
            raise FileExistsError(marker)
        entries = []
        names = [p for p in sorted(folder.rglob("*")) if p.is_file()]
        if not names:
            raise ValueError("empty evidence")
        for large in (False, True):
            paths = [p for p in names if (p.name == "sequences.pt") == large]
            if not paths:
                continue
            target = self.out / (key + ("-data" if large else "") + ".zip")
            with tempfile.TemporaryDirectory(dir=self.out) as td:
                tmp = Path(td) / "archive.zip"
                files = {}
                with zipfile.ZipFile(
                    tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1
                ) as z:
                    for p in paths:
                        rel = str(p.relative_to(self.root))
                        files[rel] = sha256(p)
                        z.write(p, rel)
                os.link(tmp, target)
            entries.append(
                dict(
                    name=target.name, sha256=sha256(target), files=files, size=target.stat().st_size
                )
            )
        receipt = dict(
            id=key, protocol=self.expected, kind=kind, progress=progress, archives=entries
        )
        write_new(marker, receipt)
        print("PUBLISHED", key, sha256(marker), sum(r["size"] for r in entries), flush=True)
        return receipt

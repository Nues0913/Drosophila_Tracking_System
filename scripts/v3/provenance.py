"""Reconcile publication logs, Drive readbacks, archives and unpacked results."""

import hashlib
import zipfile
from pathlib import Path

from flytrack_v3.train import sha256

from scripts.v3.evaluate import protocol_files
from scripts.v3.registry import read, verify_sources
from scripts.v3.sync_results import identifier, published, safe_name, verify_checkpoint


def publications(root):
    events = {}
    for p in sorted((root / "jobs").glob("*.log")):
        for key, item in published(p.read_text()).items():
            if events.setdefault(key, item) != item:
                raise ValueError(f"conflicting publication for {key}")
    if not events:
        raise ValueError("missing publication records")
    return events


def locate(key, kind, item):
    """No two paths may use the same evidence key."""
    key = identifier(key)
    folder = safe_name(item).parent
    if kind == "fit" and folder.name in ("head", "v1compat", "wind"):
        folder = folder.parent
    if not folder.parts or kind != folder.parts[0] or key != "-".join(folder.parts):
        raise ValueError(f"wrong destination for {key}: {item}")
    return Path(folder)


def checkpoint_path(folder, progress):
    if (
        folder.parts
        != ("fit", progress["variant"], f"s{progress['seed']}", f"stage{progress['stage']}")
        or type(progress["step"]) is not int
        or progress["step"] < 1
    ):
        raise ValueError("wrong training location")
    return str(folder / str(progress["step"]) / "checkpoint.pt")


def inspect_unit(root, key, expected, event, cfg):
    """Validate each unit without writing into the experiment directory."""
    key = identifier(key)
    marker = read(root / "verified" / f"{key}.json")
    file = root / "receipts" / f"{key}.json"
    digest, total = event
    if marker["receipt"] != digest or marker["protocol"] != expected or sha256(file) != digest:
        raise ValueError(f"receipt failed verification: {key}")
    receipt = read(file)
    kind = receipt["kind"]
    if (
        receipt["id"] != key
        or kind not in ("audit", "fit", "selection", "choice", "seal", "formal")
        or receipt["protocol"] != expected
        or len(receipt["archives"]) != (2 if kind == "fit" else 1)
        or (receipt["progress"] is None) != (kind != "fit")
        or sum(x["size"] for x in receipt["archives"]) != total
    ):
        raise ValueError(f"inconsistent evidence record: {key}")
    files = {}
    stored = {}
    folders = set()
    for i, unit in enumerate(receipt["archives"]):
        name = key + ("-data" if i else "") + ".zip"
        path = root / "receipts" / name
        if (
            unit["name"] != name
            or not unit["files"]
            or path.stat().st_size != unit["size"]
            or sha256(path) != unit["sha256"]
        ):
            raise ValueError(f"archive mismatch: {key}")
        stored[f"receipts/{name}"] = unit["sha256"]
        with zipfile.ZipFile(path) as z:
            if sorted(z.namelist()) != sorted(unit["files"]):
                raise ValueError(f"wrong members: {key}")
            for rel, checksum in unit["files"].items():
                folders.add(locate(key, kind, rel))
                path = root / rel
                if (
                    rel in files
                    or not path.resolve().is_relative_to(root.resolve())
                    or bool(i) != (path.name == "sequences.pt")
                ):
                    raise ValueError(f"unexpected archive member: {rel}")
                with z.open(rel) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                        raise ValueError(f"archived result changed: {rel}")
                if (not i or path.exists()) and sha256(path) != checksum:
                    raise ValueError(f"unpacked result changed: {rel}")
                files[rel] = checksum
    if len(folders) != 1:
        raise ValueError("ambiguous output folder")
    folder = folders.pop()
    if kind == "fit":
        p = receipt["progress"]
        dest = checkpoint_path(folder, p)
        stored[dest] = p["checkpoint"]
        if (
            read(root / "readbacks" / f"{key}.json")
            != dict(receipt=digest, remote=dest, checkpoint=p["checkpoint"])
            or sha256(root / folder / "head/checkpoint.pt.readback") != p["checkpoint"]
        ):
            raise ValueError("checkpoint readback mismatch")
        paths = {folder / w / "sequences.pt" for w in cfg["training"]["worlds"]}
        if set(map(Path, receipt["archives"][1]["files"])) != paths:
            raise ValueError("incomplete training data")
        for path in paths:
            if files[str(path)] != read(root / path.parent / "manifest.json")["sha256"]:
                raise ValueError("sequence digest mismatch")
        verify_checkpoint(root / folder, p, cfg)
    if marker["stored"] != stored:
        raise ValueError(f"Drive inventory differs: {key}")
    return folder, receipt


class Evidence:
    def __init__(self, root, expected):
        self.root = Path(root).resolve()
        self.expected = expected
        self.cfg, _ = protocol_files(expected)
        self.registry = verify_sources(self.cfg)
        self.events = publications(self.root)
        self.checked = {}

    def check(self, key):
        if key not in self.events:
            raise ValueError(f"unit never published: {key}")
        if key not in self.checked:
            self.checked[key] = inspect_unit(
                self.root, key, self.expected, self.events[key], self.cfg
            )
        return self.checked[key]

    def require(self, path, *names):
        folder, receipt = self.check("-".join(Path(path).parts))
        if folder != Path(path):
            raise ValueError("unexpected experiment folder")
        for rel in names:
            item = str(folder / safe_name(rel))
            if item not in receipt["archives"][0]["files"]:
                raise ValueError(f"result absent from receipt: {item}")
        return self.root / folder

    def complete(self):
        if set(self.events) != self.checked.keys():
            raise ValueError("unaccounted experiment units")
        for base in ("receipts", "verified"):
            if {p.stem for p in (self.root / base).glob("*.json")} != self.checked.keys():
                raise ValueError(f"missing or extra results: {base}")
        return {key: self.events[key][0] for key in sorted(self.checked)}

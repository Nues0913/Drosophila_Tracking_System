"""Copy only completed units of a V3 study via the local Colab and rclone clients.

Run from the v3 checkout. The remote has no Drive configuration. The job log
contains hashes of receipts, each receipt authenticates its archives and files.
Local verification is independent of Drive availability. A retry reuses only
files whose content matches the previous receipt.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from flytrack_v3.train import sha256

from scripts.v3.evaluate import CONFIG, protocol_files
from scripts.v3.registry import ROOT, read, write_new

LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}")
EVENT = re.compile(r"PUBLISHED ([a-zA-Z0-9_-]+) ([0-9a-f]{64}) ([1-9][0-9]*)")


def identifier(value):
    if not LABEL.fullmatch(value):
        raise ValueError("invalid run or job name")
    return value


def published(log):
    """Ignore partial tail lines until the worker closes them."""
    seen = {}
    for raw in log.splitlines(keepends=True):
        if not raw.endswith("\n") or not raw.startswith("PUBLISHED "):
            continue
        match = EVENT.fullmatch(raw.rstrip("\r\n"))
        if not match:
            raise ValueError("unrecognized receipt")
        name, digest, size = match.groups()
        key = identifier(name)
        if key in seen and seen[key] != (digest, int(size)):
            raise ValueError("contradictory receipts")
        seen[key] = (digest, int(size))
    return seen


def safe_name(name):
    member = PurePosixPath(name)
    if (
        member.is_absolute()
        or ".." in member.parts
        or "\\" in name
        or str(member) != name
        or not member.parts
    ):
        raise ValueError("invalid evidence path")
    return member


def verify_archive(archive, unit, root):
    if sha256(archive) != unit["sha256"] or archive.stat().st_size != unit["size"]:
        raise ValueError("bad archive")
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(unit["files"]):
            raise ValueError("missing, extra or repeated archive members")
        for rel, digest in unit["files"].items():
            member = safe_name(rel)
            target = root / member
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError("unsafe destination")
            with z.open(rel) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("bad archive member")
            if member.name == "sequences.pt":
                continue  # Retain the original verified ZIP for training traces.
            if target.exists():
                if sha256(target) != digest:
                    raise ValueError("existing result differs from receipt")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as td:
                tmp = Path(td) / "file"
                with z.open(rel) as stream, tmp.open("xb") as dest:
                    shutil.copyfileobj(stream, dest)
                if sha256(tmp) != digest:
                    raise ValueError("extraction failed")
                os.link(tmp, target)


def verify_checkpoint(folder, progress, protocol):
    import torch

    from scripts.v3.study import fetch_training, validate_stage

    stage = progress["stage"]
    variant = progress["variant"]
    seed = progress["seed"]
    if variant not in protocol["variants"]:
        raise ValueError("unregistered variant")
    registry = read(ROOT / "configs/v3/backbones.json")
    backbone = registry[variant[:-1] + "2"][str(seed)]
    card = validate_stage(folder, protocol, sha256(CONFIG), variant, seed, stage, backbone)
    path = folder / "head/checkpoint.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    recipe, opts = fetch_training(protocol, seed, stage)
    opt = state["optimizer"]["state"]
    if (
        progress != read(folder / "progress.json")
        or state["settings"] != card["settings"]
        or state["steps"] != progress["step"]
        or state["steps"] != recipe["steps"]
        or state["losses"] != card["losses"]
        or len(state["losses"]) != opts["epochs"]
        or progress["optimizer_seed"] != opts["seed"]
        or state["rng"].numel() < 1
        or not opt
        or not all(int(v["step"]) == state["steps"] for v in opt.values())
    ):
        raise ValueError("incomplete optimizer or wrong progress")
    head = torch.load(folder / "head/head.pt", weights_only=True, map_location="cpu")
    if set(head) != set(state["model"]) or not all(
        torch.equal(state["model"][k], v) and torch.isfinite(v).all() for k, v in head.items()
    ):
        raise ValueError("deployed weights differ from the checkpoint")
    return path


def command(args, timeout=480):
    """Do not copy service URLs, auth errors or client output into experiment logs."""
    try:
        res = subprocess.run(
            args, cwd=ROOT, timeout=timeout, stdin=subprocess.DEVNULL, capture_output=True
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{args[0]} timed out") from None
    if res.returncode:
        detail = res.stderr.lower()
        reason = "service error"
        for token in (
            b"ratelimitexceeded",
            b"quota",
            b"invalid_grant",
            b"timed out",
            b"not found",
            b"no space",
            b"immutable",
            b"permission denied",
        ):
            if token in detail:
                reason = token.decode()
                break
        raise RuntimeError(f"{args[0]} exit {res.returncode}: {reason}")


class Transfer:
    def __init__(self, args):
        if (
            Path.cwd().resolve() != ROOT
            or subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
            != "v3"
        ):
            raise ValueError("run only at the root of the v3 checkout")
        subprocess.run(
            ["git", "status", "--short", "--branch"], stdout=subprocess.DEVNULL, check=True
        )
        subprocess.run(["git", "rev-parse", "HEAD"], stdout=subprocess.DEVNULL, check=True)
        self.run = identifier(args.run_id)
        self.session = identifier(args.session)
        self.job = identifier(args.job)
        self.study = identifier(args.study)
        self.base = ROOT / "runs/v3" / self.run
        if (self.base / "session").read_text().strip() != self.session:
            raise ValueError("unregistered session")
        self.local = self.base / self.study
        self.local.mkdir(parents=True, exist_ok=True)
        self.remote = f"/content/{self.study}"
        self.drive = f"flytrack:Drosophila_Tracking_System/v3/{self.run}/{self.study}"
        self.protocol, _ = protocol_files(args.expected)
        self.digest = args.expected
        self.logs = self.local / "jobs"
        self.logs.mkdir(exist_ok=True)
        self.receipts = self.local / "receipts"
        self.receipts.mkdir(exist_ok=True)
        self.validated = set()

    def download(self, remote, file):
        command(["colab", "--auth=adc", "download", "--session", self.session, remote, str(file)])

    def obtain(self, name, digest):
        path = self.receipts / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=self.local) as td:
                tmp = Path(td) / name
                self.download(f"{self.remote}/receipts/{name}", tmp)
                if sha256(tmp) != digest:
                    raise ValueError("checksum differs from Colab")
                os.link(tmp, path)
        if sha256(path) != digest:
            raise ValueError("previous download modified")
        return path

    def stage(self, key, digest, size):
        path = self.obtain(key + ".json", digest)
        receipt = read(path)
        if receipt["id"] != key or receipt["protocol"] != self.digest:
            raise ValueError("unit identity mismatch")
        archives = receipt["archives"]
        if not archives or sum(item["size"] for item in archives) != size:
            raise ValueError("invalid receipt size")
        if key not in self.validated:
            for i, unit in enumerate(archives):
                name = unit["name"]
                if i > 1 or name != key + ("-data" if i else "") + ".zip":
                    raise ValueError("unrecognized archive")
                archive = self.obtain(name, unit["sha256"])
                verify_archive(archive, unit, self.local)
            if receipt["kind"] == "fit":
                folder = self.training_path(receipt)
                verify_checkpoint(folder, receipt["progress"], self.protocol)
            print("LOCAL", key, digest, flush=True)
            self.validated.add(key)
        return receipt

    def training_path(self, receipt):
        p = receipt["progress"]
        path = (
            Path("fit")
            / identifier(p["variant"])
            / f"s{int(p['seed'])}"
            / f"stage{int(p['stage'])}"
        )
        if "-".join(path.parts) != receipt["id"]:
            raise ValueError("wrong stage path")
        return self.local / path

    def send(self, path, rel):
        dest = f"{self.drive}/{rel}"
        flags = [
            "--tpslimit",
            "3",
            "--low-level-retries",
            "7",
            "--retries",
            "2",
            "--retries-sleep",
            "20s",
            "--log-level",
            "ERROR",
        ]
        command(
            [
                "rclone",
                "copyto",
                str(path),
                dest,
                "--checksum",
                "--immutable",
                "--drive-chunk-size",
                "64M",
                *flags,
            ]
        )
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            returned = Path(td) / "readback"
            command(["rclone", "copyto", dest, str(returned), *flags])
            if sha256(returned) != sha256(path):
                raise ValueError("Drive readback mismatch")
            if path.name == "checkpoint.pt":
                target = path.with_suffix(".pt.readback")
                if not target.exists():
                    os.link(returned, target)
                if sha256(target) != sha256(path):
                    raise ValueError("local readback mismatch")

    def sync_batch(self, events):
        """Copy closed checkpoint files first, then verify a whole receipt batch in two calls."""
        groups = {}
        items = {}
        for key, (digest, _size) in events.items():
            marker = self.local / "verified" / (key + ".json")
            record = self.receipts / (key + ".json")
            if sha256(record) != digest:
                raise ValueError("verified receipt was replaced")
            if marker.exists():
                if read(marker)["receipt"] != digest:
                    raise ValueError("wrong receipt history")
                continue
            receipt = read(record)
            sent = {}
            if receipt["kind"] == "fit":
                folder = self.training_path(receipt)
                p = receipt["progress"]
                path = folder / "head/checkpoint.pt"
                dest = f"{folder.relative_to(self.local)}/{p['step']}/checkpoint.pt"
                if sha256(path) != p["checkpoint"]:
                    raise ValueError("checkpoint changed before upload")
                proof = self.local / "readbacks" / (key + ".json")
                evidence = dict(receipt=digest, remote=dest, checkpoint=p["checkpoint"])
                if not proof.exists():
                    self.send(path, dest)
                    write_new(proof, evidence)
                    print("CHECKPOINT", dest, p["optimizer_seed"], p["checkpoint"], flush=True)
                if (
                    read(proof) != evidence
                    or sha256(path.with_suffix(".pt.readback")) != p["checkpoint"]
                ):
                    raise ValueError("changed direct readback")
                sent[dest] = p["checkpoint"]
            for unit in receipt["archives"]:
                name = unit["name"]
                items[name] = unit["sha256"]
                sent["receipts/" + name] = unit["sha256"]
            items[record.name] = digest
            groups[key] = (marker, dict(receipt=digest, stored=sent, protocol=self.digest))
        if not items:
            return
        with tempfile.TemporaryDirectory(dir=self.local) as td:
            path = Path(td)
            # A private hard-link tree avoids re-uploading unrelated receipts and timeouts
            # when a long study has a large collection of previously checked trajectories.
            batch = path / "upload"
            batch.mkdir()
            for name, digest in items.items():
                src = self.receipts / name
                if sha256(src) != digest:
                    raise ValueError("archive changed after local check")
                os.link(src, batch / name)
            listing = path / "files"
            listing.write_text("".join(name + "\n" for name in items))
            remote = f"{self.drive}/receipts"
            shared = [
                "--tpslimit",
                "4",
                "--low-level-retries",
                "9",
                "--retries",
                "2",
                "--retries-sleep",
                "25s",
                "--log-level",
                "ERROR",
                "--transfers",
                "2",
                "--checkers",
                "2",
            ]
            command(
                [
                    "rclone",
                    "copy",
                    str(batch),
                    remote,
                    "--immutable",
                    "--checksum",
                    "--drive-chunk-size",
                    "64M",
                    *shared,
                ],
                timeout=900,
            )
            command(
                [
                    "rclone",
                    "copy",
                    remote,
                    str(path / "return"),
                    "--files-from-raw",
                    str(listing),
                    *shared,
                ],
                timeout=900,
            )
            for name, digest in items.items():
                output = path / "return" / name
                if not output.is_file() or sha256(output) != digest:
                    raise ValueError("archive readback failed")
            for key, (marker, data) in groups.items():
                write_new(marker, data)
                print("VERIFIED", key, data["receipt"], flush=True)

    def follow(self, follow, only_local):
        with ThreadPoolExecutor(max_workers=1) as uploader:
            return self._follow(follow, only_local, uploader)

    def _follow(self, follow, only_local, uploader):
        retries = 0
        sending = None
        while True:
            try:
                with tempfile.TemporaryDirectory(dir=self.local) as td:
                    tmp = Path(td) / "progress.log"
                    self.download(f"/content/v3-r1/{self.job}.log", tmp)
                    log = tmp.read_text()
                    tmp.replace(self.logs / (self.job + ".log"))
                events = published(log)
                for key, (digest, size) in events.items():
                    if key not in self.validated:
                        marker = self.local / "verified" / (key + ".json")
                        if marker.exists():
                            if (
                                read(marker)["receipt"] != digest
                                or sha256(self.receipts / (key + ".json")) != digest
                            ):
                                raise ValueError("wrong receipt history")
                            self.validated.add(key)
                        else:
                            self.stage(key, digest, size)
                failed = "Traceback (most recent call last)" in log
                done = any(line.startswith("FINISHED ") for line in log.splitlines())
                stopping = failed or done or not follow
                if sending and (stopping or sending.done()):
                    previous, sending = sending, None
                    previous.result()
                    retries = 0
                if not only_local and sending is None:
                    if stopping:
                        self.sync_batch(events)
                        if done:
                            self.send(self.logs / (self.job + ".log"), "jobs/" + self.job + ".log")
                    elif events:
                        sending = uploader.submit(self.sync_batch, events)
                if failed:
                    raise ValueError("inspect failed remote worker")
                if stopping:
                    print("COMPLETE" if done else "SNAPSHOT", self.job, len(events), flush=True)
                    return
            except RuntimeError as exc:
                if not follow or retries >= 8:
                    raise
                retries += 1
                print("RETRY", retries, str(exc), flush=True)
            time.sleep(45 if not retries else min(100, 30 * retries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--study", default="flight1")
    parser.add_argument("--expected", required=True)
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument(
        "--follow", action="store_true", help="stay with this job until its FINISHED record"
    )
    args = parser.parse_args()
    Transfer(args).follow(args.follow, args.local_only)


if __name__ == "__main__":
    main()

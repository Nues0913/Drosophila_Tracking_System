"""Stage verified Flight 1 archives on a fresh worker.

This loader is standard-library only. It never allocates a runtime, touches a
Drive client or starts a study on import. Use in a Colab kernel after uploading
the three already prepared archives. Pass all paths to the study explicitly.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

PROTOCOL = "96456c7070ebff22ada52112fec3e494ce23393b47171d63c3351564949ddea3"
SOURCE_COMMIT = "7948851878c930e3e2ae13c685282a1468243a7d"
# Hashing the original public model archives avoids recompressing them for recovery.
ARCHIVES = {
    "formal1.zip": (
        "src-formal1",
        "4e4d5d13ef7a3a28179c8e270f7e8d9e5efc567d2d11dfb38711faf8b010b6e2",
    ),
    "r3-all.zip": (
        "flytrack-r3",
        "1e4424d0e7adf0b52e523079d948f7b5c8b2f59898c268b3bbd732c0e123c78f",
    ),
    "legacy1.zip": (
        "src-legacy1",
        "22e9e596ab6f22ade77f9f4d34417271d2f1db9ff27b8813b006689483558b7d",
    ),
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install_input(archive, folder, expected, commit=None):
    """Verify the compressed bytes and all existing output bytes before reuse."""
    if digest(archive) != expected:
        raise ValueError("input digest mismatch")
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise ValueError("invalid destination")
    with zipfile.ZipFile(archive) as source:
        if commit is not None and source.comment != commit.encode("ascii"):
            raise ValueError("wrong archived commit")
        files = set()
        for item in source.infolist():
            name = item.filename
            path = Path(name)
            if (
                not path.parts
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in name
                or path.as_posix() != name.rstrip("/")
                or stat.S_ISLNK(item.external_attr >> 16)
                or path in files
            ):
                raise ValueError("invalid member in archive")
            if not item.is_dir():
                files.add(path)
        if not files:
            raise ValueError("empty archive")
        if folder.exists():
            found = set()
            for p in folder.rglob("*"):
                if p.is_symlink():
                    raise ValueError("unexpected link in extracted files")
                if p.is_file():
                    found.add(p.relative_to(folder))
            if found != files:
                raise ValueError("different contents in existing installation")
            for name in files:
                with source.open(name.as_posix()) as member:
                    if hashlib.file_digest(member, "sha256").hexdigest() != digest(folder / name):
                        raise ValueError(f"extracted file changed: {name}")
        else:
            with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
                unpack = Path(temp) / "files"
                source.extractall(unpack)
                unpack.rename(folder)
        return len(files)


def stage(base):
    base = Path(base).resolve(strict=True)
    for filename, (name, expected) in ARCHIVES.items():
        n = install_input(
            base / filename,
            base / name,
            expected,
            SOURCE_COMMIT if filename == "formal1.zip" else None,
        )
        print("INPUT", filename, expected, n, flush=True)
    if digest(base / "src-formal1/configs/v3/evaluation_protocol.yaml") != PROTOCOL:
        raise ValueError("study protocol mismatch")


class Runtime:
    def __init__(self, base="/content"):
        self.base = Path(base).resolve(strict=True)
        self.source = self.base / "src-formal1"
        self.python = self.base / "ft-env/bin/python"
        self.models = self.base / "flytrack-r3/models"
        self.legacy = self.base / "src-legacy1"
        self.logs = self.base / "v3-r1"
        self.root = self.base / "flight1"
        self.env = dict(
            os.environ,
            PYTHONPATH=str(self.source / "python"),
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            TORCHINDUCTOR_COMPILE_THREADS="1",
        )
        self.current = None
        self.ready = False

    def prepare(self):
        """Finish all checks before attaching to a restored study."""
        raise RuntimeError("R1 is permanently withdrawn. The R4 external GRU is ineligible.")
        if self.current is not None and self.current.poll() is None:
            raise RuntimeError("worker already busy")
        self.ready = False
        stage(self.base)
        self.logs.mkdir(exist_ok=True)
        info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        )
        if info.strip() != "Tesla T4":
            raise ValueError("requires one T4")
        if not shutil.which("uv"):
            raise RuntimeError("worker requires uv")
        commands = []
        if not self.python.exists():
            commands.append(["uv", "venv", "--python", "3.12", str(self.python.parent.parent)])
        commands.append(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(self.python),
                "--require-hashes",
                "-r",
                "requirements/ml-cu126-py312.lock",
            ]
        )
        commands.append(
            [
                str(self.python),
                "-c",
                """
import sys, torch
from pathlib import Path
from scripts.v3.evaluate import protocol_files
from scripts.v3.registry import artifact,verify_sources
cfg,_=protocol_files(sys.argv[1])
r=verify_sources(cfg)
h=cfg["hardware"]
py = f"{sys.version_info.major}.{sys.version_info.minor}"
found = (py, str(torch.__version__), torch.version.cuda, torch.cuda.get_device_name())
if found != (h["python"],h["torch"],h["cuda"],h["gpu"]):
    raise RuntimeError("incompatible environment")
for v in cfg["variants"]+cfg["references"]:
    for s in cfg["train_seeds"]:
        artifact(Path(sys.argv[2]),Path(sys.argv[3]),cfg,r,v,s)
print(sys.version.split()[0],torch.__version__,torch.version.cuda,torch.cuda.get_device_name())
""",
                PROTOCOL,
                str(self.models),
                str(self.legacy),
            ]
        )
        with (self.logs / "resume-environment.log").open("a") as f:
            for command in commands:
                subprocess.run(
                    command,
                    check=True,
                    env=self.env,
                    cwd=self.source,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
        self.ready = True
        print("READY", PROTOCOL, flush=True)

    def job(self, label, phase, variants=None):
        """Start one explicit phase. Caller follows and synchronizes the returned process."""
        raise RuntimeError("R1 is permanently withdrawn. The R4 external GRU is ineligible.")
        if not self.ready:
            raise RuntimeError("worker not verified")
        if self.current is not None and self.current.poll() is None:
            raise RuntimeError("concurrent GPU work is disabled")
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,99}", label):
            raise ValueError("invalid job name")
        if phase not in ("audit", "transfer", "fit", "choose", "seal", "evaluate"):
            raise ValueError("invalid phase")
        if phase == "evaluate" and not (self.root / "receipts/seal.json").is_file():
            raise ValueError("need a verified seal")
        if variants is not None and (not variants or phase in ("audit", "seal")):
            raise ValueError("no applicable variants")
        argv = [
            str(self.python),
            "-u",
            "-m",
            "scripts.v3.study",
            phase,
            "--models",
            str(self.models),
            "--legacy",
            str(self.legacy),
            "--root",
            str(self.root),
            "--expected",
            PROTOCOL,
        ]
        if variants:
            argv.extend(["--variants", *variants])
        with (self.logs / (label + ".log")).open("x") as f:
            self.current = subprocess.Popen(
                argv,
                env=self.env,
                cwd=self.source,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        print("STARTED", label, self.current.pid, flush=True)
        return self.current

"""Write-once storage for the new circuit study, independent of the withdrawn pipeline."""

import json
import os
import tempfile
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_file(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "completed"
        with stage.open("xb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        digest = file_sha256(stage)
        os.link(stage, path)
    if file_sha256(path) != digest:
        raise OSError(f"failed readback: {path.name}")
    return digest


def write_new(path, obj):
    raw = (json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    return write_file(path, lambda stream: stream.write(raw))


def save_state(path, obj):
    return write_file(path, lambda stream: torch.save(obj, stream))

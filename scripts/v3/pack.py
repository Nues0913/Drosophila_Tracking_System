"""Create a read-only V3 source snapshot and include explicitly selected public artifacts."""

import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (
    "python",
    "configs",
    "scripts/v2/evaluate_v2.py",
    "scripts/v3",
    "pyproject.toml",
    "README.md",
    "requirements/ml-cu126-py312.lock",
    "data/subgraphs/v2_cx_lat/graph.npz",
    "artifacts/frontend_v2/frontend.npz",
    "artifacts/input_norm_v2_dual/input_norm.npz",
)
FILES = {
    "model_card.json",
    "sensor_contract.json",
    "graph.npz",
    "frontend.npz",
    "input_norm.npz",
    "weights.pt",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def pack(out, root, variants, seeds):
    if git("branch", "--show-current").strip() != b"v3":
        raise ValueError("pack only from v3")
    if git("status", "--porcelain", "--", *SOURCES):
        raise ValueError("snapshot inputs differ from the recorded source commit")
    sha = git("rev-parse", "HEAD").decode().strip()
    data = git("archive", "--format=zip", sha, "--", *SOURCES)
    checks = {}
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as target:

        def write(name, content):
            if name in checks:
                raise ValueError(f"duplicate path {name}")
            checks[name] = hashlib.sha256(content).hexdigest()
            target.writestr(name, content)

        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for item in archive.infolist():
                if not item.is_dir():
                    write(item.filename, archive.read(item))
        for variant in variants:
            for seed in seeds:
                prefix = f"{variant}/seed_{seed}/stage2/final"
                folder = root / prefix
                sums = (folder / "SHA256SUMS").read_bytes()
                write(f"models/{prefix}/SHA256SUMS", sums)
                for line in sums.decode().splitlines():
                    expected, name = line.split(maxsplit=1)
                    if name not in FILES:
                        raise ValueError("unexpected model file")
                    content = (folder / name).read_bytes()
                    if hashlib.sha256(content).hexdigest() != expected:
                        raise ValueError(f"invalid {name}")
                    write(f"models/{prefix}/{name}", content)
        target.writestr("v3_snapshot.json", json.dumps({"git_sha": sha, "files": checks}, indent=2))
    with zipfile.ZipFile(out) as z:
        if z.testzip():
            raise OSError("bad zip")
    return {
        "git_sha": sha,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "bytes": out.stat().st_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("runs/v3/research/raw"))
    parser.add_argument(
        "--variants", nargs="+", default=["VO2"], choices=["VO2", "V2", "GRU2", "O2", "ER2", "RW2"]
    )
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(1, 6), default=[1])
    args = parser.parse_args()
    print(json.dumps(pack(args.out, args.root, args.variants, args.seeds)))

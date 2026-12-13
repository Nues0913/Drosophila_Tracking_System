"""Train V3 readouts from authenticated exploration traces only."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from flytrack_v3.distill import joint_data, train_joint
from flytrack_v3.train import reject_r1, sha256

ROOT = Path(__file__).resolve().parents[2]


def main():
    reject_r1()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--recipe", choices=["speed", "joint", "servo"], default="joint")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--turn", type=float, default=0.65)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = ROOT / "configs/v3/evaluation_protocol.yaml"
    data, backbone, hashes = joint_data(
        args.data, yaml.safe_load(cfg.read_text()), sha256(cfg), args.recipe
    )
    report = train_joint(
        data,
        args.out,
        backbone=backbone,
        hashes=hashes,
        recipe=args.recipe,
        seed=args.seed,
        epochs=args.epochs,
        batch=args.batch,
        turn=args.turn,
        device=args.device,
        resume=args.resume,
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

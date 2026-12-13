"""Fit the speed readout from verified, exploration-only sequence caches."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from flytrack_v3.actor import MODES
from flytrack_v3.train import fit, reject_r1, sha256, training_data


def main():
    reject_r1()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--mode", choices=MODES, default="temporal")
    parser.add_argument("--recipe", choices=["r1", "r2"], default="r1")
    parser.add_argument("--seed", type=int, default=301)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = Path(__file__).resolve().parents[2] / "configs/v3/evaluation_protocol.yaml"
    data, backbone, hashes = training_data(
        args.data, yaml.safe_load(cfg.read_text()), sha256(cfg), args.recipe
    )
    report = fit(
        data,
        args.out,
        backbone=backbone,
        hashes=hashes,
        mode=args.mode,
        recipe=args.recipe,
        seed=args.seed,
        epochs=args.epochs,
        resume=args.resume,
        device=args.device,
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()

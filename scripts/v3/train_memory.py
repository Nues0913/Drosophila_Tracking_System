"""Train V3 readouts from authenticated exploration traces only."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from flytrack_v3.learn import sequence_data, train_memory
from flytrack_v3.train import reject_r1, sha256

ROOT = Path(__file__).resolve().parents[2]


def main():
    reject_r1()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--mode", choices=["all", "neural", "receptors"], default="all")
    parser.add_argument("--gap", type=float, default=0.68)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--residual", type=float, default=0.2)
    parser.add_argument("--chunk", type=int, default=120)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = ROOT / "configs/v3/evaluation_protocol.yaml"
    data, backbone, hashes = sequence_data(
        args.data, yaml.safe_load(cfg.read_text()), sha256(cfg), gap=args.gap
    )
    report = train_memory(
        data,
        args.out,
        backbone=backbone,
        hashes=hashes,
        mode=args.mode,
        gap=args.gap,
        chunk=args.chunk,
        hidden=args.hidden,
        residual=args.residual,
        seed=args.seed,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        resume=args.resume,
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

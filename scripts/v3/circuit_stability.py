"""Fixed-input dynamics check for every proposed circuit, before behavioural selection."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from flytrack_v3.circuit import (
    PRIMARY,
    STRUCTURAL,
    load_circuit,
)
from flytrack_v3.deterministic import MatchedInference
from flytrack_v3.narrow import NarrowInference
from flytrack_v3.stability import quiet

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new


@torch.no_grad()
def run(args):
    if args.narrow and args.device != "cpu":
        raise ValueError("invalid CPU kernel request")
    torch.set_num_threads(1)
    mode = (
        MatchedInference()
        if args.device == "cuda"
        else NarrowInference(args.narrow)
        if args.narrow
        else nullcontext()
    )
    records = {}
    with mode:
        c = load_circuit(
            args.models,
            REGISTRY,
            args.parent,
            args.seed,
            args.device,
            structural_control=args.parent in STRUCTURAL,
        )
        for path in [None, *args.vectors]:
            key = "parent"
            if path:
                card = restore_vectors(c, path)
                key = card["vectors"]
            if key in records:
                raise ValueError("repeated evaluation")
            v = records[key] = quiet(c)
            print(
                key[:14],
                v["eligible"],
                v["recurrent"]["absolute_ratio"],
                v["neutral"][-1],
                flush=True,
            )
    print(
        "RECORDED",
        write_new(
            args.out,
            dict(
                revision=args.revision,
                variant=args.parent,
                seed=args.seed,
                parent=c.parent_digest,
                reduction=type(mode).__name__,
                torch=str(torch.__version__),
                device=args.device,
                records=records,
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--vectors", nargs="+", type=Path, default=[])
    parser.add_argument("--parent", choices=PRIMARY + STRUCTURAL, default="VO2")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--narrow", type=Path)
    run(parser.parse_args())

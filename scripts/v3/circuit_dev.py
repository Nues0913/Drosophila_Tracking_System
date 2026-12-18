"""Run a single development step. No formal data or Gazebo entry point."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import PRIMARY, STRUCTURAL, CircuitActor, load_circuit
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.narrow import NarrowInference
from flytrack_v3.ordered import OrderedInference
from flytrack_v3.plasticity import Fit

from scripts.v3.circuit_audit import REGISTRY, audit
from scripts.v3.circuit_data import collect
from scripts.v3.circuit_fit import fit, restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import evaluate, settings


def arguments(argv=None):
    cfg, _ = settings()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--parent", choices=PRIMARY + STRUCTURAL, default="VO2")
    p.add_argument("--seed", type=int, choices=cfg["train_seeds"], default=1)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--narrow", type=Path)
    phases = p.add_subparsers(dest="phase", required=True)
    testing = phases.add_parser("audit")
    testing.add_argument("--ordered", action="store_true")
    gather = phases.add_parser("collect")
    optimize = phases.add_parser("fit")
    evaluation = phases.add_parser("evaluate")
    for cli in (testing, gather, evaluation):
        cli.add_argument("--vectors", type=Path)
    for cli in (gather, evaluation):
        cli.add_argument("--world", choices=cfg["worlds"], required=True)
        cli.add_argument("--offset", type=int, default=0)
    gather.add_argument("--counts", nargs=4, type=int, required=True)
    gather.add_argument("--demo", type=float, default=0.25)
    gather.add_argument("--chunk", type=int, default=80)
    gather.add_argument("--steps", type=int, default=1200)
    optimize.add_argument("--data", nargs="+", type=Path, required=True)
    optimize.add_argument("--overlap", action="store_true", help="Registered D3 16+64 windows")
    optimize.add_argument("--resume", type=Path)
    optimize.add_argument("--start", type=Path)
    optimize.add_argument("--updates", type=int, required=True)
    optimize.add_argument("--every", type=int, default=64)
    for field in dataclasses.fields(Fit):
        dest = "learner_" + field.name
        option = "--learner-seed" if field.name == "seed" else "--" + field.name.replace("_", "-")
        optimize.add_argument(option, dest=dest, type=type(field.default), default=field.default)
    evaluation.add_argument("--motion", choices=cfg["motions"], required=True)
    evaluation.add_argument(
        "--cases", choices=cfg["scenarios"], nargs="+", default=cfg["scenarios"]
    )
    evaluation.add_argument("--episodes", type=int, required=True)
    evaluation.add_argument("--trace", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    disable_tf32()
    if len(args.revision) != 40 or set(args.revision) - set("0123456789abcdef"):
        raise ValueError("use the full snapshot SHA")
    if args.device != "cpu" and args.narrow:
        raise ValueError("CPU kernel supplied to non-CPU worker")
    torch.set_num_threads(1)
    print("CIRCUIT", args.phase, args.revision, args.parent, args.seed, args.device, flush=True)
    with NarrowInference(args.narrow) if args.narrow else nullcontext():
        c = load_circuit(
            args.models,
            REGISTRY,
            args.parent,
            args.seed,
            args.device,
            structural_control=args.parent in STRUCTURAL,
        )
        record = restore_vectors(c, args.vectors) if getattr(args, "vectors", None) else None
        if args.phase == "audit":
            if args.ordered and args.narrow:
                raise ValueError("choose only one CSR implementation")
            with OrderedInference() if args.ordered else nullcontext() as order:
                result = audit(c)
            if args.ordered:
                if not order.calls:
                    raise ValueError("ordered audit was not active")
                result.update(reduction="ordered CSR", multiplications=order.calls)
            print("AUDIT", write_new(args.out, dict(revision=args.revision, **result)))
        elif args.phase == "collect":
            collect(
                c,
                args.out,
                args.world,
                args.counts,
                args.offset,
                args.demo,
                args.chunk,
                args.revision,
                steps=args.steps,
            )
        elif args.phase == "fit":
            config = Fit(
                **{
                    key.removeprefix("learner_"): v
                    for key, v in vars(args).items()
                    if key.startswith("learner_")
                }
            )
            fit(
                c,
                args.data,
                args.out,
                config,
                args.updates,
                args.every,
                args.revision,
                overlap=args.overlap,
                resume=args.resume,
                start=args.start,
            )
        elif args.phase == "evaluate":
            evaluate(
                CircuitActor(c),
                args.out,
                args.world,
                args.motion,
                args.cases,
                args.episodes,
                args.offset,
                args.revision,
                trace=args.trace,
                record=record,
                weights=args.vectors,
                backend=("narrow-" + file_sha256(args.narrow)) if args.narrow else "torch",
            )
    print("FINISHED", args.phase, flush=True)


if __name__ == "__main__":
    sys.exit(main())

"""Run one pre-registered numerical section under the correct, isolated source profile."""

import argparse
import os
import re
import time
from pathlib import Path

import torch
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.deterministic import MatchedInference, disable_tf32

from scripts.v3.circuit_io import write_new
from scripts.v3.phase_closed import closed
from scripts.v3.phase_common import MODELS, check_frozen, endpoint
from scripts.v3.phase_probe import probe


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    disable_tf32()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        raise ValueError("missing source commit")
    if args.device == "cuda":
        if (
            os.getenv("NVIDIA_TF32_OVERRIDE") != "0"
            or os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "0"
        ):
            raise ValueError("TF32 must be disabled before running a treatment")
        torch.cuda.set_device(0)
        device = torch.cuda.get_device_name().upper()
        if not (
            "A100" in device
            or "RTX PRO 6000" in device
            and "BLACKWELL" in device
            or "RTX 3090" in device
            and "3090 TI" not in device
        ):
            raise ValueError("not registered for this series")
    elif not args.smoke:
        raise ValueError("CPU is for small independent tests only")
    mode = MatchedInference() if args.device == "cuda" else ScipyInference()
    start = time.monotonic()
    with mode:
        p, info, match = endpoint(args.inputs, args.model, args.device)
    print(
        "READY",
        args.model,
        info["device"],
        info["parameters"]["dynamics"],
        time.monotonic() - start,
        flush=True,
    )
    for cell in args.cells:
        for section in args.tasks:
            tag = f"{args.model}-{args.block}-{cell}-{section}"
            folder = args.out / tag
            if folder.exists():
                raise FileExistsError(folder)
            t = time.monotonic()
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with mode:
                if section == "probe":
                    report = probe(p, info, match, cell, args.block, folder, args.smoke)
                else:
                    report = closed(
                        p, info, match, cell, args.block, folder, args.revision, args.smoke
                    )
                check_frozen(p, info["parameters"])
            if args.device == "cuda":
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 2**20
            else:
                peak = None
            dt = time.monotonic() - t
            meta = dict(
                section=section,
                identity=info,
                revision=args.revision,
                smoke=args.smoke,
                tf32=False,
                block=args.block,
                cell=cell,
                unmodified=True,
                seconds=dt,
                peak_mib=peak,
                matmuls=getattr(mode, "calls", None),
                report=report,
            )
            sha = write_new(folder / "result.json", meta)
            print("COMPLETE", tag, sha, round(dt, 3), peak, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, choices=MODELS)
    cli.add_argument("--block", required=True, choices=["baseline", "silence"])
    cli.add_argument("--cells", required=True, nargs="+", type=int, choices=range(4))
    cli.add_argument("--tasks", required=True, nargs="+", choices=("probe", "closed"))
    cli.add_argument("--inputs", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--revision", required=True)
    cli.add_argument("--smoke", action="store_true")
    run(cli.parse_args())

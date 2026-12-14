"""Short instrumented CUDA verification for the mechanism runner, never used for scoring."""

import argparse
import os
import time
from pathlib import Path

import torch
from flytrack_v3.circuit import fingerprint
from flytrack_v3.deterministic import MatchedInference, disable_tf32

from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import episode_numbers, settings, simulation
from scripts.v3.phase_closed import Conditions
from scripts.v3.phase_common import N, check_frozen, endpoint


@torch.no_grad()
def test_width(inputs, sync, worker):
    if (
        os.getenv("NVIDIA_TF32_OVERRIDE") != "0"
        or os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "0"
    ):
        raise ValueError("invalid precision configuration")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    disable_tf32()
    p, info, match = endpoint(inputs, "ap", "cuda")
    actor = Conditions(p, "ap", "baseline", N * 2, match)
    ids = episode_numbers(settings()[0], "mechanism", 1, 56500, N)
    opts = (["occlusion"] * N + ["normal"] * N) * len(actor.labels)
    sim = simulation(p.contract, "wind", "curved", opts, p.log_std.device)
    seeds = torch.tensor(ids * 2 * len(actor.labels), dtype=torch.long, device="cuda")
    actor.reset(len(seeds), seeds.device)
    obs = sim.reset(None, seeds)
    reset = None
    torch.cuda.reset_peak_memory_stats()
    frames = []
    live = torch.ones(len(seeds), device="cuda", dtype=torch.bool)
    for i in range(220):
        if i == 160:
            torch.cuda.synchronize()
            write_new(sync / f"ready-{worker}.json", dict(worker=worker))
            until = time.monotonic() + 200
            while not (sync / "go").is_file():
                if time.monotonic() > until:
                    raise TimeoutError("benchmark peers")
                time.sleep(0.05)
            begin = time.monotonic()
        action = actor.act(obs, reset)
        res = sim.step(action)
        obs, reset = res.obs, res.terminated | res.truncated
        if i >= 160:
            frames.append(torch.where(live[:, None], action, 0.0))
        live &= ~reset
    torch.cuda.synchronize()
    end = time.monotonic()
    commands = torch.stack(frames)
    if (
        not torch.isfinite(commands).all()
        or not bool(actor.same)
        or not torch.equal(commands[:, : N * 2], commands[:, N * 2 : N * 4])
    ):
        # After a terminal auto-reset the replacement seeds are excluded.
        raise ValueError("pilot requires identical intact and sham through the measured interval")
    check_frozen(p, info["parameters"])
    write_new(
        sync / f"finished-{worker}.json",
        dict(
            worker=worker,
            started=begin,
            finished=end,
            seconds=end - begin,
            rows=len(seeds),
            steps=len(frames),
            peak_reserved=torch.cuda.max_memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            digest=fingerprint({"actions": commands}),
        ),
    )
    sim.release_rollout_graphs()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("sync", type=Path)
    parser.add_argument("worker", type=int)
    x = parser.parse_args()
    with torch.no_grad(), MatchedInference():
        test_width(x.inputs, x.sync, x.worker)

"""Non-formal, single-thread CPU trajectories from the actual frozen A-3 policy.

These supplementary diagnostic episodes use neither the development gate
nor the formal split. Only the native sensory pathway reaches the actor.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    WORLD_VERSION,
    changes,
    fingerprint,
    frozen_fingerprint,
    observations,
)
from flytrack_v3.diagnostics import kinematics
from flytrack_v3.lesions import cells

from scripts.v3.circuit_io import write_file, write_new
from scripts.v3.circuit_world import episode_numbers, settings, simulation
from scripts.v3.odor_timing import START, STOP
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import CANDIDATES, load_a3

N = 64
OFFSETS = {
    "collect": {"curved": 82000, "wander": 82100},
    "mechanism": {"curved": 82400, "wander": 82500},
}
WORLDS = {"wind": "wind", "puff": "v1compat"}


def masked(v, alive):
    mask = alive.reshape((*alive.shape, *([1] * (v.ndim - alive.ndim))))
    return torch.where(mask, v, torch.zeros_like(v))


def trajectory(p, world, motion, seeds, *, record_prefix=False, scenarios=None):
    n = len(seeds)
    sim = simulation(
        p.contract,
        WORLDS[world],
        motion,
        ["occlusion"] * n if scenarios is None else scenarios,
        "cpu",
    )
    require(not sim.fused, "CPU only")
    obs = sim.reset(None, torch.tensor(seeds))
    sensory = p.initial_sensory_state(n, "cpu")
    state = p.initial_central_state(n, "cpu")
    ids = {k: torch.from_numpy(cells(p.graph, k)) for k in CANDIDATES}
    live = torch.ones(n, dtype=torch.bool)
    data = {}
    start = time.monotonic()
    for t in range(1200):
        # Commit the action before any diagnostic lookup. Never pass truth to the model.
        code, sensory = p.sense(observations(obs, p.contract), sensory)
        step = p.forward_code(code, state)
        state = step.central_state
        action = step.dist.mode()
        truth = sim.privileged()
        kinematic = torch.stack(kinematics(truth), 1)
        record = dict(
            action=action,
            live=live,
            raw_odor=obs["odor"].clone(),
            kinematics=kinematic,
            occluded=truth["occluded"].bool().clone(),
            sensor=code[:, 288:],
            dn=step.aux["dn_rates"],
        )
        if record_prefix and t < STOP:
            record["code"] = code
        if START <= t < STOP:
            record.update({k: state.index_select(1, v) for k, v in ids.items()})
        result = sim.step(action)
        info = result.info
        end = result.terminated | result.truncated
        record.update(
            applied=result.final_privileged["agent_velocity"],
            end=end,
            contact=info["contact_code"],
            tracked=info["tracked"],
            near=info["score_distance_m"] <= 2.0,
            terminal_success=info["episode_success"] & end,
        )
        for key, x in record.items():
            pos = t - START if key in ids else t
            if key not in data:
                size = 600 if key in ids else STOP if key == "code" else 1200
                data[key] = torch.zeros((size, *x.shape), dtype=x.dtype)
            data[key][pos] = masked(x, live)
        obs = result.obs
        live = live & ~end
        if not live.any():
            break
        if t in (19, 159, 399, 759, 999):
            s = sim._state
            require(torch.isfinite(s["puff_xy"]).all(), "invalid plume")
            print(
                "clock",
                t + 1,
                "live",
                int(live.sum()),
                "seconds",
                round(time.monotonic() - start),
                flush=True,
            )
    require(not live.any() and torch.all(data["end"].sum(0) == 1), "incomplete trajectories")
    check_records(data, ["occlusion"] * n if scenarios is None else scenarios)
    data.update(seed=torch.tensor(seeds), wander=torch.full((n,), motion == "wander"))
    return {k: t.numpy() for k, t in data.items()}


def check_records(d, scenarios):
    live = d["live"]
    done = d["end"]
    steps = live.sum(0)
    t = torch.arange(1200)[:, None]
    require(
        all(v.isfinite().all() for v in d.values())
        and torch.equal(live, t < steps)
        and torch.equal(done, t == steps - 1),
        "invalid decision clock",
    )
    hidden = torch.tensor([s == "occlusion" for s in scenarios])
    require(
        torch.equal(d["occluded"], live & (t >= START) & (t < STOP) & hidden), "invalid occlusion"
    )
    require(not (d["tracked"] & ~d["near"]).any(), "invalid range")
    contact = d["contact"] != 0
    success = (d["tracked"].sum(0) >= 960) & ~contact.any(0)
    require(
        not (contact & ~done).any()
        and not ((steps < 1200) & ~contact.any(0)).any()
        and torch.equal(success, d["terminal_success"].any(0)),
        "incorrect outcome",
    )
    require(
        torch.equal(
            d["sensor"][..., 4:6][~(d["sensor"][..., 9] > 0.5)],
            torch.zeros_like(d["sensor"][..., 4:6][~(d["sensor"][..., 9] > 0.5)]),
        ),
        "invalid wind channel",
    )


@torch.no_grad()
def run(wave, out, world, split):
    torch.set_num_threads(1)
    cfg, _ = settings()
    p = load_a3(wave)
    frozen = frozen_fingerprint(p)
    dynamics = fingerprint(changes(p))
    p.refresh_rest_state(full=True)
    folder = out / world / split
    folder.mkdir(parents=True, exist_ok=False)
    results = {}
    for motion, offset in OFFSETS[split].items():
        print("starting", world, split, motion, offset, flush=True)
        seeds = episode_numbers(cfg, split, 1, offset, N)
        records = trajectory(p, world, motion, seeds, record_prefix=split == "collect")
        digest = write_file(
            folder / (motion + ".npz"), lambda f, items=records: np.savez_compressed(f, **items)
        )
        require(
            frozen_fingerprint(p) == frozen and fingerprint(changes(p)) == dynamics,
            "changed policy",
        )
        results[motion] = dict(digest=digest, seeds=seeds, offset=offset)
        write_new(folder / (motion + ".json"), results[motion])
        print("sealed", motion, digest, flush=True)
        del records
    write_new(
        folder / "manifest.json",
        dict(
            world=world,
            split=split,
            n=N,
            device="cpu",
            seed=1,
            windows=results,
            frozen=frozen,
            dynamics=dynamics,
            world_version=WORLD_VERSION,
            frozen_version=FROZEN_VERSION,
            types=p.graph.type_names[p.graph.type_index[p.readout.node_indices.numpy()]].tolist(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("world", choices=WORLDS)
    parser.add_argument("split", choices=OFFSETS)
    args = parser.parse_args()
    run(args.wave, args.out, args.world, args.split)

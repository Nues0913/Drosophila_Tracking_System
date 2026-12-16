"""Independent training scenes for the one-way chase safeguard. No gradient or evaluation data."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.train.ppo import occlusion_speed_groups
from flytrack_v2.world.teacher import OcclusionTeacher, PrivilegedTeacher
from flytrack_v3.circuit import observations
from flytrack_v3.diagnostics import kinematics

from scripts.v3.circuit_io import write_file, write_new
from scripts.v3.circuit_world import episode_numbers, settings, simulation
from scripts.v3.step2_report import model_for, require
from scripts.v3.temporal_data import load_a3
from scripts.v3.wave2_bias import load_bias
from scripts.v3.wave2_eval import check_arm

OFFSETS = {"curved": 91200, "wander": 91300}
N = 32


@torch.no_grad()
def collect(w, world, out):
    torch.set_num_threads(1)
    a = load_a3(w)
    c = model_for(w)
    before = load_bias(c, w / "records/bias/306")
    check_arm(before, "bias", (w / "revision").read_text().strip())
    student = c.policy.requires_grad_(False)
    for p in (a, student):
        p.refresh_rest_state(full=True)
    out.mkdir(parents=True, exist_ok=False)
    for motion, offset in OFFSETS.items():
        seeds = episode_numbers(settings()[0], "collect", 1, offset, N)
        sim = simulation(a.contract, world, motion, ["occlusion"] * N, "cpu")
        teacher = OcclusionTeacher(PrivilegedTeacher(a.contract), walls=sim.walls)
        obs = sim.reset(None, torch.tensor(seeds))
        sensory = a.initial_sensory_state(N, "cpu")
        va = a.initial_central_state(N, "cpu")
        vb = student.initial_central_state(N, "cpu")
        alive = torch.ones(N, dtype=torch.bool)
        data = []
        for i in range(760):
            code, sensory = a.sense(observations(obs, a.contract), sensory)
            ref = a.forward_code(code, va)
            bias = student.forward_code(code, vb)
            va, vb = ref.central_state, bias.central_state
            act = ref.dist.mode()
            alt = bias.dist.mode()
            # No decision depends on kinematics, contacts or the teacher.
            truth = sim.privileged()
            case = teacher.cases(truth, obs)
            group = occlusion_speed_groups(case, obs["odor"], teacher.near, 0.10)
            raw = obs["odor"].clone()
            measured = torch.stack(kinematics(truth), dim=1)
            result = sim.step(act)
            if i >= 160:
                data.append(
                    dict(
                        reference=act,
                        student=alt,
                        live=alive,
                        odor=raw,
                        sensory=code[:, 288:],
                        group=group,
                        case=case,
                        audit=measured,
                        contact=result.info["contact_code"].clone(),
                    )
                )
            alive = alive & ~(result.terminated | result.truncated)
            obs = result.obs
            if i in (0, 159, 399, 759):
                print(world, motion, i + 1, flush=True)
        cols = {k: torch.stack([row[k] for row in data]).cpu().numpy() for k in data[0]}
        require(all(np.isfinite(v).all() for v in cols.values()), "nonfinite qualification data")
        packet = out / (motion + ".npz")
        digest = write_file(
            packet, lambda f, x=cols, s=seeds: np.savez_compressed(f, **x, seed=np.array(s))
        )
        write_new(
            out / (motion + ".json"),
            dict(
                world=world,
                motion=motion,
                split="collect",
                sha256=digest,
                seeds=seeds,
                reference=file_sha256(w / "inputs/a3-vectors.pt"),
                bias=before["vectors"],
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("world", choices=("wind", "v1compat"))
    ns = parser.parse_args()
    collect(ns.wave, ns.world, ns.out / ns.world)

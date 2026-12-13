"""Timing controls for the isolated GRU2 comparator. No policy update or export."""

from __future__ import annotations

import argparse
import re
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.eval.runner import json_line, run_episodes, to_records
from flytrack_v2.interfaces import policy_step
from flytrack_v2.model import GRUPolicyV2, load_policy
from flytrack_v3.circuit import BACKBONES, fingerprint, observations
from flytrack_v3.deterministic import MatchedInference
from flytrack_v3.diagnostics import Recorder
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_intervene import ONSET, RELEASE, evaluate_pairs, replicate
from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, simulation
from scripts.v3.gru_mechanism import Experiment, N

LAG = 20
OFFSETS = {"curved": 71000, "wander": 72000}
GROUPS = (
    "intact",
    "sham",
    "speed_h1",
    "turn_h1",
    "speed_stale",
    "turn_stale",
    "speed_delay",
    "turn_delay",
    "fixed18",
    "fixed20",
    "fixed22",
)


def timed_commands(p, code, rest, native, prior, delayed, available):
    """Vary one coordinate while preserving the natural GRU state for the next real step."""
    count, n, _ = native.shape
    if count != len(GROUPS) or code.shape[:2] != (count, n):
        raise ValueError("wrong timing arms")
    # Every independent arm uses its own observation and its own past, including
    # after divergence. No actual commands or states from a different arm are used.
    alternatives = (
        p.forward_code(code[2:6].flatten(0, 1), torch.cat((rest, rest, prior[4], prior[5])))
        .dist.mode()
        .reshape(4, n, 2)
    )
    out = native.clone()
    for i in range(2, 8):
        axis = i % 2
        replacement = alternatives[i - 2] if i < 6 else delayed[i]
        out[i, :, axis] = replacement[:, axis]
    for i, value in enumerate((0.18, 0.20, 0.22), 8):
        out[i, :, 0] = value
    return torch.where(available[..., None], out, native)


class Timing(Experiment):
    def __init__(self, p, n):
        if type(p) is not GRUPolicyV2 or p.variant != "GRU2":
            raise ValueError("only the original standalone GRU2 comparator is permitted")
        self.p, self.n = p, n
        self.arms, self.count = GROUPS, len(GROUPS)

    def reset(self, batch, device):
        super().reset(batch, device)
        self.windows = None
        self.rest = self.central.clone()
        self.past = deque(maxlen=LAG)
        self.age = torch.zeros(batch, dtype=torch.long, device=device)

    @torch.no_grad()
    def act(self, obs, reset_mask):
        t, n = self.tick, self.n
        self.tick += 1
        obs = observations(obs, self.p.contract)
        if reset_mask is not None:
            self.age.masked_fill_(reset_mask, 0)
        if t <= ONSET:
            self.check_prefix(obs, reset_mask)
        if t < ONSET:
            obs = {k: v[:n] for k, v in obs.items()}
            reset_mask = None if reset_mask is None else reset_mask[:n]
        if t == ONSET:
            if not bool(self.same):
                raise ValueError("different observations before fork")
            self.sensory, self.central = replicate(self.sensory, self.central, self.count)
            self.central[n : 2 * n] = self.central[n : 2 * n].clone()
        previous = self.central
        step, self.sensory, code = policy_step(self.p, obs, self.sensory, self.central, reset_mask)
        self.central = step.central_state
        native = step.dist.mode()
        if t < ONSET:
            previous = previous.repeat(self.count, 1)
            native = native.repeat(self.count, 1)
            self.features = self.central.repeat(self.count, 1)
        else:
            self.features = self.central
        action = native
        if ONSET <= t < RELEASE:
            # The first pair in the queue is (h[t-21], command[t-20]).
            prior, old = self.past[0]
            action = timed_commands(
                self.p,
                code.view(self.count, n, -1),
                self.rest,
                native.view(self.count, n, 2),
                prior,
                old,
                self.age.view(self.count, n) > LAG,
            ).flatten(0, 1)
        if ONSET - LAG <= t < RELEASE:
            self.past.append((previous.view(self.count, n, -1), native.view(self.count, n, 2)))
        self.age += 1
        return action


def run_cell(p, parent, seed, motion, options):
    begin = time.monotonic()
    cfg, _ = settings()
    n, offset = (1, 79000) if options.smoke else (N, OFFSETS[motion])
    ids = episode_numbers(cfg, "mechanism", seed, offset, n)
    actor = Timing(p, n)
    frozen = fingerprint(dict(p.named_parameters()))
    sim = simulation(p.contract, "wind", motion, ["occlusion"] * n * len(GROUPS), p.log_std.device)
    recorder = Recorder(sim, actor)
    r = run_episodes(recorder, actor, ids * len(GROUPS), 1200, snapshot_step=ONSET)
    rows = to_records(
        r,
        [{"scenario": "occlusion"}] * (n * len(GROUPS)),
        run_id="gru-timing",
        variant="GRU2",
        train_seed=seed,
        world="wind",
        motion=motion,
        artifact_sha256=parent,
        commit=options.revision,
    )
    require_fixed = fingerprint(dict(p.named_parameters()))
    if frozen != require_fixed:
        raise ValueError("timing experiment changed GRU2 weights")
    data = recorder.finish(rows)
    checks = evaluate_pairs(rows, data, r.snapshot_xy, GROUPS, ids)
    del checks["effects"]
    for i, row in enumerate(rows):
        row["onset_hidden_l1"] = row.pop("onset_dn_l1")
        row["too_far"] = bool(
            not row["success"]
            and not row["collision"]
            and round(1200 * row["within_distance_fraction"]) < 960
        )
        live = data["live"][i, ONSET:RELEASE]
        row["window_live_steps"] = int(live.sum())
        u = data["command"][i, ONSET:RELEASE][live].double()
        row["speed_sum"] = float(u[:, 0].sum())
        row["speed_sq_sum"] = float(u[:, 0].square().sum())
        row["turn_abs_sum"] = float(u[:, 1].abs().sum())
        if i // n >= 8:
            fixed = (0.18, 0.20, 0.22)[i // n - 8]
            if not ((u[:, 0] - fixed).abs() < 1e-6).all():
                raise ValueError("speed clamp failed")
    out = options.out / f"timing-{seed}-{motion}"
    out.mkdir(parents=True, exist_ok=False)
    raw = "".join(json_line(row) for row in rows).encode()
    digest = write_file(out / "episodes.jsonl", lambda f: f.write(raw))
    meta = dict(
        world_version=WORLD_VERSION,
        study="gru-timing",
        revision=options.revision,
        smoke=options.smoke,
        protocol=file_sha256(DEV),
        train_seed=seed,
        motion=motion,
        source="GRU2",
        parent=parent,
        frozen=frozen,
        window=[ONSET, RELEASE],
        lag=LAG,
        episode_seeds=ids,
        arms=list(GROUPS),
        device=str(p.log_std.device),
        torch=str(torch.__version__),
        episodes=digest,
        seconds=time.monotonic() - begin,
        **checks,
    )
    m = write_new(out / "manifest.json", meta)
    print("VERIFIED", out.name, m, round(meta["seconds"], 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision) or file_sha256(REGISTRY) != BACKBONES:
        raise ValueError("unregistered source")
    torch.set_num_threads(1)
    with torch.no_grad(), MatchedInference() if args.device == "cuda" else nullcontext():
        for seed in [1] if args.smoke else range(1, 6):
            folder = args.models / "GRU2" / f"seed_{seed}/stage2/final"
            digest = file_sha256(folder / "SHA256SUMS")
            if digest != read(REGISTRY)["GRU2"][str(seed)]:
                raise ValueError("unexpected GRU2 digest")
            p = load_policy(folder, device=args.device).eval().requires_grad_(False)
            if p.config.init_seed != seed:
                raise ValueError("unexpected training seed")
            p.refresh_rest_state(full=True)
            for motion in ["curved"] if args.smoke else OFFSETS:
                print("START timing", seed, motion, flush=True)
                run_cell(p, digest, seed, motion, args)


if __name__ == "__main__":
    main()

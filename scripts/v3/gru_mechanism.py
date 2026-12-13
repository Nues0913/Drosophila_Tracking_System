"""Isolated laboratory comparison of the frozen V2 GRU2 and VO2 policies.

No deployment or training entry point. The intervention clock operates only in
the fixture, never in a model. The observer runs after trajectory collection.
"""

from __future__ import annotations

import argparse
import io
import re
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.eval.runner import json_line, rotate_wind, run_episodes, swap_odor, to_records
from flytrack_v2.interfaces import policy_step
from flytrack_v2.model import GRUPolicyV2, load_policy
from flytrack_v3.circuit import BACKBONES, check_anatomy, fingerprint, observations
from flytrack_v3.deterministic import MatchedInference
from flytrack_v3.diagnostics import Recorder
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_intervene import (
    ONSET,
    RELEASE,
    evaluate_pairs,
    identical_inputs,
    replicate,
)
from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, simulation

COMMON = ("intact", "sham", "fixed_speed", "reset_once")
LENGTHS = {"h1": 1, "speed_h1": 1, "turn_h1": 1, "h5": 5, "h20": 20, "h80": 80}
ARMS = {"GRU2": (*COMMON, "swap_odor", "rotate_wind", *LENGTHS), "VO2": COMMON}
OFFSETS = {"curved": 61000, "wander": 62000}
N = 16
SAMPLE = 10


def load_pair(root, seed, device):
    if file_sha256(REGISTRY) != BACKBONES or seed not in range(1, 6):
        raise ValueError("invalid parent registry or seed")
    registry = read(REGISTRY)
    sources = {}
    policies = {}
    for model in ARMS:
        path = Path(root) / model / f"seed_{seed}/stage2/final"
        digest = file_sha256(path / "SHA256SUMS")
        if registry[model][str(seed)] != digest:
            raise ValueError("unknown V2 source")
        p = load_policy(path, device=device).eval().requires_grad_(False)
        if (p.variant, p.config.init_seed, p.code_size) != (model, seed, 298):
            raise ValueError("unexpected policy")
        if model == "VO2":
            check_anatomy(p)
        elif type(p) is not GRUPolicyV2 or p.central_state_size != 35:
            raise ValueError("not the independent V2 GRU")
        p.refresh_rest_state(full=True)
        sources[model] = digest
        policies[model] = p
    for f in ("sensor_contract.json", "frontend.npz", "input_norm.npz"):
        if len({file_sha256(Path(root) / v / f"seed_{seed}/stage2/final" / f) for v in ARMS}) != 1:
            raise ValueError("unmatched inputs")
    for key in (
        "odor_K",
        "odor_hill_n",
        "odor_adaptation_tau_s",
        "odor_shared_adaptation",
        "odor_adaptation_fraction",
        "odor_adaptation_fractions",
    ):
        if getattr(policies["VO2"].config, key) != getattr(policies["GRU2"].config, key):
            raise ValueError("different receptor dynamics")
    return policies, sources


class Windows:
    """Each lane j holds a replay of the last j+1 codes from settled rest.

    Lanes are never shared across interventions. Repeated codes have identical
    sensory history within an arm. Restart completed episodes independently.
    """

    def __init__(self, p, n):
        self.p = p
        self.lengths = list(LENGTHS.values())
        self.initial = p.initial_central_state(n, p.log_std.device)
        self.state = self.initial.expand(sum(self.lengths), -1, -1).clone()

    def advance(self, codes, reset):
        chunks = self.state.split(self.lengths)
        last = torch.cat([torch.cat((self.initial[None], h[:-1])) for h in chunks])
        x = torch.cat([code.expand(k, -1, -1) for code, k in zip(codes, self.lengths, strict=True)])
        if reset is not None:
            mask = torch.cat([m.expand(k, -1) for m, k in zip(reset, self.lengths, strict=True)])
            last = torch.where(mask[..., None], self.initial, last)
        r = self.p.forward_code(x.flatten(0, 1), last.flatten(0, 1))
        self.state = r.central_state.view_as(last)
        y = r.dist.mode().view(*last.shape[:2], 2)
        return [block[-1] for block in y.split(self.lengths)]


def replace_commands(full, short):
    """Apply only the registered coordinate of each ablation."""
    out = full.clone()
    out[COMMON.index("fixed_speed"), :, 0] = 0.20
    if short is not None:
        for k, values in zip(LENGTHS, short, strict=True):
            row = out[ARMS["GRU2"].index(k)]
            if k != "turn_h1":
                row[:, 0] = values[:, 0]
            if k != "speed_h1":
                row[:, 1] = values[:, 1]
    return out


class Experiment:
    def __init__(self, p, n):
        self.p, self.n = p, n
        self.arms = ARMS[p.variant]
        self.count = len(self.arms)
        self.rotate = rotate_wind(90, p.contract.antenna_angle_deg)

    def reset(self, batch, device):
        if batch != self.count * self.n:
            raise ValueError("wrong intervention layout")
        self.tick, self.codes = 0, []
        self.live = torch.ones(self.n, dtype=torch.bool, device=device)
        self.same = torch.ones((), dtype=torch.bool, device=device)
        self.sensory = self.p.initial_sensory_state(self.n, device)
        self.central = self.p.initial_central_state(self.n, device)
        self.windows = Windows(self.p, self.n) if self.p.variant == "GRU2" else None

    def check_prefix(self, obs, reset):
        if reset is not None:
            self.same &= identical_inputs(reset, self.live, self.n)
            self.live &= ~reset[: self.n]
        for x in obs.values():
            self.same &= identical_inputs(x, self.live, self.n)

    def transform(self, obs):
        changed = dict(obs)
        for key, field, op in (
            ("swap_odor", "odor", swap_odor),
            ("rotate_wind", "wind", self.rotate),
        ):
            idx = self.arms.index(key) * self.n
            part = slice(idx, idx + self.n)
            changed[field] = obs[field].clone()
            changed[field][part] = op({field: obs[field][part]})[field]
        return changed

    @torch.no_grad()
    def act(self, obs, reset_mask):
        t, n = self.tick, self.n
        self.tick += 1
        obs = observations(obs, self.p.contract)
        prefix = t < ONSET
        if t <= ONSET:
            self.check_prefix(obs, reset_mask)
        if prefix:
            obs = {k: x[:n] for k, x in obs.items()}
            reset_mask = None if reset_mask is None else reset_mask[:n]
        if t == ONSET:
            if not bool(self.same):
                raise ValueError("different pre-treatment observations")
            self.sensory, self.central = replicate(self.sensory, self.central, self.count)
            idx = self.arms.index("reset_once") * n
            self.central[idx : idx + n] = self.p.initial_central_state(n, self.central.device)
            i = self.arms.index("sham") * n
            self.central[i : i + n] = self.central[i : i + n].clone()
        inside = ONSET <= t < RELEASE
        if inside and self.windows is not None:
            obs = self.transform(obs)
        step, self.sensory, code = policy_step(self.p, obs, self.sensory, self.central, reset_mask)
        self.central = step.central_state
        if t < RELEASE:
            self.codes.append(code[:n].clone())
        features = self.central if self.windows is not None else step.aux["dn_rates"]
        self.features = features.repeat(self.count, 1) if prefix else features
        action = step.dist.mode()
        short = None
        if self.windows is not None and ONSET - max(LENGTHS.values()) < t < RELEASE:
            k = len(LENGTHS)
            codes = [code] * k if prefix else code.split(n)[-k:]
            masks = [reset_mask] * k if prefix else reset_mask.split(n)[-k:]
            short = self.windows.advance(codes, masks)
        if prefix:
            return action.repeat(self.count, 1)
        if inside:
            return replace_commands(action.view(self.count, n, 2), short).flatten(0, 1)
        return action


def observe(policies, codes, data, source):
    """Shadow both policies on exactly the same input, without controlling any world."""
    gru, fly = policies["GRU2"], policies["VO2"]
    n = len(codes[0])
    h0 = gru.initial_central_state(n, codes[0].device)
    h = h0
    v = fly.initial_central_state(n, codes[0].device)
    samples = []
    if len(codes) != RELEASE:
        raise ValueError("prematurely truncated observer input")
    for t, x in enumerate(codes):
        gs = gru.forward_code(x, h)
        fs = fly.forward_code(x, v)
        h, v = gs.central_state, fs.central_state
        if t >= ONSET and (t - ONSET) % SAMPLE == 0:
            single = gru.forward_code(x, h0)
            samples.append(
                dict(
                    code=x,
                    gru=h,
                    one=single.central_state,
                    dn=fs.aux["dn_rates"],
                    gru_action=gs.dist.mode(),
                    fly_action=fs.dist.mode(),
                    one_action=single.dist.mode(),
                )
            )
    out = {k: torch.stack([s[k] for s in samples], 1).cpu() for k in samples[0]}
    for k in ("live", "d", "bearing", "closing", "outward", "command", "applied"):
        out[k] = data[k][:n, ONSET:RELEASE:SAMPLE]
    live = out["live"]
    replay = out["gru_action" if source == "GRU2" else "fly_action"]
    error = float((replay[live] - out["command"][live]).abs().max())
    if not np.isfinite(error) or error > 1e-4:
        raise ValueError(f"observer failed to reproduce native actions ({error})")
    # Inputs after a row's first termination must never enter a decoder.
    for k, x in out.items():
        if not torch.isfinite(x[live]).all():
            raise ValueError(f"invalid measurements {k}")
        x[~live] = 0
    return {k: x.numpy() for k, x in out.items()}, error


def save_cell(out, records, measurements, meta):
    out.mkdir(parents=True, exist_ok=False)
    raw = "".join(json_line(r) for r in records).encode()
    meta["episodes"] = write_file(out / "episodes.jsonl", lambda f: f.write(raw))
    buf = io.BytesIO()
    np.savez_compressed(buf, **measurements)
    meta["measurements"] = write_file(out / "measurements.npz", lambda f: f.write(buf.getvalue()))
    return write_new(out / "manifest.json", meta)


def grid(seed, motion, smoke=False):
    cfg, _ = settings()
    n, offset = (1, 69000 + 100 * list(OFFSETS).index(motion)) if smoke else (N, OFFSETS[motion])
    ids = episode_numbers(cfg, "mechanism", seed, offset, 2 * n)
    return ids, ["occlusion"] * n + ["normal"] * n


@torch.no_grad()
def run_cell(policies, parents, variant, seed, motion, args):
    start = time.monotonic()
    ids, labels = grid(seed, motion, args.smoke)
    p = policies[variant]
    before = {k: fingerprint(dict(v.named_parameters())) for k, v in policies.items()}
    arms = ARMS[variant]
    n = len(ids)
    actor = Experiment(p, n)
    names = labels * len(arms)
    sim = simulation(p.contract, "wind", motion, names, p.log_std.device)
    recorder = Recorder(sim, actor)
    result = run_episodes(recorder, actor, ids * len(arms), 1200, snapshot_step=ONSET)
    rows = to_records(
        result,
        [{"scenario": name} for name in names],
        run_id="gru-mechanism",
        variant=variant,
        train_seed=seed,
        world="wind",
        motion=motion,
        artifact_sha256=parents[variant],
        commit=args.revision,
    )
    data = recorder.finish(rows)
    # evaluate_pairs uses the original fixed-window, onset and exact sham tests.
    checks = evaluate_pairs(rows, data, result.snapshot_xy, arms, ids)
    del checks["effects"]
    for i, r in enumerate(rows):
        if variant == "GRU2":
            r["onset_hidden_l1"] = r.pop("onset_dn_l1")
        r["too_far"] = bool(
            not r["collision"]
            and not r["success"]
            and 1200 - round(r["within_distance_fraction"] * 1200) > 240
        )
        r["window_bearing_abs_sum_deg"] = float(
            torch.rad2deg(data["bearing"][i, ONSET:RELEASE].abs()).sum()
        )
        r["window_live_steps"] = int(data["live"][i, ONSET:RELEASE].sum())
    vals, error = observe(policies, actor.codes, data, variant)
    if before != {k: fingerprint(dict(v.named_parameters())) for k, v in policies.items()}:
        raise ValueError("changed weights")
    out = args.out / f"{variant}-{seed}-{motion}"
    meta = dict(
        world_version=WORLD_VERSION,
        study="gru-mechanism",
        smoke=args.smoke,
        revision=args.revision,
        protocol=file_sha256(DEV),
        train_seed=seed,
        motion=motion,
        source=variant,
        parents=parents,
        frozen_parameters=before,
        window=[ONSET, RELEASE],
        scenarios=labels,
        episode_seeds=ids,
        arms=list(arms),
        device=str(p.log_std.device),
        torch=str(torch.__version__),
        native_max_error=error,
        seconds=time.monotonic() - start,
        **checks,
    )
    digest = save_cell(out, rows, vals, meta)
    print("VERIFIED", out.name, digest, round(meta["seconds"], 1), error, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--revision", required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--seed", type=int, choices=range(1, 6), nargs="+", default=list(range(1, 6)))
    cli.add_argument("--motion", choices=OFFSETS, nargs="+", default=list(OFFSETS))
    cli.add_argument("--source", choices=ARMS, nargs="+", default=list(ARMS))
    args = cli.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        raise ValueError("provide the frozen source commit")
    torch.set_num_threads(1)
    with torch.no_grad(), MatchedInference() if args.device == "cuda" else nullcontext():
        for seed in args.seed:
            policies, parents = load_pair(args.models, seed, args.device)
            for motion in args.motion:
                for variant in args.source:
                    print("START", variant, seed, motion, flush=True)
                    run_cell(policies, parents, variant, seed, motion, args)


if __name__ == "__main__":
    main()

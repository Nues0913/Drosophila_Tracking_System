"""Exploratory paired replay, with complete sequence caches for a frozen backbone."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from flytrack_v2.eval.runner import json_line, run_episodes, to_records
from flytrack_v2.model import load_policy
from flytrack_v2.world.wind import WindConfig
from flytrack_v3.actor import TransferActor
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.diagnostics import DiagnosticWorld, Recorder
from flytrack_v3.train import reject_r1

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ProgressRecorder(Recorder):
    def step(self, action):
        result = super().step(action)
        if len(self.trace) % 200 == 0:
            print(f"control step {len(self.trace)}/1200", flush=True)
        return result


def main():
    reject_r1()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    parser.add_argument("--scipy", action="store_true")
    parser.add_argument("--world", choices=["wind", "v1compat"], default="wind")
    parser.add_argument("--motion", choices=["curved", "wander"], required=True)
    parser.add_argument("--split", choices=["explore", "development"], required=True)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--scenarios", nargs="+", default=["occlusion", "normal"])
    parser.add_argument("--head", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--joint", action="store_true")
    group.add_argument("--memory", action="store_true")
    parser.add_argument("--replay", action="store_true", help="capture policy on CUDA")
    run(parser.parse_args())


def run(args):
    reject_r1()
    from scripts.v2.evaluate_v2 import scenario_configs

    cfg = ROOT / "configs/v3/evaluation_protocol.yaml"
    protocol = yaml.safe_load(cfg.read_text())
    parent = ROOT / protocol["parent"]
    if digest(parent) != protocol["parent_sha256"]:
        raise ValueError("V2 protocol changed")
    v2 = yaml.safe_load(parent.read_text())
    names = args.scenarios
    if len(set(names)) != len(names) or not set(names) <= set(protocol["scenarios"]):
        raise ValueError("duplicate or invalid scenarios")
    ranges = protocol["episode_seeds"]
    if args.episodes < 1 or args.offset < 0 or args.episodes + args.offset > ranges["stride"]:
        raise ValueError("episode block exceeded")
    if args.scipy and args.device != "cpu":
        raise ValueError("scipy is an optional CPU backend")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    started = time.monotonic()
    policy = load_policy(args.artifact, device=device).eval()
    seed = policy.config.init_seed
    if seed not in protocol["train_seeds"]:
        raise ValueError("unregistered backbone seed")
    base = ranges[args.split] + ranges["stride"] * seed + args.offset
    seeds = list(range(base, base + args.episodes)) * len(names)
    rows = [
        {"scenario": name, "noise_scale": protocol["noise_scale"]}
        for name in names
        for _ in range(args.episodes)
    ]
    world = DiagnosticWorld(
        policy.contract,
        num_envs=len(rows),
        scenarios=[r["scenario"] for r in rows],
        options={
            "episode_seconds": 60,
            "target_motion": args.motion,
            "plume_model": "puff",
            "domain_randomization": False,
        },
        scenario_configs=scenario_configs(protocol["noise_scale"], v2),
        device=device,
        reward="track_v2",
        occlusion_view="hide_target",
        wind=WindConfig(speed_m_s=v2["tuning"]["wind_speed_m_s"]) if args.world == "wind" else None,
    )
    backbone = digest(args.artifact / "SHA256SUMS")
    head = None
    joint = getattr(args, "joint", False)
    memory = getattr(args, "memory", False)
    if memory:
        from flytrack_v3.memory import MemoryActor

        if joint or args.replay:
            raise ValueError("memory readouts only support eager inference")
        if args.head:
            from flytrack_v3.learn import load_memory

            head = load_memory(args.head, backbone).to(device)
        actor = MemoryActor(policy, head)
    elif joint:
        from flytrack_v3.joint import JointActor

        if args.head:
            from flytrack_v3.distill import load_joint

            head = load_joint(args.head, backbone).to(device)
        actor = JointActor(policy, head)
    else:
        if args.head:
            from flytrack_v3.train import load_head

            head = load_head(args.head, backbone).to(device)
        actor = TransferActor(policy, head)
    if args.replay:
        from flytrack_v3.replay import ReplayActor

        actor = ReplayActor(actor)
    recorder = ProgressRecorder(world, actor)
    args.out.mkdir(parents=True, exist_ok=False)
    source = {
        str(p.relative_to(ROOT)): digest(p)
        for folder in ("python/flytrack_v3", "scripts/v3")
        for p in sorted((ROOT / folder).glob("*.py"))
    }
    meta = {
        "split": args.split,
        "motion": args.motion,
        "world": args.world,
        "seed": seed,
        "variant": policy.variant,
        "backbone": backbone,
        "protocol": digest(cfg),
        "head": digest(args.head / "head.pt") if args.head else None,
        "source": source,
        "torch": str(torch.__version__),
        "device": str(device),
        "scipy": args.scipy,
        "replay": args.replay,
        "joint": joint,
        "memory": memory,
    }
    print(json.dumps(meta), flush=True)
    with torch.no_grad(), ScipyInference() if args.scipy else nullcontext():
        result = run_episodes(recorder, actor, seeds, 1200, snapshot_step=160)
    records = to_records(
        result,
        rows,
        run_id=args.split,
        variant=policy.variant if head is None else policy.variant[:-1] + "3",
        train_seed=seed,
        world=args.world,
        motion=args.motion,
        artifact_sha256=meta["head"] or backbone,
        commit=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
    )
    for i, row in enumerate(records):
        if row["episode_seed"] != seeds[i]:
            raise ValueError("seed pairing failure")
        row.update({k: v[i] for k, v in result.speed_distance.items()})
        row.update({k: v[i] for k, v in result.occlusion_phases.items()})
        row["onset_xy"] = (
            result.snapshot_xy[i] if result.snapshot_xy and row["steps"] > 160 else None
        )
    trace = recorder.finish(records)
    meta["seconds"] = time.monotonic() - started
    (args.out / "episodes.jsonl").write_text("".join(json_line(row) for row in records))
    torch.save({"meta": meta, "rows": records, "trace": trace}, args.out / "traces.pt")
    meta["files"] = {key: digest(args.out / key) for key in ("episodes.jsonl", "traces.pt")}
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    for scenario in names:
        block = [r for r in records if r["scenario"] == scenario]
        print(
            scenario,
            len(block),
            {k: sum(r[k] for r in block) for k in ("collision", "success")},
            flush=True,
        )
    print(meta["seconds"], "seconds", flush=True)
    return records


if __name__ == "__main__":
    main()

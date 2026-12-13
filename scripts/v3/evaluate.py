"""Paired evaluation of a frozen actor, with contact provenance and paired interventions."""

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.eval.runner import V1Actor, V2Actor, json_line, run_episodes, to_records
from flytrack_v2.model import load_policy
from flytrack_v3.batch import Experiments, blocks, set_noise
from flytrack_v3.diagnostics import Recorder
from flytrack_v3.learn import load_memory
from flytrack_v3.memory import MemoryActor
from flytrack_v3.train import reject_r1, sha256

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/v3/evaluation_protocol.yaml"


def protocol_files(expected=None):
    reject_r1()
    protocol = yaml.safe_load(CONFIG.read_text())
    parent = ROOT / protocol["parent"]
    if sha256(parent) != protocol["parent_sha256"]:
        raise ValueError("V2 protocol changed")
    if expected is not None:
        if sha256(CONFIG) != expected or protocol["status"] != "frozen" or protocol.get("pending"):
            raise ValueError("expected frozen evaluation protocol")
    return protocol, yaml.safe_load(parent.read_text())


def load_actor(artifact, head, variant, seed, device, protocol, parent):
    reject_r1()
    if variant == "VO-late":
        from scripts.v2.evaluate_v2 import load_v1_artifact

        if head is not None:
            raise ValueError("invalid V1 reference")
        policy, card, digest = load_v1_artifact(artifact, parent)
        if (
            card["v2_train_seed"] != seed
            or card["v1_train_seed"] != protocol["reference_v1"][seed]
            or card["variant"] != "VO-late"
        ):
            raise ValueError("wrong V1 reference")
        contract = SensorContractV2.from_json(ROOT / "configs/v2/sensor_contract.json")
        return V1Actor(policy.to(device)), contract, digest, digest
    policy = load_policy(artifact, device=device).eval()
    backbone = sha256(artifact / "SHA256SUMS")
    if policy.config.init_seed != seed:
        raise ValueError("wrong backbone seed")
    # Frozen fractions are immutable and can be copied to the device once.
    if policy.encoder.channel_fractions is not None:
        policy.encoder.channel_fractions = policy.encoder.channel_fractions.to(device)
    if head is None:
        if policy.variant != variant:
            raise ValueError("wrong reference variant")
        return V2Actor(policy), policy.contract, backbone, backbone
    if variant not in protocol["variants"] or policy.variant != variant[:-1] + "2":
        raise ValueError("wrong transferred variant")
    readout = load_memory(head, backbone).to(device)
    return MemoryActor(policy, readout), policy.contract, sha256(head / "head.pt"), backbone


def attach_diagnostics(rows, trace, result, seeds, labels):
    if not torch.equal(trace["live"].sum(1), torch.tensor([r["steps"] for r in rows])):
        raise ValueError("incorrect length")
    masks = np.packbits(trace["tracked"].numpy(), axis=1, bitorder="little")
    for i, r in enumerate(rows):
        if r["episode_seed"] != seeds[i]:
            raise ValueError("episode pairing mismatch")
        r["analysis"] = labels[i]["analysis"]
        r["onset_xy"] = result.snapshot_xy[i] if r["steps"] > 160 else None
        r.update({k: v[i] for k, v in result.speed_distance.items()})
        r.update({k: v[i] for k, v in result.occlusion_phases.items()})
        r["tracked_bits"] = masks[i].tobytes().hex()
        # Preserve the final second of every real contact. The bitmap and
        # within-episode sums permit independent review without saving states.
        if r["collision"]:
            segment = slice(max(0, r["steps"] - 20), r["steps"])
            r["precontact"] = {
                k: trace[k][i, segment].tolist()
                for k in (
                    "time",
                    "d",
                    "bearing",
                    "closing",
                    "outward",
                    "command",
                    "applied",
                    "valid",
                )
            }


def diagnostics_summary(rows):
    data = {}
    for r in rows:
        key = f"{r['analysis']}/{r['scenario']}"
        if r["scenario"] == "noise":
            key += f"/{r['noise_scale']}"
        stats = data.setdefault(key, dict(episodes=0, success=0, collision=0))
        stats["episodes"] += 1
        for field in ("success", "collision"):
            stats[field] += int(r[field])
    return data


def onset_error(rows):
    baseline = {
        r["episode_seed"]: r["onset_xy"]
        for r in rows
        if r["analysis"] == "main" and r["scenario"] == "occlusion"
    }
    distances = []
    for r in rows:
        if r["analysis"] in ("wind_rotate", "odor_swap"):
            other = baseline[r["episode_seed"]]
            a = r["onset_xy"]
            if other is None or a is None:
                return None
            distances.append(math.dist(a, other))
    return max(distances, default=None)


@torch.no_grad()
def cell(
    *,
    artifact,
    head,
    variant,
    seed,
    world,
    motion,
    out,
    split="development",
    count=16,
    offset=0,
    device="cuda",
    expected=None,
    source="development",
    secondary=True,
    parent_only=False,
):
    reject_r1()
    from scripts.v3.collect_memory import make_world

    torch.set_num_threads(1)
    start = time.monotonic()
    protocol, parent = protocol_files(expected)
    if (
        seed not in protocol["train_seeds"]
        or world not in protocol["worlds"]
        or motion not in protocol["motions"]
    ):
        raise ValueError("unknown cell")
    if variant == "VO-late" and (world, motion) != ("v1compat", "curved"):
        raise ValueError("V1 only contributes to the historical comparison")
    if split != "development":
        if (
            split not in ("selection", "formal")
            or expected is None
            or source != protocol["source"]["commit"]
        ):
            raise ValueError("unregistered evaluation")
        if offset != 0:
            raise ValueError("held-out episodes start at zero")
        if split == "selection":
            if (
                count != protocol["selection_episodes_per_cell"]
                or secondary
                or parent_only != (head is None)
            ):
                raise ValueError("unexpected selection grid")
        elif (
            count != protocol["episodes_per_cell"]
            or not secondary
            or parent_only
            or variant not in protocol["variants"] + protocol["references"]
        ):
            raise ValueError("unexpected formal grid")
        if torch.cuda.get_device_name() != protocol["hardware"]["gpu"] or device != "cuda":
            raise ValueError("evaluation hardware changed")
    ep = protocol["episode_seeds"]
    if count < 1 or offset < 0 or count + offset > ep["stride"]:
        raise ValueError("invalid episode block")
    start_seed = ep[split] + seed * ep["stride"] + offset
    groups = blocks(protocol, variant, world, parent_only=parent_only, secondary=secondary)
    seed_list = list(range(start_seed, start_seed + count)) * len(groups)
    labels = [
        dict(analysis=run, scenario=name, noise_scale=scale)
        for run, name, scale in groups
        for _ in range(count)
    ]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    actor, contract, artifact_hash, base_hash = load_actor(
        Path(artifact), Path(head) if head else None, variant, seed, device, protocol, parent
    )
    sim = make_world(
        contract, protocol, parent, world, motion, [r["scenario"] for r in labels], device
    )
    set_noise(sim, groups, count, parent)
    batch = Experiments(actor, groups, count, protocol, contract)
    recorder = Recorder(sim, batch)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result = run_episodes(recorder, batch, seed_list, 1200, snapshot_step=160)
    records = to_records(
        result,
        labels,
        run_id=split,
        variant=variant,
        train_seed=seed,
        world=world,
        motion=motion,
        artifact_sha256=artifact_hash,
        commit=source,
    )
    trace = recorder.finish(records)
    attach_diagnostics(records, trace, result, seed_list, labels)
    episodes = out / "episodes.jsonl"
    episodes.write_text("".join(json_line(row) for row in records))
    t = time.monotonic() - start
    header = dict(
        split=split,
        variant=variant,
        train_seed=seed,
        world=world,
        motion=motion,
        count=count,
        offset=offset,
        protocol=sha256(CONFIG),
        source=source,
        backbone=base_hash,
        model=artifact_hash,
        implementation=sha256(__file__),
        episodes=sha256(episodes),
        seconds=t,
        throughput=sum(r["steps"] for r in records) / t,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
        max_onset_error_m=onset_error(records),
        summary=diagnostics_summary(records),
    )
    (out / "manifest.json").write_text(json.dumps(header, indent=2, allow_nan=False) + "\n")
    print(
        "EVAL",
        out.name,
        len(records),
        round(t, 2),
        round(header["throughput"], 1),
        header["max_onset_error_m"],
        header["summary"],
        flush=True,
    )
    return header


def main():
    reject_r1()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", type=Path, required=True, help="JSON list of keyword arguments for cell()"
    )
    tasks = json.loads(parser.parse_args().jobs.read_text())
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("expected at least one evaluation job")
    for kwargs in tasks:
        cell(**kwargs)
        gc.collect()


if __name__ == "__main__":
    main()

"""Compare two readouts and unmodified normal behaviour without opening the test set."""

import json
import math
import time
from collections import Counter
from itertools import product
from pathlib import Path

import torch
from flytrack_v2.eval.runner import json_line, run_episodes, to_records
from flytrack_v2.model import load_policy
from flytrack_v3.batch import Experiments, blocks, set_noise
from flytrack_v3.diagnostics import Recorder
from flytrack_v3.learn import load_memory
from flytrack_v3.memory import MemoryActor
from flytrack_v3.train import reject_r1, sha256

from scripts.v3.collect_memory import make_world
from scripts.v3.evaluate import CONFIG, attach_diagnostics, protocol_files


class GroupHead:
    """Use exactly the selected network on each slice, isolated along the batch axis."""

    def __init__(self, heads, size):
        if not heads or len({h.hidden for h in heads}) != 1 or size < 1:
            raise ValueError("incompatible candidates")
        self.hidden = heads[0].hidden
        self.heads = heads
        self.size = size

    def __call__(self, x, state):
        logits = []
        states = []
        n = self.size
        if x.size(0) < n * len(self.heads):
            raise ValueError("selection batch incomplete")
        for i, head in enumerate(self.heads):
            span = slice(i * n, (i + 1) * n)
            a, s = head(x[span], state[:, span].contiguous())
            logits.append(a)
            states.append(s)
        # The remaining rows are normal episodes for the unmodified parent.
        end = n * len(self.heads)
        logits.append(x[end:, :, :2])
        states.append(state[:, end:])
        return torch.cat(logits, 0), torch.cat(states, 1)


@torch.no_grad()
def paired_selection(
    artifact, folders, variant, seed, world, motion, out, expected, *, dev_count=None, device="cuda"
):
    reject_r1()
    started = time.monotonic()
    cfg, parent = protocol_files(expected)
    if (
        variant not in cfg["variants"]
        or seed not in cfg["train_seeds"]
        or world not in cfg["worlds"]
        or motion not in cfg["motions"]
        or len(folders) != 2
    ):
        raise ValueError("invalid selection identity")
    if dev_count is None:
        if (
            expected is None
            or device != "cuda"
            or torch.cuda.get_device_name() != cfg["hardware"]["gpu"]
        ):
            raise ValueError("selection is reserved for the frozen configuration")
        n = cfg["selection_episodes_per_cell"]
        split = "selection"
        source = cfg["source"]["commit"]
        offset = 0
    else:
        n = dev_count
        if not 1 <= n <= 100:
            raise ValueError("invalid dev count")
        split = "development"
        source = sha256(__file__)
        offset = 12000
    ranges = cfg["episode_seeds"]
    first = ranges[split] + seed * ranges["stride"] + offset
    artifact = Path(artifact)
    backbone = sha256(artifact / "SHA256SUMS")
    model = load_policy(artifact, device=device).eval()
    if model.config.init_seed != seed or model.variant != variant[:-1] + "2":
        raise ValueError("incorrect selection backbone")
    encoder = model.encoder
    if encoder.channel_fractions is not None:
        encoder.channel_fractions = encoder.channel_fractions.to(device)
    heads = [load_memory(folder, backbone).to(device) for folder in folders]
    sums = {str(i + 1): sha256(Path(folder) / "head.pt") for i, folder in enumerate(folders)}
    sums["0"] = backbone
    group = blocks(cfg, variant, world, secondary=False)
    groups = group * len(heads) + [("main", "normal", None)]
    size = len(group) * n
    which = [i + 1 for i in range(len(heads)) for _ in range(size)] + [0] * n
    labels = [
        dict(analysis=run, scenario=name, noise_scale=level)
        for run, name, level in groups
        for _ in range(n)
    ]
    seeds = list(range(first, first + n)) * len(groups)
    actor = MemoryActor(model, GroupHead(heads, size))
    batch = Experiments(actor, groups, n, cfg, model.contract)
    sim = make_world(
        model.contract, cfg, parent, world, motion, [r["scenario"] for r in labels], device
    )
    set_noise(sim, groups, n, parent)
    recorder = Recorder(sim, batch)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result = run_episodes(recorder, batch, seeds, 1200, snapshot_step=160)
    rows = to_records(
        result,
        labels,
        run_id=split,
        variant=variant,
        train_seed=seed,
        world=world,
        motion=motion,
        artifact_sha256=backbone,
        commit=source,
    )
    trace = recorder.finish(rows)
    attach_diagnostics(rows, trace, result, seeds, labels)
    for row, index in zip(rows, which, strict=True):
        row["stage"] = index
        row["artifact_sha256"] = sums[str(index)]
        if index == 0:
            row["variant"] = model.variant
    body = out / "episodes.jsonl"
    body.write_text("".join(json_line(r) for r in rows))
    meta = dict(
        source=source,
        protocol=sha256(CONFIG),
        split=split,
        seed=seed,
        world=world,
        motion=motion,
        variant=variant,
        models=sums,
        episodes=sha256(body),
        seconds=time.monotonic() - started,
        counts=dict(Counter(which)),
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(
        "SELECTED DATA",
        variant,
        seed,
        world,
        motion,
        len(rows),
        round(meta["seconds"], 1),
        flush=True,
    )
    return meta


def ranking(rows, variant, protocol, model_hashes, parameters):
    """One stage for the whole family, based only on verified selection records."""
    if variant not in protocol["variants"]:
        raise ValueError("not a transferred model")
    ranges = protocol["episode_seeds"]
    n = protocol["selection_episodes_per_cell"]
    stages = [0, 1, 2]
    pending = set()
    for stage, seed, world, motion in product(
        stages, protocol["train_seeds"], protocol["worlds"], protocol["motions"]
    ):
        first = ranges["selection"] + seed * ranges["stride"]
        for scenario in protocol["scenarios"] if stage else ["normal"]:
            pending.update((stage, seed, world, motion, scenario, first + i) for i in range(n))
    stats = {s: Counter() for s in stages}
    for r in rows:
        key = tuple(
            r[k] for k in ("stage", "train_seed", "world", "motion", "scenario", "episode_seed")
        )
        stage, seed, _, _, scenario, _ = key
        if (
            key not in pending
            or r["run_id"] != "selection"
            or r["analysis"] != "main"
            or r["commit"] != protocol["source"]["commit"]
            or r["variant"] != (variant if stage else variant[:-1] + "2")
            or r["noise_scale"] != (protocol["noise_scale"] if scenario == "noise" else None)
            or r["artifact_sha256"] != model_hashes[seed, stage]
        ):
            raise ValueError("unregistered or repeated selection row")
        pending.remove(key)
        success = r["success"]
        hit = r["collision"]
        fraction = r["tracking_fraction"]
        if (
            type(success) is not bool
            or type(hit) is not bool
            or not 0 <= fraction <= 1
            or success != (not hit and fraction >= protocol["success_rule"]["fraction"])
            or hit != (r["contact"] != "none")
            or not 1 <= r["steps"] <= 1200
            or (not hit and r["steps"] != 1200)
        ):
            raise ValueError("inconsistent selection outcome")
        stats[stage].update(
            episodes=1,
            success=int(success),
            normal=int(scenario == "normal"),
            normal_success=int(scenario == "normal" and success),
            occlusion_collision=int(scenario == "occlusion" and hit),
        )
    if pending:
        raise ValueError("incomplete selection grid")
    for s, values in stats.items():
        values["normal_rate"] = values["normal_success"] / values["normal"]
        values["success_rate"] = values["success"] / values["episodes"]
        if s:
            values["admissible"] = (
                values["normal_rate"]
                >= stats[0]["normal_rate"] - protocol["selection"]["normal_max_drop"] - 1e-12
            )
            values["parameters"] = parameters[s]
            if not math.isfinite(parameters[s]) or parameters[s] <= 0:
                raise ValueError("no parameter count")
    valid = [s for s in [1, 2] if stats[s]["admissible"]]
    chosen = (
        min(
            valid,
            key=lambda i: (-stats[i]["success"], stats[i]["occlusion_collision"], parameters[i], i),
        )
        if valid
        else None
    )
    return dict(
        variant=variant, selected=chosen, scores={str(k): dict(v) for k, v in stats.items()}
    )

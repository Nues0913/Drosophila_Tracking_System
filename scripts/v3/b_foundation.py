"""One isolated B foundation. No graph replacement in the A checkout or deployment."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.model.export import load_policy
from flytrack_v2.model.policy import ConnectomePolicyV2
from flytrack_v2.monitor import EngineeringFailure
from flytrack_v2.train import dagger, data, ppo
from flytrack_v2.train.config import CONFIG_DIR, load_config, plan_rounds, read_yaml
from flytrack_v3.circuit import SPEED, STEER, WORLD_VERSION, dn_matrices
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.ppo_world import PPOCollector, verify_worlds
from flytrack_v3.world import V3World

from scripts.v3.circuit_io import ROOT, read, write_new

B_SOURCE = "0f7f53eba2649edaec4e44a857a156adb62ff1a3cc368ce8340c15fa85eed744"
B_INVENTORY = "03c95479a4dc648109f1e8dea128c941985e9953ce7019c9eb6b081ce3cb1561"
B_FILE = "data/subgraphs/b_seed1/graph.npz"
BASE = "VO2/seed_1"
PROFILE = "gputw3090"  # Use the historical microbatch profile, record actual hardware separately.
B_GRAPH_SIZE = (8894, 190347)


def extract(raw, folder):
    """Reproduce the reviewed B0 anatomy in scratch. No input from any fitted policy."""
    from scripts.v3.compass_rest import inspect_graph

    if folder.exists() or not folder.resolve().is_relative_to("/mnt/temp-storage/test"):
        raise ValueError("new scratch destination required")
    _, g, arrays, meta = inspect_graph(raw)
    folder.mkdir(parents=True)
    anatomical = folder / "anatomy-only.npz"
    np.savez_compressed(anatomical, **arrays)
    if file_sha256(anatomical) != B_INVENTORY:
        raise ValueError("B inventory differs from B0")
    graph = replace(g, origin_sha256=B_INVENTORY, edge_type_pairs=g.label_pairs[g.edge_label])
    path = folder / "graph.npz"
    graph.save(path)
    if file_sha256(path) != B_SOURCE:
        raise ValueError("B graph serialization mismatch")
    write_new(folder / "profile.json", dict(meta, inventory=B_INVENTORY, graph_sha=B_SOURCE))


def private_root():
    """The full checkout never carries the B graph or the B receipt."""
    if (
        (ROOT / ".git").exists()
        or ROOT.name != "b-study"
        or not any(
            ROOT.is_relative_to(p) for p in (Path("/mnt/temp-storage/test"), Path("/content"))
        )
    ):
        raise ValueError("isolated b-study directory required")
    if file_sha256(ROOT / B_FILE) != B_SOURCE or (ROOT / "configs/v3/backbones.json").exists():
        raise ValueError("expected only the registered seed-1 B graph")
    return ROOT.parent / "b-foundation" / BASE


def settings():
    recipe = read_yaml(CONFIG_DIR / "a3_v15.yaml")
    cfg = load_config(CONFIG_DIR / "dagger.yaml", PROFILE)
    for key, value in recipe["stage1"].items():
        if key.startswith("model."):
            cfg["model"][key[6:]] = value
        else:
            if key not in cfg:
                raise ValueError("unexpected baseline field")
            cfg[key] = value
    cfg["model"]["graph_path"] = B_FILE
    post = ppo.load_ppo_config(CONFIG_DIR / "ppo.yaml", PROFILE)
    for key, value in recipe["stage2"].items():
        group, field = key.split(".")
        if field not in post[group]:
            raise ValueError("unexpected PPO setting")
        post[group][field] = value
    if (
        [(p.ticks, p.updates, p.first_snapshot) for p in plan_rounds(cfg)]
        != [(733, 184, i) for i in (0, 3, 6, 9)]
        or cfg["envs_per_instance"] != 256
        or cfg["batch_sequences"] != 256
        or cfg["sequence"] != {"length": 64, "burn_in": 16}
        or cfg["pair_weight"] != 10
        or len(cfg["model"]["plastic_labels"]) != 52
        or cfg["activity_coef"] != 1e-4
        or post["activity_coef"] != 1e-4
        or cfg["micro_batch"] != 128
        or post["micro_batch"] != 128
        or post["rows"] != 1024
        or post["rollout_steps"] != 32
        or post["updates"] != 306
        or post["occlusion_speed"]["coef"] != 0.02
        or post["occlusion_speed"]["trains_readout"]
    ):
        raise ValueError("unregistered parent budget")
    return cfg, post


def verify_model(policy):
    graph = policy.graph
    if (
        type(policy) is not ConnectomePolicyV2
        or policy.config.init_seed != 1
        or policy.variant != "VO2"
        or policy.config.graph_path != B_FILE
        or graph.origin_sha256 != B_INVENTORY
        or graph.source_sha256 != B_SOURCE
        or (graph.n_nodes, graph.n_edges) != B_GRAPH_SIZE
        or set(policy._modules) != {"encoder", "projection", "input_norm", "core", "readout"}
        or policy.core.substeps != 5
        or policy.encoder.layout.code_size != 298
        or policy.encoder.enabled.tolist() != [True] * 4
        or len(graph.label_pairs) != 29322
    ):
        raise ValueError("not the isolated seed-1 dual-sensory circuit")
    d = policy.readout
    nodes = d.node_indices.cpu().numpy()
    turn, speed = dn_matrices(graph, nodes)
    if (
        d.steer_types != tuple(STEER)
        or d.speed_types != SPEED
        or not torch.equal(turn, d.steer_means.cpu())
        or not torch.equal(speed, d.speed_means.cpu())
        or np.any(graph.input_mask[nodes])
        or not np.array_equal(
            np.flatnonzero(graph.input_mask), policy.projection.seed_indices.cpu().numpy()
        )
    ):
        raise ValueError("mismatched routes or DN readout")
    if any(
        isinstance(t, (torch.nn.RNNBase, torch.nn.RNNCellBase, torch.nn.Transformer))
        for t in policy.modules()
    ):
        raise ValueError("external memory")
    return True


class FoundationCollector(data.RolloutCollector):
    """The parent data layout and schedule with the finite V3 physics on all four lanes."""

    def __init__(self, *args, **kwargs):
        # Single-process builder only. No reference to a patched constructor escapes.
        with patch.object(data, "V1CompatWorld", V3World):
            super().__init__(*args, **kwargs)
        if len(self.worlds) != 4 or any(type(x) is not V3World for x in self.worlds):
            raise ValueError("non-V3 world in B foundation")

    def checkpoint(self):
        state = super().checkpoint()
        state["world_version"] = WORLD_VERSION
        verify_worlds(state)
        return state

    def restore(self, saved):
        verify_worlds(saved)
        super().restore(saved)


class FoundationDAgger(dagger.DAggerRun):
    """Announce only finished replay and round files for off-machine recovery."""

    def _start_round(self, monitor, index):
        super()._start_round(monitor, index)
        replay = self.round_dir(index) / "replay.pt"
        print("B_REPLAY", index + 1, file_sha256(replay), flush=True)

    def save(self, path):
        super().save(path)
        if path.name == "checkpoint.pt" and path.parent.name.startswith("round_"):
            print(
                "B_DAGGER", self.progress.updates, path.parent.name, file_sha256(path), flush=True
            )


class FoundationPPO(ppo.PPORun):
    """Keep recovery boundaries without changing update count or the learning schedule."""

    def should_stop(self):
        if self.update in (20, 96, 192, 288, 306):
            self.save()
            dest = self.out / "snapshots" / str(self.update)
            dest.mkdir(exist_ok=True, parents=True)
            stored = dest / "checkpoint.pt"
            if stored.exists():
                raise FileExistsError(stored)
            stored.hardlink_to(self.checkpoint_path())
            print("B_SNAPSHOT", self.update, file_sha256(stored), flush=True)
        return super().should_stop()


def stage_proof(folder, stage):
    card = read(folder / "model_card.json")
    stages = card["provenance"]["stages"]
    if (
        len(stages) != stage
        or card["variant"] != "VO2"
        or card["provenance"]["train_seed"] != 1
        or file_sha256(folder / "graph.npz") != B_SOURCE
        or card["graph_origin_sha256"] != B_INVENTORY
        or card["state"] != {"central_state_size": 8894, "code_size": 298}
    ):
        raise ValueError("wrong B artifact")
    one, two = settings()
    for source, actual in zip((one, two)[:stage], stages, strict=True):
        if not all(actual.get(k) == v for k, v in source.items()):
            raise ValueError("foundation config mismatch")
    policy = load_policy(folder, device="cpu")
    verify_model(policy)
    if not bool(policy.readout.rate_norm_fitted.item()) or any(
        not torch.isfinite(p).all() for p in policy.parameters()
    ):
        raise ValueError("invalid fitted foundation")
    return file_sha256(folder / "SHA256SUMS")


def run(stage, resume):
    directory = private_root()
    cfg, post = settings()
    disable_tf32()
    torch.set_num_threads(1)
    torch.manual_seed(1)
    if stage == "inspect":
        p = dagger.build_training_policy(
            "VO2",
            1,
            activation_checkpoint=cfg["activation_checkpoint"],
            model_overrides=cfg["model"],
            input_norm=cfg["input_norm"],
        )
        verify_model(p)
        print(
            "INITIAL",
            p.central_state_size,
            p.core.plastic_index.numel(),
            [k for k, v in p.named_parameters() if v.requires_grad],
        )
        return
    if (
        not torch.cuda.is_available()
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise ValueError("CUDA and IEEE float32 required")
    if not os.environ.get("GIT_COMMIT") or len(os.environ["GIT_COMMIT"]) != 40:
        raise ValueError("missing study revision")
    device = torch.device("cuda:0")
    target = directory / stage
    if not resume and target.exists():
        raise ValueError("no reuse of prior trial")
    target.mkdir(exist_ok=resume, parents=True)
    if stage == "stage1":
        runner = FoundationDAgger(cfg, "VO2", 1, device, target)
        verify_model(runner.policy)
        with patch.object(dagger, "RolloutCollector", FoundationCollector):
            runner.prepare((target / "config.json").read_text() if resume else None)
            try:
                runner.run()
            except EngineeringFailure as exc:
                if (
                    not (target / "final/SHA256SUMS").exists()
                    or "Stage 1 health check failed" not in str(exc)
                    or runner.progress.updates != 736
                    or runner.progress.env_steps != 3002368
                ):
                    raise
                # V2 permits a complete stage with its explicit health warning. Preserve it.
                print("COMPLETED_WITH_HEALTH_WARNING", str(exc), flush=True)
        if runner.progress.updates != 736 or runner.progress.env_steps != 3002368:
            raise ValueError("incomplete B DAgger")
        stage_number = 1
    elif stage == "stage2":
        prior = directory / "stage1/final"
        stage_proof(prior, 1)
        runner = FoundationPPO(post, prior, 1, device, target)
        verify_model(runner.policy)
        with patch.object(ppo, "PPOCollector", PPOCollector):
            runner.prepare(resume)
            runner.run()
        if runner.update != 306 or runner.env_steps != 10027008:
            raise ValueError("incomplete B PPO")
        stage_number = 2
    else:
        raise ValueError(stage)
    checksum = stage_proof(target / "final", stage_number)
    print("B_PARENT", stage, checksum, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["inspect", "stage1", "stage2", "extract"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    if opts.stage == "extract":
        if not opts.raw or not opts.out or opts.resume:
            parser.error("new raw and output paths required")
        extract(opts.raw, opts.out)
    else:
        if opts.raw or opts.out:
            parser.error("use the isolated seed-1 paths")
        run(opts.stage, opts.resume)

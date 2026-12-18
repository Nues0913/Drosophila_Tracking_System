"""Train one registered parent/seed. The launch host supplies a verified CUDA session.

The training process exits normally on a completed but ineligible Stage 1.
A separate pass after u20 verification is mandatory. Failed gates cannot
be substituted with a different seed or with a DAgger-only result.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import STRUCTURAL, load_circuit
from flytrack_v3.control_modalities import MODALITIES
from flytrack_v3.deterministic import disable_tf32

from scripts.v3 import circuit_dev, circuit_ppo
from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_factor import checkpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_gate import SCHEDULE, qualified_start
from scripts.v3.circuit_io import ROOT, read, write_new
from scripts.v3.circuit_world import settings

SPEC = ROOT / "configs/v3/fixed_conflict.yaml"
SPEC_HASH = "cfd30af8fadee403aa30a19185c202d503a4f14d984bf18ce12479b1dce36db2"
WORLDS = (("wind", "wind"), ("puff", "v1compat"))
STEPS = (20, 96, 192, 288, 306)


def registration():
    cfg, _ = settings()
    spec = yaml.safe_load(SPEC.read_text())
    if (
        file_sha256(SPEC) != SPEC_HASH
        or file_sha256(REGISTRY) != spec["backbones_sha256"]
        or any(cfg[k] != spec[k] for k in ("train_seeds", "parent_sha256", "scenarios", "motions"))
        or spec["training"]["snapshots"] != list(STEPS)
    ):
        raise ValueError("fixed protocol or backbone registry changed")
    return spec


def pack(base, archive, files):
    """Produce the exact inner archives consumed by the existing Stage 1 checks."""
    if not files or len(set(files)) != len(files):
        raise ValueError("empty or duplicate evidence")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in sorted(files):
            z.write(f, f.relative_to(base).as_posix())


def audit_ppo(folder, models, parent, seed, step, revision=None):
    """Re-open the persisted optimiser, collector and vectors, even after an interruption."""
    folder = Path(folder)
    circuit = load_circuit(
        models, REGISTRY, parent, seed, "cpu", structural_control=parent in STRUCTURAL
    )
    card = restore_vectors(circuit, folder)
    identity = card["identity"]
    if (
        step not in STEPS
        or card["step"] != step
        or identity["config"].get("wave2", {}).get("arm") != "conflict"
        or identity["seed"] != seed
        or identity["variant"] != parent
        or identity["kl_reference"]["dynamics"] != circuit.initial_dynamics
        or (revision is not None and identity["revision"] != revision)
        or card["audit"]["neutral"]["neutral"][-1]["end_s"] != 64
    ):
        raise ValueError("wrong checkpoint, starting graph, trial or budget")
    state = checkpoint(folder, card)
    circuit_ppo.verify_checkpoint(state, card, identity)
    spec = registration()
    if (
        parent == "VO2"
        and seed == 1
        and step == 306
        and (
            card["checkpoint"] != spec["pilot_checkpoint"]
            or card["dynamics"] != spec["pilot_dynamics"]
        )
    ):
        raise ValueError("wrong pilot endpoint")
    if step == 306 and (
        card["actor_steps"] != spec["training"]["actor_steps"]
        or card["critic_steps"] != spec["training"]["critic_steps"]
        or card["env_steps"] != spec["training"]["steps"]
    ):
        raise ValueError("incomplete final budget")
    return card


@dataclass(frozen=True)
class Trial:
    root: Path
    models: Path
    revision: str
    parent: str
    seed: int
    main: Path | None = None

    def __post_init__(self):
        registration()
        if (
            self.parent not in ("VO2", *STRUCTURAL, *MODALITIES)
            or type(self.seed) is not int
            or self.seed not in range(1, 6)
            or (self.parent == "VO2" and self.seed == 1)
            or (self.parent != "VO2") != bool(self.main)
            or len(self.revision) != 40
            or set(self.revision) - set("0123456789abcdef")
        ):
            raise ValueError("unregistered parent, seed, pairing or revision")

    @property
    def rounds(self):
        return [self.root / f"dag{i}/96" for i in range(1, 5)]

    @property
    def collections(self):
        return [self.root / f"c{i}{w}.zip" for i in range(1, 5) for w, _ in WORLDS]

    @property
    def grids(self):
        return [self.root / f"{k}-grid.zip" for k in ("base", "student")]

    def common(self):
        return [
            "--models",
            self.models,
            "--parent",
            self.parent,
            "--seed",
            self.seed,
            "--revision",
            self.revision,
            "--device",
            "cuda",
        ]

    def dev(self, job, *args):
        cmd = list(map(str, ["circuit_dev", *self.common(), "--out", self.root / job, *args]))
        print("FIXED_START", job, json.dumps(cmd), flush=True)
        t = time.monotonic()
        circuit_dev.main(cmd[1:])
        gc.collect()
        torch.cuda.empty_cache()
        print("FIXED_DONE", job, round(time.monotonic() - t, 3), flush=True)

    def collect_fit(self):
        folders = []
        for i, (lr, demo) in enumerate(SCHEDULE, 1):
            prev = self.rounds[i - 2] if i > 1 else None
            for label, world in WORLDS:
                job = f"c{i}{label}"
                self.dev(
                    job,
                    "collect",
                    "--world",
                    world,
                    "--counts",
                    32,
                    20,
                    16,
                    12,
                    "--offset",
                    10000 + 1000 * i,
                    "--demo",
                    demo,
                    "--chunk",
                    80,
                    *(["--vectors", prev] if prev else []),
                )
                folder = self.root / job
                folders.append(folder)
                pack(
                    self.root,
                    self.root / f"{job}.zip",
                    [folder / "manifest.json", folder / "data.pt"],
                )
            self.dev(
                f"dag{i}",
                "fit",
                "--data",
                *folders,
                "--updates",
                96,
                "--every",
                48,
                "--overlap",
                "--lr",
                lr,
                "--learner-seed",
                6200 + self.seed,
                "--teacher",
                "paper",
                "--batch",
                64,
                "--tau-factor",
                3,
                "--chemical-factor",
                1,
                "--max-delta",
                0.25,
                "--burn",
                16,
                "--delay",
                4,
                "--pair-weight",
                1,
                "--row-cap",
                0,
                "--visible-kl",
                128,
                "--turn-scale",
                "initial",
                "--visible-huber",
                1,
                *(["--start", prev] if prev else []),
            )
            card = read(self.rounds[i - 1] / "model_card.json")
            if not card["audit"]["neutral"]["eligible"] or card["step"] != 96:
                raise ValueError("failed D3 endpoint")
            print("D3_READY", i, card["dynamics"], flush=True)

    def grid(self, name, vectors=None):
        files = []
        for _, world in WORLDS:
            for motion in ("curved", "wander"):
                job = f"{name}-{world}-{motion}"
                self.dev(
                    job,
                    "evaluate",
                    "--world",
                    world,
                    "--motion",
                    motion,
                    "--episodes",
                    64,
                    "--offset",
                    1000,
                    *(["--vectors", vectors] if vectors else []),
                )
                files.extend(self.root / job / f for f in ("manifest.json", "episodes.jsonl"))
        pack(self.root, self.root / f"{name}-grid.zip", files)

    def qualify(self):
        circuit = load_circuit(
            self.models,
            REGISTRY,
            self.parent,
            self.seed,
            "cpu",
            structural_control=self.parent in STRUCTURAL,
        )
        card = restore_vectors(circuit, self.rounds[-1])
        base, student = self.grids
        record = qualified_start(circuit, card, [base], [student], self.rounds, self.collections)
        return record

    def ppo_args(self, resume):
        base, student = self.grids
        return circuit_ppo.arguments(
            list(
                map(
                    str,
                    [
                        *self.common(),
                        "--out",
                        self.root / "ppo",
                        "--start",
                        self.rounds[-1],
                        "--probes",
                        self.root / "c4wind",
                        self.root / "c4puff",
                        "--baseline",
                        base,
                        "--candidate",
                        student,
                        "--prior-rounds",
                        *self.rounds[:-1],
                        "--collections",
                        *self.collections,
                        "--envs",
                        256,
                        "--updates",
                        306,
                        "--every",
                        96,
                        "--offset",
                        0,
                        "--epochs",
                        4,
                        "--minibatches",
                        8,
                        "--expect-recipe",
                        "conflict",
                        *(
                            [
                                "--anchor",
                                circuit_ppo.pair_anchor(self.parent),
                                "--match-main",
                                self.main,
                            ]
                            if self.main
                            else ["--anchor", "vo2", "--wave2", "conflict"]
                        ),
                        *(
                            ["--resume", self.root / "ppo" / str(resume)]
                            if resume
                            else ["--until", 20]
                        ),
                    ],
                )
            )
        )

    def train(self, phase, resume):
        if not torch.cuda.is_available():
            raise RuntimeError("scheduled runs require a verified GPU")
        disable_tf32()
        torch.set_num_threads(1)
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise RuntimeError("TF32 must be off")
        if self.main:
            audit_ppo(self.main, self.models, "VO2", self.seed, 306)
        if phase in ("stage1", "through20"):
            self.root.mkdir(parents=True, exist_ok=False)
            self.collect_fit()
            self.grid("base")
            self.grid("student", self.rounds[-1])
            q = self.qualify()
            write_new(self.root / "gate.json", q)
            print("RETENTION", json.dumps(q["gate"]), flush=True)
            if phase == "stage1" or not q["gate"]["eligible"]:
                return
        if not read(self.root / "gate.json")["gate"]["eligible"]:
            raise ValueError("Stage 1 failed")
        if phase == "finish":
            if resume not in STEPS[:-1]:
                raise ValueError("a verified milestone is required")
            audit_ppo(
                self.root / "ppo" / str(resume),
                self.models,
                self.parent,
                self.seed,
                resume,
                self.revision,
            )
        elif resume is not None:
            raise ValueError("unregistered resume")
        target = 306 if resume else 20
        args = self.ppo_args(resume)
        print("FIXED_PPO", target, json.dumps(vars(args), default=str), flush=True)
        circuit_ppo.run(args)
        card = audit_ppo(
            self.root / "ppo" / str(target),
            self.models,
            self.parent,
            self.seed,
            target,
            self.revision,
        )
        print("AUDITED", target, card["checkpoint"], flush=True)
        if target == 306:
            self.grid("endpoint", self.root / "ppo/306")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "models"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--main", type=Path)
    p.add_argument("--phase", choices=("stage1", "through20", "warm", "finish"), required=True)
    p.add_argument("--resume", type=int, choices=STEPS[:-1])
    opts = vars(p.parse_args())
    phase = opts.pop("phase")
    resume = opts.pop("resume")
    Trial(**opts).train(phase, resume)


if __name__ == "__main__":
    main()

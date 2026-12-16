"""Step 2 post-training measurements. The untouched world and actor produce all decisions."""

import argparse
import gc
import os
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import CircuitActor, fingerprint, load_circuit
from flytrack_v3.deterministic import MatchedInference, disable_tf32
from flytrack_v3.ppo_guidance import ARMS, recipe

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_file, write_new
from scripts.v3.circuit_ppo import parameters
from scripts.v3.circuit_world import episode_numbers, evaluate, settings
from scripts.v3.odor_timing import CELLS
from scripts.v3.phase_common import check_frozen, identity
from scripts.v3.phase_probe import PAIRS, memory, populations, settle, transmission
from scripts.v3.phase_stimulus import fixture

BASE = "fff70abc5d732977e3d4162cbb95be2e5775d39b47cd797e6b830dc0007c8b63"
ORIGINAL = "240528cd4d9e0632cce0f3c010817b625bafb85af25bcd93d78c2158bc914c98"
MODELS = ("vo2", "original", "a3", *ARMS)
PANELS = {1000: CELLS, 25000: CELLS[:2], 47000: CELLS}
N = 64


def expected(arm):
    if arm not in MODELS[1:]:
        raise ValueError("missing PPO arm")
    cfg = parameters(256, 306)
    if arm != "original":
        cfg["occlusion_speed"]["coef"] = 0.10
    if arm in ARMS:
        cfg["step2"] = recipe(arm)
    return cfg


def check_arm(record, arm, revision):
    if arm == "vo2" and record is None:
        return
    if record is None or arm == "vo2":
        raise ValueError("missing or unexpected development model")
    meta = record["identity"]
    if (
        record["step"] != 306
        or meta["variant"] != "VO2"
        or meta["seed"] != 1
        or meta["collection_seed"] != 1240100000
        or meta["kl_reference"]["mode"] != "vo2"
        or meta["original"] != BASE
        or meta["config"] != expected(arm)
        or (arm == "original" and record["checkpoint"] != ORIGINAL)
        or (arm != "original" and meta["revision"] != revision)
    ):
        raise ValueError("wrong Step 2 endpoint")


class ObservationAudit(CircuitActor):
    """Save odor for retrospective analysis only. Leave the recurrent actor untouched."""

    def reset(self, batch, device):
        self.odor = []
        super().reset(batch, device)

    def act(self, obs, reset_mask):
        output = super().act(obs, reset_mask)
        self.odor.append(obs["odor"].detach().clone())
        return output


def probe(circuit, cell, out):
    p = circuit.policy
    world, motion = CELLS[cell]
    seq = episode_numbers(settings()[0], "mechanism", 1, 57000 + 100 * cell, N)
    x = fixture(p.contract, world, motion, seq, p.log_std.device)
    settled = settle(p, x)
    groups, anatomy = populations(p)
    signals = transmission(p, x, settled, groups)
    history = memory(p, x, settled, None, True)
    signals.update({"intact_" + k: v for k, v in history.items()})
    for key in ("gap", "plume", "closing", "contrast", "antennae", "bearing", "valid"):
        signals["fixture_" + key] = x[key].cpu().numpy()
    if any(not np.isfinite(a).all() for a in signals.values()):
        raise ValueError("invalid Step 2 sensor stimulus")
    digest = write_file(out / "probe.npz", lambda f: np.savez_compressed(f, **signals))
    write_new(
        out / "result.json",
        dict(
            cell=cell,
            world=world,
            motion=motion,
            seeds=seq,
            stimulus=fingerprint(x),
            pairs=list(PAIRS),
            layers=list(groups),
            anatomy=anatomy,
            archive=digest,
        ),
    )


@torch.no_grad()
def perform(models, arm, weights, out, revision):
    cfg, _ = settings()
    torch.set_num_threads(1)
    disable_tf32()
    if (
        os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
        or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "0"
        or arm not in MODELS
    ):
        raise ValueError("precision or model not registered")
    c = load_circuit(models, REGISTRY, "VO2", 1, "cuda")
    record = restore_vectors(c, weights) if weights is not None else None
    check_arm(record, arm, revision)
    return measure(c, record, arm, weights, out, revision, PANELS)


@torch.no_grad()
def measure(c, record, arm, weights, out, revision, panels, *, performance_only=False):
    """Shared post-training measurements on the caller's registered development offsets."""
    cfg, _ = settings()
    p = c.policy.eval().requires_grad_(False)
    initial = identity(p)
    inputs = initial
    if initial["frozen"] != c.initial_frozen:
        from scripts.v3.wave2_bias import active, evaluation_key

        expected = (
            record["identity"]["config"].get("bias3", {}).get("arm", "bias") if record else None
        )
        if arm != expected or not active(record):
            raise ValueError("altered readout")
        key = evaluation_key(c, record)
        inputs = dict(frozen=key["bias_audit"]["restored"], dynamics=key["dynamics"])
    counts = {}
    stimuli = {}
    for offset, cells in panels.items():
        for world, motion in cells:
            key = f"{offset}-{world}-{motion}"
            folder = out / key
            actor = ObservationAudit(c)
            rows = evaluate(
                actor,
                folder,
                world,
                motion,
                cfg["scenarios"],
                N,
                offset,
                revision,
                trace=True,
                record=record,
                weights=weights,
            )
            odor = torch.stack(actor.odor, 1).cpu().numpy()
            if odor.shape != (4 * N, 1200, 2) or not np.isfinite(odor).all() or len(rows) != 4 * N:
                raise ValueError("incomplete observation trace")
            counts[key] = dict(
                rows=len(rows),
                manifest=file_sha256(folder / "manifest.json"),
                odor=write_file(
                    folder / "odor.npy", lambda f, odor=odor: np.save(f, odor, allow_pickle=False)
                ),
            )
            del actor, odor
            check_frozen(p, initial)
            gc.collect()
    calls = 0
    if not performance_only:
        with MatchedInference() as mode:
            p.refresh_rest_state(full=True)
            for i in range(4):
                folder = out / f"stimulus-{i}"
                probe(c, i, folder)
                stimuli[str(i)] = file_sha256(folder / "result.json")
                check_frozen(p, initial)
            calls = mode.calls
    if (not performance_only and not calls) or sum(x["rows"] for x in counts.values()) != sum(
        map(len, panels.values())
    ) * 4 * N:
        raise ValueError("incomplete evaluation")
    return write_new(
        out / "summary.json",
        dict(
            arm=arm,
            revision=revision,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            inputs=inputs,
            matmuls=calls,
            tf32=False,
            cells=counts,
            stimuli=stimuli,
            checkpoint=record["checkpoint"] if record is not None else None,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=MODELS, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print("EVALUATED", args.arm, perform(**vars(args)), flush=True)

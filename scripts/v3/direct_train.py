"""Deterministic population training on the registered graph and collection split only."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    PLASTIC,
    WORLD_VERSION,
    CircuitActor,
    changes,
    check_anatomy,
    fingerprint,
    frozen_fingerprint,
    install,
    load_circuit,
)
from flytrack_v3.deterministic import MatchedInference, disable_tf32
from flytrack_v3.direct_search import (
    ALGORITHM,
    DIM,
    HORIZON,
    POP,
    SNAPSHOTS,
    STEPS,
    N,
    Search,
    plan,
)
from flytrack_v3.ordered import OrderedInference
from flytrack_v3.stability import quiet

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_io import read, save_state, write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, simulation
from scripts.v3.direct_rollout import TrainingEpisodes
from scripts.v3.recovery_eval import CONFLICT, CONFLICT_REVISION, restore
from scripts.v3.step2_report import require

# Separate immutable identities for the anchor, the collection-only basis, and its receipt.
ANCHOR = "07c6603e75cf08e64a7d7a8a076fc723baeec19dfe19e1dda63fd42cf23047c6"
BASIS = "5c8d862ff128a80d9464b69a6ce4e5f815e2c71d54be8d07173a0c6942986daa"
REGISTRATION = "9d4c3fd2bd338f4fc87ef403336e66593f3ae2e9"
NAMES = (
    "common_speed",
    "strong_speed",
    "wind_speed",
    "bias_cancel",
    "conflict",
    "odor",
    "wind",
    "offset",
    "carry",
    "motion",
    "plume",
    "visible",
)


def precision():
    torch.set_num_threads(1)
    disable_tf32()
    require(
        torch.cuda.is_available()
        and not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32
        and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "0"
        and os.environ.get("NVIDIA_TF32_OVERRIDE") == "0",
        "CUDA with TF32 disabled required",
    )
    gpu = torch.cuda.get_device_name()
    require(
        ("A100" in gpu and str(torch.__version__) == "2.9.1+cu126")
        or (
            "RTX PRO 6000" in gpu and "Blackwell" in gpu and str(torch.__version__) == "2.9.1+cu128"
        ),
        "unregistered training device",
    )


def flatten(x):
    return np.concatenate([x[k].detach().cpu().numpy().ravel() for k in PLASTIC])


class Basis:
    """Materialize a fixed policy. The coordinates never enter the actor."""

    def __init__(self, c, inputs, revision):
        vo = changes(c.policy)
        anchor = restore(c, "conflict", inputs / "conflict", CONFLICT_REVISION)
        require(
            anchor["dynamics"] == ANCHOR and anchor["identity"]["parent"] == c.parent_digest,
            "wrong conflict response anchor",
        )
        self.base = changes(c.policy)
        self.vo = vo
        file = inputs / "basis.npz"
        require(file_sha256(file) == BASIS, "unregistered search space")
        with np.load(file, allow_pickle=False) as data:
            self.v = data["vectors"].copy()
            self.radius = data["radius"].copy()
            require(tuple(data["names"]) == NAMES, "wrong response order")
        size = len(flatten(self.base))
        require(
            self.v.shape == (DIM, size)
            and self.radius.shape == (size,)
            and np.isfinite(self.v).all()
            and np.isfinite(self.radius).all()
            and (self.radius >= 0).all()
            and np.abs(self.v).max() <= 2.0
            and np.array_equal(
                self.v[:, c.policy.core.plastic_index.cpu().numpy()],
                np.zeros((DIM, len(c.policy.core.plastic_index))),
            ),
            "invalid biological axes",
        )
        self.identity = dict(
            algorithm=ALGORITHM,
            study="circuit-development",
            revision=revision,
            registration=REGISTRATION,
            protocol=file_sha256(DEV),
            seed=1,
            variant="VO2",
            world_version=WORLD_VERSION,
            frozen_version=FROZEN_VERSION,
            parent=c.parent_digest,
            frozen=c.initial_frozen,
            original=c.initial_dynamics,
            anchor=ANCHOR,
            anchor_checkpoint=CONFLICT["checkpoint.pt"],
            basis=BASIS,
            config=dict(
                generations=STEPS, number_of_policies=POP, episodes=N, episode_steps=HORIZON
            ),
            development_only=True,
        )
        # Store the allowable chemical bounds in *raw* coordinates.
        core = c.policy.core
        self.indices = core.plastic_index.cpu().numpy()
        self.low = core.plastic_lo.cpu().numpy()
        self.high = core.plastic_hi.cpu().numpy()

    def weights(self, z):
        z = np.asarray(z, dtype=np.float64)
        require(
            z.shape == (DIM,) and np.isfinite(z).all() and abs(z).max() <= 2.5,
            "out of range search coordinates",
        )
        # Fixed-order binary64 sum then a common scalar bound. Avoid changing relative
        # e.g. left and right contributions by clipping individual edges afterwards.
        total = (self.v * z[:, None]).sum(0)
        delta = (self.radius * (total / max(1.0, float(abs(total).max())))).round(10)
        result = {}
        start = 0
        for k, cap in zip(PLASTIC, (0.75, 20.0, 10.0), strict=True):
            end = start + self.base[k].numel()
            value = self.base[k] + torch.from_numpy(delta[start:end]).to(self.base[k])
            require(
                float((value - self.vo[k]).abs().max()) <= cap + 1e-6, "invalid parameter radius"
            )
            result[k] = value
            start = end
        raw = result[PLASTIC[0]].numpy()[self.indices] + result[PLASTIC[1]].numpy()
        gains = np.logaddexp(0.0, raw.astype(float))
        require(
            (gains >= self.low - 1.0e-6).all() and (gains <= self.high + 1.0e-6).all(),
            "out of range chemical labels",
        )
        return result


def validate_history(basis, archive, step):
    """Rebuild every proposal including the partially accumulated block at u20."""
    require(
        step in SNAPSHOTS
        and archive["identity"] == basis.identity
        and len(archive["ledger"]) == step,
        "wrong snapshot",
    )
    search = Search()
    for t, row in enumerate(archive["ledger"], 1):
        pop = search.ask()
        world, offset = plan(t)
        require(
            row["step"] == t and row["world"] == world and row["offset"] == offset,
            "training split, order or generation drift",
        )
        require(
            row["dynamics"] == [fingerprint(basis.weights(z)) for z in pop],
            "proposal history changed",
        )
        score = search.tell(row["motion"].numpy(), row["rows"].numpy())
        require(row["score"] == score.tolist(), "score mismatch")
    require(
        search.decisions == archive["decisions"]
        and search.center.tolist() == archive["point"]
        and archive["dynamics"] == fingerprint(basis.weights(search.center)),
        "inexact reconstruction",
    )
    return search


def verified(c, basis, folder, step):
    m = read(folder / "model_card.json")
    data = folder / "checkpoint.pt"
    require(
        m["identity"] == basis.identity
        and m["step"] == step
        and file_sha256(data) == m["checkpoint"]
        and file_sha256(folder / "vectors.pt") == m["vectors"],
        "broken model lineage",
    )
    state = torch.load(data, weights_only=True, map_location="cpu")
    search = validate_history(basis, state, step)
    values = torch.load(folder / "vectors.pt", weights_only=True, map_location="cpu")
    require(
        m["dynamics"] == state["dynamics"] == fingerprint(values)
        and m["env_steps"] == step * POP * N * HORIZON
        and m["audit"]["step"] == step
        and m["live_steps"] == sum(int(x["rows"][:, :, 0].long().sum()) for x in state["ledger"])
        and m["audit"]["signed_graph_unchanged"]
        and m["audit"]["neutral"]["finite_64s"]
        and m["audit"]["neutral"]["eligible"]
        and m["audit"]["neutral"]["dynamics"] == m["dynamics"]
        and m["audit"]["neutral"]["frozen"] == c.initial_frozen
        and m["privilege_check"]["privileged_removed"]
        and m["privilege_check"]["action_error"] == 0
        and m["privilege_check"]["rejected"]
        and m["privilege_check"]["steps"] == 32
        and m["privilege_check"]["bitwise"]
        and m["privilege_check"]["matched_products"] > 0
        and m["replay"]["restoration_error"] == 0
        and m["replay"]["rows"] == 16
        and m["replay"]["reference"] == ANCHOR
        and m["replay"]["vo2"] == c.initial_dynamics,
        "invalid physiological, provenance or integrity audit",
    )
    install(c.policy, values)
    return search, state["ledger"], m


@torch.no_grad()
def raw_replay(actor, obs, sim, device):
    """Keep both reset and action accumulation ordered, including the eyes.

    Replay the recorded observation packets with the simulator detached. Store
    independent copies even if the device reuses input or action buffers.
    """
    raw, expected = [], []
    with MatchedInference() as online:
        actor.reset(4, device)
        for _ in range(32):
            raw.append({k: v.clone() for k, v in obs.items()})
            command = actor.act(obs, None)
            expected.append(command.clone())
            obs = sim.step(command).obs
    del sim, obs, command
    with MatchedInference() as offline:
        actor.reset(4, device)
        actual = torch.stack([actor.act(ob, None).clone() for ob in raw])
    expected = torch.stack(expected)
    require(
        online.calls == offline.calls > 0
        and expected.shape == actual.shape == (32, 4, 2)
        and actual.dtype == expected.dtype == torch.float32
        and torch.isfinite(expected).all()
        and torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)),
        f"action mismatch without simulator (products {online.calls}/{offline.calls}, "
        f"max_abs={float((actual - expected).abs().max()):.10g})",
    )
    return dict(
        privileged_removed=True,
        bitwise=True,
        matched_products=online.calls,
        action_error=0.0,
        steps=32,
    )


@torch.no_grad()
def control_audit(c, basis, values, inputs):
    """Independently replay stored normal, noise and hidden sensory codes.

    Swap only the three core vectors and re-install the candidate. The same
    initial voltages and stepwise observations are used on each path.
    """
    src = inputs / "audit.npz"
    require(file_sha256(src) == AUDIT, "unregistered control observations")
    p = c.policy
    with np.load(src, allow_pickle=False) as d:
        x = torch.tensor(d["code"], device=p.log_std.device)
        initial = torch.tensor(d["initial"], device=p.log_std.device)
        visible = torch.tensor(d["visible"], device=p.log_std.device)
    require(
        x.shape == (16, 60, 298)
        and initial.shape == (16, 8792)
        and visible.dtype == torch.bool
        and visible.sum().item() == 8,
        "bad audit sequences",
    )

    def replay(w):
        install(p, w)
        v = initial.clone()
        out = []
        for code in x.unbind(1):
            step = p.forward_code(code, v)
            v = step.central_state
            out.append(step.dist.mode())
        return torch.stack(out[40:], 1)

    with OrderedInference(16) as mode:
        after = replay(values)
        before = replay(basis.base)
        parent = replay(basis.vo)
        restored = replay(values)
    require(
        mode.calls == 4 * 60 * 5 and torch.isfinite(after).all() and torch.equal(after, restored),
        "inexact core rollback",
    )

    def result(q):
        return {
            k: (q[mask] - after[mask]).abs().amax((0, 1)).tolist()
            for k, mask in [("visible", visible), ("hidden", ~visible)]
        }

    report = dict(
        rows=16,
        reference=ANCHOR,
        vo2=c.initial_dynamics,
        restoration_error=0.0,
        vs_anchor=result(before),
        vs_vo2=result(parent),
        steps=60,
        ordered_products=mode.calls,
    )
    # Check the actual policy interface on observation packets from a separate
    # collection. These samples never enter selection or the basis calculation.
    cfg, _ = settings()
    sim = simulation(
        c.contract,
        "wind",
        cfg["motions"],
        ["normal", "noise", "occlusion", "occlusion"],
        p.log_std.device,
    )
    obs = sim.reset(
        None, torch.tensor(episode_numbers(cfg, "collect", 1, 32400, 4), device=p.log_std.device)
    )
    forbidden = False
    try:
        c({**obs, **sim.privileged()}, c.initial_state(4, p.log_std.device))
    except ValueError as exc:
        forbidden = "Privileged" in str(exc)
    require(forbidden, "actor accepted simulator state")
    privilege = raw_replay(CircuitActor(c), obs, sim, p.log_std.device)
    return report, dict(rejected=forbidden, **privilege)


AUDIT = "0488d0c8a25ee8cca4de5ea49dcca1a2d89c46adb362b4acc1ef2028d69beff6"


@torch.no_grad()
def snapshot(c, basis, search, ledger, dest, inputs):
    step = search.generation
    folder = dest / str(step)
    values = basis.weights(search.center)
    signature = fingerprint(values)
    install(c.policy, values)
    check_anatomy(c.policy)
    core = c.policy.core
    require(
        frozen_fingerprint(c.policy) == c.initial_frozen
        and torch.equal(core.weight_values().sign(), core.signed_fraction.sign())
        and float(core.time_constants().min()) >= 0.009999
        and float(core.time_constants().max()) <= 10.0,
        "structure changed",
    )
    neutral = quiet(c)
    require(neutral["eligible"] and neutral["finite_64s"], "unstable endpoint")
    replay, privilege = control_audit(c, basis, values, inputs)
    require(fingerprint(changes(c.policy)) == signature, "post-rollback parameters changed")
    checkpoint = dict(
        identity=basis.identity,
        ledger=ledger,
        decisions=search.decisions,
        point=search.center.tolist(),
        dynamics=signature,
    )
    card = dict(
        identity=basis.identity,
        step=step,
        dynamics=signature,
        vectors=save_state(folder / "vectors.pt", values),
        checkpoint=save_state(folder / "checkpoint.pt", checkpoint),
        audit=dict(step=step, signed_graph_unchanged=True, neutral=neutral),
        env_steps=step * POP * N * HORIZON,
        live_steps=sum(int(x["rows"][:, :, 0].long().sum()) for x in ledger),
        replay=replay,
        privilege_check=privilege,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write_new(folder / "model_card.json", card)
    verified(c, basis, folder, step)
    print("SAVED", step, signature, card["live_steps"], flush=True)


@torch.no_grad()
def train(models, inputs, out, revision, stop, resume=None, checkpoint=None):
    precision()
    torch.manual_seed(618317)
    circuits = [load_circuit(models, REGISTRY, "VO2", 1, "cuda") for _ in range(POP)]
    primary = circuits[0]
    basis = Basis(primary, inputs, revision)
    require(
        stop in (20, STEPS) and (resume is not None) == (stop == STEPS),
        "u20 must be verified before continuing",
    )
    if resume is None:
        ledger = []
        search = Search()
    else:
        require(file_sha256(resume / "checkpoint.pt") == checkpoint, "wrong resume snapshot")
        step = read(resume / "model_card.json")["step"]
        require(step in SNAPSHOTS[:-1], "invalid resume boundary")
        search, ledger, _ = verified(primary, basis, resume, step)
    # Fail before any new learning if a fresh device cannot reproduce the actor.
    _, preflight = control_audit(primary, basis, basis.weights(search.center), inputs)
    print("REPLAY_PREFLIGHT", preflight, flush=True)
    env = TrainingEpisodes(circuits)
    # Identical weights and seeds must give the same first episode across
    # all eight rows of the population. Excluded from the learning budget.
    for j, world in enumerate(("wind", "v1compat")):
        start = time.monotonic()
        env.run(world, 32600 + 100 * j, [basis.base] * POP, check_duplicates=True)
        print("DUPLICATES", world, round(time.monotonic() - start, 3), flush=True)
    while search.generation < stop:
        start = time.monotonic()
        t = search.generation + 1
        world, offset = plan(t)
        vectors = [basis.weights(z) for z in search.ask()]
        motion, rows = env.run(world, offset, vectors)
        score = search.tell(motion, rows)
        elapsed = time.monotonic() - start
        ledger.append(
            dict(
                step=t,
                world=world,
                offset=offset,
                dynamics=[fingerprint(x) for x in vectors],
                motion=torch.tensor(motion, dtype=torch.int16),
                rows=torch.tensor(rows, dtype=torch.int16),
                score=score.tolist(),
                seconds=elapsed,
            )
        )
        print("GEN", t, world, round(elapsed, 4), round(float(score.max()), 5), flush=True)
        if t % 8 == 0:
            print("UPDATE", search.decisions[-1], flush=True)
        if t in SNAPSHOTS:
            snapshot(primary, basis, search, ledger, out, inputs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("models", "inputs", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--stop", required=True, type=int, choices=(20, STEPS))
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--checkpoint")
    train(**vars(ap.parse_args()))

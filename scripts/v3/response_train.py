"""Select a single core on fresh, paired training episodes after offline calibration.

No candidate identity, controller selection, score or bank evaluation is part of
the actor. Each individual rollout uses unchanged, original circuit inference.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    PLASTIC,
    WORLD_VERSION,
    changes,
    check_anatomy,
    fingerprint,
    frozen_fingerprint,
    install,
    load_circuit,
)
from flytrack_v3.response_search import ALGORITHM, HORIZON, POP, SAVES, STEPS, N, compare, plan
from flytrack_v3.stability import quiet

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_io import read, save_state, write_new
from scripts.v3.circuit_world import DEV
from scripts.v3.direct_rollout import TrainingEpisodes
from scripts.v3.direct_train import ANCHOR, control_audit, precision
from scripts.v3.recovery_eval import CONFLICT, CONFLICT_REVISION, restore
from scripts.v3.step2_report import require

BANK = "63f5f7bda9583fd285f784430c17b80cc09ac77398d92b34cc11d306892f50a0"
NAMES = ("conflict", "boost", "cohere", "dspace", "djoint", "bridge", "both", "pulse")
REGISTRATION = "b99b170fd2e9a0ff650ae1cac9769fd55291fe97"


def check_weights(core, ref, base, update):
    if set(update) != set(PLASTIC):
        raise ValueError("three vectors required")
    for k, radius in zip(PLASTIC, (0.75, 20.0, 10.0), strict=True):
        v = update[k]
        require(
            v.shape == base[k].shape
            and v.dtype == torch.float32
            and v.device.type == "cpu"
            and bool(v.isfinite().all())
            and float((v - ref[k]).abs().max()) <= radius + 1.0e-6,
            "out-of-range core",
        )
    idx = core.plastic_index.cpu()
    require(
        torch.equal(update[PLASTIC[0]][idx], base[PLASTIC[0]][idx]),
        "shared chemical gain altered twice",
    )
    raw = update[PLASTIC[0]][idx] + update[PLASTIC[1]]
    g = torch.nn.functional.softplus(raw)
    require(
        ((g >= core.plastic_lo.cpu()) & (g <= core.plastic_hi.cpu())).all().item(),
        "chemical gain out of range",
    )


class Policies:
    def __init__(self, c, inputs, revision):
        self.vo = changes(c.policy)
        m = restore(c, "conflict", inputs / "conflict", CONFLICT_REVISION)
        require(
            m["dynamics"] == ANCHOR
            and m["identity"]["parent"] == c.parent_digest
            and frozen_fingerprint(c.policy) == c.initial_frozen,
            "wrong parent",
        )
        self.base = changes(c.policy)
        path = inputs / "bank.npz"
        require(file_sha256(path) == BANK, "unregistered calibrated collection")
        with np.load(path, allow_pickle=False) as z:
            require(
                set(z.files) == {"names", *PLASTIC}
                and tuple(z["names"]) == NAMES
                and len(NAMES) == POP
                and NAMES[0] == "conflict",
                "wrong roster",
            )
            stack = {k: torch.from_numpy(z[k].copy()) for k in PLASTIC}
        require(all(v.shape[0] == POP for v in stack.values()), "unregistered candidate count")
        self.bank = [{k: v[j].clone() for k, v in stack.items()} for j in range(POP)]
        for item in self.bank:
            check_weights(c.policy.core, self.vo, self.base, item)
        self.hashes = list(map(fingerprint, self.bank))
        require(
            self.hashes[0] == ANCHOR and len(set(self.hashes)) == POP,
            "missing reference or duplicate",
        )
        self.identity = dict(
            algorithm=ALGORITHM,
            study="circuit-development",
            revision=revision,
            protocol=file_sha256(DEV),
            registration=REGISTRATION,
            variant="VO2",
            seed=1,
            frozen_version=FROZEN_VERSION,
            world_version=WORLD_VERSION,
            parent=c.parent_digest,
            original=c.initial_dynamics,
            frozen=c.initial_frozen,
            anchor=ANCHOR,
            anchor_checkpoint=CONFLICT["checkpoint.pt"],
            bank=BANK,
            names=list(NAMES),
            candidates=self.hashes,
            config=dict(
                generations=STEPS, number_of_policies=POP, episodes=N, episode_steps=HORIZON
            ),
            development_only=True,
        )


def decide(ledger):
    cache = []
    history = []
    for i, item in enumerate(ledger, 1):
        require(
            set(item) == {"motion", "rows", "world", "step", "offset", "seconds"}
            and item["motion"].dtype == item["rows"].dtype == torch.int16
            and 0 < item["seconds"] < 3600,
            "invalid episode evidence",
        )
        cache.append({**item, "motion": item["motion"].numpy(), "rows": item["rows"].numpy()})
        if i in SAVES:
            history.append(compare(cache))
    require(
        len(ledger) in SAVES and history[-1]["step"] == len(ledger), "not at a checkpoint boundary"
    )
    return history


def verified(c, p, folder, step):
    require(step in SAVES, "unknown step")
    m = read(folder / "model_card.json")
    path = folder / "checkpoint.pt"
    require(
        m["identity"] == p.identity
        and m["step"] == step
        and file_sha256(path) == m["checkpoint"]
        and file_sha256(folder / "vectors.pt") == m["vectors"],
        "checkpoint manifest mismatch",
    )
    state = torch.load(path, weights_only=True, map_location="cpu")
    values = torch.load(folder / "vectors.pt", weights_only=True, map_location="cpu")
    require(state["identity"] == p.identity and len(state["ledger"]) == step, "wrong checkpoint")
    history = decide(state["ledger"])
    winner = history[-1]["winner"]
    check_weights(c.policy.core, p.vo, p.base, values)
    require(
        history == state["decisions"]
        and 0 < winner < POP
        and m["winner"] == NAMES[winner]
        and m["dynamics"] == state["dynamics"] == p.hashes[winner] == fingerprint(values),
        "selection mismatch",
    )
    audit = m["audit"]
    rest = audit["neutral"]
    priv = m["privilege_check"]
    back = m["replay"]
    require(
        audit["signed_graph_unchanged"]
        and audit["step"] == step
        and rest["eligible"]
        and rest["finite_64s"]
        and rest["dynamics"] == m["dynamics"]
        and rest["frozen"] == c.initial_frozen
        and priv["privileged_removed"]
        and priv["rejected"]
        and priv["bitwise"]
        and priv["steps"] == 32
        and priv["matched_products"] > 0
        and priv["action_error"] == 0
        and back["restoration_error"] == 0
        and back["rows"] == 16
        and back["vo2"] == c.initial_dynamics
        and back["reference"] == ANCHOR
        and back["ordered_products"] == 1200
        and m["env_steps"] == step * POP * N * HORIZON
        and m["live_steps"] == sum(int(a["rows"][:, :, 0].long().sum()) for a in state["ledger"]),
        "missing physiological or isolation evidence",
    )
    install(c.policy, values)
    check_anatomy(c.policy)
    require(frozen_fingerprint(c.policy) == c.initial_frozen, "changed frozen circuit")
    return history, state["ledger"], m


@torch.no_grad()
def check_core(c, values):
    install(c.policy, values)
    check_anatomy(c.policy)
    core = c.policy.core
    require(
        frozen_fingerprint(c.policy) == c.initial_frozen
        and torch.equal(core.weight_values().sign(), core.signed_fraction.sign())
        and float(core.time_constants().min()) >= 0.009999
        and float(core.time_constants().max()) <= 10.0,
        "structural or time constant change",
    )
    neutral = quiet(c)
    require(neutral["eligible"] and neutral["finite_64s"], "unstable core")
    return neutral


@torch.no_grad()
def snapshot(c, p, ledger, dest, inputs):
    t = len(ledger)
    d = dest / str(t)
    decisions = decide(ledger)
    winner = decisions[-1]["winner"]
    values = p.bank[winner]
    dynamics = p.hashes[winner]
    neutral = check_core(c, values)
    replay, priv = control_audit(c, p, values, inputs)
    require(fingerprint(changes(c.policy)) == dynamics, "inexact core restoration")
    state = dict(identity=p.identity, ledger=ledger, decisions=decisions, dynamics=dynamics)
    card = dict(
        identity=p.identity,
        step=t,
        winner=NAMES[winner],
        dynamics=dynamics,
        vectors=save_state(d / "vectors.pt", values),
        checkpoint=save_state(d / "checkpoint.pt", state),
        env_steps=t * POP * N * HORIZON,
        live_steps=sum(int(a["rows"][:, :, 0].long().sum()) for a in ledger),
        audit=dict(step=t, signed_graph_unchanged=True, neutral=neutral),
        replay=replay,
        privilege_check=priv,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write_new(d / "model_card.json", card)
    verified(c, p, d, t)
    print("SAVED", t, dynamics, card["live_steps"], flush=True)


@torch.no_grad()
def train(models, inputs, out, revision, stop, resume=None, checkpoint=None):
    precision()
    torch.manual_seed(428211)
    arms = [load_circuit(models, REGISTRY, "VO2", 1, "cuda") for _ in range(POP)]
    c = arms[0]
    p = Policies(c, inputs, revision)
    require(
        stop in (20, STEPS) and (stop == 20) == (resume is None),
        "u20 must be independently verified",
    )
    ledger = []
    if resume is not None:
        require(file_sha256(resume / "checkpoint.pt") == checkpoint, "wrong resume payload")
        start = read(resume / "model_card.json")["step"]
        require(start in SAVES[:-1], "not resumable")
        _, ledger, _ = verified(c, p, resume, start)
    for j, values in enumerate(p.bank):
        guard = check_core(c, values)
        print("REST", j, guard["dynamics"], guard["neutral"][-1]["drift"], flush=True)
    _, priv = control_audit(c, p, p.base, inputs)
    print("REPLAY_PREFLIGHT", priv, flush=True)
    env = TrainingEpisodes(arms)
    for j, world in enumerate(("wind", "v1compat")):
        start = time.monotonic()
        env.run(world, 32600 + 100 * j, [p.base] * POP, check_duplicates=True)
        print("DUPLICATES", world, round(time.monotonic() - start, 3), flush=True)
    while len(ledger) < stop:
        t = len(ledger) + 1
        start = time.monotonic()
        world, offset = plan(t)
        motion, rows = env.run(world, offset, p.bank)
        elapsed = time.monotonic() - start
        ledger.append(
            dict(
                step=t,
                world=world,
                offset=offset,
                motion=torch.tensor(motion, dtype=torch.int16),
                rows=torch.tensor(rows, dtype=torch.int16),
                seconds=elapsed,
            )
        )
        print("GEN", t, world, round(elapsed, 4), flush=True)
        if t in SAVES:
            snapshot(c, p, ledger, out, inputs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "inputs", "out", "resume"):
        cli.add_argument("--" + name, type=Path, required=name != "resume")
    cli.add_argument("--revision", required=True)
    cli.add_argument("--stop", type=int, choices=(20, STEPS), required=True)
    cli.add_argument("--checkpoint")
    train(**vars(cli.parse_args()))

"""Rebuild the training audit from the sealed Wave 1 checkpoints without running the actor."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from flytrack_v3 import ppo_wave as wave

from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_ppo import parameters
from scripts.v3.step2_report import require
from scripts.v3.step2_verify import audit_replay, unpack, warm_state
from scripts.v3.wave1_eval import A3, PARENT_REVISION, check_arm

UNITS = (20, 96, 192, 288, 306)
SEED = 1_240_100_000


def permutations(history, rows=1024, seed=SEED):
    # Shuffling is by environment, once per epoch, not per minibatch. Longer
    # horizons intentionally consume fewer permutations at the same budget.
    generator = torch.Generator().manual_seed(seed ^ 0x0BB0)
    for row in history:
        for _ in range(int(row["epochs_run"])):
            torch.randperm(rows, generator=generator, device="cpu")
    return generator.get_state()


def check_identity(card, parent, arm, unit, rev):
    cfg = wave.configure(parameters(256, 306), arm)
    step = wave.count(cfg, unit)
    check_arm(parent, "a3", PARENT_REVISION)
    expected = dict(parent["identity"], algorithm=wave.ALGORITHM, config=cfg, revision=rev)
    require(
        parent["checkpoint"] == A3 and card["identity"] == expected,
        "different training identity from A-3",
    )
    audit = card["audit"]
    neutral = audit["neutral"]
    require(
        card["env_steps"] == unit * 32768
        and card["step"] == audit["step"] == step
        and audit["signed_graph_unchanged"]
        and neutral["eligible"]
        and neutral["finite_64s"]
        and neutral["dynamics"] == card["dynamics"]
        and neutral["frozen"] == expected["frozen"]
        and card["privilege_check"]["privileged_removed"]
        and card["privilege_check"]["action_error"] == 0
        and card["privilege_check"]["steps"] == wave.update_config(cfg, step - 1)["rollout_steps"],
        "unqualified record or budget",
    )
    if unit == 20:
        require(
            card["actor_steps"] == 0
            and card["critic_steps"] == 640
            and card["dynamics"] == wave.DYNAMICS,
            "unexpected warmup",
        )
    if unit == 306:
        check_arm(card, arm, rev)
    return step


def warm_deltas(first, current):
    out = {}
    for k, x in first.items():
        y = current[k]
        require(x.shape == y.shape and x.dtype == y.dtype, "unexpected warmup state")
        d = (x.double() - y.double()).abs()
        out[k] = dict(
            same=torch.equal(x, y),
            n=x.numel(),
            changed=int(d.count_nonzero()),
            mae=float(d.mean()),
            max=float(d.max()),
        )
    require(
        all(out[k]["same"] for k in ("weights", "sample_rng", "mix_rng")),
        "actor or rollout randomness changed",
    )
    return out


def measurements(arm, history):
    def mean(k, rows):
        return sum(r[k] for r in rows) / len(rows)

    if arm == "heading":
        return dict(
            mean_cost=mean("heading_cost", history),
            peak=max(r["heading_peak"] for r in history),
            active=mean("heading_active", history),
            eligible=mean("heading_eligible", history),
            original_reward=mean("reward_per_step", history),
            with_cost=mean("heading_reward", history),
        )
    if arm == "advisor":
        decisions = history[20:]

        def group(name):
            n = "advisor_" + name + "_n"
            k = "advisor_" + name + "_weight"
            total = sum(r[n] for r in decisions)
            return dict(
                n=int(total),
                mean_weight=sum(r[k] * r[n] for r in decisions) / total if total else None,
            )

        return (
            dict(
                aligned=group("aligned"),
                conflict=group("conflict"),
                updates=len(decisions),
                mean_over_updates={
                    k: mean("advisor_" + k, decisions)
                    for k in ("speed", "turn", "policy", "speed_error", "turn_error")
                },
                support={
                    axis: int(sum(r[f"advisor_{axis}_support"] for r in decisions))
                    for axis in wave.AXES
                },
            )
            if decisions
            else {}
        )
    return {}


@torch.no_grad()
def audit(root, *, warmup=False):
    torch.set_num_threads(1)
    revision = (root / "revision").read_text().strip()
    parent = read(root / "inputs/a3-model_card.json")
    decision = read(root / "inputs/decision.json")
    require(
        decision["selection"] == "r128" and decision["revision"] == revision,
        "missing locked fourth arm",
    )
    units = UNITS[:1] if warmup else UNITS
    first = None
    starts = None
    results = {}
    for arm in wave.ARMS:
        cfg = wave.configure(parameters(256, 306), arm)
        prev = []
        receipts = {}
        for unit in units:
            n = wave.count(cfg, unit)
            card, state = unpack(root, arm, n, unit=unit)
            require(
                check_identity(card, parent, arm, unit, revision) == n, "learner step out of sync"
            )
            rows = state["history"]
            require(rows[: len(prev)] == prev and len(rows) == n, "history changed across restart")
            require(
                torch.equal(permutations(rows), state["update_rng"]),
                "permutation generator mismatch",
            )
            prev = rows
            if unit == 20:
                now = warm_state(state)
                if first is None:
                    first = now
                diff = warm_deltas(first, now)
                del now
            replay = audit_replay(card)
            idx = card["replay"]["sequence_indices"]
            if starts is None:
                starts = idx
            require(starts == idx, "different rollback probes")
            bad = [
                int((~torch.isfinite(v["state"]["puff_xy"])).sum())
                for v in state["collector"]["worlds"]
            ]
            require(bad == [0, 0, 0, 0], "nonfinite puff locations")
            receipts[str(unit)] = dict(
                updates=n,
                env_steps=card["env_steps"],
                actor=card["actor_steps"],
                critic=card["critic_steps"],
                permutations=sum(int(r["epochs_run"]) for r in rows),
                checkpoint=card["checkpoint"],
                dynamics=card["dynamics"],
                seconds=card["fit_seconds"],
                tau_s=card["audit"]["tau_s"],
                gain=card["audit"]["gain"],
                neutral=card["audit"]["neutral"]["neutral"][-1],
                nonfinite_xy=bad,
                privilege_error=card["privilege_check"]["action_error"],
                final_kl=card["last_update"]["checkpoint_approx_kl"],
                peak_mib=card["peak_allocated_mib"],
            )
            del state
            print("VERIFIED", arm, unit, n, card["checkpoint"][:12], flush=True)
        results[arm] = dict(
            cards=receipts, warm_vs_heading=diff, measures=measurements(arm, prev), **replay
        )
    return dict(
        revision=revision,
        arms=results,
        units=units,
        parent=A3,
        reference_identity=hashlib.sha256(
            json.dumps(parent["identity"], sort_keys=True).encode()
        ).hexdigest(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--warmup", action="store_true")
    args = ap.parse_args()
    print(write_new(args.out, audit(args.root, warmup=args.warmup)))

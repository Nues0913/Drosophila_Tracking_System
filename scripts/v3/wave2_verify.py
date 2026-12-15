"""Rebuild the training audit from the sealed Wave 2 checkpoints without running the actor."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_wave2 as wave

from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_ppo import parameters
from scripts.v3.step2_report import model_for, require
from scripts.v3.step2_verify import audit_replay, unpack, warm_state
from scripts.v3.wave1_verify import permutations, warm_deltas
from scripts.v3.wave2_bias import active, install_bias
from scripts.v3.wave2_eval import A3, PARENT_REVISION, check_arm

UNITS = (20, 96, 192, 288, 306)


def check_identity(card, parent, arm, unit, rev):
    cfg = wave.configure(parameters(256, 306), arm)
    step = unit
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
        and (
            (
                active(card)
                and neutral["frozen"] == audit["actual_nonvector_hash"]
                and audit["frozen_after_factor_removal"] == expected["frozen"]
            )
            or (
                not active(card)
                and neutral["dynamics"] == card["dynamics"]
                and neutral["frozen"] == expected["frozen"]
            )
        )
        and card["privilege_check"]["privileged_removed"]
        and card["privilege_check"]["action_error"] == 0
        and card["privilege_check"]["steps"] == cfg["rollout_steps"],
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


def measurements(arm, history):
    rows = history[20:]
    if not rows:
        return {}
    counts = {k: sum(row[k] for row in rows) for k in wave.FIELDS.get(arm, ())}
    if arm == "conflict":
        require(counts["w2_conflict"] > 0 and counts["w2_regained"] > 0, "empty treatment")
    if arm == "brake":
        require(counts["w2_mass"] > 0 and counts["w2_loss"] > 0, "no brake support")
        counts["mean_weighted_excess"] = counts["w2_excess"] / counts["w2_mass"]
        counts["mean_loss"] = counts["w2_loss"] / len(rows)
    return dict(
        updates=len(rows),
        first_zero=next((r["update"] for r in rows if r["kick_lambda"] == 0), None),
        actor_weight_sum=sum(r["kick_lambda"] for r in rows),
        **counts,
    )


@torch.no_grad()
def audit(root, *, warmup=False):
    torch.set_num_threads(1)
    revision = (root / "revision").read_text().strip()
    parent = read(root / "inputs/a3-model_card.json")
    decision = read(root / "inputs/decision.json")
    require(
        decision["selection"] == list(wave.ARMS)
        and decision["registration"] == wave.REGISTRATION
        and decision["holdout"] == wave.HOLDOUT
        and decision["revision"] == revision
        and decision["precheck"] == file_sha256(root / "inputs/precheck.json"),
        "missing locked treatments or precheck",
    )
    units = UNITS[:1] if warmup else UNITS
    first = None
    starts = None
    results = {}
    for arm in wave.ARMS:
        prev = []
        receipts = {}
        for unit in units:
            n = unit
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
            if active(card):
                c = model_for(root)
                install_bias(c, card, state["weights"])
                receipts[str(unit)]["bias"] = dict(
                    **card["audit"]["updates"][wave.BIAS],
                    baseline=card["audit"]["frozen_after_factor_removal"],
                    actual=card["audit"]["actual_nonvector_hash"],
                    rescue=card["factor_replay"]["restoration_error"],
                )
                del c
            del state
            print("VERIFIED", arm, unit, n, card["checkpoint"][:12], flush=True)
        results[arm] = dict(
            cards=receipts, warm_vs_conflict=diff, measures=measurements(arm, prev), **replay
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

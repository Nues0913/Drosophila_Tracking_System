"""Verify the sealed bias trio. No training, selection or policy replay here."""

import argparse
import hashlib
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_bias3 as b
from flytrack_v3 import ppo_wave2 as prior

from scripts.v3.bias3_eval import PINS, verify_card
from scripts.v3.bias3_gate import eligible
from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_ppo import parameters
from scripts.v3.step2_report import model_for, require
from scripts.v3.step2_verify import audit_replay, unpack, warm_state
from scripts.v3.wave1_verify import permutations, warm_deltas
from scripts.v3.wave2_bias import active, install_bias
from scripts.v3.wave2_verify import UNITS


def selected(root):
    decision = read(root / "inputs/decision.json")
    pre = root / "inputs/precheck.json"
    data = read(pre)
    arms = eligible(data["worlds"])
    revision = (root / "revision").read_text().strip()
    require(
        data["registration"] == b.REGISTRATION
        and data["decision"] == arms
        and decision
        == dict(
            registration=b.REGISTRATION,
            precheck=file_sha256(pre),
            revision=revision,
            holdout=b.HOLDOUT,
            selection=arms["selection"],
        ),
        "unregistered or ineligible treatment",
    )
    return arms["selection"], revision


def identity(card, parent, arm, step, revision):
    cfg = b.configure(parameters(256, 306), arm)
    expected = dict(parent["identity"], algorithm=b.ALGORITHM, config=cfg, revision=revision)
    audit = card["audit"]
    n = audit["neutral"]
    require(
        card["identity"] == expected
        and step == card["step"] == audit["step"]
        and card["env_steps"] == 32768 * step
        and audit["signed_graph_unchanged"]
        and n["eligible"]
        and n["finite_64s"]
        and card["privilege_check"]["privileged_removed"]
        and card["privilege_check"]["action_error"] == 0
        and card["privilege_check"]["steps"] == cfg["rollout_steps"],
        "different cohort, failed safety check or wrong budget",
    )
    if step == 20:
        require(
            not active(card)
            and n["dynamics"] == card["dynamics"] == prior.DYNAMICS
            and n["frozen"] == expected["frozen"]
            and card["actor_steps"] == 0
            and card["critic_steps"] == 640,
            "incorrect critic warmup",
        )
    else:
        require(
            active(card)
            and n["frozen"] == audit["actual_nonvector_hash"]
            and audit["frozen_after_factor_removal"] == expected["frozen"]
            and card["factor_replay"]["restoration_error"] == 0,
            "unexplained frozen change or bias rollback failed",
        )
    if step == 306:
        verify_card(card, arm, revision)


def gradients(trace, history, cfg):
    """Reconcile every actual Adam minibatch with each rollout's four recorded averages."""
    counts = [cfg["minibatches"] * int(r["epochs_run"]) for r in history[20:]]
    require(sum(counts) == len(trace), "missing optimizer exposures")
    result = dict(samples=len(trace), sha256=hashlib.sha256(trace.numpy().tobytes()).hexdigest())
    if not counts:
        return result
    avg = torch.stack([q[:, :4].mean(0) for q in trace.split(counts)])
    seen = torch.tensor([[r["b3_" + k] for k in b.FIELDS[:4]] for r in history[20:]])
    require(torch.allclose(avg, seen, rtol=2e-5, atol=1e-6), "gradient averages changed")
    require(
        torch.allclose(trace[:, :2].clamp_max(b.CLIP), trace[:, 2:4], rtol=1e-5, atol=2e-6),
        "missing group or unexpected second clip",
    )
    result["clipped"] = {g: int((trace[:, i] > b.CLIP).sum()) for i, g in enumerate(b.GROUPS)}
    result["mean"] = dict(zip(b.FIELDS, trace.double().mean(0).tolist(), strict=True))
    result["last"] = dict(zip(b.FIELDS, trace[-1].tolist(), strict=True))
    return result


def summary(arm, history):
    rows = history[20:]
    extra = {}
    if rows and arm != "split":
        extra.update({k: sum(r[k] for r in rows) for k in b.COUNTS})
        extra["b3_loss"] /= len(rows)
        extra["exposures"] = sum(r["b3_selected"] * r["epochs_run"] for r in rows)
    if rows and arm == "combine":
        extra.update({k: sum(r[k] for r in rows) for k in prior.FIELDS["conflict"]})
    return dict(updates=len(rows), **extra)


@torch.no_grad()
def audit(root, warmup=False):
    torch.set_num_threads(1)
    arms, rev = selected(root)
    pin = root / "inputs/a3-model_card.json"
    require(file_sha256(pin) == PINS["a3"][0], "wrong reference")
    parent = read(pin)
    verify_card(parent, "a3", rev)
    first = starts = None
    results = {}
    for arm in arms:
        entries = {}
        prev = []
        grad = torch.empty((0, len(b.FIELDS)))
        for step in UNITS[:1] if warmup else UNITS:
            card, state = unpack(root, arm, step)
            identity(card, parent, arm, step, rev)
            rows = state["history"]
            require(
                rows[: len(prev)] == prev
                and len(rows) == step
                and torch.equal(permutations(rows), state["update_rng"]),
                "history or RNG drift",
            )
            prev = rows
            sample = state["bias3"]["trace"]
            require(torch.equal(sample[: len(grad)], grad), "altered optimizer trace on restart")
            grad = sample
            if step == 20:
                now = warm_state(state)
                if first is None:
                    first = now
                diff = warm_deltas(first, now)
                require(diff["update_rng"]["same"], "different actor shuffle")
                del now
            replay = audit_replay(card)
            idx = card["replay"]["sequence_indices"]
            if starts is None:
                starts = idx
            require(idx == starts, "different rollback probes")
            bad = [
                int((~torch.isfinite(v["state"]["puff_xy"])).sum())
                for v in state["collector"]["worlds"]
            ]
            require(bad == [0] * 4, "nonfinite puff locations")
            entry = entries[str(step)] = dict(
                updates=step,
                env_steps=card["env_steps"],
                actor=card["actor_steps"],
                critic=card["critic_steps"],
                checkpoint=card["checkpoint"],
                dynamics=card["dynamics"],
                seconds=card["fit_seconds"],
                neutral=card["audit"]["neutral"]["neutral"][-1],
                nonfinite_xy=bad,
                privilege_error=card["privilege_check"]["action_error"],
                peak_mib=card["peak_allocated_mib"],
                gradients=gradients(grad, rows, card["identity"]["config"]),
            )
            if step > 20:
                c = model_for(root)
                install_bias(c, card, state["weights"])
                entry["bias"] = dict(
                    **card["audit"]["updates"][prior.BIAS],
                    baseline=card["audit"]["frozen_after_factor_removal"],
                    actual=card["audit"]["actual_nonvector_hash"],
                    rescue=card["factor_replay"]["restoration_error"],
                )
                del c
            print("VERIFIED", arm, step, card["checkpoint"][:12], flush=True)
            del state
        results[arm] = dict(
            cards=entries, warm_vs_split=diff, measures=summary(arm, prev), **replay
        )
    return dict(revision=rev, arms=results, parent=parent["checkpoint"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--warmup", action="store_true")
    a = ap.parse_args()
    print(write_new(a.out, audit(a.root, a.warmup)))

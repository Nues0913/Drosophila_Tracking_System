"""Offline audit of each Step 2 training archive, including warmup divergence."""

import argparse
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import torch
from flytrack_v3.circuit import fingerprint

from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_ppo import verify_checkpoint
from scripts.v3.step2_eval import BASE, MODELS, check_arm, expected
from scripts.v3.step2_report import require, sealed_read, verify_receipt

TRAINED = MODELS[2:]
STEPS = (20, 48, 96, 144, 192, 240, 288, 306)


def audit_replay(card):
    summary = {}
    for key in ("replay", "stage1_replay"):
        r = card[key]
        require(
            math.isfinite(r["before"])
            and math.isfinite(r["after"])
            and r["after"] == r["rescued"]
            and r["restoration_error"] == 0
            and r["burn"] == 16
            and set(r["strata"]) == {"occluded", "visible"}
            and r["sequences"] == len(set(r["sequence_indices"])) == 16,
            "invalid rollback",
        )
        for values in r["strata"].values():
            require(
                values["before"]["steps"] == values["after"]["steps"] > 0
                and values["after"] == values["rescued"]
                and values["restoration_error"] == 0,
                "invalid stratified recovery",
            )
        summary[key] = r
    require(
        card["replay"]["sequence_indices"] == card["stage1_replay"]["sequence_indices"]
        and all(
            card["replay"]["strata"][k]["after"] == card["stage1_replay"]["strata"][k]["after"]
            for k in ["visible", "occluded"]
        ),
        "different probes",
    )
    return summary


def unpack(root, arm, step, *, unit=None):
    """For longer rollouts, archives use equivalent units and cards use real updates."""
    path, receipt = verify_receipt(root, f"{arm}-{step if unit is None else unit}")
    with zipfile.ZipFile(path) as z:
        card = json.loads(sealed_read(z, receipt, "model_card.json"))
        weights = torch.load(
            io.BytesIO(sealed_read(z, receipt, "vectors.pt")), map_location="cpu", weights_only=True
        )
        with io.BytesIO(sealed_read(z, receipt, "checkpoint.pt")) as f:
            state = torch.load(f, map_location="cpu", weights_only=True)
    require(
        card["checkpoint"] == receipt["inner"]["checkpoint.pt"]
        and card["vectors"] == receipt["inner"]["vectors.pt"]
        and fingerprint(weights) == card["dynamics"]
        and state["step"] == step == card["step"]
        and state["history"][-1] == card["last_update"],
        "checkpoint mismatch",
    )
    verify_checkpoint(state, card, card["identity"])
    return card, state


def warm_state(state):
    d = {k: state[k] for k in ["rest", "teacher_rest", "update_rng"]}
    for key in ("critic", "weights"):
        d[key] = torch.cat([v.flatten() for _, v in sorted(state[key].items())])
    for key in ("sample_rng", "mix_rng", "central", "teacher_central"):
        d[key] = state["collector"][key]
    return d


def deltas(first, other):
    out = {}
    for name, x in first.items():
        y = other[name]
        require(x.shape == y.shape and x.dtype == y.dtype, "missing warm state")
        diff = (x.double() - y.double()).abs()
        out[name] = dict(
            same=torch.equal(x, y),
            changed=int((diff != 0).sum()),
            n=x.numel(),
            mae=float(diff.mean()),
            max=float(diff.max()),
        )
    require(
        all(out[k]["same"] for k in ("weights", "sample_rng", "mix_rng", "update_rng")),
        "different actors or random generator states",
    )
    return out


def treatment(history, arm):
    # Count optimizer exposures across epochs. These are not distinct environmental steps.
    extra = [r for r in history if "step2_loss" in r]
    if arm == "a3" or len(history) == 20:
        require(not extra, "active before treatment")
        return None
    require(extra == history[20:], "missing treatment updates")
    counts = {
        k: sum(int(r["step2_" + k]) for r in extra) for k in ["batches", "puff", "wind", "samples"]
    }
    optim = sum(8 * int(r["epochs_run"]) for r in extra)
    weighted = sum(r["step2_loss"] * 8 * r["epochs_run"] for r in extra)
    return dict(
        **counts,
        optimizer_steps=optim,
        mean_loss=weighted / optim,
        positive_updates=sum(r["step2_loss"] > 0 for r in extra),
        actor_updates=len(extra),
    )


def check_card(card, arm, step, rev):
    meta = card["identity"]
    require(
        meta["revision"] == rev
        and meta["seed"] == 1
        and meta["variant"] == "VO2"
        and meta["stage1"] == "24b11d37ef27b72174b6c052d883cdb3ab6a470fd5ccde6fc9ac43d624ab3452"
        and meta["original"] == BASE
        and meta["config"] == expected(arm)
        and meta["collection_seed"] == 1240100000
        and meta["kl_reference"]["mode"] == "vo2"
        and meta["device"] == "cuda"
        and card["env_steps"] == 32768 * step,
        "unexpected arm or budget",
    )
    require(
        card["audit"]["signed_graph_unchanged"]
        and card["audit"]["neutral"]["finite_64s"]
        and card["audit"]["neutral"]["eligible"]
        and card["audit"]["neutral"]["dynamics"] == card["dynamics"]
        and card["privilege_check"]["privileged_removed"]
        and card["privilege_check"]["action_error"] == 0,
        "failed safety audit",
    )
    if step == 20:
        require(
            card["actor_steps"] == 0 and card["critic_steps"] == 640 and card["dynamics"] == BASE,
            "changed warm actor",
        )
    if step == 306:
        check_arm(card, arm, rev)
    return {k: v for k, v in meta.items() if k != "config"}


@torch.no_grad()
def audit(root, steps=STEPS):
    torch.set_num_threads(1)
    rev = (root / "revision").read_text().strip()
    out = {}
    first = None
    ref = None
    starts = None
    warm_hist = {}
    for arm in TRAINED:
        prev = []
        cards = {}
        for step in steps:
            card, state = unpack(root, arm, step)
            common = check_card(card, arm, step, rev)
            if ref is None:
                ref = common
            require(common == ref, "changed training identity")
            history = state["history"]
            require(len(history) == step and prev == history[: len(prev)], "history discontinuity")
            prev = history
            if step == 20:
                warm_hist[arm] = history
                warm = warm_state(state)
                if first is None:
                    first = warm
                diff = deltas(first, warm)
                del warm
            replay = audit_replay(card)
            ids = card["replay"]["sequence_indices"]
            if starts is None:
                starts = ids
            require(starts == ids, "new replay indices")
            cards[str(step)] = dict(
                checkpoint=card["checkpoint"],
                dynamics=card["dynamics"],
                actor=card["actor_steps"],
                critic=card["critic_steps"],
                seconds=card["fit_seconds"],
                tau_s=card["audit"]["tau_s"],
                gain=card["audit"]["gain"],
                quiet=card["audit"]["neutral"]["neutral"][-1],
                nonfinite_xy=[
                    int((~torch.isfinite(v["state"]["puff_xy"])).sum())
                    for v in state["collector"]["worlds"]
                ],
            )
            del state
            print("VERIFIED", arm, step, card["checkpoint"][:12], flush=True)
        out[arm] = dict(cards=cards, warm_vs_a3=diff, exposure=treatment(prev, arm), **replay)
    spread = {
        k: max(
            max(h[i][k] for h in warm_hist.values()) - min(h[i][k] for h in warm_hist.values())
            for i in range(20)
        )
        for k in ["reward_per_step", "value_loss"]
    }
    return dict(
        arms=out,
        revision=rev,
        steps=steps,
        matched_history=all(x == warm_hist["a3"] for x in warm_hist.values()),
        warm_spread=spread,
        training_identity_sha256=hashlib.sha256(
            json.dumps(ref, sort_keys=True).encode()
        ).hexdigest(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--warm-only", action="store_true")
    args = ap.parse_args()
    print(
        "VERIFIED_PACKETS",
        write_new(args.out, audit(args.root, (20,) if args.warm_only else STEPS)),
    )

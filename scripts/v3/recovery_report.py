"""CPU revalidation of registered training snapshots and paired pursuit outcomes."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_recovery as trial
from flytrack_v3.circuit import fingerprint, install

from scripts.v3.bias3_report import detail, kinematics, transition
from scripts.v3.circuit_gate import retention
from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_ppo import parameters
from scripts.v3.recovery_eval import CONFLICT, CONTROLS, MODELS, PANELS, verify_card
from scripts.v3.step2_report import (
    compare_models,
    measure_packet,
    model_for,
    require,
    sealed_read,
    verify_receipt,
)
from scripts.v3.step2_verify import audit_replay, unpack, warm_state
from scripts.v3.wave1_verify import permutations, warm_deltas
from scripts.v3.wave2_report import SEED, saturation

UNITS = (20, 96, 192, 288, 306)


def revision(root):
    rev = (root / "revision").read_text().strip()
    lock = read(root / "inputs/decision.json")
    require(
        lock
        == dict(
            revision=rev,
            registration=trial.REGISTRATION,
            selection=list(trial.ARMS),
            precheck=file_sha256(root / "inputs/precheck.json"),
            holdout=trial.HOLDOUT,
        ),
        "different registration or calibration",
    )
    return rev


def training_identity(card, reference, arm, n, rev):
    verify_card(reference, "conflict", rev)
    expected = dict(
        reference["identity"],
        algorithm=trial.ALGORITHM,
        config=trial.configure(parameters(256, 306), arm),
        revision=rev,
    )
    require(card["identity"] == expected, "changed budget, start, or training inputs")
    verify_card(card, arm, rev, n)


@torch.no_grad()
def audit(root, warm):
    torch.set_num_threads(1)
    rev = revision(root)
    parent = root / "inputs/conflict-model_card.json"
    require(file_sha256(parent) == CONFLICT["model_card.json"], "wrong reference")
    baseline = read(parent)
    units = UNITS[:1] if warm else UNITS
    first = start = None
    results = {}
    for arm in trial.ARMS:
        cards = {}
        previous = []
        for unit in units:
            card, state = unpack(root, arm, unit)
            training_identity(card, baseline, arm, unit, rev)
            rows = state["history"]
            require(
                rows[: len(previous)] == previous and len(rows) == unit, "checkpoint prefix changed"
            )
            require(torch.equal(permutations(rows), state["update_rng"]), "shuffle RNG changed")
            previous = rows
            if unit == 20:
                now = warm_state(state)
                if first is None:
                    first = now
                diff = warm_deltas(first, now)
                require(diff["update_rng"]["same"], "different warmup shuffle")
                del now
            replay = audit_replay(card)
            idx = card["replay"]["sequence_indices"]
            if start is None:
                start = idx
            require(start == idx, "different rollback windows")
            bad = [
                int((~torch.isfinite(q["state"]["puff_xy"])).sum())
                for q in state["collector"]["worlds"]
            ]
            require(bad == [0, 0, 0, 0], "non-finite plume state")
            cards[str(unit)] = dict(
                env_steps=card["env_steps"],
                actor=card["actor_steps"],
                critic=card["critic_steps"],
                checkpoint=card["checkpoint"],
                dynamics=card["dynamics"],
                seconds=card["fit_seconds"],
                tau_s=card["audit"]["tau_s"],
                neutral=card["audit"]["neutral"]["neutral"][-1],
                nonfinite_xy=bad,
                privilege_error=card["privilege_check"]["action_error"],
                final_kl=card["last_update"]["checkpoint_approx_kl"],
                peak_mib=card["peak_allocated_mib"],
            )
            del state
            print("VERIFIED", arm, unit, card["checkpoint"][:12], flush=True)
        active = previous[20:]
        metrics = {}
        if active:
            keys = {k for k in active[0] if k.startswith(("w2_", "recovery_", "barrier_"))}
            metrics = {k: sum(r[k] for r in active) / len(active) for k in sorted(keys)}
            primary = dict(
                barrier="barrier_cost_mean", pathwise="recovery_loss", impulse="recovery_loss"
            )
            require(metrics[primary[arm]] > 0 and metrics["w2_selected"] > 0, "empty treatment")
        results[arm] = dict(cards=cards, warm_vs_barrier=diff, actor_means=metrics, **replay)
    return dict(revision=rev, units=units, arms=results, reference=CONFLICT["checkpoint.pt"])


@torch.no_grad()
def report(root, arm, out):
    torch.set_num_threads(1)
    rev = revision(root)
    require(arm in MODELS, "unknown model")
    c = model_for(root)
    verified = c.initial_dynamics, None, None
    if arm != "vo2":
        if arm == "conflict":
            f = root / "inputs/conflict-model_card.json"
            require(file_sha256(f) == CONFLICT["model_card.json"], "incorrect reference")
            card = read(f)
            source = (root / "inputs/conflict-vectors.pt").read_bytes()
        else:
            packet, receipt = verify_receipt(root, arm + "-306")
            with zipfile.ZipFile(packet) as z:
                card = json.loads(sealed_read(z, receipt, "model_card.json"))
                source = sealed_read(z, receipt, "vectors.pt")
            require(card["checkpoint"] == receipt["inner"]["checkpoint.pt"], "unlinked snapshot")
            training_identity(card, read(root / "inputs/conflict-model_card.json"), arm, 306, rev)
        verify_card(card, arm, rev)
        weights = torch.load(io.BytesIO(source), map_location="cpu", weights_only=True)
        meta = card["identity"]
        require(
            meta["parent"] == c.parent_digest
            and meta["frozen"] == c.initial_frozen
            and meta["kl_reference"]["dynamics"] == c.initial_dynamics
            and hashlib.sha256(source).hexdigest() == card["vectors"]
            and fingerprint(weights) == card["dynamics"],
            "changed actor",
        )
        verified = card["dynamics"], card["checkpoint"], card["vectors"]
        cap = saturation(weights["core.gain_theta"], c.policy.core.gain_theta, 0.25)
        install(c.policy, weights)
    digest = measure_packet(
        root, out, arm, rev, c, verified, PANELS, details=detail, performance_only=True
    )
    if arm != "vo2":
        write_new(out / arm / "projection.json", dict(gain_theta=cap))
    return digest


def fixed_controls(rows):
    """Absolute thresholds keep a small VO2 replay drift from loosening any gate."""
    require(len(rows) == 1024, "incomplete development panel")
    hidden = [r for r in rows if r["world"] == "wind" and r["scenario"] == "occlusion"]
    counts = {}
    for key, seq in (
        ("occlusion", hidden),
        ("curved", [r for r in hidden if r["motion"] == "curved"]),
        ("wander", [r for r in hidden if r["motion"] == "wander"]),
        ("pooled_normal", [r for r in rows if r["scenario"] == "normal"]),
        ("non_occluded", [r for r in rows if r["scenario"] != "occlusion"]),
    ):
        counts[key] = dict(
            n=len(seq),
            success=sum(r["outcome"] == "success" for r in seq),
            collision=sum(r["collision"] for r in seq),
        )
    require(
        [v["n"] for v in counts.values()] == [128, 64, 64, 256, 768], "incomplete absolute gate"
    )
    checks = dict(
        success_gain=counts["occlusion"]["success"] >= 35,
        collision_reduction=counts["occlusion"]["collision"] <= 41,
        curved=counts["curved"]["success"] >= 12 and counts["curved"]["collision"] <= 33,
        wander=counts["wander"]["success"] >= 10 and counts["wander"]["collision"] <= 28,
        pooled_normal=counts["pooled_normal"]["success"] >= 243,
        pooled_non_occluded_contacts=counts["non_occluded"]["collision"] <= 37,
    )
    return checks, counts


def decision(root, out):
    rev = revision(root)
    index = read(out / "comparisons.json")
    require(
        index["intervals"]["seed"] == SEED and set(index["models"]) == set(MODELS), "changed panel"
    )
    data = {}
    for name in MODELS:
        f = out / name / "model.json"
        require(file_sha256(f) == index["models"][name], "changed report")
        data[name] = read(f)["episodes"]
    results = {}
    for name in MODELS:
        rows = data[name]
        fixed, counts = fixed_controls(rows["1000"])
        entry = results[name] = dict(counts=counts, kinematics={}, transitions={})
        for off, panel in PANELS.items():
            table = entry["kinematics"][str(off)] = {}
            for world in sorted({w for w, _ in panel}):
                seq = [
                    r
                    for r in rows[str(off)]
                    if r["world"] == world and r["scenario"] == "occlusion"
                ]
                require(len(seq) == 128, "unpaired kinematic rows")
                table[world] = {k: kinematics(seq, k) for k in ("chase", "near")}
        for left in CONTROLS:
            if left == name:
                break
            key = left + "-to-" + name
            f = out / "pairs" / (key + ".json")
            require(file_sha256(f) == index["comparisons"][key]["sha256"], "unmatched pair")
            paired = read(f)
            if left == "vo2":
                relative = paired["six"]["checks"]
                require(relative.keys() == fixed.keys(), "criterion revision")
                checks = {k: bool(relative[k] and fixed[k]) for k in fixed}
                entry.update(
                    relative=relative,
                    absolute=fixed,
                    six=checks,
                    passed=all(checks.values()),
                    retention=retention(paired["comparisons"]["1000"]),
                    projection=read(out / name / "projection.json"),
                )
            entry["transitions"][left] = {
                str(off): {
                    w: transition(data[left][str(off)], rows[str(off)], w)
                    for w in sorted({w for w, _ in panel})
                }
                for off, panel in PANELS.items()
            }
        if name in trial.ARMS:
            wind = entry["transitions"]["conflict"][str(trial.HOLDOUT)]["wind"]
            a = entry["kinematics"]
            require(len(a) == len(PANELS), "missing transfer panel")

            def collisions(m):
                return sum(
                    row["collision"]
                    for row in data[m][str(trial.HOLDOUT)]
                    if row["world"] == "wind" and row["scenario"] == "occlusion"
                )

            entry["replicated"] = wind["gained"] > wind["lost"] and collisions(name) <= collisions(
                "conflict"
            )

    def priority(name):
        info = results[name]
        q = info["counts"]["occlusion"]
        return (
            not info["replicated"],
            not info["retention"]["eligible"],
            -q["success"],
            q["collision"],
            name,
        )

    passed = sorted([name for name in trial.ARMS if results[name]["passed"]], key=priority)
    return write_new(
        out / "decision.json",
        dict(
            registration=trial.REGISTRATION,
            revision=rev,
            models=results,
            holdout=trial.HOLDOUT,
            six_pass=passed,
            confirmed=[name for name in passed if results[name]["replicated"]],
        ),
    )


def run(root, out, arm):
    if arm in ("warm", "training"):
        return write_new(out / (arm + ".json"), audit(root, arm == "warm"))
    if arm == "compare":
        return compare_models(
            root, out, MODELS, PANELS, (("vo2", MODELS[1:]), ("conflict", trial.ARMS)), seed=SEED
        )
    if arm == "decision":
        return decision(root, out)
    return report(root, arm, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--arm", choices=(*MODELS, "warm", "training", "compare", "decision"), required=True
    )
    print("VERIFIED", run(**vars(parser.parse_args())), flush=True)

"""Validation of the frozen circuit. Perturbations exist only in this test fixture."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.eval.runner import json_line, run_episodes, to_records
from flytrack_v3.circuit import (
    PLASTIC,
    changes,
    fingerprint,
    frozen_fingerprint,
    install,
    load_circuit,
    observations,
)
from flytrack_v3.deterministic import MatchedInference, disable_tf32
from flytrack_v3.diagnostics import Recorder
from flytrack_v3.lesions import Perturbation

from scripts.v3.circuit_audit import REGISTRY, identical
from scripts.v3.circuit_intervene import ONSET, PAIR, RELEASE, Experiment, evaluate_pairs
from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.circuit_probe import cases, difference, response
from scripts.v3.circuit_world import settings, simulation
from scripts.v3.fixed_eval import SPEC_HASH, certified_actor, episode_seeds, registration
from scripts.v3.fixed_summary import compare_family
from scripts.v3.fixed_summary import family as hardware_family

SEEDS = (3901, 3902, 3903)
TARGETS = ("silence/PFL3", "feedback/PFNa")
RESET = ("reset_core", "reset_frontend", "reset_orn")
VERSION = "fixed-window-1"


def block_names():
    return {
        **{target: (target, *(f"matched_{target}/{j}" for j in SEEDS)) for target in TARGETS},
        "rewire": tuple(f"rewire/{j}" for j in SEEDS),
        "memory": RESET,
    }


def restoration(p, trial):
    """Undo the perturbation in a fresh branch at the same pre-treatment state."""
    reference = Perturbation.create(p)
    if trial.description["kind"] in ("cut", "silence"):
        # Restore the actual deleted edge values, retaining all other entries.
        original = reference.matrix.values()
        repaired = trial.matrix.clone()
        changed = repaired.values() != original
        if not changed.any() or (repaired.values()[changed] != 0).any():
            raise ValueError("the original effective projection was not removed")
        repaired.values()[changed] = original[changed]
        if not torch.equal(
            repaired.crow_indices(), reference.matrix.crow_indices()
        ) or not torch.equal(repaired.col_indices(), reference.matrix.col_indices()):
            raise ValueError("unexpected layout change")
        reference.matrix = repaired
    elif trial.description["kind"] == "rewire":
        if not trial.description["changed_edges"]:
            raise ValueError("no disruption")
        # Reinstate the original pre/post mapping together with its sorted weights.
        reference.layout = p.core.csr
        reference.matrix = reference.layout.matrix(p.core.weight_values().clone())
    else:
        raise ValueError("no intervention to restore")
    if not torch.equal(reference.matrix.values(), p.core.weight_values()):
        raise ValueError("failure restoring original weights")
    return reference


def build_block(p, selected, operators):
    out = {"intact": None, "sham": Perturbation.create(p)}
    for name in selected:
        if name in RESET:
            out[name] = None
        elif name in operators:
            out[name] = operators[name]
    if selected != RESET and selected[0] in out:
        out["restored"] = restoration(p, out[selected[0]])
    if len(out) <= 2:
        raise ValueError("no available intervention")
    return out


def sample_codes(circuit, seed):
    p = circuit.policy
    device = p.log_std.device
    ids = episode_seeds(seed, "intervention")[:8]
    width = len(ids)
    world = simulation(circuit.contract, "wind", "curved", ["occlusion"] * width, device)
    live = torch.ones(width, device=device, dtype=torch.bool)
    obs = world.reset(None, torch.tensor(ids, device=device, dtype=torch.long))
    p.refresh_rest_state(full=True)
    sensory, state = circuit.initial_state(width, device)
    codes = []
    for _ in range(ONSET + 40):
        code, sensory = p.sense(observations(obs, circuit.contract), sensory)
        step = p.forward_code(code, state)
        state = step.central_state
        nxt = world.step(step.dist.mode())
        live &= ~(nxt.terminated | nxt.truncated)
        obs = nxt.obs
        codes.append(code)
    # Termination only censors the test replay. No privileged variable is an actor input.
    return torch.stack(codes, 1)[live], [k for k, ok in zip(ids, live.tolist(), strict=True) if ok]


def onset(policy, codes):
    policy.refresh_rest_state(full=True)
    rest = policy.initial_central_state(len(codes), codes.device)
    return response(policy, codes[:, :ONSET], rest)[2]


def replay(circuit, base, codes, ids):
    """Re-run the identical observed prefix and suffix after each core rollback."""
    if not ids:
        return dict(eligible=False, reason="no complete 200-step prefix")
    p = circuit.policy
    weights = changes(p)
    initial = changes(base.policy)
    if base.initial_frozen != circuit.initial_frozen:
        raise ValueError("the readout or other frozen parameters changed")
    ref = onset(p, codes)
    suffix = codes[:, ONSET:]
    natural = response(p, suffix, ref)
    identical(natural, response(p, suffix, ref, Perturbation.create(p)))
    rollback = {}
    for key in (*PLASTIC, "all"):
        try:
            install(p, {k: initial[k] if key in (k, "all") else weights[k] for k in PLASTIC})
            result = response(p, suffix, onset(p, codes))
            rollback[key] = difference(natural, result)
        finally:
            install(p, weights)
        identical(natural, response(p, suffix, onset(p, codes)))
    if (
        fingerprint(changes(p)) != fingerprint(weights)
        or frozen_fingerprint(p) != circuit.initial_frozen
    ):
        raise ValueError("rollback did not restore the actor")
    return dict(
        eligible=True, episode_seeds=ids, window=len(suffix[0]), rollback=rollback, restored=True
    )


def operators(circuit, codes, ids):
    cfg = settings()[0]["interventions"]
    if cfg["graph_seeds"] != list(SEEDS):
        raise ValueError("matching seeds changed")
    p = circuit.policy
    ops = {}
    evidence = {}
    active = set().union(*block_names().values())
    if ids:
        pre = onset(p, codes)
        window = codes[:, ONSET:]
        reference = response(p, window, pre)
    for name, rule in cases(p, cfg):
        if "unavailable" in rule:
            evidence[name] = dict(available=False, reason=rule["unavailable"])
            continue
        trial = Perturbation.create(p, **rule)
        if name in active:
            ops[name] = trial
        item = dict(available=True, mask=trial.description)
        if ids:
            observed = response(p, window, pre, trial)
            item["effect"] = difference(reference, observed)
            restored = restoration(p, trial)
            identical(reference, response(p, window, pre, restored))
            item["restored"] = True
        evidence[name] = item
    if not all(k in ops for k in (*TARGETS, "rewire/3901")):
        raise ValueError("missing primary perturbation")
    return ops, evidence


def check_recovery(rows, data, arms, n):
    if "restored" not in arms:
        return None
    j = list(arms).index("restored")
    for key in ("command", "x", "live", "tracked", "contact", "d", "bearing"):
        if not torch.equal(data[key][:n], data[key][j * n : (j + 1) * n]):
            raise ValueError("reinstated graph did not recover " + key)
    if rows[:n] != rows[j * n : (j + 1) * n]:
        raise ValueError("different outcomes after full restoration")
    return True


def cell(circuit, seed, revision, world, motion, scene, arms):
    p = circuit.policy
    ids = episode_seeds(seed, "intervention")
    n = len(ids)
    actor = Experiment(circuit, arms, n)
    labels = [scene] * (n * len(arms))
    sim = simulation(circuit.contract, world, motion, labels, p.log_std.device)
    recorder = Recorder(sim, actor)
    result = run_episodes(recorder, actor, ids * len(arms), 1200, snapshot_step=ONSET)
    rows = to_records(
        result,
        [{"scenario": k} for k in labels],
        run_id=VERSION,
        variant="VO3",
        train_seed=seed,
        world=world,
        motion=motion,
        artifact_sha256=fingerprint(changes(p)),
        commit=revision,
    )
    data = recorder.finish(rows)
    restored = check_recovery(rows, data, arms, n)
    check = evaluate_pairs(rows, data, result.snapshot_xy, arms, ids)
    check["restored"] = restored
    check["sham_and_intact_complete"] = True
    for i, k in enumerate(arms):
        other = slice(i * n, (i + 1) * n)
        live = data["live"][other, ONSET:RELEASE] & data["live"][:n, ONSET:RELEASE]

        def gaps(x, i=i, live=live):
            gap = (x[i * n : (i + 1) * n, ONSET:RELEASE] - x[:n, ONSET:RELEASE]).abs()
            return gap[live].double().mean(0).tolist()

        check["effects"][k].update(
            paired_steps=int(live.sum()), action_abs=gaps(data["command"]), dn_abs=gaps(data["x"])
        )
    return rows, check


def score_group(rows, evidence, target):
    """One matched contrast per seed and scenario. Never treat graph shuffles as seeds."""
    keys = block_names()[target]
    if not set(keys) <= set(rows):
        return None
    if target == "rewire":
        reference = [rows["intact"]]
        perturbed = [rows[k] for k in keys]
    else:
        if target not in TARGETS:
            raise ValueError("not a registered primary contrast")
        controls = [evidence[k]["mask"]["slots_sha256"] for k in keys[1:]]
        if len(set(controls)) != 3:
            return None
        reference = [rows[k] for k in keys[1:]]
        perturbed = [rows[target]]
    return sum(reference) / len(reference) - sum(perturbed) / len(perturbed)


def contrasts(folders):
    """Six one-sided tests over paired seeds. A failed prerequisite remains missing."""
    results = {}
    revision = None
    for folder in folders:
        doc = read(folder / "causal.json")
        seed = doc["seed"]
        if revision is None:
            revision = doc["revision"]
        if (
            not re.fullmatch("[0-9a-f]{40}", revision)
            or doc["revision"] != revision
            or hardware_family(doc["device"]) != ("3090" if seed in (4, 5) else "A100")
            or doc["spec"] != SPEC_HASH
            or doc["version"] != VERSION
            or seed in results
            or seed not in registration()["train_seeds"]
            or doc["tf32"]
        ):
            raise ValueError("wrong or duplicate causal evidence")
        if file_sha256(folder / "open.json") != doc["open"]:
            raise ValueError("open-loop evidence changed")
        replay_doc = read(folder / "open.json")
        if replay_doc["dynamics"] != doc["dynamics"] or replay_doc["seed"] != seed:
            raise ValueError("open and closed loops used different models")
        expected = {
            f"{w}-{m}-{c}-{name.replace('/', '_')}"
            for w in registration()["worlds"]
            for m in registration()["motions"]
            for c in ("normal", "occlusion")
            for name in block_names()
        }
        if set(doc["cells"]) != expected:
            raise ValueError("missing intervention cell")
        evidence = replay_doc["masks"]
        by_scene = {k: {"normal": [], "occlusion": []} for k in block_names()}
        for tag, record in doc["cells"].items():
            w, m, c, _ = tag.split("-", 3)
            group = record["group"]
            loc = folder / (tag + ".jsonl")
            if (
                file_sha256(loc) != record["episodes"]
                or group.replace("/", "_") != tag.split("-", 3)[3]
            ):
                raise ValueError("unknown paired cohort")
            arm_names = record["arms"]
            n = registration()["episodes_per_cell"]
            expected_arms = [
                *PAIR,
                *(k for k in block_names()[group] if k in RESET or evidence[k]["available"]),
            ]
            if group != "memory":
                expected_arms.append("restored")
            if arm_names != expected_arms:
                raise ValueError("intervention arms changed")
            rows = [json.loads(t) for t in loc.read_text().splitlines()]
            if len(rows) != n * len(arm_names):
                raise ValueError("missing intervention episodes")
            audit = record["audit"]
            if (
                not 0.0 <= audit["onset_max_distance_m"] <= 0.01
                or not audit["sham_identical"]
                or not audit["pre_window_identical"]
                or (group != "memory" and audit["restored"] is not True)
            ):
                raise ValueError("pairing, sham or restoration failed")
            scores = {}
            for i, k in enumerate(arm_names):
                arm = rows[i * n : (i + 1) * n]
                if [r["episode_seed"] for r in arm] != episode_seeds(seed, "intervention"):
                    raise ValueError("mispaired seeds")
                for r in arm:
                    if (
                        r["variant"] != "VO3"
                        or r["train_seed"] != seed
                        or r["world"] != w
                        or r["motion"] != m
                        or r["scenario"] != c
                        or r["intervention"] != k
                        or r["artifact_sha256"] != doc["dynamics"]
                        or r["run_id"] != VERSION
                        or r["commit"] != doc["revision"]
                        or not 0 <= r["intervention_tracked"] <= RELEASE - ONSET
                        or r["intervention_fraction"]
                        != r["intervention_tracked"] / (RELEASE - ONSET)
                    ):
                        raise ValueError("invalid intervention record")
                if k in ("sham", "restored"):
                    for ref, test in zip(rows[:n], arm, strict=True):
                        if dict(test, intervention="intact") != ref:
                            raise ValueError("individual closed-loop control mismatch")
                scores[k] = sum(r["intervention_fraction"] for r in arm) / n
                if not math.isclose(
                    scores[k], audit["effects"][k]["intervention_fraction"], abs_tol=1.0e-12
                ):
                    raise ValueError("inconsistent tracking")
            if (
                scores["sham"] != scores["intact"]
                or scores.get("restored", scores["intact"]) != scores["intact"]
            ):
                raise ValueError("failed closed-loop controls")
            by_scene[group][c].append(scores)
        pooled = {}
        for group, scenes in by_scene.items():
            pooled[group] = {}
            for c, blocks in scenes.items():
                if len(blocks) != 4 or any(set(a) != set(blocks[0]) for a in blocks):
                    raise ValueError("different arms across worlds or motion")
                per_arm = {k: sum(r[k] for r in blocks) / 4 for k in blocks[0]}
                score = None
                if (
                    group != "memory"
                    and replay_doc["replay"].get("restored")
                    and all(evidence[k].get("restored") for k in block_names()[group])
                ):
                    score = score_group(per_arm, evidence, group)
                pooled[group][c] = dict(scores=per_arm, effect=score)
        results[seed] = pooled
    family = {}
    for target in (*TARGETS, "rewire"):
        occluded = {}
        visible = {}
        for seed, values in results.items():
            x = values[target]
            if x["normal"]["effect"] is None or x["occlusion"]["effect"] is None:
                continue
            occluded[seed] = x["occlusion"]["effect"]
            visible[seed] = x["normal"]["effect"]
        family[target + "/loss"] = (occluded, {s: 0.0 for s in occluded}, None, 0.0)
        family[target + "/specificity"] = (occluded, visible, None, 0.0)
    tests = compare_family(family)
    verdict = {}
    for k in (*TARGETS, "rewire"):
        passed = [tests[k + tag]["passed"] for tag in ("/loss", "/specificity")]
        verdict[k] = all(passed) if None not in passed else None
    return dict(per_seed=results, family=tests, specific_dependency=verdict)


@torch.no_grad()
def run(args):
    disable_tf32()
    torch.set_num_threads(1)
    if (
        args.seed not in registration()["train_seeds"]
        or not re.fullmatch("[0-9a-f]{40}", args.revision)
        or file_sha256(args.actors / "proofs.json") != args.proofs
    ):
        raise ValueError("unverified causal run")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    actor, digest = certified_actor(
        args.models, args.actors, "VO3", args.seed, read(args.actors / "proofs.json"), "cuda"
    )
    circuit = actor.circuit
    base = load_circuit(args.models, REGISTRY, "VO2", args.seed, "cuda")
    before = frozen_fingerprint(circuit.policy)
    cells = {}
    with MatchedInference() as mode:
        codes, kept = sample_codes(circuit, args.seed)
        comparisons = replay(circuit, base, codes, kept)
        ops, masks = operators(circuit, codes, kept)
        opened = write_new(
            output / "open.json",
            dict(seed=args.seed, dynamics=digest, replay=comparisons, masks=masks),
        )
        del codes, base
        for name, selected in block_names().items():
            group = build_block(circuit.policy, selected, ops)
            for w in registration()["worlds"]:
                for m in registration()["motions"]:
                    for scene in ("normal", "occlusion"):
                        start = time.monotonic()
                        rows, checks = cell(circuit, args.seed, args.revision, w, m, scene, group)
                        tag = f"{w}-{m}-{scene}-{name.replace('/', '_')}"
                        raw = "".join(json_line(r) for r in rows).encode()
                        sha = write_file(output / (tag + ".jsonl"), lambda f, raw=raw: f.write(raw))
                        cells[tag] = dict(
                            group=name,
                            episodes=sha,
                            audit=checks,
                            arms=list(group),
                            seconds=time.monotonic() - start,
                        )
                        print(
                            "CAUSAL",
                            args.seed,
                            tag,
                            len(rows),
                            round(cells[tag]["seconds"], 2),
                            flush=True,
                        )
    if (
        not mode.calls
        or fingerprint(changes(circuit.policy)) != digest
        or frozen_fingerprint(circuit.policy) != before
    ):
        raise ValueError("non-matched inference or actor mutation")
    write_new(
        output / "causal.json",
        dict(
            version=VERSION,
            spec=SPEC_HASH,
            revision=args.revision,
            seed=args.seed,
            dynamics=digest,
            tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            device=torch.cuda.get_device_name(),
            open=opened,
            cells=cells,
            proofs=args.proofs,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    for key in ("models", "actors", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--proofs", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

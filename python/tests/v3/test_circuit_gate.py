"""PPO starts only after paired retention. No formal data are used."""

import hashlib
import json
import zipfile
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from flytrack_core.contracts import file_sha256
from flytrack_v3.plasticity import Fit

from scripts.v3 import circuit_gate as module
from scripts.v3.circuit_compare import (
    CONDITIONS,
    development_targets,
    offset_sensitivity,
    paired,
    range_outcome,
    range_pairing,
    validate,
    wind_pair,
)
from scripts.v3.circuit_gate import MOTIONS, WORLDS, qualification, retention
from scripts.v3.circuit_world import DEV, episode_numbers, settings, summary


def result():
    def counts():
        return {k: dict(n=128, success=120, collision=2) for k in CONDITIONS}

    run = dict(
        revision="a" * 40,
        device="cpu",
        torch="2.9.1",
        backend="torch",
        world_version="v3-world-1",
        frozen_version="v3-frozen-2",
        frozen="frozen",
    )
    return dict(
        split="development",
        before=dict(
            **run,
            vectors=None,
            variant="VO2",
            parent_variant="VO2",
            n=64,
            offset=1000,
            seed=1,
            parent="parent",
            dynamics="base",
        ),
        after=dict(**run, vectors="vector", variant="VO3", parent_variant="VO2", dynamics="fit"),
        worlds={
            key: dict(motions=dict.fromkeys(MOTIONS), before=counts(), after=counts())
            for key in WORLDS
        },
    )


def test_collection_hash_covers_the_training_tensor(tmp_path):
    path = tmp_path / "round.zip"
    meta = {"sha256": hashlib.sha256(b"first").hexdigest()}
    for payload in (b"first", b"other"):
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("wind/manifest.json", json.dumps(meta))
            z.writestr("wind/data.pt", payload)
        if payload == b"first":
            assert module.collection_manifest(path) == meta
        else:
            with pytest.raises(ValueError, match="digest"):
                module.collection_manifest(path)
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("v1compat/manifest.json", json.dumps(meta))
    with pytest.raises(ValueError, match="unambiguous"):
        module.collection_manifest(path)


def budget_inputs(variant, seed=2):
    cfg, _ = settings()
    circuit = SimpleNamespace(
        initial_dynamics="original",
        initial_frozen="x",
        parent_digest="parent",
        policy=SimpleNamespace(config=SimpleNamespace(init_seed=seed), variant=variant),
    )
    common = dict(
        variant=variant,
        parent="parent",
        seed=seed,
        protocol=file_sha256(DEV),
        frozen="x",
        chunk=80,
        world_version="v3-world-1",
        frozen_version="v3-frozen-2",
    )
    cards, inputs = [], []
    for i, (lr, demo) in enumerate(
        zip((0.00045, 0.00032, 0.00021, 0.0001), (1, 0.5, 0.25, 0), strict=True)
    ):
        offset = 11000 + i * 1000
        source = cards[-1]["dynamics"] if i else "original"
        for w in ("wind", "v1compat"):
            inputs.append(
                dict(
                    **common,
                    world=w,
                    split="collect",
                    source=source,
                    collection="observation-dagger-v1",
                    episodes=episode_numbers(cfg, "collect", seed, offset, 80),
                    offset=offset,
                    steps=1200,
                    counts=[32, 20, 16, 12],
                    detect=1e-3,
                    pair_window=16,
                    demo=demo,
                    teacher_actions=int(90000 * demo),
                    motion_wander=[False, True] * 40,
                    case_counts=[60000, 10000, 10000, 10000],
                    samples=90000,
                    episode_lengths=[1125] * 80,
                    sha256=f"{w}-{i}",
                )
            )
        identity = dict(
            **common,
            study="circuit-development",
            original=source,
            reference="original",
            warm_start=cards[-1]["vectors"] if i else None,
            data=[m["sha256"] for m in inputs],
            samples=180000 * (i + 1),
            refresh_every=48,
            windows=module.window_plan(inputs, 6200 + seed)[-1],
            fit=asdict(
                Fit(
                    lr=lr,
                    seed=6200 + seed,
                    chemical_factor=1,
                    pair_weight=1,
                    visible_kl=128,
                    turn_scale="initial",
                    visible_huber=1,
                )
            ),
        )
        cards.append(
            dict(identity=identity, step=96, checkpoint=f"c{i}", vectors=f"v{i}", dynamics=f"d{i}")
        )
    return circuit, cards, inputs


def sample_proof(parent="VO2", seed=2, *, endpoint=None):
    circuit, cards, inputs = budget_inputs(parent, seed)
    if endpoint is not None:
        cards[-1].update(endpoint)
    proof = module.check_rounds(circuit, cards, inputs)
    hashes = [
        hashlib.sha256((json.dumps(c, sort_keys=True, indent=2) + "\n").encode()).hexdigest()
        for c in cards
    ]
    proof.update(
        students=cards,
        collections=inputs,
        cards=hashes,
        archives=[hashlib.sha256(str(i).encode()).hexdigest() for i in range(8)],
    )
    evidence = result()
    evidence["before"].update(
        variant=parent, dynamics="original", seed=seed, parent_variant=parent, frozen="x"
    )
    evidence["after"] = dict(
        evidence["before"],
        variant=parent + "-development",
        dynamics=cards[-1]["dynamics"],
        vectors=cards[-1]["vectors"],
    )
    return dict(
        variant=parent,
        seed=seed,
        parent="parent",
        frozen="x",
        world_version="v3-world-1",
        frozen_version="v3-frozen-2",
        stage1=hashes[-1],
        warm_start=cards[-1]["vectors"],
        original=cards[-1]["dynamics"],
        retention=dict(training=proof, gate=retention(evidence), evidence=evidence),
    )


@pytest.mark.parametrize("parent", ["VO2", "RW2", "ER2"])
def test_ppo_identity_requires_a_bound_full_training_history(parent):
    from copy import deepcopy

    identity = sample_proof(parent)
    module.verify_qualification(identity)
    for corrupt in (
        lambda r: r["training"]["students"].pop(),
        lambda r: r["training"]["rounds"][2].update(optimizer_steps=95),
        lambda r: r["training"]["collections"][3].update(demo=0.0),
        lambda r: r["training"]["collections"][1].update(world_version="v2"),
        lambda r: r["training"]["students"][2]["identity"]["fit"].update(batch=33),
        lambda r: r["training"]["cards"].reverse(),
        lambda r: r["training"]["archives"].pop(),
        lambda r: r["evidence"]["after"].update(vectors="swapped"),
        lambda r: r["evidence"]["after"].update(revision="b" * 40),
        lambda r: r["evidence"]["worlds"]["wind"]["after"]["normal"].update(success=0),
    ):
        other = deepcopy(identity)
        corrupt(other["retention"])
        with pytest.raises(ValueError):
            module.verify_qualification(other)


@pytest.mark.parametrize("variant", ["VO2", "RW2", "ER2"])
def test_dagger_budget_covers_each_round_and_both_worlds(variant):
    circuit, cards, inputs = budget_inputs(variant)
    proof = module.check_rounds(circuit, cards, inputs)
    assert proof["updates"] == 384 and proof["samples"] == 720000
    assert proof["rounds"][-1]["vectors"] == "v3"
    with pytest.raises(ValueError, match="four students"):
        module.check_rounds(circuit, cards[1:], inputs[2:])
    for item, key, value in (
        (cards[0], "step", 48),
        (cards[2]["identity"], "warm_start", "other"),
        (cards[3]["identity"], "windows", None),
        (cards[0]["identity"]["windows"], "sha256", "reordered"),
        (cards[1]["identity"]["windows"]["coverage"][0]["events"]["160"], "scheduled", 0),
        (cards[3]["identity"]["fit"], "seed", 6201),
        (cards[1]["identity"], "data", [m["sha256"] for m in inputs[2:4]]),
        (inputs[1], "world", "wind"),
        (inputs[3], "source", "original"),
        (inputs[4], "demo", 0.5),
        (inputs[6], "teacher_actions", 1),
        (inputs[7], "episodes", inputs[5]["episodes"]),
        (inputs[2], "motion_wander", [True, False] * 40),
    ):
        saved = item[key]
        item[key] = value
        with pytest.raises(ValueError, match="round"):
            module.check_rounds(circuit, cards, inputs)
        item[key] = saved


def test_paired_retention_requires_every_world_and_both_conditions():
    data = result()
    worlds = data["worlds"]
    assert retention(data)["eligible"]
    worlds["wind"]["after"]["noise"]["success"] -= 2
    worlds["wind"]["after"]["occlusion"]["collision"] += 100
    assert retention(data)["eligible"]
    worlds["wind"]["after"]["noise"]["success"] -= 1
    worlds["v1compat"]["after"]["noise"]["success"] += 3
    assert not retention(data)["eligible"]
    with pytest.raises(ValueError):
        del worlds["wind"]["motions"]["curved"]
        retention(data)
    with pytest.raises(ValueError):
        del worlds["wind"]
        retention(data)


def test_pool_excludes_occlusion_and_includes_conflict():
    data = result()
    contact = data["worlds"]["wind"]["after"]["conflict"]
    contact["collision"] += 15
    assert retention(data)["eligible"]
    contact["collision"] += 1
    report = retention(data)
    assert report["non_occluded_episodes"] == 768
    assert report["contact_increase"] == 16
    assert not report["checks"]["pooled_contacts"]
    data["worlds"]["wind"]["after"]["normal"]["n"] -= 1
    with pytest.raises(ValueError):
        retention(data)


def full_episode(tracked, near):
    return dict(
        steps=1200,
        collision=False,
        success=tracked >= 960,
        tracking_fraction=tracked / 1200,
        within_distance_fraction=near / 1200,
    )


def test_range_failure_is_exclusive_and_keeps_the_planned_denominator():
    hit = dict(steps=275, collision=True, success=False, contact="target")
    limit = full_episode(960, 960)
    angle = full_episode(959, 960)
    far = full_episode(800, 959)
    assert range_outcome(limit) == ("success", (240, 0))
    assert range_outcome(angle) == ("other_miss", (240, 1))
    assert range_outcome(far) == ("too_far", (241, 159))
    assert range_outcome(hit) == ("contact", None)
    before = {1: hit, 2: angle, 3: limit, 4: hit}
    after = {4: hit, 2: limit, 1: far, 3: far}
    data = range_pairing(before, after)
    assert data["n"] == 4
    assert data["before"]["contact"] == 2 and data["after"]["contact"] == 1
    assert data["transitions"]["contact->too_far"] == 1
    assert data["outcome_transitions"]["target->too_far"] == 1
    assert sum(data["outcome_transitions"].values()) == data["n"]
    assert data["change_pp"]["too_far"] == 50
    assert data["change_pp"]["contact_or_too_far"] == 25
    joint = data["joint_survivors"]
    assert joint["n"] == 2 and joint["steps"] == 2400
    assert joint["before"] == dict(outside_distance=480 / 2400, near_outside_bearing=1 / 2400)
    assert joint["after"] == dict(outside_distance=481 / 2400, near_outside_bearing=159 / 2400)
    empty = range_pairing({1: hit}, {1: limit})["joint_survivors"]
    assert empty == dict(n=0, steps=0, before=None, after=None)
    with pytest.raises(ValueError, match="unpaired"):
        range_pairing({1: hit}, {2: limit})
    with pytest.raises(ValueError, match="unclassified"):
        range_pairing({1: limit}, {1: dict(hit, contact="none")})


def test_range_steps_must_match_measured_discrete_trajectory():
    row = full_episode(960, 1150)
    for edit in (
        dict(steps=1199),
        dict(collision=True),
        dict(success=False),
        dict(within_distance_fraction=0.2),
        dict(within_distance_fraction=None),
        dict(within_distance_fraction=0.9004),
        dict(tracking_fraction=float("nan")),
    ):
        with pytest.raises(ValueError):
            range_outcome(dict(row, **edit))


def test_wind_replication_has_a_disjoint_grid_and_does_not_unlock_the_gate():
    cells = {("wind", "wander"), ("wind", "curved")}
    base = dict(result()["before"], offset=25000)
    model = dict(base, dynamics="end", variant="VO3")
    wind_pair(cells, base, model)
    wind_pair(cells, dict(base, variant="VO3"), model)
    for seed in range(1, 6):
        wind_pair(cells, dict(base, seed=seed), dict(model, seed=seed, variant="VO2-development"))
    for seed in (0, 6, True, 1.0):
        with pytest.raises(ValueError):
            wind_pair(cells, dict(base, seed=seed), dict(model, seed=seed))
    for grid in (set(), {("wind", "wander")}, cells | {("v1compat", "wander")}):
        with pytest.raises(ValueError):
            wind_pair(grid, base, model)
    for edit in (
        dict(offset=1000),
        dict(variant="VO2-speed-study"),
        dict(n=32),
        dict(seed=2),
        dict(dynamics="base"),
        dict(parent="different"),
    ):
        with pytest.raises(ValueError):
            wind_pair(cells, base, dict(model, **edit))
    with pytest.raises(ValueError):
        wind_pair(cells, dict(base, offset=1000), dict(model, offset=1000))
    with pytest.raises(ValueError):
        development_targets(dict(result(), before=base, after=model))


def test_range_comparison_reports_each_contact_type_and_far_failures():
    def rows(contacts):
        ret = []
        for i, contact in enumerate(contacts):
            r = full_episode(950, 950)
            r.update(
                world="wind",
                motion="wander",
                scenario="occlusion",
                episode_seed=i,
                contact=contact,
                collision=contact != "none",
            )
            ret.append(r)
        return ret

    a = rows(["target", "wall", "both", "none"])
    b = rows(["target", "target", "none", "none"])
    report = paired(a, b, range_audit=True)
    assert report["contact_counts"]["before"] == dict(target=1, wall=1, both=1)
    assert report["contact_counts"]["after"] == dict(target=2, wall=0, both=0)
    assert report["range"]["after"]["too_far"] == 2
    assert report["range"]["outcome_transitions"] == {
        "target->target": 1,
        "wall->target": 1,
        "both->too_far": 1,
        "too_far->too_far": 1,
    }
    assert "contact_counts" not in paired(a, b)


def test_wind_reversals_use_paired_counts_per_motion_and_identical_actors():
    def episode(i, outcome):
        contact = outcome if outcome in ("target", "wall", "both") else "none"
        return dict(
            full_episode(965 if outcome == "success" else 950, 965),
            world="wind",
            motion="wander" if i < 64 else "curved",
            scenario="occlusion",
            episode_seed=i,
            contact=contact,
            collision=contact != "none",
        )

    def grid(repeat):
        r = result()
        r["before"]["offset"] = 25000 if repeat else 1000
        r["after"] = dict(r["before"], variant="VO3", dynamics="end")
        if repeat:
            r["scope"] = "wind replication only"
            del r["worlds"]["v1compat"]
        a = [episode(i, "success" if i % 2 else "target") for i in range(128)]
        b = a.copy()
        if repeat:
            b[1] = episode(1, "wall")
        else:
            b[0] = episode(0, "success")
        b[64] = episode(64, "other_miss")

        def cells(lo, hi):
            change = paired(a[lo:hi], b[lo:hi], range_audit=True)
            return dict.fromkeys(CONDITIONS, change)

        r["worlds"]["wind"].update(
            paired=cells(0, 128), motions=dict(wander=cells(0, 64), curved=cells(64, 128))
        )
        return r

    first, repeat = grid(False), grid(True)
    out = offset_sensitivity(first, repeat)
    assert out["wander"]["occlusion"]["reversed"] == ["success", "contact"]
    assert out["curved"]["occlusion"]["reversed"] == []
    pooled = out["pooled_motions"]["occlusion"]
    assert pooled["reversed"] == ["success"]
    assert pooled["delta_1000"]["contact"] == -2
    assert pooled["delta_25000"]["contact"] == 0
    assert pooled["delta_25000"]["wall"] == 1
    for key in ("before", "after"):
        for edit in (dict(dynamics="other"), dict(seed=2), dict(offset=17000)):
            bad = {**repeat, key: dict(repeat[key], **edit)}
            with pytest.raises(ValueError, match="same actors"):
                offset_sensitivity(first, bad)
    for field in ("revision", "device", "torch", "backend", "world_version", "frozen_version"):
        altered = {k: {**repeat[k], field: "other"} for k in ("before", "after")}
        with pytest.raises(ValueError, match="same actors"):
            offset_sensitivity(first, {**repeat, **altered})
        # Even identical cross-offset changes cannot mix environments within a pair.
        for block in (first, repeat):
            block["after"][field] = "other"
        with pytest.raises(ValueError):
            offset_sensitivity(first, repeat)
        for block in (first, repeat):
            block["after"][field] = block["before"][field]
    repeat["worlds"]["wind"]["motions"]["curved"]["noise"]["n"] = 63
    with pytest.raises(ValueError, match="incomplete"):
        offset_sensitivity(first, repeat)


def test_development_counts_do_not_conflate_survival_and_tracking():
    data = result()
    data["after"] = dict(data["before"], variant="VO3", dynamics="new")
    wind = data["worlds"]["wind"]
    wind["before"]["occlusion"].update(success=23, collision=61)
    wind["after"]["occlusion"].update(success=23, collision=41)
    wind["paired"] = {"occlusion": {"transitions": {"target->miss": 18, "wall->miss": 2}}}
    wind["motions"] = {
        m: dict(occlusion=dict(n=64, success_pp=0, collision_pp=-15.625)) for m in MOTIONS
    }
    out = development_targets(data)
    assert "single-seed" in out["scope"] and "eligible" not in out
    assert out["contacts_to_miss"] == 20 and out["contacts_to_success"] == 0
    assert out["checks"]["collision_reduction"] and not out["checks"]["success_gain"]
    wind["after"]["occlusion"].update(success=36, collision=42)
    out = development_targets(data)
    assert not out["checks"]["collision_reduction"] and out["checks"]["success_gain"]
    wind["motions"]["curved"]["occlusion"]["collision_pp"] = 1.5625
    wind["after"]["normal"]["success"] -= 6
    checks = development_targets(data)["checks"]
    assert not checks["curved"] and not checks["pooled_normal"]
    data["after"]["variant"] = "VO2-speed-study"
    with pytest.raises(ValueError):
        development_targets(data)
    data["after"]["variant"] = "VO3"
    data["after"]["seed"] = 2
    with pytest.raises(ValueError):
        development_targets(data)


def test_episode_audit_rechecks_outcomes_even_if_the_summary_was_recomputed():
    cfg, _ = settings()
    meta = dict(
        split="development",
        protocol=file_sha256(DEV),
        seed=1,
        n=1,
        offset=1000,
        world="wind",
        motion="curved",
        revision="source",
        dynamics="core",
        variant="VO3",
    )
    (seed,) = episode_numbers(cfg, "development", 1, 1000, 1)
    rows = [
        dict(
            run_id="development",
            train_seed=1,
            world="wind",
            motion="curved",
            scenario=case,
            episode_seed=seed,
            commit="source",
            artifact_sha256="core",
            variant="VO3",
            noise_scale=0.75 if case == "noise" else None,
            tracking_fraction=0.8,
            within_distance_fraction=0.9,
            fixed_window_tracking=0.6 if case == "occlusion" else None,
            steps=1200,
            success=True,
            collision=False,
            contact="none",
        )
        for case in CONDITIONS
    ]
    assert validate(dict(meta, summary=summary(rows)), rows) == ("wind", "curved")
    for edit in (
        dict(intervention_only=True),
        dict(study_vectors="joint", control_vectors="control"),
        dict(variant="VO2-speed-study"),
    ):
        with pytest.raises(ValueError, match="study identity"):
            validate(dict(meta, summary=summary(rows), **edit), rows)
    for change in (
        dict(success=False),
        dict(steps=1199),
        dict(contact="obstacle", collision=True, success=False),
        dict(noise_scale=0.75),
        dict(tracking_fraction=0.799),
        dict(tracking_fraction=0.8001, within_distance_fraction=0.7),
        dict(tracking_fraction=0.8001),
        dict(within_distance_fraction=0.7),
        dict(within_distance_fraction=0.9001),
        dict(within_distance_fraction=float("inf")),
        dict(tracking_fraction=float("nan")),
    ):
        bad = [dict(rows[0], **change), *rows[1:]]
        with pytest.raises(ValueError):
            validate(dict(meta, summary=summary(bad)), bad)


@pytest.mark.parametrize("parent", ["VO2", "RW2", "ER2"])
def test_wrong_checkpoint_or_absent_occlusion_cannot_unlock_ppo(monkeypatch, parent):
    data = result()
    data["before"].update(variant=parent, parent_variant=parent)
    data["after"].update(variant=parent + "-development", parent_variant=parent)
    monkeypatch.setattr(module, "compare", lambda *_: data)
    circuit = SimpleNamespace(
        parent_digest="parent",
        initial_dynamics="base",
        policy=SimpleNamespace(variant=parent),
        structural_control=parent in ("RW2", "ER2"),
    )
    card = dict(
        identity=dict(
            variant=parent,
            seed=1,
            frozen="frozen",
            world_version="v3-world-1",
            frozen_version="v3-frozen-2",
        ),
        step=96,
        vectors="vector",
        dynamics="fit",
        audit=dict(
            signed_graph_unchanged=True,
            neutral=dict(
                frozen="frozen",
                dynamics="fit",
                eligible=True,
                finite_64s=True,
                neutral=[dict(end_s=64)],
            ),
        ),
        replay=dict(
            restoration_error=0,
            strata={
                k: dict(
                    before=dict(steps=7),
                    after=dict(steps=7, sequences=1),
                    rescued=dict(steps=7, sequences=1),
                    restoration_error=0,
                )
                for k in ("visible", "occluded")
            },
        ),
    )
    assert qualification(circuit, card, [], [])["gate"]["eligible"]
    data["after"]["variant"] = "VO2-speed-study"
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])
    data["after"]["variant"] = parent + "-development"
    other = "RW2" if parent != "RW2" else "VO2"
    data["after"]["parent_variant"] = other
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])
    data["after"]["parent_variant"] = parent
    circuit.structural_control = not circuit.structural_control
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])
    circuit.structural_control = not circuit.structural_control
    with pytest.raises(ValueError):
        qualification(circuit, {**card, "dynamics": "other"}, [], [])
    card["replay"]["strata"]["occluded"]["restoration_error"] = 0.001
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])
    del card["replay"]["strata"]["occluded"]
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])

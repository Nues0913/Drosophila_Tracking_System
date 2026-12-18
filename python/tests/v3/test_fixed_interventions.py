"""Preconditions and exact restoration for fixed-circuit interventions."""

import json
from types import SimpleNamespace

import pytest
import torch
from flytrack_core.contracts import file_sha256

from scripts.v3 import fixed_interventions as study


def test_unit_contrast_has_three_distinct_matching_draws():
    name = "feedback/PFNa"
    keys = study.block_names()[name]
    rows = dict(zip(keys, (0.1, 0.2, 0.4, 0.6), strict=True))
    evidence = {k: dict(mask=dict(slots_sha256=str(i))) for i, k in enumerate(keys)}
    assert study.score_group(rows, evidence, name) == pytest.approx(0.3)
    evidence[keys[2]] = evidence[keys[1]]
    assert study.score_group(rows, evidence, name) is None
    assert study.score_group({}, evidence, name) is None
    shuffled = dict.fromkeys(study.block_names()["rewire"], 0.75)
    assert study.score_group(dict(shuffled, intact=0.5), {}, "rewire") == -0.25


def test_repair_needs_genuinely_removed_connections(monkeypatch):
    def matrix(w):
        return torch.tensor([[w, -1.0], [1.0, 2.0]]).to_sparse_csr()

    original = matrix(1.0)
    actor = SimpleNamespace(core=SimpleNamespace(weight_values=lambda: original.values()))
    monkeypatch.setattr(
        study.Perturbation,
        "create",
        lambda _: SimpleNamespace(matrix=original.clone()),
    )
    trial = SimpleNamespace(matrix=matrix(1.0), description={"kind": "cut"})
    with pytest.raises(ValueError, match="removed"):
        study.restoration(actor, trial)
    trial.matrix.values()[0] = 0.5
    with pytest.raises(ValueError, match="removed"):
        study.restoration(actor, trial)
    trial.matrix.values()[0] = 0
    fixed = study.restoration(actor, trial)
    assert torch.equal(fixed.matrix.values(), original.values())
    assert trial.matrix.values()[0] == 0


def test_restored_neural_and_action_traces_are_exact():
    arms = ["intact", "sham", "cut", "restored"]
    data = {
        k: torch.zeros(8, 2) for k in ("command", "x", "live", "tracked", "contact", "d", "bearing")
    }
    rows = [1, 2] * 4
    assert study.check_recovery(rows, data, arms, 2)
    data["x"][7, 0] = 1e-9
    with pytest.raises(ValueError, match="recover x"):
        study.check_recovery(rows, data, arms, 2)


def fixture(path, seed, **updates):
    path.mkdir()
    spec = study.registration()
    groups = study.block_names()
    masks = {
        k: dict(available=True, restored=True, mask=dict(slots_sha256=k))
        for keys in groups.values()
        for k in keys
    }
    doc = dict(
        version=study.VERSION,
        seed=seed,
        spec=study.SPEC_HASH,
        tf32=False,
        cells={},
        revision="a" * 40,
        dynamics="b" * 64,
        device="NVIDIA A100-SXM4-80GB" if seed < 4 else "NVIDIA GeForce RTX 3090",
    )
    opened = dict(seed=seed, dynamics=doc["dynamics"], replay=dict(restored=True), masks=masks)
    (path / "open.json").write_text(json.dumps(opened))
    doc["open"] = file_sha256(path / "open.json")
    for name, keys in groups.items():
        arms = [*study.PAIR, *keys]
        if name != "memory":
            arms.append("restored")
        for w in spec["worlds"]:
            for m in spec["motions"]:
                for scene in ("normal", "occlusion"):
                    tag = f"{w}-{m}-{scene}-{name.replace('/', '_')}"
                    rows = []
                    effects = {}
                    for k in arms:
                        targeted = k == name or k.startswith("rewire/")
                        count = 500 - ((60 + seed) if targeted and scene == "occlusion" else 0)
                        r = dict(
                            run_id=study.VERSION,
                            train_seed=seed,
                            world=w,
                            motion=m,
                            scenario=scene,
                            intervention=k,
                            intervention_tracked=count,
                            intervention_fraction=count / 600,
                            artifact_sha256=doc["dynamics"],
                            commit=doc["revision"],
                            variant="VO3",
                        )
                        effects[k] = dict(intervention_fraction=count / 600)
                        for i in study.episode_seeds(seed, "intervention"):
                            rows.append(json.dumps(dict(r, episode_seed=i)))
                    f = path / (tag + ".jsonl")
                    f.write_text("\n".join(rows))
                    audit = dict(
                        onset_max_distance_m=0.01,
                        sham_identical=True,
                        pre_window_identical=True,
                        restored=name != "memory",
                        effects=effects,
                    )
                    doc["cells"][tag] = dict(
                        arms=arms, group=name, episodes=file_sha256(f), audit=audit
                    )
    doc.update(updates)
    (path / "causal.json").write_text(json.dumps(doc))
    return path


def test_incomplete_seed_family_and_strict_pairing(monkeypatch, tmp_path):
    spec = dict(study.registration(), episodes_per_cell=2)
    monkeypatch.setattr(study, "registration", lambda: spec)
    monkeypatch.setattr(study, "episode_seeds", lambda seed, cohort: [10 * seed, 10 * seed + 1])
    paths = [fixture(tmp_path / str(s), s) for s in range(1, 6)]
    result = study.contrasts(paths[:4])
    assert set(result["specific_dependency"].values()) == {None}
    result = study.contrasts(paths)
    assert len(result["family"]) == 6
    assert set(result["specific_dependency"].values()) == {True}
    with pytest.raises(ValueError, match="duplicate"):
        study.contrasts([paths[0], paths[0]])
    f = next(paths[0].glob("*silence_PFL3.jsonl"))
    with f.open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="cohort"):
        study.contrasts(paths)

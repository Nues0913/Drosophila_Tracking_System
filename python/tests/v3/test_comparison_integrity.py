"""Check synthetic development archives without loading a model or running a world."""

import hashlib
import json
import zipfile

import pytest
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import FROZEN_VERSION
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_compare import CONDITIONS, compare, load_grid, validate
from scripts.v3.circuit_world import DEV, SPEED_VARIANT, episode_numbers, settings, summary


def cell(*, seed=3, n=1, variant="VO2", parent_variant="VO2", **changes):
    cfg, _ = settings()
    baseline = variant == parent_variant
    meta = dict(
        split="development",
        protocol=file_sha256(DEV),
        seed=seed,
        n=n,
        offset=1000,
        world="wind",
        motion="curved",
        revision="a" * 40,
        dynamics="base" if baseline else "student",
        variant=variant,
        parent_variant=parent_variant,
        parent="parent",
        device="cpu",
        backend="torch",
        torch="2.9.1",
        frozen="frozen",
        frozen_version=FROZEN_VERSION,
        world_version=WORLD_VERSION,
        vectors=None if baseline else "trained vectors",
    )
    meta.update(changes)
    ids = episode_numbers(cfg, "development", seed, meta["offset"], n)
    rows = [
        dict(
            run_id="development",
            train_seed=seed,
            world=meta["world"],
            motion=meta["motion"],
            scenario=case,
            episode_seed=episode,
            commit=meta["revision"],
            artifact_sha256=meta["dynamics"],
            variant=variant,
            noise_scale=cfg["noise_scale"] if case == "noise" else None,
            tracking_fraction=0.800000011920929,
            within_distance_fraction=0.9,
            fixed_window_tracking=0.7 if case == "occlusion" else None,
            occlusion_tracking_fraction=0.7 if case == "occlusion" else None,
            steps=1200,
            end_s=60.0,
            success=True,
            collision=False,
            contact="none",
        )
        for case in CONDITIONS
        for episode in ids
    ]
    return meta, rows


def archive(path, *cells):
    with zipfile.ZipFile(path, "w") as z:
        for i, (meta, rows) in enumerate(cells):
            body = "".join(json.dumps(row) + "\n" for row in rows).encode()
            info = dict(meta, summary=summary(rows), episodes=hashlib.sha256(body).hexdigest())
            z.writestr(f"{i}/manifest.json", json.dumps(info))
            z.writestr(f"{i}/episodes.jsonl", body)
    return path


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("parent", ["VO2", "RW2", "ER2"])
def test_grid_keeps_development_identity_and_execution_provenance(tmp_path, seed, parent):
    a = cell(seed=seed, variant=parent, parent_variant=parent)
    b = cell(seed=seed, variant=parent + "-development", parent_variant=parent)
    report = compare([archive(tmp_path / "a", a)], [archive(tmp_path / "b", b)])
    assert report["before"]["vectors"] is None
    assert report["after"]["vectors"] == "trained vectors"
    assert report["after"]["variant"] == parent + "-development"
    for key in (
        "revision",
        "device",
        "torch",
        "backend",
        "world_version",
        "frozen_version",
        "frozen",
    ):
        assert report["before"][key] == report["after"][key] == a[0][key]


@pytest.mark.parametrize(
    "field,other",
    [
        ("revision", "b" * 40),
        ("device", "cuda:0"),
        ("torch", "2.9.1+cu126"),
        ("backend", "narrow-" + "a" * 64),
        ("world_version", "old"),
        ("frozen_version", "old"),
        ("frozen", "different"),
    ],
)
def test_environment_must_be_present_and_match_within_grid_and_pair(tmp_path, field, other):
    a = cell()
    changed = {field: other}
    mixed = archive(tmp_path / "mixed", a, cell(motion="wander", **changed))
    with pytest.raises(ValueError):
        load_grid([mixed])
    b = cell(variant="VO2-development", **changed)
    with pytest.raises(ValueError):
        compare([archive(tmp_path / "a", a)], [archive(tmp_path / "b", b)])
    del a[0][field]
    with pytest.raises(ValueError):
        load_grid([archive(tmp_path / "incomplete", a)])


def test_duplicate_or_missing_grid_data_and_mixed_weights_fail(tmp_path):
    a = cell(variant="VO2-development")
    b = cell(variant="VO2-development", motion="wander")
    for cells in ((a, a), (a, (dict(b[0], vectors="other"), b[1]))):
        with pytest.raises(ValueError, match="mixed or duplicate"):
            load_grid([archive(tmp_path / "mixed", *cells)])
    with pytest.raises(ValueError, match="grids"):
        compare([archive(tmp_path / "a", a, b)], [archive(tmp_path / "b", a)])
    with pytest.raises(ValueError, match="empty"):
        load_grid([])
    for rows in (a[1][:-1], [*a[1][:-1], a[1][0]]):
        with pytest.raises(ValueError):
            load_grid([archive(tmp_path / "partial", (a[0], rows))])
    for edit in (dict(vectors=None), dict(backend=" "), dict(seed=True), dict(offset=1000.0)):
        with pytest.raises(ValueError):
            load_grid([archive(tmp_path / "bad", (dict(a[0], **edit), a[1]))])


def test_speed_intervention_keeps_distinct_identity_and_original_seed_limit(tmp_path):
    options = dict(
        variant=SPEED_VARIANT,
        intervention_only=True,
        study_vectors="speed",
        control_vectors="ordinary",
        frozen="changed",
        n=64,
    )
    a = archive(tmp_path / "a", cell(seed=1, n=64))
    b = archive(tmp_path / "b", cell(seed=1, **options))
    report = compare([a], [b])
    assert report["after"]["study_vectors"] == "speed"
    assert report["after"]["frozen"] != report["before"]["frozen"]
    with pytest.raises(ValueError, match="speed study"):
        load_grid([archive(tmp_path / "other", cell(seed=3, **options))])


def test_early_collision_uses_actual_steps_even_without_range_audit(tmp_path):
    meta, rows = cell()
    rows[0].update(
        collision=True,
        contact="target",
        steps=7,
        end_s=0.34,
        success=False,
        tracking_fraction=3 / 7,
        within_distance_fraction=5 / 7,
    )
    assert validate(dict(meta, summary=summary(rows)), rows) == ("wind", "curved")
    for edit in (
        dict(tracking_fraction=0.25),
        dict(within_distance_fraction=0.5),
        dict(tracking_fraction=6 / 7),
        dict(within_distance_fraction=True),
        dict(steps=7.0),
        dict(steps=0),
        dict(end_s=float("inf")),
    ):
        bad = [dict(rows[0], **edit), *rows[1:]]
        with pytest.raises(ValueError):
            load_grid([archive(tmp_path / "bad", (meta, bad))])


@pytest.mark.parametrize(
    "n,end,live,hits",
    [(160, 7.99, 0, 1), (160, 8.0, 1, 1), (760, 37.99, 601, 600), (760, 38.0, 600, 600)],
)
def test_partial_final_step_can_differ_from_fixed_occlusion_window(n, end, live, hits):
    meta, rows = cell()
    hidden = rows[1]
    hidden.update(
        steps=n,
        end_s=end,
        collision=True,
        contact="wall",
        success=False,
        tracking_fraction=1.0,
        within_distance_fraction=1.0,
        fixed_window_tracking=hits / 600,
        occlusion_tracking_fraction=1.0 if live else None,
    )
    assert validate(dict(meta, summary=summary(rows)), rows) == ("wind", "curved")
    for edit in (
        dict(fixed_window_tracking=0.8001),
        dict(fixed_window_tracking=0),
        dict(occlusion_tracking_fraction=0.1234),
    ):
        bad = [rows[0], dict(hidden, **edit), *rows[2:]]
        with pytest.raises(ValueError):
            validate(dict(meta, summary=summary(bad)), bad)

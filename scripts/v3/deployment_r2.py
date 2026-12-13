"""Admission of already registered Round 2 bundles. Never selects or seals a model."""

import hashlib
import json
import re

import yaml
from flytrack_v3 import portable
from flytrack_v3.train import sha256

from scripts.v3.registry import ROOT, read

PROTOCOL = ROOT / "configs/v3/deployment_r2.yaml"
VIEWS = {"training": "hide_target", "planar": "blackout", "gazebo": "blackout"}


def inventory(folder):
    result = {}
    if folder.is_symlink():
        raise ValueError("linked deployment folder")
    for f in sorted(folder.rglob("*")):
        if f.is_symlink() or not f.resolve().is_relative_to(folder.resolve()):
            raise ValueError("unexpected external file")
        if f.is_file():
            result[f.relative_to(folder).as_posix()] = sha256(f)
    return result


def protocol_files(expected):
    cfg = yaml.safe_load(PROTOCOL.read_text())
    if (
        sha256(PROTOCOL) != expected
        or cfg.get("status") != "frozen"
        or cfg.get("pending")
        or cfg.get("revision") != 2
        or cfg.get("spec_version") != "v3"
        or cfg.get("schema_version") != portable.SCHEMA
        or cfg.get("world_version") != portable.WORLD_VERSION
        or cfg.get("occlusion_views") != VIEWS
    ):
        raise ValueError("expected frozen Round 2 deployment protocol")
    parent = ROOT / "configs/v2/evaluation_protocol.yaml"
    if sha256(parent) != cfg["parent_sha256"]:
        raise ValueError("V2 protocol changed")
    d = cfg["deployment"]
    actors = d["actors"]
    if (
        type(cfg["episode_seeds"]["deployment"]) is not int
        or cfg["episode_seeds"]["deployment"] <= 0
        or d["max_pose_skew_s"] != cfg["dt_s"] / 2
        or len(actors) != 2
        or "VO3" not in actors
        or len(set(actors)) != len(actors)
        or not set(actors) <= {p[:-1] + "3" for p in portable.PRIMARY}
        or type(d["train_seed"]) is not int
        or d["train_seed"] not in range(1, 6)
        or sorted(d["worlds"]) != ["v1compat", "wind"]
        or sorted(cfg["scenarios"]) != ["conflict", "noise", "normal", "occlusion"]
        or sorted(cfg["motions"]) != ["curved", "wander"]
        or cfg["occlusion_s"] != [8, 38]
        or cfg["success_rule"]
        != dict(distance_m=2.0, bearing_deg=45.0, fraction=0.8, collision_invalidates=True)
        or d["min_sample_coverage"] != 0.95
        or d["watchdog_s"] != 0.2
        or d["target_clock"] != "simulation"
        or d["latency"]["episodes"] != 15
        or (d["latency"]["motion"], d["latency"]["scenario"]) != ("curved", "normal")
        or d["latency_clock"] != "monotonic_shared_host"
        or d["latency_metric"] != "oldest_required_sensor_generation_to_command_publish"
        or d["episodes_per_actor_world"] != 24
        or d["pairing"]["require_matching_success_and_contact"] is not True
        or d["pairing"]["episodes_per_cell"] != 3
        or not re.fullmatch("[a-f0-9]{64}", str(cfg["seal"]))
        or not re.fullmatch("[a-f0-9]{64}", str(cfg["compact"]))
        or (cfg["episode_seconds"], cfg["dt_s"], d["frequency_hz"]) != (60, 0.05, 20)
        or d["max_command_interval_s"] != cfg["dt_s"]
        or d["latency_p95_strict_max_ms"] != 50
    ):
        raise ValueError("unregistered deployment matrix")
    return cfg, yaml.safe_load(parent.read_text())


def check_manifest(root, cfg, expected, deployment=True):
    """Bind every cell to the frozen seed, circuit, hashes and CPU library."""
    if not deployment or root.is_symlink():
        raise ValueError("expected a registered deployment")
    if (
        cfg.get("status") != "frozen"
        or cfg.get("schema_version") != portable.SCHEMA
        or {p.name for p in root.iterdir()} != {"deployment.json", *cfg["deployment"]["actors"]}
        or (root / "deployment.json").is_symlink()
    ):
        raise ValueError("unexpected deployment contents or draft")
    supplied = read(root / "deployment.json")
    rows = []
    seed = cfg["deployment"]["train_seed"]
    for name in cfg["deployment"]["actors"]:
        path = root / name / f"s{seed}"
        if (
            (root / name).is_symlink()
            or path.is_symlink()
            or set((root / name).iterdir()) != {path}
        ):
            raise ValueError("linked actor directory")
        card = portable.inspect(path)
        digest = sha256(path / "SHA256SUMS")
        if (
            digest not in portable.RELEASES
            or card["variant"] != name
            or card["provenance"]["train_seed"] != seed
            or card["provenance"]["step"] != 306
        ):
            raise ValueError("expected a registered schema 2 actor")
        rows.append(dict(variant=name, seed=seed, files=inventory(path)))
    table = dict(
        schema_version=portable.SCHEMA,
        protocol=expected,
        seal=cfg["seal"],
        compact=cfg["compact"],
        actors=rows,
    )
    seal = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if supplied != table or not rows or cfg["seal"] != seal:
        raise ValueError("deployment manifest does not match its registered circuits")
    return supplied

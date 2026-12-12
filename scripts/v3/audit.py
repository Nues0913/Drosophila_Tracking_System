"""Pair privileged, observation-only and blind policies on the V3 audit block."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.world.audit import audit_world
from flytrack_v2.world.wind import WindConfig
from flytrack_v3.train import sha256

from scripts.v2.evaluate_v2 import scenario_configs
from scripts.v3.evaluate import CONFIG, ROOT, protocol_files


def run(out, expected, device):
    torch.set_num_threads(1)
    cfg, base = protocol_files(expected)
    rules = base["world_audits"]
    contract = SensorContractV2.from_json(ROOT / "configs/v2/sensor_contract.json")
    if device != "cuda" or torch.cuda.get_device_name() != cfg["hardware"]["gpu"]:
        raise ValueError("audit requires the declared device")
    out.mkdir(parents=True, exist_ok=True)
    for kind, motion, scenario in product(cfg["worlds"], cfg["motions"], cfg["scenarios"]):
        path = out / f"{kind}-{motion}-{scenario}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["protocol"] != expected or (
                saved["world"],
                saved["target_motion"],
                saved["scenario"],
            ) != (kind, motion, scenario):
                raise ValueError("invalid existing audit")
            print("previous", path.name, saved["passed"], flush=True)
            continue
        start = time.monotonic()
        report = audit_world(
            contract,
            scenario,
            dict(
                episode_seconds=cfg["episode_seconds"],
                target_motion=motion,
                plume_model="puff",
                domain_randomization=False,
            ),
            episodes=rules["episodes_per_scenario"],
            device=device,
            seed_start=cfg["episode_seeds"]["audit"],
            scenario_configs=scenario_configs(cfg["noise_scale"], base),
            wind=WindConfig(speed_m_s=base["tuning"]["wind_speed_m_s"]) if kind == "wind" else None,
            min_teacher_success=rules["privileged_teacher_min_success"],
            min_odor_teacher_success=rules["odor_teacher_min_occlusion_success"],
            max_blind_success=rules["blind_fixed_action_max_success"],
        )
        if set(report["blind_policies"]) != set(rules["blind_policies"]):
            raise ValueError("missing blind control")
        report.update(
            world=kind,
            target_motion=motion,
            protocol=sha256(CONFIG),
            source=cfg["source"]["commit"],
            seconds=time.monotonic() - start,
        )
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
        print(
            "AUDIT",
            path.name,
            report["passed"],
            round(report["seconds"], 1),
            report["teacher"]["success_rate"],
            max(r["success_rate"] for r in report["blind_policies"].values()),
            report.get("failures"),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected", required=True)
    args = parser.parse_args()
    run(args.out, args.expected, "cuda")

"""Export the independently re-counted V3 study as CSV and an offline viewer.

The public entry point always rebuilds the data from the original receipts.
No intermediate training run or selection split can produce a formal report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

from flytrack_v3.train import sha256

from scripts.v3.checks import protocol_files
from scripts.v3.recalculate import calculate
from scripts.v3.registry import write_new


def unpack(row, prefix=""):
    """Flatten descriptive statistics using stable field names for sparse counts."""
    for key, value in row.items():
        label = prefix + str(key)
        if isinstance(value, dict):
            yield from unpack(value, label + "_")
        elif value is None or isinstance(value, (str, int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("non-finite result")
            yield label, value
        else:
            raise ValueError(f"expected a scalar in {label}")


def flatten_cell(row):
    n = row["episodes"]
    counts = (row["success"], row["collision"], row["miss_without_hit"])
    if n < 1 or sum(counts) != n or min(counts) < 0:
        raise ValueError("inconsistent outcomes")
    contact = {key: 0 for key in ("none", "target", "wall", "both")}
    contact.update(row["contact"])
    if len(contact) != 4 or min(contact.values()) < 0 or sum(contact.values()) != n:
        raise ValueError("inconsistent contact classes")
    phase = {key: 0 for key in ("before", "during", "after", "visible")}
    phase.update(row["contact_phase"])
    if (
        len(phase) != 4
        or min(phase.values()) < 0
        or n - contact["none"] != counts[1]
        or sum(phase.values()) != counts[1]
    ):
        raise ValueError("inconsistent contact totals")
    return dict(unpack(dict(row, contact=contact, contact_phase=phase)))


def contrasts(formal):
    primary = formal["primary"]
    families = [
        ("collision", "VO3", primary["collision"], False),
        ("primary", "VO3", primary["primary"], False),
        ("speed", "VO3", formal["A3"]["tests"], False),
    ]
    for name, item in formal["E1"].items():
        families.append(("attribution", name, item["tests"], item["descriptive_only"]))
    for family, variant, comparisons, descriptive in families:
        for name, test in comparisons.items():
            if name != test["name"]:
                raise ValueError("comparison identity mismatch")
            d, b = test["difference"], test["bootstrap"]
            if d["n_seeds"] != b["n_seeds"] or d["mean"] != b["mean"]:
                raise ValueError("incompatible intervals")
            yield dict(
                family=family,
                variant=variant,
                test=name,
                descriptive_only=descriptive,
                kind=test["kind"],
                threshold=test["threshold"],
                n_seeds=d["n_seeds"],
                difference=d["mean"],
                t_lower=d["low"],
                t_upper=d["high"],
                bootstrap_lower=b["low"],
                bootstrap_upper=b["high"],
                method="sign_flip" if test["degenerate"] else "paired_t",
                p_value=test["p_value"],
                p_holm=test["p_holm"],
                significant=test["passed"],
                meets_gate=test.get("meets_gate"),
            )


def attribution(formal):
    for variant, item in formal["E1"].items():
        for scope, group in (("all", item), ("wander", item["wander"])):
            for condition, rows in group["fixed_window"].items():
                for seed, value in rows.items():
                    yield dict(
                        variant=variant,
                        descriptive_only=item["descriptive_only"] or scope != "all",
                        motion=scope,
                        intervention=condition,
                        train_seed=seed,
                        observed_window=group["during"][condition].get(seed),
                        fixed_window=value,
                        group_eligible=group["eligible"],
                        group_matched=group["matched"],
                        group_max_onset_error_m=group["max_onset_error_m"],
                    )


def tables(report):
    """Keep formal data, selection scores and training costs in separate tables."""
    formal = report["formal"]
    for name in ("cells", "seed_cells", "world_scenario", "seed_world_scenario"):
        yield name, [flatten_cell(r) for r in formal[name]]
    yield "contrasts", list(contrasts(formal))
    yield "attribution", list(attribution(formal))
    yield "speed", [dict(train_seed=s, **item) for s, item in formal["A3"]["samples"].items()]
    selection, training = [], []
    for v, review in report["selection"]["variants"].items():
        choice = review["choice"]
        for stage, row in choice["scores"].items():
            selection.append(
                dict(variant=v, stage=int(stage), selected=int(stage) == choice["selected"], **row)
            )
        for case in review["training"]:
            training.extend(dict(variant=v, **cost) for cost in case["costs"])
    yield "selection", selection
    yield "training", training


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"no data for {path.name}")
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(keys), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def viewer(report, cfg, report_digest, contrasts):
    formal = report["formal"]
    main = formal["primary"]
    tests = main["primary"]
    speed = formal["A3"]
    e1 = formal["E1"]["VO3"]
    gates = {
        "collision": main["collision_gate"],
        "G-A": main["G-A"],
        "G-B": tests["G-B"]["meets_gate"],
        "G-C": all(tests[f"G-C_{k}"]["meets_gate"] for k in ("RW", "ER", "GRU")),
        "G-D": tests["G-D"]["meets_gate"],
        "E1": e1["meets_gate"],
        "A3": speed["meets_gate"],
    }
    if any(type(x) is not bool for x in gates.values()):
        raise ValueError("missing registered verdict")
    data = dict(
        protocol=report["protocol"],
        report=report_digest,
        selection=report["selection"]["selected"],
        variants=cfg["variants"] + cfg["references"],
        seeds=cfg["train_seeds"],
        worlds=cfg["worlds"],
        motions=cfg["motions"],
        scenarios=cfg["scenarios"],
        noise=cfg["noise_scale"],
        counts=formal["counts"],
        gates=gates,
        contrasts=contrasts,
        speed_positive=speed["positive"],
        e1={k: e1[k] for k in ("eligible", "matched", "pairs", "max_onset_error_m")},
        costs=report["engineering"]["costs"],
        cells=[r for r in formal["seed_cells"] if r["analysis"] == "main"],
    )
    if sum(r["episodes"] for r in data["cells"]) != formal["counts"]["main"]:
        raise ValueError("main cell count mismatch")
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("@@RESULTS@@") != 1:
        raise ValueError("bad viewer template")
    return template.replace("@@RESULTS@@", payload.replace("<", "\\u003c"))


def export(report, cfg, out):
    """Publish atomically after JSON, all CSV tables and the viewer have been written."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "data"
        stage.mkdir()
        write_new(stage / "recount.json", report)
        inputs = {}
        for name, rows in tables(report):
            write_csv(stage / f"{name}.csv", rows)
            if name == "contrasts":
                inputs[name] = rows
        html = viewer(report, cfg, sha256(stage / "recount.json"), inputs["contrasts"])
        (stage / "index.html").write_text(html, encoding="utf-8")
        hashes = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(stage.iterdir()))
        (stage / "SHA256SUMS").write_text(hashes, encoding="utf-8")
        stage.rename(out)
    return sha256(out / "SHA256SUMS")


def run(root, expected, out):
    cfg, _ = protocol_files(expected)
    report = calculate(root, expected)
    return export(report, cfg, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected", required=True)
    args = parser.parse_args()
    print("SHA256SUMS", run(args.root, args.expected, args.out))

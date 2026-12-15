"""Reproduce the offline ten-DN analysis using Step 2 verification.zip and six raw evals."""

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.motion_archive import CASES, EVIDENCE, REV, Study
from scripts.v3.motion_probe import BANDS, LABELS, MIN_BLOCKS, REPS, SEED, summarize_closed
from scripts.v3.motion_stimulus import controlled, open_summary
from scripts.v3.odor_timing import CELLS
from scripts.v3.step2_eval import MODELS
from scripts.v3.step2_report import require

REGISTRATION = "1d85d6c"
CHECKS = (("wind", 47000), ("wind", 25000), ("v1compat", 47000))


def run(study, arm):
    with study.archive(arm) as z:
        summary = study.summary(z, arm)
        source = study.models[arm]
        fixtures = []
        control = {}
        for ix, (world, motion) in enumerate(CELLS):
            data, seeds = study.fixture(z, arm, summary, ix)
            group = controlled(data, seeds, study.motor)
            np.testing.assert_allclose(
                group["fields"]["mean"].mean(),
                1000 * source["stimuli"][ix]["responses"]["motion_gap"]["speed"],
                atol=1e-6,
                rtol=0,
            )
            fixtures.append(group)
            control[f"{world}-{motion}"] = open_summary([group])
        control["pooled"] = open_summary(fixtures)
        samples, errors = study.closed(z, arm, summary)
    cells = {}
    pairs = []
    for world, offset in CHECKS:
        for case in CASES:
            key = f"{world}-{offset}-{case}"
            fit = samples[world, case, 1000]
            test = samples[world, case, offset]
            probes, paired = summarize_closed(fit, test, study.motor)
            cells[key] = dict(
                world=world,
                offset=offset,
                case=case,
                fit=len(fit["seed"]),
                test=len(test["seed"]),
                probes=probes,
            )
            pairs.extend([dict(cell=key, **r) for r in paired])
    return dict(
        arm=arm,
        registration=REGISTRATION,
        evidence=EVIDENCE,
        revision=REV,
        source=source["archive"],
        checkpoint=source["checkpoint"],
        dynamics=source["dynamics"],
        frozen=study.frozen,
        body_ids=study.motor.ids,
        speed_weights=study.motor.speed_w.tolist(),
        n_closed_audited=2560,
        n_controlled=256,
        kinematics_error=errors,
        settings=dict(reps=REPS, seed=SEED, min_blocks=MIN_BLOCKS, fit_offset=1000),
        controls=control,
        cells=cells,
        pairs=pairs,
    )


def write_csv(path, rows):
    keys = list(rows[0])
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return write_file(path, lambda f: f.write(text.getvalue().encode("utf-8-sig")))


def unpack(x):
    return [x["value"], *(x["ci"] if x["ci"] else [None, None])]


def overview(study, out):
    estimates = []
    parameters = []
    pair_rows = []
    cells = []
    hashes = {}
    for arm in MODELS:
        path = out / (arm + ".json")
        x = read(path)
        hashes[arm] = file_sha256(path)
        require(
            x["registration"] == REGISTRATION
            and x["arm"] == arm
            and x["revision"] == REV
            and x["evidence"] == EVIDENCE
            and x["source"] == study.models[arm]["archive"]
            and x["body_ids"] == list(study.motor.ids)
            and x["settings"] == dict(reps=REPS, seed=SEED, min_blocks=MIN_BLOCKS, fit_offset=1000)
            and set(x["cells"]) == {f"{w}-{offset}-{c}" for w, offset in CHECKS for c in CASES}
            and x["dynamics"] == study.models[arm]["dynamics"]
            and x["checkpoint"] == study.models[arm]["checkpoint"],
            "invalid or partial motion results",
        )
        pair_rows.extend([dict(model=arm, **r) for r in x["pairs"]])
        for cell, panel in x["cells"].items():
            base = dict(model=arm, world=panel["world"], offset=panel["offset"], case=panel["case"])
            require(
                cell == f"{panel['world']}-{panel['offset']}-{panel['case']}", "mislabeled test"
            )
            for label in LABELS:
                cohorts = panel["probes"][label]
                require(
                    sum(cohorts[k]["n"] for k in BANDS) == panel["test"] == cohorts["all"]["n"],
                    "distance bins do not partition the study",
                )
                for band in ("all", *BANDS):
                    u = cohorts[band]
                    f = dict(**base, label=label, band=band)
                    m = u.get("matched", {})
                    cells.append(
                        dict(
                            **f,
                            n=u["n"],
                            positive=u["positive"],
                            negative=u["negative"],
                            episodes=u["episodes"],
                            blocks=u["blocks"],
                            pairs=m.get("n"),
                            pair_blocks=m.get("blocks"),
                            same_episode=m.get("same_episode"),
                        )
                    )
                    for family in ("r2", "increment", "effects", "rank"):
                        for feature, item in (u if family in u else m).get(family, {}).items():
                            mid, lo, hi = unpack(item)
                            estimates.append(
                                dict(
                                    **f, family=family, feature=feature, estimate=mid, lo=lo, hi=hi
                                )
                            )
        for cell, group in x["controls"].items():
            for subset in ("all", "matched"):
                q = group[subset]
                for family in ("effects", "rank"):
                    for name, measurement in q[family].items():
                        mid, lo, hi = unpack(measurement)
                        parameters.append(
                            dict(
                                model=arm,
                                cell=cell,
                                subset=subset,
                                family=family,
                                feature=name,
                                n=q["test" if family == "rank" else "n"],
                                estimate=mid,
                                lo=lo,
                                hi=hi,
                            )
                        )
    require(sum((x["pairs"] or 0) for x in cells) == len(pair_rows), "wrong pair count")
    tables = {"coverage": cells, "scores": estimates, "stimuli": parameters, "pairs": pair_rows}
    results = {
        k: dict(rows=len(rows), sha256=write_csv(out / (k + ".csv"), rows))
        for k, rows in tables.items()
    }
    return dict(
        inputs=EVIDENCE,
        registration=REGISTRATION,
        models=hashes,
        files=results,
        environment=dict(
            python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__)
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=(*MODELS, "summary", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if (
        args.root.resolve() == args.out.resolve()
        or args.root.resolve() in args.out.resolve().parents
    ):
        raise ValueError("use a separate fresh output folder")
    study = Study(args.root)
    if args.arm != "summary":
        for arm in MODELS if args.arm == "all" else [args.arm]:
            path = args.out / (arm + ".json")
            require(not path.exists(), "refusing to overwrite a completed arm")
            print("MOTION", arm, write_new(path, run(study, arm)), flush=True)
    if args.arm in ("all", "summary"):
        print("VERIFIED", write_new(args.out / "index.json", overview(study, args.out)), flush=True)


if __name__ == "__main__":
    main()

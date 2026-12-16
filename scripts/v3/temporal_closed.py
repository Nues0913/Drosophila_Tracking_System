"""Paired research-only CPU tests for the registered short-history trial.

These use new mechanism scenes and the same CPU widths for both arms. They do
not count toward the six development gates or change any deployment artifact.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint

from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.circuit_world import episode_numbers, settings
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_events import is_case, summarize
from scripts.v3.temporal_probe import REPS, SEED, interval
from scripts.v3.temporal_rollout import OFFSETS, WORLDS, N, check_records, trajectory
from scripts.v3.temporal_transfer import load_packet, outcomes
from scripts.v3.temporal_trial import load_treatment

MOTIONS = ("curved", "wander")
CONTACT = ("target", "wall", "both")
VISIBLE = {"curved": 84000, "wander": 84100}


def roster(panel, motion):
    if panel == "hidden":
        offset = OFFSETS["mechanism"][motion]
        cases = ["occlusion"] * N
    else:
        require(panel == "visible", "unknown CPU panel")
        offset = VISIBLE[motion]
        cases = ["normal"] * (N // 2) + ["noise"] * (N // 2)
    return episode_numbers(settings()[0], "mechanism", 1, offset, N), cases


def verify_batch(arrays, panel, motion):
    seeds, scenarios = roster(panel, motion)
    require(
        arrays["seed"].tolist() == seeds and arrays["wander"].tolist() == [motion == "wander"] * N,
        "unpaired CPU trajectories",
    )
    check_records({k: torch.from_numpy(v) for k, v in arrays.items()}, scenarios)
    events = outcomes(arrays)
    for i, seed in enumerate(seeds):
        r = events[str(seed)]
        r.update(
            seed=seed,
            motion=motion,
            scenario=scenarios[i],
            tracked=int(arrays["tracked"][:, i].sum()),
            steps=int(arrays["live"][:, i].sum()),
        )
        if panel == "visible":
            events[str(seed)] = {
                k: r[k] for k in ("seed", "motion", "scenario", "tracked", "steps", "outcome")
            }
    return events


def sealed(result, world, arm, panel, motion, p):
    base = result / world / arm / panel
    path = base / (motion + ".npz")
    receipt = read(path.with_suffix(".json"))
    require(
        receipt
        == dict(
            world=world,
            arm=arm,
            panel=panel,
            motion=motion,
            data=file_sha256(path),
            frozen=frozen_fingerprint(p),
            dynamics=fingerprint(changes(p)),
        ),
        "changed test artifact or circuit",
    )
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    return verify_batch(data, panel, motion)


@torch.no_grad()
def produce(wave, trial, out, world, arm, panel, motions):
    require(panel == "visible" or arm == "tau", "use the existing unmodified mechanism stream")
    p = load_a3(wave) if arm == "a3" else load_treatment(wave, trial)
    fixed = frozen_fingerprint(p)
    dynamics = fingerprint(changes(p))
    p.refresh_rest_state(full=True)
    folder = out / world / arm / panel
    folder.mkdir(exist_ok=True, parents=True)
    for motion in motions:
        print("running", world, arm, panel, motion, flush=True)
        dest = folder / (motion + ".npz")
        require(not dest.exists() and not dest.with_suffix(".json").exists(), "already tested")
        seeds, cases = roster(panel, motion)
        x = trajectory(p, world, motion, seeds, scenarios=cases)
        verify_batch(x, panel, motion)
        require(
            fixed == frozen_fingerprint(p) and dynamics == fingerprint(changes(p)),
            "changed parameters",
        )
        keys = (
            "seed",
            "wander",
            "kinematics",
            "raw_odor",
            "sensor",
            "live",
            "occluded",
            "dn",
            "tracked",
            "near",
            "contact",
            "action",
            "applied",
            "terminal_success",
            "end",
        )
        data = {k: x[k] for k in keys}
        digest = write_file(dest, lambda f, record=data: np.savez_compressed(f, **record))
        write_new(
            dest.with_suffix(".json"),
            dict(
                data=digest,
                frozen=fixed,
                dynamics=dynamics,
                arm=arm,
                panel=panel,
                motion=motion,
                world=world,
            ),
        )
        del x, data
        print("sealed", digest, flush=True)


def counts(rows):
    result = Counter(r["outcome"] for r in rows)
    return dict(
        n=len(rows),
        success=result["success"],
        collision=sum(result[k] for k in CONTACT),
        target=result["target"],
        wall=result["wall"],
        both=result["both"],
        far=result["too_far"],
        other=result["other_miss"],
        tracking=float(np.mean([r["tracked"] / 1200 for r in rows])),
    )


def compare(before, after, scenario):
    require(before.keys() == after.keys() and before, "unmatched episode set")
    names = sorted(before, key=lambda k: (before[k]["motion"], int(k)))
    for k in names:
        for field in ("motion", "scenario", "seed"):
            require(before[k][field] == after[k][field], "identity mismatch")
        require(
            before[k]["scenario"] == scenario and int(k) == before[k]["seed"], "mixed scenarios"
        )
    a, b = ([r[k] for k in names] for r in (before, after))
    n = len(a) // 2
    require(
        n == (64 if scenario == "occlusion" else 32)
        and len(a) == 2 * n
        and [r["motion"] for r in a] == [m for m in MOTIONS for _ in range(n)],
        "unbalanced samples",
    )
    result = dict(a3=counts(a), tau=counts(b), motions={}, transitions={}, estimates={})
    for i, m in enumerate(MOTIONS):
        s = slice(i * n, (i + 1) * n)
        result["motions"][m] = dict(a3=counts(a[s]), tau=counts(b[s]))
    for x, y in zip(a, b, strict=True):
        table = result["transitions"].setdefault(x["outcome"], {})
        table[y["outcome"]] = table.get(y["outcome"], 0) + 1

    def values(rows):
        return np.array(
            [
                [
                    r["outcome"] == "success",
                    r["outcome"] in CONTACT,
                    r["outcome"] == "too_far",
                    r["tracked"] / 1200,
                ]
                for r in rows
            ]
        )

    rng = np.random.default_rng(SEED)
    plan = np.column_stack([rng.integers(n, size=(REPS, n)), n + rng.integers(n, size=(REPS, n))])
    differences = values(b) - values(a)
    for j, key in enumerate(("success", "collision", "far", "tracking")):
        result["estimates"][key] = dict(
            delta=float(differences[:, j].mean()), interval=interval(differences[plan, j].mean(1))
        )
    if scenario == "occlusion":
        both = [
            k
            for k in names
            if before[k].get("confirmed_before") and after[k].get("confirmed_before")
        ]
        recovered = {
            tag: sum(rows[k]["in4_before"] for k in both)
            for tag, rows in [("a3", before), ("tau", after)]
        }
        result.update(
            a3_events=summarize(a),
            tau_events=summarize(b),
            common_exit=dict(n=len(both), **recovered),
            old_opportunities=dict(
                Counter(after[k]["outcome"] for k in names if is_case(before[k]))
            ),
        )
    return result


@torch.no_grad()
def report(wave, trial, trajectories, out, world):
    models = {"a3": load_a3(wave), "tau": load_treatment(wave, trial)}
    paired = {}
    for scenario in ("occlusion", "normal", "noise"):
        panel = "hidden" if scenario == "occlusion" else "visible"
        arms = {}
        for arm, p in models.items():
            rows = arms[arm] = {}
            for motion in MOTIONS:
                if arm == "a3" and panel == "hidden":
                    x, _, _ = load_packet(trajectories, world, "mechanism", motion, p)
                    current = verify_batch(x, panel, motion)
                    del x
                else:
                    current = sealed(out, world, arm, panel, motion, p)
                require(not rows.keys() & current.keys(), "duplicated seed")
                rows.update({k: v for k, v in current.items() if v["scenario"] == scenario})
        paired[scenario] = compare(arms["a3"], arms["tau"], scenario)
        write_new(out / world / (scenario + "-rows.json"), arms)
    write_new(out / world / "paired.json", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "trial", "trajectories", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("world", choices=WORLDS)
    parser.add_argument("arm", choices=("report", "a3", "tau"))
    parser.add_argument("--panel", choices=("visible", "hidden"), default="visible")
    parser.add_argument("--motion", choices=MOTIONS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.arm == "report":
        report(args.wave, args.trial, args.trajectories, args.out, args.world)
    else:
        produce(
            args.wave,
            args.trial,
            args.out,
            args.world,
            args.arm,
            args.panel,
            [args.motion] if args.motion else MOTIONS,
        )

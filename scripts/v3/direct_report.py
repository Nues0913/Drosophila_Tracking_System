"""Replay a registered whole-episode experiment and score the unmodified dev grids."""

import argparse
import tempfile
import zipfile
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.direct_search import SNAPSHOTS, STEPS

from scripts.v3.bias3_report import detail, kinematics, transition
from scripts.v3.circuit_gate import retention
from scripts.v3.circuit_io import read, write_new
from scripts.v3.direct_eval import HOLDOUT, MODELS, PANELS, endpoint
from scripts.v3.direct_train import Basis, verified
from scripts.v3.recovery_report import fixed_controls
from scripts.v3.step2_report import (
    compare_models,
    measure_packet,
    model_for,
    require,
    sealed_read,
    verify_receipt,
)
from scripts.v3.wave2_report import SEED


def _study(key):
    if key == "E1":
        return (MODELS, PANELS, HOLDOUT, SNAPSHOTS, STEPS, Basis, verified, endpoint)
    if key == "E2":
        from flytrack_v3.response_search import SAVES

        from scripts.v3 import response_eval as e

        return (e.MODELS, e.PANELS, e.HOLDOUT, SAVES, e.STEPS, e.Policies, e.verified, e.endpoint)
    raise ValueError("unknown experiment")


def revision(root):
    return (root / "revision").read_text().strip()


def extract(root, step, path, *, study="E1"):
    models, _, _, snapshots, *_ = _study(study)
    require(step in snapshots, "invalid generation")
    packet, receipt = verify_receipt(root, models[-1] + "-" + str(step))
    with zipfile.ZipFile(packet) as z:
        names = {"model_card.json", "vectors.pt", "checkpoint.pt"}
        require(
            len(z.namelist()) == 4 and set(z.namelist()) == names | {"HASHES.sha256"},
            "bad candidate packet",
        )
        lines = z.read("HASHES.sha256").decode().splitlines()
        require(
            len(lines) == 3 and set(lines) == {receipt["inner"][k] + "  " + k for k in names},
            "unbound member digest",
        )
        for name in names:
            with (path / name).open("xb") as f:
                f.write(sealed_read(z, receipt, name))


@torch.no_grad()
def training(root, out, until, *, study="E1"):
    _, _, _, snapshots, _, factory, validate, _ = _study(study)
    require(until in (20, snapshots[-1]), "unregistered stop")
    c = model_for(root)
    basis = factory(c, root / "inputs", revision(root))
    history = []
    steps = {}
    for step in snapshots:
        if step > until:
            break
        with tempfile.TemporaryDirectory() as d:
            extract(root, step, Path(d), study=study)
            search, ledger, card = validate(c, basis, Path(d), step)
        for row, old in zip(ledger[: len(history)], history, strict=True):
            require(
                row.keys() == old.keys()
                and all(
                    torch.equal(val, old[k]) if torch.is_tensor(val) else val == old[k]
                    for k, val in row.items()
                ),
                "training history changed on resume",
            )
        history = ledger
        steps[step] = dict(
            dynamics=card["dynamics"],
            peak_mib=card["peak_mib"],
            checkpoint=card["checkpoint"],
            vectors=card["vectors"],
            audit=card["audit"],
            replay=card["replay"],
            privilege_check=card["privilege_check"],
            simulated=card["env_steps"],
            live=card["live_steps"],
        )
    require(len(history) == until, "truncated trial")
    return write_new(
        out / f"training-{until}.json",
        dict(
            steps=steps,
            identity=basis.identity,
            seconds=[r["seconds"] for r in history],
            trajectory=search.decisions if study == "E1" else search,
        ),
    )


@torch.no_grad()
def evaluate(root, out, arm, *, study="E1"):
    models, panels, _, _, total, _, _, load = _study(study)
    require(arm in models, "unregistered model")
    c = model_for(root)
    rev = revision(root)
    with tempfile.TemporaryDirectory() as d:
        folder = None
        if arm == models[-1]:
            folder = Path(d)
            extract(root, total, folder, study=study)
        card = load(c, root / "inputs", rev, arm, folder)
    identity = (
        (c.initial_dynamics, None, None)
        if card is None
        else (card["dynamics"], card["checkpoint"], card["vectors"])
    )
    return measure_packet(
        root, out, arm, rev, c, identity, panels, details=detail, performance_only=True
    )


def decision(root, out, *, study="E1"):
    models, panels, holdout, _, total, *_ = _study(study)
    pairs = (("vo2", models[1:]), ("conflict", (models[-1],)))

    compare_models(root, out, models, panels, pairs, seed=SEED)
    index = read(out / "comparisons.json")
    proof = read(out / f"training-{total}.json")
    data = {}
    for arm in models:
        f = out / arm / "model.json"
        require(index["models"][arm] == file_sha256(f), "unverified model")
        model = read(f)
        if arm == models[-1]:
            require(
                model["dynamics"] == proof["steps"][str(total)]["dynamics"], "changed final weights"
            )
        data[arm] = model["episodes"]
    results = {}
    for arm in models:
        rows = data[arm]
        fixed, counts = fixed_controls(rows["1000"])
        entry = results[arm] = dict(counts=counts, kinematics={}, transitions={})
        for off, panel in panels.items():
            z = entry["kinematics"][str(off)] = {}
            for world in sorted({w for w, _ in panel}):
                h = [
                    r
                    for r in rows[str(off)]
                    if r["world"] == world and r["scenario"] == "occlusion"
                ]
                require(len(h) == 128, "incomplete hidden evaluation")
                z[world] = {k: kinematics(h, k) for k in ("near", "chase")}
        for other in models[: models.index(arm)]:
            key = other + "-to-" + arm
            file = out / "pairs" / (key + ".json")
            require(index["comparisons"][key]["sha256"] == file_sha256(file), "unbound pair")
            pair = read(file)
            if other == "vo2":
                relative = pair["six"]["checks"]
                require(relative.keys() == fixed.keys(), "changed primary criteria")
                both = {k: bool(relative[k] and fixed[k]) for k in fixed}
                entry.update(
                    six=both,
                    passed=all(both.values()),
                    absolute=fixed,
                    relative=relative,
                    retention=retention(pair["comparisons"]["1000"]),
                )
            entry["transitions"][other] = {
                str(off): {
                    w: transition(data[other][str(off)], rows[str(off)], w)
                    for w in sorted({w for w, _ in panel})
                }
                for off, panel in panels.items()
            }
    candidate = results[models[-1]]
    h = candidate["transitions"]["conflict"][str(holdout)]["wind"]

    def contacts(name):
        return sum(
            r["collision"]
            for r in data[name][str(holdout)]
            if r["scenario"] == "occlusion" and r["world"] == "wind"
        )

    candidate["replicated"] = h["gained"] > h["lost"] and contacts(models[-1]) <= contacts(
        "conflict"
    )
    recommend = (
        candidate["passed"] and candidate["retention"]["eligible"] and candidate["replicated"]
    )
    return write_new(
        out / "decision.json",
        dict(
            revision=revision(root),
            results=results,
            comparisons=file_sha256(out / "comparisons.json"),
            training=file_sha256(out / f"training-{total}.json"),
            old_controls=["vo2", "conflict"],
            holdout=holdout,
            proposal=models[-1] if recommend else None,
            eligible_for_deployment=False,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--study", choices=("E1", "E2"), default="E1")
    ap.add_argument("mode", choices=("warm", "training", "decision", *MODELS, "response"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.mode in ("warm", "training"):
        digest = training(
            args.root,
            args.out,
            20 if args.mode == "warm" else _study(args.study)[4],
            study=args.study,
        )
    elif args.mode == "decision":
        digest = decision(args.root, args.out, study=args.study)
    else:
        digest = evaluate(args.root, args.out, args.mode, study=args.study)
    print("VERIFIED", args.mode, digest)

"""Export the sealed V3 policies from verified local results, without optimizer data."""

from __future__ import annotations

import argparse
import gc
import math
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
from flytrack_v3.compact import prepare_runtime
from flytrack_v3.deployment import export_bundle, load_bundle
from flytrack_v3.memory import MemoryActor
from flytrack_v3.narrow import NarrowInference
from flytrack_v3.train import sha256

from scripts.v3.checks import matches
from scripts.v3.registry import read, write_new


def actor_list(cfg, deployment=False):
    first = [(v, cfg["deployment"]["train_seed"]) for v in cfg["deployment"]["actors"]]
    if deployment:
        return first
    return first + [
        (v, s) for v in cfg["variants"] for s in cfg["train_seeds"] if (v, s) not in first
    ]


def inventory(folder):
    result = {}
    for f in sorted(folder.rglob("*")):
        if f.is_symlink() or not f.resolve().is_relative_to(folder.resolve()):
            raise ValueError("unexpected external file")
        if f.is_file():
            result[str(f.relative_to(folder))] = sha256(f)
    return result


def verify_identity(folder, variant, seed, models, cfg):
    parent, weights = models
    actual = inventory(folder)
    card = read(folder / "model_card.json")
    head = read(folder / "readout/model_card.json")
    matches(
        card,
        spec_version="v3",
        variant=variant,
        readout="memory",
        base_manifest=parent,
        head_card=actual["readout/model_card.json"],
        trainable_parameters=cfg["training"]["parameters"],
    )
    matches(card["provenance"], train_seed=seed, readout_seed=cfg["training"]["seed_base"] + seed)
    matches(head["settings"], seed=card["provenance"]["readout_seed"])
    if (
        actual["base/SHA256SUMS"] != parent
        or head["weights"] != weights
        or actual["readout/head.pt"] != weights
        or head["settings"]["backbone"] != parent
        or (folder / "SHA256SUMS").read_text().strip()
        != actual["model_card.json"] + "  model_card.json"
    ):
        raise ValueError("bundle differs from sealed selection")
    base = {}
    for line in (folder / "base/SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        if (
            Path(name).name != name
            or name in base
            or name
            not in {
                "frontend.npz",
                "input_norm.npz",
                "weights.pt",
                "graph.npz",
                "sensor_contract.json",
                "model_card.json",
            }
            or actual["base/" + name] != digest
        ):
            raise ValueError("inconsistent base files")
        base[name] = digest
    if set(actual) != {
        "SHA256SUMS",
        "model_card.json",
        "base/SHA256SUMS",
        "readout/head.pt",
        "readout/model_card.json",
        *["base/" + k for k in base],
    }:
        raise ValueError("unexpected deployment input")
    return actual


@torch.no_grad()
def parity(folder, compact=None, narrow=None, steps=8):
    """Compare the deployed adapter with the evaluation actor, with resets in both worlds."""
    if steps < 1:
        raise ValueError("no equivalence sample")

    def context():
        return NarrowInference(narrow) if narrow else nullcontext()

    # Moving the adapter onto its final device clears the rest cache. Use
    # exactly the same sparse implementation at reset as during each rollout.
    with context():
        original, contract, _ = load_bundle(folder)
        compiled, _, _ = load_bundle(folder)
    model = MemoryActor(original.policy, original.head)
    if compact:
        prepare_runtime(compiled, compact)
    rng = torch.Generator().manual_seed(1788)
    # V2 export tests specify this tolerance for cross-kernel float32 results.
    # Require exact equality between the two ordered CSR implementations.
    numerical = bool(compact and not narrow)
    tol = dict(atol=1e-6, rtol=1e-5) if numerical else dict(atol=0, rtol=0)
    counts = {}
    for world in ("wind", "v1compat"):
        with context():
            model.reset(1, "cpu")
        with nullcontext() if compact else context():
            state = compiled.initial_state(1, "cpu")
        torch.testing.assert_close(state, (model.sensory, model.central, model.hidden), **tol)
        count = 4 if world == "wind" else 3
        max_error = 0.0
        max_central_error = 0.0
        for _ in range(steps):
            obs = dict(
                vision=torch.rand(1, 2, contract.n_ommatidia, generator=rng),
                odor=torch.rand(1, 2, generator=rng),
                valid=(torch.rand(1, count, generator=rng) > 0.1).float(),
            )
            if count == 4:
                obs["wind"] = torch.randn(1, 2, generator=rng)
                full = obs
            else:
                full = dict(
                    obs,
                    wind=torch.zeros(1, 2),
                    valid=torch.cat([obs["valid"], torch.zeros(1, 1)], dim=1),
                )
            with context():
                expected = model.act(full, None)
            with nullcontext() if compact else context():
                value, state, _ = compiled(obs, state)
            torch.testing.assert_close(value, expected, **tol)
            torch.testing.assert_close(state, (model.sensory, model.central, model.hidden), **tol)
            max_central_error = max(
                max_central_error, float((state[1] - model.central).abs().max())
            )
            err = float((value - expected).abs().max())
            if not math.isfinite(err):
                raise ValueError("non-finite action")
            max_error = max(max_error, err)
        counts[world] = dict(
            steps=steps, max_error=max_error, max_central_error=max_central_error, **tol
        )
    return counts


def check_manifest(root, cfg, expected, deployment=False):
    name = "deployment.json" if deployment else "actors.json"
    table = read(root / name)
    matches(table, protocol=expected, source=cfg["source"]["commit"])
    names = actor_list(cfg, deployment)
    if [(r["variant"], r["seed"]) for r in table["actors"]] != names:
        raise ValueError("incomplete actor list")
    for row in table["actors"]:
        v, s = row["variant"], row["seed"]
        files = verify_identity(root / v / f"s{s}", v, s, row["models"], cfg)
        if row["stage"] not in cfg["selection"]["candidates"] or files != row["files"]:
            raise ValueError("export changed after verification")
    return table


def export_study(study, models, root, expected, compact, narrow):
    # Only the offline export needs trajectory replay and statistical dependencies.
    from scripts.v3.provenance import Evidence
    from scripts.v3.recalculate import identity, review_seal

    torch.set_num_threads(1)
    db = Evidence(study, expected)
    cfg = db.cfg
    seal = review_seal(db)
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    meta = dict(
        protocol=expected,
        source=cfg["source"]["commit"],
        seal=seal["sha256"],
        compact=sha256(compact),
        narrow=sha256(narrow),
    )
    deploy = actor_list(cfg, True)
    for v, s in actor_list(cfg):
        selected = seal["selected"][v]
        parent = models / (v[:-1] + "2") / f"seed_{s}/stage2/final"
        head = db.root / f"fit/{v}/s{s}/stage{selected}/head"
        ids = identity(db, seal, v, s)
        if [sha256(parent / "SHA256SUMS"), sha256(head / "head.pt")] != ids:
            raise ValueError("export source mismatch")
        final = root / v / f"s{s}"
        final.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as td:
            bundle = Path(td) / "bundle"
            with torch.no_grad(), NarrowInference(narrow):
                export_bundle(parent, head, bundle)
            files = verify_identity(bundle, v, s, ids, cfg)
            target = (v, s) in deploy
            check = parity(bundle, compact if target else None, narrow, steps=80 if target else 8)
            native = parity(bundle, compact, steps=30) if target else None
            bundle.rename(final)
        rows.append(
            dict(
                variant=v,
                seed=s,
                stage=selected,
                models=ids,
                files=files,
                parity=check,
                native_parity=native,
            )
        )
        if len(rows) == len(deploy):
            write_new(root / "deployment.json", dict(meta, actors=rows))
            check_manifest(root, cfg, expected, True)
        print("BUNDLE", v, s, selected, files["model_card.json"], flush=True)
        gc.collect()
    write_new(root / "actors.json", dict(meta, actors=rows))
    check_manifest(root, cfg, expected)
    print("VERIFIED", len(rows), sha256(root / "actors.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "models", "root", "compact", "narrow"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--expected", required=True)
    export_study(**vars(p.parse_args()))

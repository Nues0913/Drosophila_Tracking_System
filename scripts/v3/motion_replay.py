"""A-3 open-loop verification and factorial state replay. No output reaches the world."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import fingerprint, load_circuit
from flytrack_v3.deterministic import MatchedInference, disable_tf32

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_intervene import replicate
from scripts.v3.circuit_io import write_file, write_new
from scripts.v3.motion_archive import EVIDENCE, REV, odor_features
from scripts.v3.motion_matched import ReplayOrder
from scripts.v3.motion_stimulus import validate_pair
from scripts.v3.odor_timing import CELLS, EPS
from scripts.v3.phase_common import check_frozen, identity
from scripts.v3.phase_probe import PAIRS, advance, feed, settle
from scripts.v3.phase_stimulus import fixture
from scripts.v3.step2_eval import N, check_arm
from scripts.v3.step2_report import require

ARM = "a3"
CHECKPOINT = "893dc2f5de92aaa05b9e9ad80c235dd43c6a1d36bcad76667c7235da6a334b0f"
PACKED = "0a641982657ab9e7ef6285edba568bf240d4b325c382e8ca7da2527c3cc801f8"
HORIZONS = (1, 5, 10, 20, 40)
FACTORS = ("central", "adaptation", "tail")
CUDA_NAMES = "33d35351392ffa9d20ba8aa91d1474b6d0e519ec46fc0a7d02e21cdb593d0c96"


def cuda_gate(xml):
    require(xml is not None, "missing qualification")
    cases = list(ET.parse(xml).iter("testcase"))
    names = sorted(c.attrib.get("name", "") for c in cases)
    require(
        len(cases) == len(set(names)) == 9
        and hashlib.sha256(json.dumps(names).encode()).hexdigest() == CUDA_NAMES
        and all(c.find(k) is None for k in ("skipped", "error", "failure") for c in cases),
        "require nine passed CUDA checks",
    )
    require(
        "A100" in torch.cuda.get_device_name()
        and str(torch.__version__) == "2.9.1+cu126"
        and os.getenv("NVIDIA_TF32_OVERRIDE") == "0"
        and os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "0",
        "same-series A100 replay only",
    )


def endpoint(bundle, device):
    with TemporaryDirectory() as td:
        directory = Path(td)
        with ZipFile(io.BytesIO(bundle.read("inputs/models.zip"))) as weights:
            weights.extractall(directory)
        for f in ("vectors.pt", "model_card.json"):
            (directory / f).write_bytes(bundle.read("records/a3/306/" + f))
        c = load_circuit(directory, REGISTRY, "VO2", 1, device)
        card = restore_vectors(c, directory)
        check_arm(card, ARM, REV)
        require(card["checkpoint"] == CHECKPOINT, "unverified endpoint")
        p = c.policy.eval().requires_grad_(False)
        p.refresh_rest_state(full=True)
        locked = identity(p)
        require(
            locked == dict(frozen=c.initial_frozen, dynamics=card["dynamics"]), "changed endpoint"
        )
        check_frozen(p, locked)
        return p, locked


def signal(z, cell, device):
    meta = json.loads(z.read(f"stimulus-{cell}/result.json"))
    wanted = (
        "fixture_gap",
        "fixture_plume",
        "fixture_antennae",
        "fixture_bearing",
        "fixture_closing",
        "fixture_valid",
        "sensors",
        "command",
        "latent",
        "dn",
        "receptors",
    )
    with np.load(io.BytesIO(z.read(f"stimulus-{cell}/probe.npz")), allow_pickle=False) as raw:
        a = {k: raw[k] for k in wanted}
    require(validate_pair(a) == N and tuple(meta["pairs"]) == PAIRS, "paired fixture required")
    j = PAIRS.index("motion")
    record = {
        k: torch.from_numpy(a[k][j]).permute(2, 0, 1, 3).reshape(2 * N, 60, -1).to(device)
        for k in ("dn", "receptors", "command", "sensors")
    }
    record["valid"] = torch.from_numpy(a["fixture_valid"]).to(device)
    return record, meta


def prepare(p, record, seeds, cell):
    # Rebuild the common wall image. The chemical channels always use the saved inputs.
    world, motion = CELLS[cell]
    x = fixture(p.contract, world, motion, seeds, p.log_std.device)
    require(torch.equal(x["valid"], record["valid"]), "validity flags changed")
    wind = record["sensors"][:, :, 2:]
    require(torch.equal(wind[:N], wind[N:]), "unequal wind")
    x["wind"] = wind[:N, -1]
    sensory, state = replicate(*settle(p, x), 2)
    vision = x["geometry"].repeat(1, 2, 1, 1)
    flags = record["valid"].repeat(2, 1)
    frames = [(vision[i], record["sensors"][:, i, :2], wind[:, i], flags) for i in range(60)]
    return sensory, state, frames, fingerprint({"shared_visibility": x["geometry"], "valid": flags})


def compare_error(current, recorded):
    require(current.shape == recorded.shape and torch.isfinite(current).all(), "invalid replay")
    return float((current.double() - recorded.double()).abs().max())


def guard(errors):
    require(
        set(errors) == {"speed", "turn", "dn", "receptors"}
        and all(0 <= v <= EPS for v in errors.values()),
        "replay outside predeclared tolerance",
    )


def baseline(p, record, seeds, cell):
    sensory, state, frames, image = prepare(p, record, seeds, cell)
    fork = {}
    measured = {"dn": [], "receptors": [], "command": []}
    for i, frame in enumerate(frames):
        if 60 - i in HORIZONS:
            fork[60 - i] = (sensory, state)
        code, sensory = feed(p, frame, sensory)
        require(
            torch.equal(
                code[:N, : p.encoder.chemical_columns.start],
                code[N:, : p.encoder.chemical_columns.start],
            ),
            "different visual histories",
        )
        cmd, state, dn = advance(p, None, code, state)
        measured["command"].append(cmd)
        measured["dn"].append(dn)
        measured["receptors"].append(code[:, p.encoder.chemical_columns])
    result = {k: torch.stack(v, dim=1) for k, v in measured.items()}
    errors = {k: compare_error(result[k], record[k]) for k in ("dn", "receptors")}
    for j, name in enumerate(("speed", "turn")):
        errors[name] = compare_error(result["command"][..., j], record["command"][..., j])
    print("REPLAY", cell, errors, flush=True)
    return frames, fork, result, dict(errors=errors, background=image)


def cube_parts(y):
    """Mean marginal difference over all six paths. Also retain absolute one-factor changes."""
    require(y.shape[:3] == (2, 2, 2) and np.isfinite(y).all(), "incomplete cube")
    signed = np.zeros((3, *y.shape[3:]), dtype=float)
    absolute = []
    for order in itertools.permutations(range(3)):
        state = [0, 0, 0]
        for axis in order:
            before = y[tuple(state)]
            state[axis] = 1
            signed[axis] += (y[tuple(state)] - before) / 6
    for k in range(3):
        absolute.append(np.abs(np.diff(y, axis=k)).mean(axis=(0, 1, 2)))
    np.testing.assert_allclose(signed.sum(0), y[1, 1, 1] - y[0, 0, 0], atol=1e-10, rtol=0)
    return signed, np.stack(absolute)


def swap(x):
    require(len(x) > 0 and len(x) % 2 == 0, "unpaired state")
    a, b = x.chunk(2)
    return torch.cat([b, a])


def exchange(p, frames, start, ref, k):
    """The tail stays in native order. Exchange central and/or receptor histories only."""
    sensory, voltage = start
    n = len(voltage) // 2
    require(
        k in HORIZONS
        and n == N
        and torch.equal(sensory.frontend[:, : 2 * n], sensory.frontend[:, 2 * n :]),
        "unmatched fork",
    )
    commands = np.full((2, 2, 2, n, 2), np.nan)
    dn = np.full((2, 2, 2, n, 10), np.nan)
    # Run intact last. Every command and DN sample after a double swap must be restored.
    for change_k in (True, False):
        adaptation = swap(sensory.odor_K)
        if not change_k:
            adaptation = swap(adaptation)
        state = sensory._replace(odor_K=adaptation)
        codes = []
        for frame in frames[-k:]:
            code, state = feed(p, frame, state)
            codes.append(code)
        for change_v in (True, False):
            v = swap(voltage)
            if not change_v:
                v = swap(v)
            for i, code in enumerate(codes):
                cmd, v, rates = advance(p, None, code, v)
                if not change_k and not change_v:
                    require(
                        torch.equal(cmd, ref["command"][:, i - k])
                        and torch.equal(rates, ref["dn"][:, i - k]),
                        "sham or restoration failed",
                    )
            for side in (0, 1):
                key = (side ^ change_v, side ^ change_k, side)
                rows = slice(side * n, (side + 1) * n)
                commands[key] = cmd[rows].cpu().numpy()
                dn[key] = rates[rows].cpu().numpy()
    require(np.isfinite(dn).all() and np.isfinite(commands).all(), "nonfinite replay")
    return commands, dn


def factors(p, cell, meta, record, frames, forks, result):
    out = dict(seeds=np.asarray(meta["seeds"]), steps=np.array(HORIZONS))
    obs = odor_features(record["sensors"][:, -1, :2].cpu().numpy())
    out["matched"] = (np.abs(obs[:N, :2] - obs[N:, :2]) <= 0.25).all(1) & (obs[:N, 2] == obs[N:, 2])
    for k in HORIZONS:
        cmd, dn = exchange(p, frames, forks[k], result, k)
        signed, absolute = cube_parts(cmd[..., 0] * 1000.0)
        out[f"cmd_{k}"] = cmd
        out[f"dn_{k}"] = dn
        out[f"signed_{k}"] = signed
        out[f"absolute_{k}"] = absolute
        print("RESTORED", cell, k, flush=True)
    return out


@torch.no_grad()
def run(inputs, out, library, qualification, audit_only):
    require(file_sha256(inputs) == PACKED, "unverified replay inputs")
    disable_tf32()
    torch.set_num_threads(1)
    if qualification is not None:
        cuda_gate(qualification)
        mode, device = MatchedInference(), "cuda"
    else:
        mode, device = ReplayOrder(library), "cpu"
    require(not out.exists(), "use a fresh replay directory")
    with mode, ZipFile(inputs) as z:
        p, locked = endpoint(z, device)
        checks = []
        for cell in range(4):
            record, meta = signal(z, cell, device)
            _, _, _, audit = baseline(p, record, meta["seeds"], cell)
            check_frozen(p, locked)
            checks.append(audit)
        require(mode.calls > 0, "no sparse products")
        write_new(
            out / "baseline.json",
            dict(
                arm=ARM,
                registration="a4020b0",
                checkpoint=CHECKPOINT,
                evidence=EVIDENCE,
                inputs=PACKED,
                device=device,
                backend=type(mode).__name__,
                threshold=EPS,
                identity=locked,
                checks=checks,
            ),
        )
        for a in checks:
            guard(a["errors"])
        if audit_only:
            return
        reports = {}
        for cell in range(4):
            record, meta = signal(z, cell, device)
            frames, forks, reference, audit = baseline(p, record, meta["seeds"], cell)
            guard(audit["errors"])
            require(audit == checks[cell], "nonreproducible reference")
            metrics = factors(p, cell, meta, record, frames, forks, reference)
            check_frozen(p, locked)
            reports[str(cell)] = write_file(
                out / f"cell-{cell}.npz", lambda f, data=metrics: np.savez_compressed(f, **data)
            )
        return write_new(
            out / "completed.json",
            dict(
                packets=reports,
                restored=True,
                factors=FACTORS,
                mm_calls=mode.calls,
                baseline=file_sha256(out / "baseline.json"),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--library", type=Path)
    backend.add_argument("--qualification", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    print("RESULT", run(**vars(parser.parse_args())))

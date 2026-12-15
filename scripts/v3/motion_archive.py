"""Read only the sealed Step 2 observations. Nothing in this module rolls out a policy."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import DETECT
from flytrack_v3.circuit import FROZEN_VERSION, SPEED, STEER, WORLD_VERSION

from scripts.v3.circuit_compare import CONDITIONS, validate
from scripts.v3.circuit_world import episode_numbers, settings
from scripts.v3.odor_timing import CELLS, START, STOP, odor_detected
from scripts.v3.phase_pairs import check_actions
from scripts.v3.phase_probe import PAIRS
from scripts.v3.step2_eval import MODELS, PANELS, N
from scripts.v3.step2_report import check_trace, model_for, require, sealed_read

EVIDENCE = "7ba334624944d12cf78def04bc009f95b70103cf22e87a677719fd655d94cc22"
REV = "6bf0000c37b42c47bd69cfad99be8534ae94836b"
PAST = (5, 20, 40)
CASES = ("occlusion", "normal")


def read_manifest(z):
    items = z.read("EVIDENCE.sha256").decode().splitlines()
    entries = dict(line.split("  ", 1)[::-1] for line in items)
    require(len(items) == len(entries) == 364, "incomplete evidence")
    return {"inner": entries}


@dataclass(frozen=True)
class Readout:
    """Constants from the frozen VO2 readout. No fitted or mutable parameters."""

    ids: tuple
    center: np.ndarray
    scale: np.ndarray
    speed_w: np.ndarray
    turn_w: np.ndarray
    bias: np.ndarray

    @classmethod
    def from_circuit(cls, c):
        p = c.policy
        r = p.readout
        ids = tuple(p.graph.node_ids[r.node_indices.cpu().numpy()].tolist())
        require(set(ids) == {q for pair in STEER.values() for q in pair}, "wrong DN IDs")
        return cls(
            ids,
            r.rate_mean.numpy().astype(float),
            r.rate_scale.numpy().astype(float),
            r.speed_weight.numpy().astype(float),
            r.steer_weight.numpy().astype(float),
            np.array([float(r.speed_bias), float(r.turn_bias)]),
        )

    @property
    def speed_idx(self):
        return [self.ids.index(body) for name in SPEED for body in STEER[name]]

    def sums(self, dn):
        return dn[..., self.speed_idx].reshape(*dn.shape[:-1], 2, 2).sum(-1)

    def reconstruct(self, x):
        z = (np.asarray(x, float) - self.center) / self.scale
        diff = np.stack(
            [z[..., self.ids.index(i)] - z[..., self.ids.index(j)] for i, j in STEER.values()],
            axis=-1,
        )
        logits = np.stack([self.sums(z) @ self.speed_w, diff @ self.turn_w], axis=-1)
        return z, logits + self.bias


def verify_kinematics(t):
    active = t["live"][:, 1:]
    prev = t["applied"][:, :-1, 0].astype(float)
    derived = t["outward"][:, 1:].astype(float) - prev * np.cos(t["bearing"][:, 1:].astype(float))
    err = np.abs(derived + t["closing"][:, 1:])[active]
    require(err.size and err.max() <= 2e-6, "wrong closing-rate clock")
    return float(err.max())


def odor_features(a):
    """Preserve left and right and the raw 1e-3 detection rule."""
    require(np.isfinite(a).all() and (a >= 0).all(), "invalid recorded concentration")
    return np.concatenate(
        (
            np.log1p(a.astype(float) / DETECT),
            odor_detected(a)[..., None].astype(float),
        ),
        axis=-1,
    )


def causal_means(a, row, tick):
    """Time axis 1, with the current tick excluded. No wraparound or future access."""
    require((tick >= max(PAST)).all() and (tick < a.shape[1]).all(), "incomplete history")
    sums = np.cumsum(a, axis=1, dtype=float)
    c = np.concatenate((np.zeros_like(sums[:, :1]), sums), axis=1)
    return np.concatenate([(c[row, tick] - c[row, tick - k]) / k for k in PAST], axis=-1)


def closed_samples(t, dn, rows, case, motion):
    chosen = np.array([i for i, r in enumerate(rows) if r["scenario"] == case])
    ticks = np.arange(START + max(PAST), STOP, 5)
    loc = np.ix_(chosen, ticks)
    valid = t["valid"][chosen, :, 2] > 0.5
    mask = np.lib.stride_tricks.sliding_window_view(valid, max(PAST) + 1, axis=1)
    ok = mask[:, ticks - max(PAST)].all(-1) & t["live"][loc]
    ok &= (np.abs(t["bearing"][loc]) <= np.pi / 4) & (t["d"][loc] <= 2)
    pos, col = np.nonzero(ok)
    row, tick = chosen[pos], ticks[col]
    odor = odor_features(t["odor"][chosen])
    return dict(
        seed=np.array([rows[j]["episode_seed"] for j in chosen], dtype=np.int64)[pos],
        block=pos // 2,
        motion=np.full(len(row), motion, dtype=int),
        tick=tick,
        d=t["d"][row, tick].astype(float),
        b=t["bearing"][row, tick].astype(float),
        odor=odor[pos, tick],
        odor_past=causal_means(odor, pos, tick),
        dn=dn[row, tick],
        dn_past=causal_means(dn[chosen], pos, tick),
        command=t["command"][row, tick, 0].astype(float),
        applied=t["applied"][row, tick, 0].astype(float),
        prior=t["applied"][row, tick - 1].astype(float),
        outward=t["outward"][row, tick].astype(float),
        separation=-t["closing"][row, tick].astype(float),
    )


def verify_layout(meta, rows, arm, study, offset, world, motion):
    require(
        meta["revision"] == REV
        and meta["dynamics"] == study.models[arm]["dynamics"]
        and meta["frozen"] == study.frozen
        and meta["parent"] == study.parent
        and meta["world_version"] == WORLD_VERSION
        and meta["frozen_version"] == FROZEN_VERSION
        and meta["seed"] == 1
        and meta["n"] == N
        and meta["offset"] == offset
        and meta["parent_variant"] == "VO2"
        and meta["backend"] == "torch"
        and validate(meta, rows) == (world, motion),
        "wrong evaluation panel",
    )
    seeds = episode_numbers(settings()[0], "development", 1, offset, N)
    order = [(case, seed) for case in CONDITIONS for seed in seeds]
    require([(r["scenario"], r["episode_seed"]) for r in rows] == order, "wrong seed order")


class Study:
    """Anchor all input identities to a published digest instead of adjacent mutable files."""

    def __init__(self, root):
        self.root = Path(root)
        path = self.root / "verification.zip"
        require(file_sha256(path) == EVIDENCE, "unverified Step 2 evidence")
        with ZipFile(path) as z, TemporaryDirectory() as folder:
            h = read_manifest(z)
            require(sealed_read(z, h, "revision").decode().strip() == REV, "wrong Step 2 version")
            self.ledger = json.loads(sealed_read(z, h, "logs/drive-raw.json"))
            self.models = {
                m: json.loads(sealed_read(z, h, f"results/{m}/model.json")) for m in MODELS
            }
            location = Path(folder)
            (location / "inputs").mkdir()
            (location / "inputs/models.zip").write_bytes(sealed_read(z, h, "inputs/models.zip"))
            c = model_for(location)
            self.motor = Readout.from_circuit(c)
            self.frozen = c.initial_frozen
            self.parent = c.parent_digest

    def receipt(self, arm):
        return self.ledger[f"raw/{arm}-eval.zip"]

    def archive(self, arm):
        receipt = self.receipt(arm)
        model = self.models[arm]
        path = self.root / "raw" / (arm + "-eval.zip")
        require(
            model["arm"] == arm
            and model["revision"] == REV
            and path.stat().st_size == receipt["bytes"]
            and file_sha256(path)
            == model["archive"]
            == receipt["sha256"]
            == receipt["remote_sha256"]
            == receipt["drive_readback"],
            "unverified Step 2 archive",
        )
        return ZipFile(path)

    def summary(self, z, arm):
        receipt = self.receipt(arm)
        require(
            sorted(z.namelist()) == sorted([*receipt["inner"], "HASHES.sha256"]),
            "archive member list mismatch",
        )
        data = json.loads(sealed_read(z, receipt, "summary.json"))
        model = self.models[arm]
        require(
            data["revision"] == REV
            and data["arm"] == arm
            and data["tf32"] is False
            and data["checkpoint"] == model["checkpoint"]
            and data["inputs"]["frozen"] == self.frozen
            and data["device"] == model["device"] == "NVIDIA A100-SXM4-40GB"
            and data["inputs"]["dynamics"] == model["dynamics"]
            and len(data["cells"]) == 10
            and len(data["stimuli"]) == 4,
            "mixed model or device",
        )
        return data

    def panel(self, z, arm, summary, offset, world, motion):
        key = f"{offset}-{world}-{motion}"
        h = self.receipt(arm)

        def get(name):
            return sealed_read(z, h, key + "/" + name)

        raw = summary["cells"][key]
        meta = json.loads(get("manifest.json"))
        rows = list(map(json.loads, get("episodes.jsonl").splitlines()))
        verify_layout(meta, rows, arm, self, offset, world, motion)
        for name, digest in (
            ("manifest.json", raw["manifest"]),
            ("episodes.jsonl", meta["episodes"]),
            ("trace.pt", meta["trace"]),
            ("odor.npy", raw["odor"]),
        ):
            require(h["inner"][key + "/" + name] == digest, "unbound trace or sensor data")
        t = {
            k: v.numpy()
            for k, v in torch.load(
                io.BytesIO(get("trace.pt")), weights_only=True, map_location="cpu"
            ).items()
        }
        t["odor"] = np.load(io.BytesIO(get("odor.npy")), allow_pickle=False)
        check_trace(rows, t)
        dn, t["latent"] = self.motor.reconstruct(t["x"])
        check_actions(t)
        err = verify_kinematics(t)
        data = {
            case: closed_samples(t, dn, rows, case, 0 if motion == "curved" else 1)
            for case in CASES
        }
        return data, err

    def closed(self, z, arm, summary):
        grouped = {}
        audit = {}
        for offset, cells in PANELS.items():
            for world, motion in cells:
                rows, err = self.panel(z, arm, summary, offset, world, motion)
                audit[f"{offset}-{world}-{motion}"] = err
                for case, data in rows.items():
                    grouped.setdefault((world, case, offset), []).append(data)
        result = {}
        for key, parts in grouped.items():
            require(len(parts) == 2, "incomplete trajectory coverage")
            result[key] = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
        return result, audit

    def fixture(self, z, arm, summary, cell):
        h = self.receipt(arm)
        path = f"stimulus-{cell}/"
        meta = json.loads(sealed_read(z, h, path + "result.json"))
        seeds = episode_numbers(settings()[0], "mechanism", 1, 57000 + 100 * cell, N)
        require(
            h["inner"][path + "result.json"] == summary["stimuli"][str(cell)]
            and h["inner"][path + "probe.npz"] == meta["archive"]
            and meta["stimulus"]
            == self.models[arm]["stimuli"][cell]["stimulus"]
            == self.models["vo2"]["stimuli"][cell]["stimulus"]
            and tuple(meta["anatomy"]["bodies"]["DN"]) == self.motor.ids
            and tuple(meta["pairs"]) == PAIRS
            and meta["cell"] == cell
            and (meta["world"], meta["motion"]) == CELLS[cell]
            and meta["seeds"] == seeds,
            "invalid controlled pair",
        )
        blob = sealed_read(z, h, path + "probe.npz")
        wanted = (
            "fixture_gap",
            "fixture_plume",
            "fixture_antennae",
            "fixture_bearing",
            "fixture_closing",
            "sensors",
            "command",
            "latent",
            "dn",
            "receptors",
        )
        with np.load(io.BytesIO(blob), allow_pickle=False) as x:
            a = {k: x[k] for k in wanted}
        require(all(np.isfinite(v).all() for v in a.values()), "nonfinite controlled stimulus")
        dn, logits = self.motor.reconstruct(a["dn"])
        np.testing.assert_allclose(logits, a["latent"], atol=2e-5, rtol=0)
        pred = np.stack(
            [0.5 / (1 + np.exp(-logits[..., 0])), 1.5 * np.tanh(logits[..., 1])], axis=-1
        )
        np.testing.assert_allclose(pred, a["command"], atol=2e-6, rtol=0)
        a["dn"] = dn
        return a, seeds

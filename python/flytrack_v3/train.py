"""Deterministic readout-only imitation on complete rollouts from a frozen backbone."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import NoReturn

import torch
import torch.nn.functional as F

from .actor import INPUTS, SpeedHead


def reject_r1() -> NoReturn:
    """Keep the R1 implementations for audit without any executable recovery path."""
    raise RuntimeError(
        "R1 is permanently withdrawn. The R4 external GRU and other R1 readouts "
        "are ineligible as main models. See docs/v3/撤回紀錄.md."
    )


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def speed_targets(x, distance, bearing, closing, recipe="r1"):
    """Offline labels only. Hold speed in the middle band and when facing away."""
    if recipe not in ("r1", "r2"):
        raise ValueError("unknown recipe")
    original = 0.5 * x[:, 6].sigmoid()
    # Positive radial closing speeds reduce available room. The 0.33 m contact
    # surface is inside both bands. These are training hyperparameters, not physics.
    prediction = distance - 0.6 * closing.clamp_min(0)
    risk = ((0.80 - prediction) / 0.40).clamp(0, 1)
    aligned = bearing.cos().clamp_min(0).square()
    far = ((distance - 1.15) / 0.75).clamp(0, 1) * aligned
    gain = 0.45 if recipe == "r1" else 0.85
    target = original * (1 - 0.85 * risk) + gain * far * (0.5 - original)
    return target, 1 + 2 * risk + far


def read_rollout(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name in ("traces.pt", "episodes.jsonl"):
        if sha256(folder / name) != manifest["files"][name]:
            raise ValueError(f"corrupt pilot file {name}")
    result = torch.load(folder / "traces.pt", weights_only=True, map_location="cpu")
    if result["meta"] != {k: v for k, v in manifest.items() if k != "files"}:
        raise ValueError("trace metadata mismatch")
    return result


def training_data(folders, protocol, protocol_digest, recipe):
    reject_r1()
    parts, seen, hashes = [], set(), []
    backbone = None
    for folder in folders:
        run = read_rollout(folder)
        meta, trace = run["meta"], run["trace"]
        if meta["split"] != "explore" or meta["protocol"] != protocol_digest:
            raise ValueError("only matching exploration caches may train the readout")
        if backbone and backbone != meta["backbone"]:
            raise ValueError("cannot mix backbones")
        backbone = meta["backbone"]
        ranges = protocol["episode_seeds"]
        begin = ranges["explore"] + ranges["stride"] * meta["seed"]
        if len(run["rows"]) != trace["live"].size(0):
            raise ValueError("incorrect batch size")
        for i, row in enumerate(run["rows"]):
            key = tuple(row[k] for k in ("world", "motion", "scenario", "episode_seed"))
            if key in seen or not begin <= row["episode_seed"] < begin + ranges["stride"]:
                raise ValueError("duplicate or out of range exploration episode")
            if row["train_seed"] != meta["seed"] or int(trace["live"][i].sum()) != row["steps"]:
                raise ValueError("seed or length mismatch")
            seen.add(key)
        live = trace["live"]
        x = trace["x"][live]
        if x.size(-1) != INPUTS:
            raise ValueError("incorrect feature shape")
        y, w = speed_targets(
            x, trace["d"][live], trace["bearing"][live], trace["closing"][live], recipe
        )
        parts.append((x, y, w))
        hashes.append(sha256(folder / "traces.pt"))
    return tuple(torch.cat(xs) for xs in zip(*parts, strict=True)), backbone, hashes


def save_state(path, obj):
    """Atomically replace one epoch. Check its bytes again after the rename."""
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        torch.save(obj, stream)
        stream.flush()
        os.fsync(stream.fileno())
    expected = sha256(tmp)
    tmp.replace(path)
    if sha256(path) != expected:
        raise OSError("checkpoint readback failed")
    return expected


def fit(
    data,
    out,
    *,
    backbone,
    hashes,
    mode="temporal",
    recipe="r1",
    seed=301,
    epochs=20,
    batch=512,
    resume=False,
    device="cpu",
):
    reject_r1()
    if epochs < 1 or batch < 1 or len(data) != 3 or not len(data[0]):
        raise ValueError("invalid training settings")
    if not all(t.isfinite().all() for t in data):
        raise ValueError("nonfinite training data")
    x, y, w = (t.to(device) for t in data)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = SpeedHead(mode).to(device)
    model.fit_norm(x)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    settings = {
        "mode": mode,
        "seed": seed,
        "recipe": recipe,
        "batch": batch,
        "backbone": backbone,
        "data": hashes,
        "device": str(device),
        "torch": str(torch.__version__),
        "train_source": sha256(Path(__file__)),
        "actor_source": sha256(Path(__file__).with_name("actor.py")),
    }
    out.mkdir(parents=True, exist_ok=resume)
    path = out / "checkpoint.pt"
    losses = []
    if resume:
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["settings"] != settings or len(state["losses"]) > epochs:
            raise ValueError("checkpoint does not match this run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        losses = state["losses"]
    for _ in range(len(losses), epochs):
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(x), generator=rng).to(device).split(batch):
            prediction = 0.5 * model(x[ids]).sigmoid()
            error = F.smooth_l1_loss(prediction, y[ids], beta=0.03, reduction="none")
            loss = (w[ids] * error).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(ids)
        losses.append(float(total / len(x)))
        save_state(
            path,
            {
                "settings": settings,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rng": rng.get_state(),
                "losses": losses,
            },
        )
    weights = save_state(out / "head.pt", model.state_dict())
    report = {
        "settings": settings,
        "losses": losses,
        "epochs": len(losses),
        "samples": len(x),
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights": weights,
        "checkpoint": sha256(path),
    }
    (out / "model_card.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def load_head(folder, backbone):
    reject_r1()
    report = json.loads((folder / "model_card.json").read_text())
    settings = report["settings"]
    if settings["backbone"] != backbone or sha256(folder / "head.pt") != report["weights"]:
        raise ValueError("wrong backbone or corrupt speed head")
    if settings["actor_source"] != sha256(Path(__file__).with_name("actor.py")):
        raise ValueError("speed head implementation changed")
    model = SpeedHead(settings["mode"])
    model.load_state_dict(torch.load(folder / "head.pt", weights_only=True, map_location="cpu"))
    if not all(x.isfinite().all() for x in model.state_dict().values()) or (model.scale <= 0).any():
        raise ValueError("invalid speed head")
    return model.eval()

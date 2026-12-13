"""Offline truncated BPTT on complete, separately seeded exploration trajectories."""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .memory import INPUTS, MemoryHead
from .train import reject_r1, save_state, sha256


def load_memory(folder, backbone):
    reject_r1()
    folder = Path(folder)
    card = json.loads((folder / "model_card.json").read_text())
    opts = card["settings"]
    if (
        opts["backbone"] != backbone
        or opts["actor_source"] != sha256(Path(__file__).with_name("memory.py"))
        or opts["recipe"] != "memory"
        or sha256(folder / "head.pt") != card["weights"]
    ):
        raise ValueError("memory head does not match the backbone, source or checksum")
    head = MemoryHead(opts["hidden"], opts["residual"], opts["mode"])
    head.load_state_dict(torch.load(folder / "head.pt", weights_only=True, map_location="cpu"))
    if (head.scale <= 0).any() or not all(a.isfinite().all() for a in head.state_dict().values()):
        raise ValueError("invalid readout state")
    return head.eval()


def teacher_labels(truth, gap):
    # Truth is for supervised training only. The deployment module never calls this.
    distance, bearing, closing, outward = truth.unbind(-1)
    ahead = bearing.cos().clamp_min(0)
    v = (0.19 + 0.62 * (distance - gap) + 0.36 * (outward - 0.18) - 0.10 * closing).clamp(
        0.0, 0.5
    ) * ahead
    w = (2.0 * bearing).clamp(-1.5, 1.5)
    near = ((0.62 - distance + 0.3 * closing.relu()) / 0.24).clamp(0, 1)
    weight = 1.0 + near + 0.3 * (distance > 1.6).float()
    return torch.stack((v / 0.5, w / 1.5, weight), dim=-1)


def sequence_data(folders, protocol, protocol_digest, *, gap=0.68):
    reject_r1()
    if not 0.4 <= gap <= 1.5:
        raise ValueError("unsupported following distance")
    ranges = protocol["episode_seeds"]
    seen = set()
    hashes = []
    key = None
    parts = []
    for name in folders:
        folder = Path(name)
        path = folder / "sequences.pt"
        card = json.loads((folder / "manifest.json").read_text())
        digest = sha256(path)
        if digest != card["sha256"]:
            raise ValueError("corrupt exploration sequences")
        payload = torch.load(path, weights_only=True, map_location="cpu")
        meta = payload["meta"]
        t = payload["trace"]
        if (
            card["meta"] != meta
            or meta["protocol"] != protocol_digest
            or meta["split"] != "explore"
            or meta["actor_source"] != sha256(Path(__file__).with_name("memory.py"))
            or meta["world"] not in protocol["worlds"]
            or meta["seed"] not in protocol["train_seeds"]
        ):
            raise ValueError("held-out or incompatible sequences")
        identity = meta["backbone"], meta["variant"], meta["seed"]
        if key is not None and identity != key:
            raise ValueError("mixed identities")
        key = identity
        live = t["live"]
        n, steps = live.shape
        start = ranges["explore"] + meta["seed"] * ranges["stride"]
        if not start <= meta["base"] or meta["base"] + n > start + ranges["stride"]:
            raise ValueError("outside exploration block")
        ids = {(meta["world"], meta["base"] + i) for i in range(n)}
        if seen & ids:
            raise ValueError("repeated training episode")
        seen.update(ids)
        expected = [
            scenario
            for scenario, count in zip(protocol["scenarios"], meta["counts"], strict=True)
            for _ in range(count)
        ]
        if (
            not n
            or steps != round(protocol["episode_seconds"] / protocol["dt_s"])
            or expected != payload["names"]
            or n != len(expected)
            or not live[:, 0].all()
            or live.dtype != torch.bool
            or (live[:, 1:] & ~live[:, :-1]).any()
            or t["x"].shape != (n, steps, INPUTS)
            or t["truth"].shape != (n, steps, 4)
            or card["samples"] != int(live.sum())
            or not all(v.isfinite().all() for v in t.values())
        ):
            raise ValueError("invalid exploration sequence")
        x = t["x"]
        labels = teacher_labels(t["truth"], gap)
        labels[:, :, 2] *= live
        parts.append((x, labels))
        hashes.append(digest)
    if not parts:
        raise ValueError("empty training set")
    tensors = tuple(torch.cat(group) for group in zip(*parts, strict=True))
    return tensors, key[0], hashes


def train_memory(
    data,
    out,
    *,
    backbone,
    hashes,
    seed,
    epochs,
    batch=64,
    chunk=120,
    device="cpu",
    hidden=48,
    gap=0.68,
    residual=0.2,
    mode="all",
    learning_rate=0.003,
    resume=False,
):
    reject_r1()
    if min(epochs, batch, chunk, hidden) < 1 or not 0 < learning_rate < 1:
        raise ValueError("invalid training settings")
    start = time.monotonic()
    x, y = (a.to(device) for a in data)
    if (
        x.ndim != 3
        or x.size(2) != INPUTS
        or not len(x)
        or x.size(1) < 1
        or y.shape != (*x.shape[:2], 3)
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
        or (y[:, :, 2] < 0).any()
        or not (y[:, 0, 2] > 0).all()
    ):
        raise ValueError("invalid training batch")
    live = y[:, :, 2] > 0
    if (live[:, 1:] & ~live[:, :-1]).any():
        raise ValueError("sequence resumes after termination")
    count = int(live.sum())
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = MemoryHead(hidden, residual, mode).to(device)
    model.fit_norm(x[live])
    settings = dict(
        recipe="memory",
        seed=seed,
        batch=batch,
        backbone=backbone,
        data=hashes,
        hidden=hidden,
        learning_rate=learning_rate,
        chunk=chunk,
        mode=mode,
        gap=gap,
        residual=residual,
        device=str(device),
        torch=str(torch.__version__),
        actor_source=sha256(Path(__file__).with_name("memory.py")),
        train_source=sha256(__file__),
    )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.001,
        fused=torch.device(device).type == "cuda",
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=resume)
    path = out / "checkpoint.pt"
    losses = []
    steps = 0
    elapsed = 0
    stride = math.ceil(len(x) / batch) * math.ceil(x.size(1) / chunk)
    if resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved["settings"] != settings
            or len(saved["losses"]) > epochs
            or saved["steps"] != stride * len(saved["losses"])
        ):
            raise ValueError("incompatible checkpoint")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        rng.set_state(saved["rng"])
        losses, steps, elapsed = saved["losses"], saved["steps"], saved["seconds"]
    for epoch in range(len(losses), epochs):
        total = torch.zeros((), device=device)
        for indices in torch.randperm(len(x), generator=rng).to(device).split(batch):
            memory = None
            for begin in range(0, x.size(1), chunk):
                source = x[indices, begin : begin + chunk]
                target = y[indices, begin : begin + chunk]
                logits, memory = model(source, memory)
                memory = memory.detach()
                v = F.smooth_l1_loss(
                    logits[..., 0].sigmoid(), target[..., 0], reduction="none", beta=0.08
                )
                w = F.smooth_l1_loss(
                    logits[..., 1].tanh(), target[..., 1], reduction="none", beta=0.07
                )
                weighted = target[..., 2] * (v + 1.5 * w)
                loss = weighted.sum() / target[..., 2].sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += weighted.detach().sum()
                steps += 1
        if not torch.isfinite(total) or not all(p.isfinite().all() for p in model.parameters()):
            raise FloatingPointError("nonfinite loss or weights")
        losses.append(float(total / count))
        checkpoint = save_state(
            path,
            dict(
                settings=settings,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=rng.get_state(),
                losses=losses,
                steps=steps,
                seconds=elapsed + time.monotonic() - start,
            ),
        )
        print(
            f"epoch {epoch + 1} step {steps} loss {losses[-1]:.6f} sha256 {checkpoint}", flush=True
        )
    weights = save_state(out / "head.pt", model.state_dict())
    report = dict(
        settings=settings,
        losses=losses,
        epochs=len(losses),
        steps=steps,
        samples=count,
        episodes=len(x),
        length=x.size(1),
        parameters=sum(p.numel() for p in model.parameters()),
        weights=weights,
        checkpoint=sha256(path),
        seconds=elapsed + time.monotonic() - start,
    )
    (out / "model_card.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report

"""Offline action regression and checksummed reload of a joint V3 readout."""

import json
from pathlib import Path

import torch

from .joint import JointHead
from .train import reject_r1, sha256


def load_joint(folder, backbone):
    reject_r1()
    folder = Path(folder)
    card = json.loads((folder / "model_card.json").read_text())
    settings = card["settings"]
    if settings["backbone"] != backbone or sha256(folder / "head.pt") != card["weights"]:
        raise ValueError("wrong backbone or corrupt joint head")
    if settings["actor_source"] != sha256(Path(__file__).with_name("joint.py")):
        raise ValueError("joint actor implementation changed")
    head = JointHead(settings["hidden"], settings["turn"])
    head.load_state_dict(torch.load(folder / "head.pt", weights_only=True, map_location="cpu"))
    if not all(t.isfinite().all() for t in head.state_dict().values()) or (head.scale <= 0).any():
        raise ValueError("invalid joint head")
    return head.eval()


def supervised_targets(x, distance, bearing, closing, occluded, recipe):
    """Create targets on the training side only, with no acceleration clipping.

    Preserve the pretrained command when sufficient clearance remains. During
    occlusion stronger feedback in the middle band encourages a stable gap.
    """
    if recipe not in {"speed", "joint", "servo"}:
        raise ValueError("unknown supervision recipe")
    original = x[:, 0].sigmoid()
    align = bearing.cos().clamp_min(0)
    risk = ((0.82 - distance + 0.65 * closing.relu()) / 0.42).clamp(0, 1)
    far = ((distance - 1.18) / 0.68).clamp(0, 1) * align.square()
    anchored = original * (1 - 0.9 * risk) + 0.75 * far * (1 - original)
    desired = ((distance - 0.73) * 1.35 - 0.55 * closing).clamp(0, 1) * align
    blend = 0.25 + 0.5 * occluded if recipe == "servo" else 0
    speed = anchored * (1 - blend) + desired * blend
    base_turn = x[:, 1].tanh()
    requested = (bearing * (2.0 / 1.5)).clamp(-1, 1)
    gain = 0.22 + 0.5 * occluded
    turn = base_turn + gain * (requested - base_turn)
    weight = 1 + 0.8 * occluded + 0.6 * risk + 0.3 * far
    return torch.stack((speed, turn, weight), dim=1)


def joint_data(folders, protocol, protocol_digest, recipe):
    reject_r1()
    from .joint import INPUTS
    from .train import read_rollout

    keys = set()
    backbone = None
    parts = []
    hashes = []
    for folder in folders:
        rollout = read_rollout(folder)
        meta, t, rows = rollout["meta"], rollout["trace"], rollout["rows"]
        if (
            meta["split"] != "explore"
            or meta["protocol"] != protocol_digest
            or not meta.get("joint")
            or meta["seed"] not in protocol["train_seeds"]
            or meta["source"]["python/flytrack_v3/joint.py"]
            != sha256(Path(__file__).with_name("joint.py"))
        ):
            raise ValueError("incompatible or held-out rollout")
        if backbone is not None and meta["backbone"] != backbone:
            raise ValueError("mixed backbones")
        backbone = meta["backbone"]
        live = t["live"]
        if t["x"].shape != (*live.shape, INPUTS) or live.size(0) != len(rows):
            raise ValueError("incorrect joint feature shape")
        ranges = protocol["episode_seeds"]
        start = ranges["explore"] + ranges["stride"] * meta["seed"]
        for i, row in enumerate(rows):
            key = tuple(row[k] for k in ("world", "scenario", "motion", "episode_seed"))
            if (
                key in keys
                or row["train_seed"] != meta["seed"]
                or not start <= row["episode_seed"] < start + ranges["stride"]
                or row["world"] != meta["world"]
                or row["motion"] != meta["motion"]
                or row["steps"] != int(live[i].sum())
                or not live[i, : row["steps"]].all()
            ):
                raise ValueError("invalid training episode")
            keys.add(key)
        x = t["x"][live]
        # Label weighting is offline only. The trace starts at action index
        # zero. Use the exact protocol window, independent of float64 tick drift.
        steps = torch.arange(live.size(1)) * protocol["dt_s"]
        lo, hi = protocol["occlusion_s"]
        hide = torch.tensor([r["scenario"] == "occlusion" for r in rows])
        occluded = hide[:, None] & ((steps >= lo) & (steps < hi))
        target = supervised_targets(
            x, t["d"][live], t["bearing"][live], t["closing"][live], occluded[live].float(), recipe
        )
        parts.append((x, target))
        hashes.append(sha256(folder / "traces.pt"))
    return tuple(torch.cat(values, dim=0) for values in zip(*parts, strict=True)), backbone, hashes


def train_joint(
    data,
    out,
    *,
    backbone,
    hashes,
    recipe,
    seed,
    epochs,
    batch=4096,
    device="cpu",
    resume=False,
    hidden=64,
    turn=0.65,
    learning_rate=0.002,
):
    reject_r1()
    import math
    import time

    import torch.nn.functional as F

    from .train import save_state

    if epochs < 1 or batch < 1 or not 0 <= turn <= 1.5 or hidden < 1:
        raise ValueError("invalid joint settings")
    start = time.monotonic()
    x, targets = (tensor.to(device) for tensor in data)
    if not len(x) or not torch.isfinite(x).all() or not torch.isfinite(targets).all():
        raise ValueError("empty or nonfinite data")
    if targets.shape != (len(x), 3) or (targets[:, 2] <= 0).any():
        raise ValueError("invalid joint targets")
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    turn = 0.0 if recipe == "speed" else turn
    model = JointHead(hidden, turn).to(device)
    model.fit_norm(x)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.001,
        fused=torch.device(device).type == "cuda",
    )
    settings = dict(
        hidden=hidden,
        turn=turn,
        recipe=recipe,
        seed=seed,
        batch=batch,
        backbone=backbone,
        data=hashes,
        learning_rate=learning_rate,
        device=str(device),
        torch=str(torch.__version__),
        actor_source=sha256(Path(__file__).with_name("joint.py")),
        train_source=sha256(__file__),
    )
    path = out / "checkpoint.pt"
    out.mkdir(parents=True, exist_ok=resume)
    losses = []
    steps = 0
    elapsed = 0
    if resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            saved["settings"] != settings
            or len(saved["losses"]) > epochs
            or saved["steps"] != len(saved["losses"]) * math.ceil(len(x) / batch)
        ):
            raise ValueError("incompatible checkpoint")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        rng.set_state(saved["rng"])
        losses, steps, elapsed = saved["losses"], saved["steps"], saved["seconds"]
    for epoch in range(len(losses), epochs):
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(x), generator=rng).to(device).split(batch):
            action = model(x[ids])
            y = targets[ids]
            speed = F.smooth_l1_loss(action[:, 0].sigmoid(), y[:, 0], beta=0.06, reduction="none")
            omega = F.smooth_l1_loss(action[:, 1].tanh(), y[:, 1], beta=0.05, reduction="none")
            loss = (y[:, 2] * (speed + (0.65 if turn else 0) * omega)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(ids)
            steps += 1
        if not torch.isfinite(total) or not all(
            torch.isfinite(p).all() for p in model.parameters()
        ):
            raise FloatingPointError("nonfinite loss or parameter")
        losses.append(float(total / len(x)))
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
        samples=len(x),
        parameters=sum(p.numel() for p in model.parameters()),
        weights=weights,
        checkpoint=sha256(path),
        seconds=elapsed + time.monotonic() - start,
    )
    (out / "model_card.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report

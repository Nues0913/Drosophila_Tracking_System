"""One local tau-only learning test, never a deployment or formal checkpoint.

The autonomous diagnostic only decides whether to run. It supplies no labels,
training windows, teacher parameters, initial state or model selection signal.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import PLASTIC, Circuit, changes, fingerprint, frozen_fingerprint, install
from flytrack_v3.plasticity import Fit, Plasticity
from flytrack_v3.stability import quiet

from scripts.v3.circuit_io import read, save_state, write_file, write_new
from scripts.v3.odor_timing import START
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import load_a3, source
from scripts.v3.temporal_fade import autonomous, eligible, summarize
from scripts.v3.temporal_memory import mirror, verify
from scripts.v3.temporal_probe import REPS, SEED, interval

STEPS = 24
PAIRS = 8
HORIZON = 64
MARGIN = 0.20
TAU = "core.tau_theta"
CONFIG = Fit(
    seed=SEED,
    batch=PAIRS * 2,
    lr=0.002,
    tau_factor=10,
    tau_radius=0.5,
    chemical_factor=0,
    coordinates="tau",
    burn=24,
)


@dataclass(frozen=True)
class Window:
    # No pose, movement, targets, timestamps after the decision, or demonstrations.
    history: torch.Tensor
    sign: int
    episode: int


def extract(code, raw, valid, live, hidden, case, seeds):
    """Observation teacher for a predeclared fade. Exclude wall overrides."""
    end, t, lane, s = eligible(
        raw[START:].numpy(), valid[START:].numpy() > 0.5, (live & hidden)[START:].numpy(), stride=1
    )
    spans = []
    for e, now, j, sign in zip(end, t, lane, s, strict=True):
        a = START + e - 9
        b = START + now
        if case[b, j] != 2 or (case[a : b + 1, j] == 3).any():
            continue
        require(
            (case[a : a + 10, j] == 1).all()
            and b - a == 19
            and torch.all((valid[a : b + 1, j] > 0.5) & live[a : b + 1, j] & hidden[a : b + 1, j]),
            "invalid observed temporal cue",
        )
        spans.append(Window(code[: b + 1, j], int(sign), int(seeds[j])))
    return spans


def training_data(clean):
    train = []
    test = []
    for k in range(1, 5):
        m, r = source(clean, f"c{k}wind")
        rows = extract(
            r["code"],
            r["raw_odor"],
            r["odor_valid"],
            r["live"],
            r["occluded"],
            r["case"],
            m["episodes"][32:52],
        )
        (train if k < 4 else test).extend(rows)
    fit_ids = {w.episode for w in train}
    test_ids = {w.episode for w in test}
    require(
        (len(train), len(test), len(fit_ids), len(test_ids)) == (134, 50, 15, 6)
        and not fit_ids & test_ids,
        "unexpected eligible cases",
    )
    return train, test


def draws(rows):
    rng = np.random.default_rng(SEED)
    schedule = []
    for _ in range(STEPS):
        batch = []
        for s in (-1, 1):
            pool = sorted({w.episode for w in rows if w.sign == s})
            require(len(pool) >= 4, "insufficient support for a side")
            for ep in rng.choice(pool, PAIRS // 2, replace=False):
                choices = [i for i, w in enumerate(rows) if w.episode == ep and w.sign == s]
                batch.append(int(rng.choice(choices)))
        schedule.append(batch)
    return schedule


def pair(x):
    require(
        x.ndim == 3 and x.shape[0] == HORIZON and x.shape[-1] == 298, "incorrect training horizon"
    )
    flipped = x.clone()
    flipped[-20:-10] = mirror(x[-20:-10], "odor")
    return torch.cat([x, flipped], dim=1)


def temporal_loss(latent, s):
    original, control = latent.chunk(2)
    require(original.shape == s.shape == control.shape and torch.all(s.abs() == 1), "invalid pairs")
    correct = (MARGIN - s * original).relu().square().mean()
    delayed = (MARGIN - s * (original - control)).relu().square().mean()
    return 0.5 * (correct + delayed)


@torch.no_grad()
def prefix(p, rows):
    """Refresh with the *current* time constants, from reset. No donor state."""
    length = max(len(w.history) for w in rows) - HORIZON
    require(min(len(w.history) for w in rows) >= HORIZON + CONFIG.burn, "insufficient burn-in")
    x = torch.zeros(length, len(rows), 298)
    pad = torch.empty(len(rows), dtype=torch.long)
    for j, w in enumerate(rows):
        start = length + HORIZON - len(w.history)
        pad[j] = start
        x[start:, j] = w.history[:-HORIZON]
    p.refresh_rest_state(full=True)
    state = p.initial_central_state(len(rows), "cpu")
    for i, code in enumerate(x):
        v = p.forward_code(code, state).central_state
        state = torch.where((i >= pad)[:, None], v, state)
    require(torch.isfinite(state).all(), "prefix instability")
    return state


def forward(p, rows):
    state = prefix(p, rows).repeat(2, 1)
    batch = pair(torch.stack([w.history[-HORIZON:] for w in rows], 1))
    activity = []
    for frame in batch:
        step = p.forward_code(frame, state, non_readout_activity=True)
        state = step.central_state
        activity.append(step.aux["activity_sq"].mean())
    return step.dist.mean[:, 1], step.dist.mode(), torch.stack(activity).mean()


def signs(rows):
    return torch.tensor([w.sign for w in rows], dtype=torch.float)


@torch.no_grad()
def score(p, rows):
    latent, actions, activity = forward(p, rows)
    require(
        torch.isfinite(actions).all() and torch.isfinite(activity) and torch.isfinite(latent).all(),
        "nonfinite response",
    )
    baseline, control = actions.chunk(2)
    s = signs(rows)
    output = torch.column_stack(
        (
            s * baseline[:, 1],
            s * (baseline[:, 1] - control[:, 1]),
            0.5 + 0.5 * torch.sign(s * baseline[:, 1]),
            baseline[:, 0],
            s,
            control[:, 0],
            latent[: len(s)],
            latent[len(s) :],
        )
    )
    return output.numpy()


def paired(rows, x, y):
    require(x.shape == y.shape == (len(rows), 8), "malformed trial")
    episodes = np.array([r.episode for r in rows])
    fields = ["signed_turn", "signed_contrast", "side_accuracy", "speed"]
    rng = np.random.default_rng(SEED)
    result = {}
    for subset, mask in (
        ("pooled", np.ones(len(rows), dtype=bool)),
        ("right", x[:, 4] < 0),
        ("left", x[:, 4] > 0),
    ):
        group = np.unique(episodes[mask])
        z = np.stack(
            [
                np.stack([a[mask & (episodes == e), :4].astype(float).mean(0) for a in (x, y)])
                for e in group
            ]
        )
        d = z[:, 1] - z[:, 0]
        plan = rng.integers(len(d), size=(REPS, len(d)))
        result[subset] = dict(
            episodes=len(group),
            windows=int(mask.sum()),
            scores={
                k: dict(
                    before=float(z[:, 0, i].mean()),
                    after=float(z[:, 1, i].mean()),
                    delta=float(d[:, i].mean()),
                    interval=interval(d[plan, i].mean(1)),
                )
                for i, k in enumerate(fields)
            },
        )
    return result


def validate_gate(path, wave, trajectories):
    record = read(path)
    # Recreate the cue counts from both bound CPU packets. No old panel can
    # qualify a treatment by copying its summary into an independent gate.
    results, evidence = autonomous(wave, trajectories, "wind")
    require(record == dict(results=results, records=evidence), "independent gate not reproduced")
    rows = record["records"]["mechanism"]
    test = summarize(rows)
    require(
        test == record["results"]["mechanism"]["all"] and test["passes"],
        "natural direction check failed",
    )
    return file_sha256(path)


@torch.no_grad()
def load_treatment(wave, trial):
    """Return the isolated research policy, never mark it deployable."""
    r = read(trial / "summary.json")
    file = trial / "research-tau-24.pt"
    rest = read(trial / "rest.json")
    p = load_a3(wave)
    require(
        r["eligible"]
        and r["step"] == STEPS
        and r["deployable"] is False
        and r["rest"] == file_sha256(trial / "rest.json")
        and rest["eligible"]
        and rest["finite_64s"]
        and rest["dynamics"] == r["dynamics"]
        and rest["frozen"] == r["frozen"]
        and len(r["rollbacks"]) == 2
        and all(0 <= v <= 2e-5 for v in r["rollbacks"])
        and r["checkpoint"] == file_sha256(file)
        and r["frozen"] == frozen_fingerprint(p)
        and r["reference"] == fingerprint(changes(p)),
        "unverified temporal test",
    )
    data = torch.load(file, map_location="cpu", weights_only=True)
    require(
        set(data) == {TAU}
        and (data[TAU] - p.core.tau_theta).abs().max() <= CONFIG.tau_radius + 1e-6,
        "non-tau change",
    )
    install(p, {**changes(p), **data})
    require(
        fingerprint(changes(p)) == r["dynamics"] and frozen_fingerprint(p) == r["frozen"],
        "trial replay mismatch",
    )
    return p


def run(wave, clean, trajectories, gate, out):
    torch.set_num_threads(1)
    gate_digest = validate_gate(gate, wave, trajectories)
    torch.manual_seed(SEED)
    p = load_a3(wave)
    actor = Circuit(p)
    source_weights = changes(p)
    frozen = frozen_fingerprint(p)
    train, test = training_data(clean)
    schedule = draws(train)
    out.mkdir(parents=True, exist_ok=False)
    write_new(
        out / "design.json",
        dict(
            eligible_data=gate_digest,
            reference=fingerprint(source_weights),
            train=[[x.episode, len(x.history), x.sign] for x in train],
            test=[[x.episode, len(x.history), x.sign] for x in test],
            sampler=schedule,
            fit=vars(CONFIG),
            margin=MARGIN,
            steps=STEPS,
            horizon=HORIZON,
        ),
    )
    print("data", len(train), len(test), flush=True)
    baseline = score(p, test)
    update = Plasticity(actor, CONFIG)
    require([k for k, v in p.named_parameters() if v.requires_grad] == [TAU], "not tau-only")
    history = []
    for i, idx in enumerate(schedule, 1):
        start = time.monotonic()
        rows = [train[k] for k in idx]
        update.optimizer.zero_grad(set_to_none=True)
        latent, _, reg = forward(p, rows)
        teacher = temporal_loss(latent, signs(rows))
        loss = teacher + CONFIG.activity * reg
        require(torch.isfinite(loss), "invalid loss")
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_([p.core.tau_theta], 1.0, error_if_nonfinite=True)
        update.optimizer.step()
        update.project()
        update.step += 1
        record = dict(
            step=i,
            teacher=float(teacher.detach()),
            activity=float(reg.detach()),
            norm=float(size),
            delta=float((p.core.tau_theta.detach() - source_weights[TAU]).abs().max()),
            seconds=time.monotonic() - start,
        )
        history.append(record)
        print("tau", i, record["teacher"], record["delta"], round(record["seconds"], 1), flush=True)
        if i in (20, STEPS):
            audit = update.audit()
            checkpoint = save_state(
                out / f"research-tau-{i}.pt", {TAU: p.core.tau_theta.detach().clone()}
            )
            write_new(
                out / f"audit-{i}.json", dict(audit=audit, history=history, checkpoint=checkpoint)
            )
    p.requires_grad_(False)
    trained = changes(p)
    require(
        all(torch.equal(source_weights[k], trained[k]) for k in PLASTIC if k != TAU)
        and not torch.equal(source_weights[TAU], trained[TAU]),
        "unexpected learning coordinates",
    )
    stable = quiet(actor)
    write_new(out / "rest.json", stable)
    require(stable["eligible"] and stable["finite_64s"], "failed 64s neutral replay")
    y = score(p, test)
    install(p, source_weights)
    err_before = verify(score(p, test), baseline)
    install(p, trained)
    err_after = verify(score(p, test), y)
    require(frozen == frozen_fingerprint(p), "fixed readout violation")
    scores = paired(test, baseline, y)
    output = write_file(
        out / "control.npz", lambda f: np.savez_compressed(f, baseline=baseline, trained=y)
    )
    write_new(
        out / "summary.json",
        dict(
            eligible=True,
            deployable=False,
            frozen=frozen,
            reference=fingerprint(source_weights),
            dynamics=fingerprint(trained),
            checkpoint=checkpoint,
            step=STEPS,
            rest=file_sha256(out / "rest.json"),
            rollbacks=[err_before, err_after],
            directional_transfer=all(
                scores["pooled"]["scores"][k]["delta"] > 0
                for k in ("signed_turn", "signed_contrast")
            ),
            test=scores,
            control=output,
        ),
    )
    print("complete", checkpoint, "recovery", err_before, err_after, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "clean", "trajectories", "gate", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.wave, args.clean, args.trajectories, args.gate, args.out)

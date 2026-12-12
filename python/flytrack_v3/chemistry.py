"""Training-only observation pairs for manuscript equations 11 and 12.

Cases come from OcclusionTeacher.cases on *raw* observations. A Hill response
cannot identify whether the original concentration was above threshold.
All tensors here are batch-major [sequences, time, ...].
"""

from __future__ import annotations

import torch
from flytrack_v2.interfaces import unsquash
from flytrack_v2.train.update import label_margins, shrink_labels

DETECT = 1e-3
WINDOW = 16
DELAY = 4
ACTIVITY = 1e-4


def latents(commands, contract):
    """Clamp teacher labels to |z*| <= 3. Never squash a student's predicted latent."""
    v, w = contract.v_max, contract.omega_max
    margin = label_margins({"label_latent_bound": 3.0})
    return unsquash(shrink_labels(commands, v, w, margin), v, w).clamp(-3.0, 3.0)


def present(odor, valid):
    """Mirror the strict threshold of the raw-observation teacher, including equality."""
    if odor.shape != (*valid.shape, 2):
        raise ValueError("expected raw bilateral odor")
    return (valid > 0) & (odor.double().clamp_min(0).amax(-1) > DETECT)


def propagation_mask(eligible, window=WINDOW, delay=DELAY):
    """Wait for sustained evidence after each fork, loss, wall or occlusion onset."""
    if (
        eligible.dtype != torch.bool
        or eligible.ndim != 2
        or not 0 < delay < window
        or eligible.size(1) % window
    ):
        raise ValueError("expected complete positive-delay windows")
    blocks = eligible.unflatten(1, (-1, window))
    valid = blocks.unfold(-1, delay + 1, 1).all(-1)
    return torch.nn.functional.pad(valid, (delay, 0), value=False).flatten(1)


def pair_mask(batch, columns, *, burn, window=WINDOW, delay=DELAY):
    """Reject stale data and withhold pair gradients on lost, wall and invalid rows."""
    required = {"raw_odor", "odor_valid", "case", "case_pair", "chemical", "teacher_pair"}
    if not required.issubset(batch):
        raise ValueError("need teacher cases and raw odor; recollect both worlds")
    base = batch["code"][:, burn:, columns]
    changed = (batch["chemical"][:, burn:] != base).any(-1)
    use = (
        batch["live"]
        & batch["occluded"]
        & present(batch["raw_odor"], batch["odor_valid"])
        & (batch["case"] == 1)
        & (batch["case_pair"] == 1)
    )[:, burn:]
    return propagation_mask(use & changed, window, delay)


def pair_cost(latent, alternative, expected, mask):
    """Eq. 12, mean of both squared *latent* differences per eligible step."""
    if not (
        latent.shape == alternative.shape == expected.shape == (*mask.shape, 2)
        and mask.dtype == torch.bool
    ):
        raise ValueError("expected two latent components per step")
    error = alternative - latent - expected.detach()
    return torch.where(mask[..., None], error, 0.0).square().sum() / mask.sum().clamp_min(1)


def replay(p, batch, burn, *, paired, window=WINDOW, delay=DELAY):
    """Recompute state, then fork a perturbed trajectory every 16 control steps.

    Chunks stop contributing at the first termination. The burn-in is detached.
    The student only sees encoder codes and its own voltage. Only chemical
    columns of the counterfactual can change. Labels never enter either branch.
    """
    code = batch["code"]
    state = batch["initial"].detach()
    if burn < 0 or burn >= code.shape[1]:
        raise ValueError("invalid burn-in")
    with torch.no_grad():
        for signal in code[:, :burn].unbind(1):
            state = p.forward_code(signal, state).central_state
    if paired:
        columns = p.encoder.chemical_columns
        mask = pair_mask(batch, columns, burn=burn, window=window, delay=delay)
        idx = mask.any(1).nonzero().flatten()
    else:
        mask = torch.zeros_like(batch["live"][:, burn:])
        idx = ()
    n = state.size(0)
    means, alternatives, activity = [], [], []
    for t, signal in enumerate(code[:, burn:].unbind(1)):
        if len(idx):
            if not t % window:
                branch = state[idx]
            altered = signal[idx].clone()
            altered[:, columns] = torch.where(
                batch["occluded"][idx, burn + t, None],
                batch["chemical"][idx, burn + t],
                altered[:, columns],
            )
            signal = torch.cat((signal, altered))
            state = torch.cat((state, branch))
        step = p.forward_code(signal, state, non_readout_activity=True)
        means.append(step.dist.mean[:n])
        activity.append(step.aux["activity_sq"][:n])
        state = step.central_state[:n]
        if len(idx):
            alternatives.append(step.dist.mean[n:])
            branch = step.central_state[n:]
    latent = torch.stack(means, 1)
    pair = latent.new_zeros(())
    if len(idx):
        truth = latents(batch["teacher"][idx, burn:], p.contract)
        alt_truth = latents(batch["teacher_pair"][idx, burn:], p.contract)
        pair = pair_cost(latent[idx], torch.stack(alternatives, 1), alt_truth - truth, mask[idx])
    return latent, torch.stack(activity, 1), pair, mask

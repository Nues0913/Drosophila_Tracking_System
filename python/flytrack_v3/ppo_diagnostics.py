"""Checkpoint diagnostics on recorded recurrent rollouts. No optimizer or sampling."""

import torch
from flytrack_v2.train.config import MOTION_NAMES, SCENARIO_NAMES, WORLD_NAMES
from flytrack_v2.train.ppo import _actor_replay


def replay_subset(tags, rollout):
    """Select one row per populated world, motion and scenario combination.

    Prefer the first row with an observed occlusion in each occlusion stratum.
    A scenario label alone says nothing about this rollout's time window.
    """
    steps, rows = rollout.code.shape[:2]
    if (
        tags.shape != (rows, 3)
        or tags.dtype not in (torch.uint8, torch.int32, torch.int64)
        or rollout.features.shape[:2] != (steps, rows)
    ):
        raise ValueError("misaligned PPO replay tags")
    # The critic's pre-decision occlusion flag is used for audit selection only.
    flags = rollout.features[..., 16]
    if not ((flags == 0) | (flags == 1)).all():
        raise ValueError("invalid PPO occlusion flag")
    counts = flags.long().sum(0).tolist()
    selected = {}
    for row, (world, motion, scenario) in enumerate(tags.tolist()):
        if (
            not 0 <= world < len(WORLD_NAMES)
            or not 0 <= motion < len(MOTION_NAMES)
            or not 0 <= scenario < len(SCENARIO_NAMES)
            or (counts[row] and SCENARIO_NAMES[scenario] != "occlusion")
        ):
            raise ValueError("invalid PPO replay stratum")
        key = world, motion, scenario
        if key not in selected or (counts[row] and not counts[selected[key]]):
            selected[key] = row
    strata = [
        dict(
            world=WORLD_NAMES[world],
            motion=MOTION_NAMES[motion],
            scenario=SCENARIO_NAMES[scenario],
            row=row,
            occluded_steps=counts[row],
        )
        for (world, motion, scenario), row in sorted(selected.items())
    ]
    occlusion_rows = sum(s["scenario"] == "occlusion" for s in strata)
    if len({(w, m) for w, m, _ in selected}) != 4 or not occlusion_rows:
        raise ValueError("PPO replay requires all four instances and the occlusion scenario")
    subset = torch.tensor([s["row"] for s in strata], device=rollout.code.device)
    return subset, dict(
        strata=strata,
        occlusion_scenario_rows=occlusion_rows,
        occluded_steps=sum(s["occluded_steps"] for s in strata),
        available_occluded_steps=sum(counts),
    )


@torch.no_grad()
def checkpoint_kl(policy, rollout, micro_batch, action_log_ratio=None):
    """Estimate KL(behavior || final policy) on every decision of one rollout.

    Replay whole time sequences with the training likelihood, including CAPG
    during critic warmup. Sum before dividing to accommodate a short last part.
    """
    steps, rows = rollout.code.shape[:2]
    if not steps or not rows or rollout.logp.shape != (steps, rows) or micro_batch < 1:
        raise ValueError("invalid PPO checkpoint replay batch")
    total = rollout.logp.new_zeros((), dtype=torch.float64)
    for part in torch.arange(rows, device=rollout.code.device).split(micro_batch):
        logp, _, means, _, _ = _actor_replay(policy, rollout, part, speed_readout=False)
        if action_log_ratio is None:
            change = logp.double() - rollout.logp[:, part].double()
        else:
            change = action_log_ratio(means, part).double()
        total += (torch.expm1(change) - change).sum()
    if not total.isfinite():
        raise ValueError("non-finite PPO checkpoint KL")
    return total / rollout.logp.numel()

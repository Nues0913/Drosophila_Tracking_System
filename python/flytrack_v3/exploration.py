"""Scale only the sampled latent and its PPO density, never the frozen KL reference."""

import math
from contextlib import contextmanager
from dataclasses import replace

FACTOR = 0.125


def exploration_spec():
    return {
        "name": "latent-std-eighth-v1",
        "factor": FACTOR,
        "axes": ["speed", "turn"],
        "kickstart": "original-frozen-std",
    }


@contextmanager
def training_distribution(policy, cfg):
    """Keep the V2 graph class, recurrent replay and auxiliary loss paths intact.

    The V2 KL regularizer reads policy.log_std directly. Modifying that parameter
    would also amplify the mean penalty by 64. Scope the change to distributions
    constructed for this one student's sampling, replay and checkpoint KL.
    """
    if "exploration" not in cfg:
        yield None
        return
    if (
        cfg["exploration"] != exploration_spec()
        or "applied_ratio" in cfg
        or "approach_cost" in cfg
        or "_distribution" in vars(policy)
        or policy.log_std.requires_grad
        or policy.log_std.shape != (2,)
    ):
        raise ValueError("invalid exploration study or trainable reference scale")
    original = policy._distribution
    log_std = policy.log_std.detach() + math.log(FACTOR)
    if not (log_std.exp().isfinite() & (log_std.exp() > 0)).all():
        raise ValueError("nonfinite or zero exploration scale")

    def scaled(mean):
        return replace(original(mean), log_std=log_std)

    policy._distribution = scaled
    try:
        yield log_std
    finally:
        del policy._distribution

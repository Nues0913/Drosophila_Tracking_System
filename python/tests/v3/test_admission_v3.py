"""Negative and positive admission cases with no training or deployment."""

from types import SimpleNamespace

import pytest
import torch
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint
from test_circuit_factor import simple
from test_circuit_gate import sample_proof

from scripts.v3.circuit_export import completed
from scripts.v3.circuit_fit import require_refresh_boundary
from scripts.v3.circuit_gate import qualified_start
from scripts.v3.circuit_ppo import arguments, configure_reward, parameters
from scripts.v3.circuit_world import evaluation_identity


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_five_seed_arguments_and_budget(seed):
    base = (
        "--models m --out o --start s --probes a b --revision abc --anchor vo2 "
        "--approach-cost --envs 256 --updates 306 --every 48 --seed".split()
        + [str(seed)]
    )
    with pytest.raises(SystemExit):
        arguments(base)
    args = arguments(base + "--prior-rounds p q r --collections 1 2 3 4 5 6 7 8".split())
    assert args.seed == seed
    assert "approach_cost" in configure_reward(parameters(256, 306), args)
    with pytest.raises(SystemExit):
        arguments(base + ["--seed", "6"])


def test_only_complete_dagger_blocks_can_be_resumed():
    for step in (48, 96):
        require_refresh_boundary(step, 48)
    for bad in (0, 47, 49, 95, True):
        with pytest.raises(ValueError, match="refresh_every"):
            require_refresh_boundary(bad, 48)
    with pytest.raises(ValueError, match="prior rounds"):
        qualified_start(None, None, None, None, [], [])


def test_unqualified_vectors_cannot_use_the_final_identity_or_be_exported():
    p = simple()
    p.variant = "VO2"
    p.config = SimpleNamespace(init_seed=2)
    c = SimpleNamespace(
        policy=p,
        initial_dynamics=fingerprint(changes(p)),
        initial_frozen=frozen_fingerprint(p),
        parent_digest="parent",
    )
    with torch.no_grad():
        p.core.tau_theta.add_(0.05)
    current = fingerprint(changes(p))
    identity = sample_proof()
    identity.update(frozen=c.initial_frozen)
    for stage, step in [("dagger4", 96), ("ppo2", 48)]:
        if stage == "ppo2":
            identity["algorithm"] = "circuit-recurrent-ppo"
        card = dict(
            identity=identity, step=step, dynamics=current, audit=dict(neutral=dict(eligible=True))
        )
        assert evaluation_identity(c, record=card)["variant"] == "VO2-development"
        with pytest.raises(ValueError, match="incomplete"):
            completed(card)
        with pytest.raises(ValueError, match="different circuit"):
            evaluation_identity(c, record=dict(card, dynamics="other"))

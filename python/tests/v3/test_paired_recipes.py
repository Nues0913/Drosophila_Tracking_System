"""CPU-only qualification and recipe checks. No rollout, optimizer or GPU."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_wave, ppo_wave2
from flytrack_v3.plasticity import Fit
from test_circuit_gate import sample_proof

from scripts.v3 import circuit_ppo as runner
from scripts.v3.circuit_export import completed
from scripts.v3.circuit_gate import verify_qualification


def options(seed, conflict, parent="VO2"):
    main = parent == "VO2"
    return SimpleNamespace(
        seed=seed,
        parent=parent,
        anchor="vo2" if main else "structural-parent",
        every=96 if conflict else 48,
        offset=0,
        lr=0.0003,
        chemical_factor=1,
        tau_factor=1,
        max_delta=0.25,
        speed_control=None,
        approach_cost=False,
        wave2="conflict" if main and conflict else None,
        stronger_speed_guidance=main and not conflict,
        expect_recipe="conflict" if conflict else "a3",
    )


def identity(args, cfg):
    origin = 1_240_000_000 + args.seed * 100_000
    pilot = args.seed == 1 and args.parent == "VO2" and "wave2" in cfg
    endpoint = dict(dynamics=ppo_wave.DYNAMICS, checkpoint=ppo_wave.START) if pilot else None
    proof = sample_proof(args.parent, args.seed, endpoint=endpoint)
    result = dict(
        **proof,
        config=cfg,
        algorithm=ppo_wave2.ALGORITHM if "wave2" in cfg else runner.ALGORITHM,
        study="circuit-development",
        collection_seed=origin,
        kl_reference=runner.anchor_identity(
            args.anchor, args.parent, "original", proof["original"]
        ),
        recipe_sha256=[file_sha256(runner.CONFIG), file_sha256(runner.RECIPE)],
        circuit_limits=asdict(
            Fit(seed=origin, lr=args.lr, chemical_factor=1, tau_factor=1, pair_weight=0)
        ),
    )
    if args.parent != "VO2":
        result["matched_main"] = dict(model_card="a" * 64, checkpoint="b" * 64, vectors="c" * 64)
    return result


def main_record(base, seed, conflict):
    opts = options(seed, conflict)
    cfg = runner.configure_reward(base, opts)
    return dict(
        identity=identity(opts, cfg),
        step=306,
        env_steps=10_027_008,
        actor_steps=9152,
        dynamics="end",
        audit=dict(
            neutral=dict(eligible=True, frozen="x", dynamics="end", finite_64s=True),
            signed_graph_unchanged=True,
        ),
        privilege_check=dict(action_error=0.0, privileged_removed=True),
        replay=dict(restoration_error=0.0),
        stage1_replay=dict(restoration_error=0.0),
    )


@pytest.mark.parametrize("seed", range(1, 6))
@pytest.mark.parametrize("conflict", [False, True], ids=["a3", "conflict"])
def test_pair_both_graphs_without_copying_the_pilot(seed, conflict):
    base = runner.parameters(256, 306)
    main = main_record(base, seed, conflict)
    before = deepcopy(main)
    if conflict:
        with pytest.raises(ValueError):
            completed(main)  # Matching does not confer deployment eligibility.
    for variant in ("RW2", "ER2"):
        opts = options(seed, conflict, variant)
        cfg = runner.structural_recipe(base, opts, main)
        assert cfg["total_env_steps"] == 10_027_008
        assert cfg["occlusion_speed"]["coef"] == 0.10
        assert not cfg["occlusion_speed"]["trains_readout"]
        assert cfg["updates"] == 306
        if conflict:
            assert cfg["wave2"]["multiplier"] == 2
            assert cfg["wave2"]["reacquire_steps"] == 1
            assert cfg["wave2"]["checkpoint_units"] == opts.every
            assert "start" not in cfg["wave2"]
        else:
            assert "wave2" not in cfg
        ctrl = identity(opts, cfg)
        verify_qualification(ctrl)
        runner._verify_pair_identity(ctrl)
        for field in ("matched_main", "kl_reference"):
            wrong = dict(ctrl, **{field: {}})
            with pytest.raises(ValueError):
                runner._verify_pair_identity(wrong)
        assert main == before and base == runner.parameters(256, 306)


@pytest.mark.parametrize("conflict", [False, True])
def test_matching_rejects_ineligible_or_different_recipes(conflict):
    base = runner.parameters(256, 306)
    main = main_record(base, 3, conflict)
    opts = options(3, conflict, "ER2")
    different = "a3" if conflict else "conflict"
    with pytest.raises(ValueError, match="requested recipe"):
        runner.configure_reward(base, opts_with(options(3, conflict), "expect_recipe", different))
    with pytest.raises(ValueError, match="requested recipe"):
        runner.structural_recipe(base, opts_with(opts, "expect_recipe", different), main)
    for edit in (
        lambda x: x["identity"]["config"].update(epochs=3),
        lambda x: x["identity"]["config"]["occlusion_speed"].update(coef=0.02),
        lambda x: x["identity"]["retention"]["gate"].update(eligible=False),
        lambda x: x["identity"]["retention"]["training"]["collections"].pop(),
        lambda x: x["identity"]["kl_reference"].update(dynamics="student"),
        lambda x: x["identity"].update(collection_seed=1_240_100_000),
        lambda x: x.update(step=288),
    ):
        wrong = deepcopy(main)
        edit(wrong)
        with pytest.raises(ValueError):
            runner.structural_recipe(base, opts, wrong)
    if conflict:
        for k, v in (("multiplier", 1), ("start", ppo_wave.START), ("arm", "bias")):
            wrong = deepcopy(main)
            wrong["identity"]["config"]["wave2"][k] = v
            with pytest.raises(ValueError):
                runner.structural_recipe(base, opts, wrong)
    for k, v in (("seed", 1), ("every", 48 if conflict else 96), ("anchor", "vo2")):
        with pytest.raises(ValueError):
            runner.structural_recipe(base, opts_with(opts, k, v), main)


def opts_with(opts, key, value):
    return SimpleNamespace(**{**vars(opts), key: value})


@pytest.mark.parametrize("variant", ["V2", "O2", "GRU2", "RW2", "ER2"])
def test_no_direct_guidance_or_conflict_on_other_parents(variant):
    base = runner.parameters(256, 306)
    for conflict in (False, True):
        with pytest.raises(ValueError):
            runner.configure_reward(base, opts_with(options(4, conflict), "parent", variant))


@pytest.mark.parametrize("conflict", [False, True])
def test_preflight_blocks_skipping_warmup_before_any_model_is_loaded(monkeypatch, conflict):
    def reject_load(*_args, **_kwargs):
        pytest.fail("budget check must precede model loading")

    monkeypatch.setattr(runner, "load_circuit", reject_load)
    args = options(5, conflict)
    args.envs, args.updates, args.epochs, args.minibatches = 256, 306, 4, 8
    args.match_main = args.until = args.resume = args.expect_recipe = None
    args.models = args.device = "cpu"
    with pytest.raises(ValueError, match="u20"):
        runner.run(args)

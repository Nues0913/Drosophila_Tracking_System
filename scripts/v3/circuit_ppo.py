"""Recurrent PPO on registered MaleCNS trajectories. Development only.

Use the original reward, GAE, four worlds, per-episode recurrent resets,
teacher auxiliaries and asymmetric critic. The primary study exports only
three circuit vectors. A separate, non-deployable study additionally trains
the two original speed weights. Critic and simulator stay in checkpoint.pt.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.train.config import CONFIG_DIR, read_yaml
from flytrack_v2.train.ppo import (
    CRITIC_FEATURES,
    Critic,
    PPOSettings,
    _actor_replay,
    ppo_update,
    steps_teacher,
)
from flytrack_v3 import ppo_barrier, ppo_bias3, ppo_guidance, ppo_recovery, ppo_wave, ppo_wave2
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    PLASTIC,
    PRIMARY,
    STRUCTURAL,
    changes,
    fingerprint,
    frozen_fingerprint,
    load_circuit,
)
from flytrack_v3.control_modalities import MODALITIES, restrictions
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.exploration import exploration_spec, training_distribution
from flytrack_v3.ordered import OrderedInference
from flytrack_v3.plasticity import Fit, Plasticity
from flytrack_v3.ppo_diagnostics import checkpoint_kl, replay_subset
from flytrack_v3.ppo_likelihood import (
    applied_spec,
    check_shares,
    collect_applied,
    update_applied,
    verify_applied_boundary,
)
from flytrack_v3.ppo_reward import approach_spec, collect_with_cost
from flytrack_v3.ppo_world import PPOCollector, verify_worlds
from flytrack_v3.stability import quiet
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import target, training_set
from scripts.v3.circuit_factor import (
    EXTRAS,
    STUDY,
    AdditionalGroup,
    checkpoint,
    load_study_from_start,
    replay_arms,
    values,
)
from scripts.v3.circuit_fit import restore_vectors, rollback
from scripts.v3.circuit_gate import qualified_start, verify_qualification
from scripts.v3.circuit_io import read, save_state, write_new
from scripts.v3.circuit_world import DEV

ALGORITHM = "circuit-recurrent-ppo"
SPEED_STUDY = "circuit-ppo-speed-comparison"
SPEED_GROUP = "readout.speed_weight"
CONFIG = CONFIG_DIR / "ppo.yaml"
RECIPE = CONFIG_DIR / "a3_v15.yaml"
PAIRED_CONFLICT = "conflict-per-parent-d3-v1"


def parameters(envs, updates, epochs=4, minibatches=8, actor_lr=3e-4):
    """Keep the manuscript's 20 critic-only updates and 20-step actor ramp."""
    cfg = read_yaml(CONFIG)
    for path, value in read_yaml(RECIPE)["stage2"].items():
        group, field = path.split(".")
        if field not in cfg[group]:
            raise ValueError("unexpected stage 2 setting")
        cfg[group][field] = value
    if (
        type(envs) is not int
        or envs < 20
        or (envs % 20 and envs != cfg["envs_per_instance"])
        or updates < 41
        or not 1 <= epochs <= 4
        or not 1 <= minibatches <= 8
        or 4 * envs % minibatches
        or not 0 < actor_lr <= 3e-4
    ):
        raise ValueError("invalid development budget")
    rows = envs * 4
    if (
        cfg["rollout_steps"] != 32
        or cfg["activity_coef"] != 1e-4
        or cfg["critic_hidden"] != [256, 256]
        or cfg["occlusion_speed"]["trains_readout"]
        or cfg["warmup"] != {"critic_only_updates": 20, "actor_ramp_updates": 20}
    ):
        raise ValueError("unexpected baseline PPO settings")
    cfg.update(
        envs_per_instance=envs,
        rows=rows,
        updates=updates,
        epochs=epochs,
        actor_lr=actor_lr,
        minibatches=minibatches,
        micro_batch=rows // minibatches,
        total_env_steps=rows * updates * cfg["rollout_steps"],
    )
    return cfg


def separate(p, teacher, critic, optimizer, *, speed_study=False, bias_study=False):
    """Reject aliasing and externally trainable actor parameters."""
    ids = {id(x) for x in p.parameters()}
    if speed_study and bias_study:
        raise ValueError("one additional group only")
    names = (*PLASTIC, SPEED_GROUP) if speed_study else PLASTIC
    if bias_study:
        names = (*PLASTIC, ppo_wave2.BIAS)
    expected = {id(x) for name, x in p.named_parameters() if name in names}
    learned = {id(x) for x in p.parameters() if x.requires_grad}
    received = {id(x) for g in optimizer.param_groups for x in g["params"]}
    if (
        len(expected) != len(names)
        or speed_study
        and p.readout.speed_weight.shape != (2,)
        or expected != learned
        or learned != received
        or any(x.requires_grad for x in teacher.parameters())
        or ids & {id(x) for x in critic.parameters()}
        or ids & {id(x) for x in teacher.parameters()}
    ):
        raise ValueError("actor, critic and teacher must be independent")


def pair_anchor(variant):
    if variant in MODALITIES:
        return "modality-parent"
    if variant in STRUCTURAL:
        return "structural-parent"
    return "vo2"


def anchor_identity(mode, variant, parent, student):
    """Bind KL to the requested immutable policy, separate from the PPO warm start."""
    if mode == "stage1" and variant in PRIMARY:
        return dict(mode=mode, dynamics=student)
    if mode == "vo2" and variant == "VO2" and parent != student:
        return dict(mode=mode, dynamics=parent)
    if variant in MODALITIES + STRUCTURAL and mode == pair_anchor(variant) and parent != student:
        return dict(mode=mode, variant=variant, dynamics=parent)
    raise ValueError("expected the matching original graph or Stage 1")


def restrict(learner):
    """Apply the registered bounds at every PPO minibatch."""
    p = learner.p
    p.core.gain_theta.register_hook(lambda grad: grad.index_fill(0, p.core.plastic_index, 0.0))
    learner.optimizer.register_step_post_hook(lambda *_: learner.project())
    for g in learner.optimizer.param_groups:
        g["relative_rate"] = g["lr"] / learner.cfg.lr


@torch.no_grad()
def check_replay(p, rollout, tags):
    """Replay identical observations while replacing all privileged information.

    Use fixed-order sparse reductions for the strict paired comparison.
    """
    from dataclasses import replace

    if (
        rollout.features.shape[-1] != CRITIC_FEATURES
        or rollout.code.shape[-1] != 298
        or rollout.code.requires_grad
        or rollout.features.requires_grad
    ):
        raise ValueError("unexpected PPO observation layout")
    example = replace(
        rollout,
        features=None,
        final_features=None,
        last_features=None,
        reward=None,
        speed_label=None,
        turn_label=None,
        speed_group=None,
        teacher_mean=None,
        teacher_log_std=None,
    )
    subset, coverage = replay_subset(tags, rollout)
    with OrderedInference(16) as mode:
        base = _actor_replay(p, rollout, subset, speed_readout=False)
        stripped = _actor_replay(p, example, subset, speed_readout=False)
    for item, other in zip(base, stripped, strict=True):
        torch.testing.assert_close(item, other, atol=0, rtol=0)
    if mode.calls != 2 * p.core.substeps * len(rollout.code):
        raise ValueError("missing recurrent actor replay")
    return dict(
        steps=len(rollout.code),
        rows=len(subset),
        action_error=0.0,
        privileged_removed=True,
        **coverage,
    )


def step_count(optimizer):
    values = {int(item["step"]) for item in optimizer.state.values()}
    if not values:
        return 0
    if len(values) != 1:
        raise ValueError("optimizer step counters disagree")
    return values.pop()


def _a3(base):
    return dict(base, occlusion_speed=dict(base["occlusion_speed"], coef=0.10))


def _paired_conflict(base):
    """Use the Wave 2 loss, with the D3 origin bound by each parent's Stage 1 receipt."""
    cfg = ppo_wave2.configure(base, "conflict")
    # The old start is the *pilot's* checkpoint, not a shared weight initialization.
    del cfg["wave2"]["start"]
    cfg["wave2"]["registration"] = PAIRED_CONFLICT
    return cfg


def _per_parent(cfg):
    return cfg.get("wave2", {}).get("registration") == PAIRED_CONFLICT


def _is_a3(cfg):
    return (
        not {"wave1", "wave2", "step2"}.intersection(cfg) and cfg["occlusion_speed"]["coef"] == 0.10
    )


def _expect_recipe(args, actual):
    """An explicitly named candidate cannot silently fall back to the baseline."""
    expected = getattr(args, "expect_recipe", None)
    if expected is not None and expected != actual:
        raise ValueError("PPO settings do not match the requested recipe")


def check_history(history, cfg, step):
    if len(history) != step or not 1 <= step <= cfg["updates"]:
        raise ValueError("inconsistent PPO history length")
    wave = cfg.get("wave1", {}).get("arm")
    if "wave1" in cfg and cfg != ppo_wave.configure(parameters(256, 306), wave):
        raise ValueError("noncanonical wave PPO settings")
    second = cfg.get("wave2", {}).get("arm")
    final = cfg.get("bias3", {}).get("arm")
    if second in ppo_recovery.ARMS:
        if cfg != ppo_recovery.configure(parameters(256, 306), second):
            raise ValueError("noncanonical pursuit protocol")
    elif "bias3" in cfg:
        if cfg != ppo_bias3.configure(parameters(256, 306), final):
            raise ValueError("noncanonical final bias configuration")
    elif "wave2" in cfg:
        base = parameters(256, 306)
        expected = _paired_conflict(base) if _per_parent(cfg) else ppo_wave2.configure(base, second)
        if cfg != expected:
            raise ValueError("noncanonical Wave 2 configuration")
    treatment = ppo_guidance.check_guidance(cfg, parameters(256, 306)) if "step2" in cfg else None
    shaped = "approach_cost" in cfg
    if shaped and cfg["approach_cost"] != approach_spec():
        raise ValueError("unregistered approach cost")
    scaled = "exploration" in cfg
    if scaled and (cfg["exploration"] != exploration_spec() or shaped or "applied_ratio" in cfg):
        raise ValueError("unregistered or mixed exploration study")
    applied = "applied_ratio" in cfg
    if applied and (shaped or cfg["applied_ratio"] != applied_spec()):
        raise ValueError("unregistered action likelihood or mixed comparisons")
    cost_fields = {
        "approach_cost_mean",
        "approach_cost_peak",
        "approach_share",
        "optimized_reward_per_step",
    }
    actor = critic = 0
    for u, row in enumerate(history):
        local = ppo_wave.update_config(cfg, u)
        check_shares(row, applied or scaled)
        # A prior --until may have produced an extra checkpoint at any update.
        if "checkpoint_approx_kl" in row or "checkpoint_kl_samples" in row:
            if (
                row.get("checkpoint_approx_kl", -1) < 0
                or row.get("checkpoint_kl_samples") != cfg["rows"] * local["rollout_steps"]
            ):
                raise ValueError("inconsistent PPO checkpoint KL")
        if cost_fields.intersection(row) != (cost_fields if shaped else set()):
            raise ValueError("reward history and PPO configuration disagree")
        if shaped and (
            not 0 <= row["approach_cost_mean"] <= row["approach_cost_peak"] <= 10
            or not 0 <= row["approach_share"] <= 1
            or not math.isclose(
                row["reward_per_step"] - row["approach_cost_mean"],
                row["optimized_reward_per_step"],
                abs_tol=2e-6,
            )
        ):
            raise ValueError("inconsistent training reward accounting")
        plan = ppo_wave.plan(cfg, u)
        ppo_wave.validate_metrics(row, wave, plan.actor_on)
        guided = final == "combine" or second in ppo_recovery.ARMS
        ppo_wave2.validate_metrics(row, "conflict" if guided else second, plan.actor_on, cfg)
        ppo_recovery.check_metrics(row, second, plan.actor_on, cfg)
        ppo_bias3.validate_metrics(row, final, plan.actor_on, cfg)
        elapsed_steps = ppo_wave.units(cfg, u + 1) * 32 if wave else (u + 1) * cfg["rollout_steps"]
        ppo_guidance.check_metrics(row, treatment, plan, cfg)
        epochs = int(row["epochs_run"])
        if (
            row["update"] != u + 1
            or row["env_steps"] != cfg["rows"] * elapsed_steps
            or row["actor_lr"] != plan.actor_lr
            or row["critic_lr"] != plan.critic_lr
            or row["kick_lambda"] != plan.kick_lambda
            or epochs != row["epochs_run"]
            or not 1 <= epochs <= cfg["epochs"]
            or not all(math.isfinite(x) for x in row.values())
        ):
            raise ValueError("inconsistent PPO update")
        critic += epochs * local["minibatches"]
        actor += epochs * local["minibatches"] * int(plan.actor_on)
    return actor, critic


def _verify_pair_identity(identity):
    """Only A-3 and conflict can use the five-seed matching path, after qualification."""
    cfg = identity["config"]
    parent, seed = identity["variant"], identity["seed"]
    if (
        parent not in ("VO2", *STRUCTURAL, *MODALITIES)
        or type(seed) is not int
        or seed not in range(1, 6)
    ):
        raise ValueError("unqualified paired PPO parent or seed")
    control = parent in STRUCTURAL + MODALITIES
    expected_seed = 1_240_000_000 + seed * 100_000
    students = identity["retention"]["training"]["students"]
    original = students[0]["identity"]["original"]
    anchor = anchor_identity(pair_anchor(parent), parent, original, identity["original"])
    base = parameters(256, 306)
    conflict = "wave2" in cfg
    if parent in MODALITIES and not conflict:
        raise ValueError("only fixed conflict can train a matched modality")
    if identity.get("modality_control") != restrictions(parent).get("modality_control"):
        raise ValueError("missing or inconsistent modality assignment")
    if conflict and parent == "VO2" and seed == 1:
        if (
            students[-1]["checkpoint"] != ppo_wave.START
            or identity["original"] != ppo_wave.DYNAMICS
        ):
            raise ValueError("wrong clean D3 start for the pilot")
        expected = ppo_wave2.configure(base, "conflict")
    elif conflict:
        expected = _paired_conflict(base)
    else:
        expected = _a3(base)
    if (
        cfg != expected
        or identity["algorithm"] != (ppo_wave2.ALGORITHM if conflict else ALGORITHM)
        or identity["collection_seed"] != expected_seed
        or identity["kl_reference"] != anchor
        or identity["circuit_limits"]
        != asdict(
            Fit(
                seed=expected_seed,
                lr=3e-4,
                chemical_factor=1,
                tau_factor=1,
                max_delta=0.25,
                pair_weight=0,
            )
        )
        or identity["recipe_sha256"] != [file_sha256(CONFIG), file_sha256(RECIPE)]
        or control != ("matched_main" in identity)
    ):
        raise ValueError("invalid paired PPO recipe, parent, seed or budget")
    if control:
        link = identity["matched_main"]
        if (
            not isinstance(link, dict)
            or set(link) != {"model_card", "vectors", "checkpoint"}
            or not all(
                isinstance(x, str) and len(x) == 64 and not set(x) - set("0123456789abcdef")
                for x in link.values()
            )
        ):
            raise ValueError("missing paired VO2 endpoint hashes")


def verify_checkpoint(saved, record, identity):
    step = saved["step"]
    speed = identity["algorithm"] == SPEED_STUDY
    names = {*PLASTIC, SPEED_GROUP} if speed else set(PLASTIC)
    second = "wave2" in identity["config"]
    bias = second and identity["config"]["wave2"]["arm"] == "bias" and step > 20
    if bias:
        names.add(ppo_wave2.BIAS)
    if (
        identity.get("world_version") != WORLD_VERSION
        or identity.get("frozen_version") != FROZEN_VERSION
        or saved["identity"] != identity
        or record["identity"] != identity
        or identity["algorithm"]
        not in (
            ALGORITHM,
            SPEED_STUDY,
            ppo_wave.ALGORITHM,
            ppo_wave2.ALGORITHM,
            ppo_bias3.ALGORITHM,
            ppo_recovery.ALGORITHM,
        )
        or identity["study"] != (STUDY if speed else "circuit-development")
        or set(saved["weights"]) != names
        or record["step"] != step
        or fingerprint(saved["weights"]) != record["dynamics"]
        or not record["audit"]["neutral"]["eligible"]
    ):
        raise ValueError("mismatched PPO provenance")
    cfg = identity["config"]
    wave = "wave1" in cfg
    if second:
        ppo_wave2.verify_tail(saved["collector"], cfg["rows"], cfg["wave2"]["arm"] == "brake")
    final = "bias3" in cfg
    if final != (identity["algorithm"] == ppo_bias3.ALGORITHM):
        raise ValueError("final bias identity mismatch")
    recovery = cfg.get("wave2", {}).get("arm") in ppo_recovery.ARMS
    if recovery != (identity["algorithm"] == ppo_recovery.ALGORITHM):
        raise ValueError("pursuit trial identity mismatch")
    if second != (
        identity["algorithm"] in (ppo_wave2.ALGORITHM, ppo_bias3.ALGORITHM, ppo_recovery.ALGORITHM)
    ):
        raise ValueError("Wave 2 identity mismatch")
    if second:
        if (
            step not in (20, 96, 192, 288, 306)
            or not record["audit"]["signed_graph_unchanged"]
            or not record["audit"]["neutral"]["finite_64s"]
            or not record["privilege_check"]["privileged_removed"]
            or record["privilege_check"]["action_error"] != 0
            or record["replay"]["restoration_error"] != 0
            or record["stage1_replay"]["restoration_error"] != 0
        ):
            raise ValueError("incomplete Wave 2 control checks")
        if bias:
            from scripts.v3.wave2_bias import verify_bias

            verify_bias(saved, record)
        elif (
            record["audit"]["neutral"]["frozen"] != identity["frozen"]
            or record["audit"]["neutral"]["dynamics"] != record["dynamics"]
            or "factor_replay" in record
        ):
            raise ValueError("changed frozen endpoint")
    if wave != (identity["algorithm"] == ppo_wave.ALGORITHM) or (
        (wave or (second and not _per_parent(cfg)))
        and (
            identity["original"] != ppo_wave.DYNAMICS
            or identity["kl_reference"]
            != dict(
                mode="vo2",
                dynamics=identity["retention"]["training"]["students"][0]["identity"]["original"],
            )
        )
    ):
        raise ValueError("unregistered Wave 1 provenance")
    if identity["variant"] in ("VO2", *STRUCTURAL, *MODALITIES):
        verify_qualification(identity)
    if identity["variant"] in MODALITIES:
        if cfg.get("wave2", {}).get("arm") != "conflict":
            raise ValueError("unregistered modality control")
        if identity["variant"] == "V2" and any(
            row.get("w2_selected", 0) for row in saved["history"]
        ):
            raise ValueError("chemical turn guidance on a vision-only actor")
    if _per_parent(cfg) or cfg.get("wave2", {}).get("arm") == "conflict" or _is_a3(cfg):
        _verify_pair_identity(identity)
    if (
        "checkpoint_approx_kl" not in record["last_update"]
        or record["last_update"].get("checkpoint_kl_samples")
        != cfg["rows"] * ppo_wave.update_config(cfg, step - 1)["rollout_steps"]
    ):
        raise ValueError("missing final-policy KL")
    if ("step2" in cfg or wave or (second and not _per_parent(cfg))) and (
        speed
        or identity["variant"] != "VO2"
        or identity["seed"] != 1
        or identity["collection_seed"] != 1_240_100_000
        or identity["kl_reference"]["mode"] != "vo2"
        or identity["circuit_limits"]
        != asdict(
            Fit(
                seed=1_240_100_000,
                lr=3e-4,
                chemical_factor=1.0,
                tau_factor=1.0,
                max_delta=0.25,
                pair_weight=0,
            )
        )
    ):
        raise ValueError("invalid Step 2 training identity")
    if speed and "applied_ratio" in cfg:
        raise ValueError("action likelihood requires a frozen readout")
    actor, critic = check_history(saved["history"], cfg, step)
    ppo_bias3.validate(saved, cfg, actor)
    if speed and (
        identity["extra"] != SPEED_GROUP
        or not actor
        or saved["weights"][SPEED_GROUP].shape != (2,)
        or record["factor_replay"]["restoration_error"] != 0
        or record["audit"]["frozen_after_factor_removal"] != identity["frozen"]
        or record["audit"]["neutral"]["dynamics"] == identity["original"]
        or record["audit"]["neutral"]["dynamics"]
        != fingerprint({k: saved["weights"][k] for k in PLASTIC})
    ):
        raise ValueError("invalid single-factor PPO checkpoint")
    for key, n in (("optimizer", actor), ("critic_optimizer", critic)):
        states = saved[key]["state"]
        groups = saved[key]["param_groups"]
        ids = {i for group in groups for i in group["params"]}
        if (
            set(states) != (ids if n else set())
            or any(int(v["step"]) != n for v in states.values())
            or not ids
        ):
            raise ValueError("PPO optimizer counters disagree")
    collection = saved["collector"]
    verify_worlds(collection)
    if "exploration" in cfg and (
        speed
        or identity["variant"] != "VO2"
        or identity["kl_reference"]["mode"] != "vo2"
        or cfg != dict(parameters(256, 306), exploration=exploration_spec())
    ):
        raise ValueError("incompatible exploration checkpoint")
    if "applied_ratio" in cfg or "exploration" in cfg:
        verify_applied_boundary(collection, cfg["rows"])
    if (
        len(collection["worlds"]) != 4
        or collection["central"].shape[0] != cfg["rows"]
        or collection["teacher_central"].shape != collection["central"].shape
        or collection["first_episode_resets"]["ticks"]
        != (ppo_wave.units(cfg, step) * 32 if wave else step * cfg["rollout_steps"])
        or collection["seen_occlusion"].shape != (cfg["rows"],)
        or record["actor_steps"] != actor
        or record["critic_steps"] != critic
        or record["env_steps"] != saved["history"][-1]["env_steps"]
        or record["last_update"] != saved["history"][-1]
        or (actor == 0) != (record["dynamics"] == identity["original"])
    ):
        raise ValueError("inconsistent PPO rollout or counters")
    return actor, critic


def speed_identity(ordinary, control, warmup):
    """Require a completed fixed-readout control and its exact critic-only fork."""
    base = control["identity"]
    cfg = ordinary["config"]
    if (
        ordinary["study"] != "circuit-development"
        or ordinary["algorithm"] != ALGORITHM
        or ordinary["variant"] != "VO2"
        or ordinary["seed"] != 1
        or ordinary["kl_reference"]["mode"] != "vo2"
        or not ordinary["retention"]["gate"]["eligible"]
        or cfg != parameters(256, 306)
        or base != dict(ordinary, revision=base["revision"])
        or warmup["identity"] != base
        or warmup["step"] != cfg["warmup"]["critic_only_updates"]
        or warmup["actor_steps"] != 0
        or warmup["dynamics"] != ordinary["original"]
        or control["step"] != cfg["updates"]
        or control["actor_steps"] <= 0
        or control["dynamics"] == ordinary["original"]
        or any(
            not c["audit"]["neutral"]["eligible"]
            or not c["privilege_check"]["privileged_removed"]
            or c["privilege_check"]["action_error"] != 0
            or c["replay"]["restoration_error"] != 0
            or c["stage1_replay"]["restoration_error"] != 0
            for c in (control, warmup)
        )
    ):
        raise ValueError("unmatched PPO speed control or warmup")
    return dict(
        ordinary,
        study=STUDY,
        algorithm=SPEED_STUDY,
        initial=ordinary["kl_reference"]["dynamics"],
        extra=SPEED_GROUP,
        extra_lr=cfg["actor_lr"] * EXTRAS[SPEED_GROUP][1],
        radius=EXTRAS[SPEED_GROUP][2],
        control=control["vectors"],
        control_checkpoint=control["checkpoint"],
        control_revision=base["revision"],
        warmup_checkpoint=warmup["checkpoint"],
    )


def matched_control(circuit, paths, ordinary):
    """Check optimizer counters, both files and the entire common history."""
    final, fork = paths
    control = restore_vectors(circuit, final)
    warmup = restore_vectors(circuit, fork)
    identity = speed_identity(ordinary, control, warmup)
    saved = checkpoint(final, control)
    verify_checkpoint(saved, control, control["identity"])
    prefix = saved["history"][: warmup["step"]]
    del saved
    state = checkpoint(fork, warmup)
    verify_checkpoint(state, warmup, control["identity"])
    if state["history"] != prefix or state["optimizer"]["state"]:
        raise ValueError("not the control's critic-only fork")
    return identity, warmup, state


def learn(
    learner, critic, critic_optimizer, collector, gen, cfg, u, *, checkpoint_diagnostics=False
):
    with training_distribution(learner.p, cfg) as diagnostic_log_std:
        return _learn(
            learner,
            critic,
            critic_optimizer,
            collector,
            gen,
            cfg,
            u,
            checkpoint_diagnostics=checkpoint_diagnostics,
            diagnostic_log_std=diagnostic_log_std,
        )


def _learn(
    learner,
    critic,
    critic_optimizer,
    collector,
    gen,
    cfg,
    u,
    *,
    checkpoint_diagnostics,
    diagnostic_log_std,
):
    start_clock = time.monotonic()
    plan = ppo_wave.plan(cfg, u)
    arm = cfg.get("wave1", {}).get("arm")
    elapsed_steps = ppo_wave.units(cfg, u + 1) * 32 if arm else (u + 1) * cfg["rollout_steps"]
    cfg = ppo_wave.update_config(cfg, u)
    for group in learner.optimizer.param_groups:
        group["lr"] = plan.actor_lr * group["relative_rate"]
    for group in critic_optimizer.param_groups:
        group["lr"] = plan.critic_lr
    ratio = None
    if diagnostic_log_std is not None:
        rollout, collected, ratio = collect_applied(
            collector,
            cfg["rollout_steps"],
            kickstart=steps_teacher(plan),
            diagnostic_log_std=diagnostic_log_std,
        )
        if ratio is not None:
            raise ValueError("exploration requires latent PPO ratios")
    elif "applied_ratio" in cfg:
        rollout, collected, ratio = collect_applied(
            collector, cfg["rollout_steps"], kickstart=steps_teacher(plan)
        )
    elif cfg.get("wave2", {}).get("arm") == "barrier":
        rollout, collected = ppo_barrier.collect(
            collector, cfg["rollout_steps"], kickstart=steps_teacher(plan)
        )
    elif arm == "heading":
        rollout, collected = ppo_wave.collect_heading(
            collector, cfg["rollout_steps"], kickstart=steps_teacher(plan)
        )
    elif "approach_cost" in cfg:
        rollout, collected = collect_with_cost(
            collector, cfg["rollout_steps"], kickstart=steps_teacher(plan)
        )
    else:
        rollout, collected = collector.collect_ppo(
            cfg["rollout_steps"], kickstart=steps_teacher(plan)
        )
    speed = cfg["occlusion_speed"]
    turn = cfg["occlusion_turn"]
    applied = ratio is not None and plan.actor_on
    update = update_applied if applied else ppo_update
    extra = {"action_log_ratio": ratio} if applied else {}
    second = cfg.get("wave2", {}).get("arm")
    if second == "brake":
        # This auxiliary history is independent of critic warmup and actor state.
        weights, collector.brake_tail, _, valid = ppo_wave2.braking(
            rollout.code,
            rollout.speed_group,
            rollout.terminated | rollout.truncated,
            collector.tags,
            collector.brake_tail,
        )
    if ("step2" in cfg or arm == "advisor" or second in ("brake", "conflict")) and plan.actor_on:
        update = ppo_guidance.guided_update
        extra = dict(objective=arm or second or cfg["step2"]["arm"], tags=collector.tags)
        if second == "brake":
            extra["brake"] = (weights, valid)
    if second in ppo_recovery.ARMS and plan.actor_on:
        update = ppo_guidance.guided_update
        extra = dict(objective="conflict", tags=collector.tags)
        if second in ppo_recovery.COEFFICIENT:
            extra["recovery"] = ppo_recovery.Auxiliary(
                second, rollout, collector.tags, collector.walls
            )
    trial = getattr(collector, "bias_trial", None)
    if ("bias3" in cfg) != (trial is not None):
        raise ValueError("wrong collector for grouped clipping")
    if trial is not None:
        trial.observe(rollout)
        if plan.actor_on:
            update = ppo_guidance.guided_update
            extra = dict(objective=trial.arm, tags=collector.tags, bias_trial=trial)
    metrics = update(
        learner.p,
        critic,
        learner.optimizer,
        critic_optimizer,
        rollout,
        PPOSettings.from_config(cfg),
        actor_on=plan.actor_on,
        kick_lambda=plan.kick_lambda,
        micro_batch=cfg["micro_batch"],
        generator=gen,
        speed_coef=speed["coef"],
        speed_scale_m_s=speed["scale_m_s"],
        turn_coef=turn["coef"],
        turn_scale_rad_s=turn["scale_rad_s"],
        speed_trains_readout=False,
        speed_groups=tuple(speed["groups"]),
        turn_groups=tuple(turn["groups"]),
        **extra,
    )
    row = dict(
        update=u + 1,
        env_steps=elapsed_steps * cfg["rows"],
        actor_lr=plan.actor_lr,
        kick_lambda=plan.kick_lambda,
        critic_lr=plan.critic_lr,
        **{k: float(v) for k, v in {**collected, **metrics}.items()},
    )
    if checkpoint_diagnostics:
        row["checkpoint_approx_kl"] = float(
            checkpoint_kl(learner.p, rollout, cfg["micro_batch"], ratio)
        )
        row["checkpoint_kl_samples"] = rollout.logp.numel()
    if not all(math.isfinite(x) for x in row.values()):
        raise ValueError("nonfinite PPO update")
    if second in ppo_recovery.ARMS:
        print(
            "PURSUIT_TIME",
            u + 1,
            int(plan.actor_on),
            round(time.monotonic() - start_clock, 6),
            flush=True,
        )
    if trial is not None:
        print(
            "BIAS3_TIME",
            u + 1,
            int(plan.actor_on),
            round(time.monotonic() - start_clock, 6),
            round(trial.reference_seconds, 6),
            flush=True,
        )
    learner.step = u + 1
    return row, rollout


def check_kl(history, cfg):
    cap = cfg["target_kl"] * cfg["kl_stop"]["factor"]
    n = cfg["kl_stop"]["patience"]
    if len(history) >= n and all(v.get("approx_kl", 0) > cap for v in history[-n:]):
        raise ValueError("consecutive high PPO KL")


def configure_reward(cfg, args):
    """Keep the readout, reward and applied-action experiments disjoint."""
    if type(args.seed) is not int or args.seed not in range(1, 6):
        raise ValueError("seed outside registered set")
    applied = getattr(args, "applied_ratio", False)
    scaled = getattr(args, "small_exploration", False)
    guided = getattr(args, "stronger_speed_guidance", False)
    step2 = getattr(args, "step2", None)
    wave = getattr(args, "wave1", None)
    second = getattr(args, "wave2", None)
    final = getattr(args, "bias3", None)
    recovery = getattr(args, "recovery", None)
    _expect_recipe(args, "a3" if guided else "conflict" if second == "conflict" else None)
    if sum(k is not None for k in (wave, second, final, recovery)) > 1:
        raise ValueError("mixed waves")
    if (getattr(args, "bias3_reference", None) is not None) != (final in ("protect", "combine")):
        raise ValueError("wrong frozen A-3 reference argument")
    if any(k is not None for k in (wave, second, final, recovery)):
        if (
            args.parent != "VO2"
            or (args.seed != 1 and second != "conflict")
            or args.anchor != "vo2"
            or any(
                (
                    args.approach_cost,
                    applied,
                    scaled,
                    guided,
                    step2 is not None,
                    args.speed_control is not None,
                )
            )
            or cfg != parameters(256, 306)
            or (args.offset, args.every) != (0, 96)
            or (args.chemical_factor, args.tau_factor, args.max_delta) != (1, 1, 0.25)
        ):
            raise ValueError("Wave 1 requires a single registered A-3 comparison")
        if recovery is not None:
            return ppo_recovery.configure(cfg, recovery)
        if final is not None:
            return ppo_bias3.configure(cfg, final)
        if second is not None:
            if second == "conflict" and args.seed != 1:
                return _paired_conflict(cfg)
            return ppo_wave2.configure(cfg, second)
        return ppo_wave.configure(cfg, wave)
    if not args.approach_cost and not applied and not scaled and not guided and step2 is None:
        return cfg
    if (
        args.speed_control is not None
        or sum((applied, args.approach_cost, scaled, guided, step2 is not None)) > 1
        or args.parent != "VO2"
        or args.seed not in range(1, 6)
        or args.anchor != "vo2"
        or cfg != parameters(256, 306)
        or (args.offset, args.every) != (0, 48)
        or (args.chemical_factor, args.tau_factor, args.max_delta) != (1, 1, 0.25)
    ):
        raise ValueError("choose one comparison on the matched fixed-readout VO2 recipe")
    if guided or step2 is not None:
        speed = cfg["occlusion_speed"]
        if (
            (step2 is not None and args.seed != 1)
            or speed["coef"] != 0.02
            or speed["trains_readout"]
        ):
            raise ValueError("unregistered speed guidance or Step 2 seed")
        result = _a3(cfg)
        if step2 is not None:
            result["step2"] = ppo_guidance.recipe(step2)
            ppo_guidance.check_guidance(result, cfg)
        return result
    if scaled:
        return dict(cfg, exploration=exploration_spec())
    if applied:
        return dict(cfg, applied_ratio=applied_spec())
    return dict(cfg, approach_cost=approach_spec())


def structural_recipe(cfg, args, main):
    """Copy just the training recipe, never VO2 weights, into the control run."""
    from scripts.v3.circuit_export import check_training_endpoint

    check_training_endpoint(main)
    source = main["identity"]
    main_cfg = source["config"]
    conflict = main_cfg.get("wave2", {}).get("arm") == "conflict"
    guided = main_cfg == _a3(cfg)
    _expect_recipe(args, "a3" if guided else "conflict" if conflict else None)
    if conflict or guided:
        _verify_pair_identity(source)
        matched = _paired_conflict(cfg) if conflict else _a3(cfg)
    else:
        matched = dict(cfg)
        if "approach_cost" in main_cfg:
            matched["approach_cost"] = approach_spec()
        if "applied_ratio" in main_cfg:
            matched["applied_ratio"] = applied_spec()
    if (
        args.parent not in STRUCTURAL + MODALITIES
        or (
            args.parent in MODALITIES
            and (not conflict or getattr(args, "expect_recipe", None) != "conflict")
        )
        or type(args.seed) is not int
        or args.seed not in range(1, 6)
        or args.anchor != pair_anchor(args.parent)
        or args.speed_control is not None
        or (args.approach_cost and "approach_cost" not in matched)
        or (getattr(args, "applied_ratio", False) and "applied_ratio" not in matched)
        or ("approach_cost" in matched and "applied_ratio" in matched)
        or source["study"] != "circuit-development"
        or source["algorithm"] != (ppo_wave2.ALGORITHM if conflict else ALGORITHM)
        or source["variant"] != "VO2"
        or source["seed"] != args.seed
        or source["kl_reference"]["mode"] != "vo2"
        or not source["retention"]["gate"]["eligible"]
        or cfg != parameters(256, 306)
        or (not conflict and main_cfg != matched)
        or main["env_steps"] != matched["total_env_steps"]
        or (args.offset, args.every) != (0, 96 if conflict else 48)
        or source["collection_seed"] != 1_240_000_000 + args.seed * 100_000
        or source["recipe_sha256"] != [file_sha256(CONFIG), file_sha256(RECIPE)]
        or source["circuit_limits"]
        != asdict(
            Fit(
                seed=source["collection_seed"],
                lr=args.lr,
                chemical_factor=args.chemical_factor,
                tau_factor=args.tau_factor,
                max_delta=args.max_delta,
                pair_weight=0,
            )
        )
    ):
        raise ValueError("must pair the same seed, PPO settings and reward with VO2")
    return matched


def run(args):
    disable_tf32()
    control = args.parent in STRUCTURAL + MODALITIES
    if (
        control != bool(args.match_main)
        or (control and args.anchor != pair_anchor(args.parent))
        or (not control and args.anchor in ("modality-parent", "structural-parent"))
    ):
        raise ValueError(
            "structural and modality controls require the matching parent anchor and --match-main"
        )
    torch.set_num_threads(1)
    if not 0 <= args.offset < 100_000 or args.every < 1:
        raise ValueError("invalid development offset or checkpoint cadence")
    cfg = parameters(args.envs, args.updates, args.epochs, args.minibatches, args.lr)
    paired = None
    if control and (
        getattr(args, "small_exploration", False)
        or getattr(args, "stronger_speed_guidance", False)
        or getattr(args, "step2", None) is not None
        or getattr(args, "wave1", None) is not None
        or getattr(args, "wave2", None) is not None
        or getattr(args, "bias3", None) is not None
        or getattr(args, "recovery", None) is not None
        or getattr(args, "bias3_reference", None) is not None
    ):
        raise ValueError("exploration and guidance studies require the original VO2 graph")
    if control:
        primary = load_circuit(args.models, REGISTRY, "VO2", args.seed, "cpu")
        main = restore_vectors(primary, args.match_main)
        cfg = structural_recipe(cfg, args, main)
        verify_checkpoint(checkpoint(args.match_main, main), main, main["identity"])
        if (
            main["identity"]["kl_reference"]["dynamics"] != primary.initial_dynamics
            or main["audit"]["neutral"]["dynamics"] != main["dynamics"]
            or main["audit"]["neutral"]["frozen"] != main["identity"]["frozen"]
        ):
            raise ValueError("wrong reference graph or neutral audit in the paired main model")
        paired = dict(
            model_card=file_sha256(args.match_main / "model_card.json"),
            vectors=main["vectors"],
            checkpoint=main["checkpoint"],
        )
        del primary
    else:
        cfg = configure_reward(cfg, args)
    budget = args.until if args.until is not None else args.updates
    if not 1 <= budget <= args.updates:
        raise ValueError("invalid stop point")
    cadence = args.every
    second = cfg.get("wave2", {}).get("arm")
    if (second or _is_a3(cfg)) and (
        (not args.resume and budget != 20) or (args.resume and budget != 306)
    ):
        raise ValueError("paired PPO requires verified u20 then resume to 306")
    if "wave1" in cfg:
        if budget not in (20, 96, 192, 288, 306):
            raise ValueError("unregistered wave checkpoint")
        budget = ppo_wave.count(cfg, budget)
        cadence = ppo_wave.count(cfg, args.every)
    device = torch.device(args.device)
    seed = 1_240_000_000 + args.seed * 100_000 + args.offset
    torch.manual_seed(seed)

    def build():
        return load_circuit(
            args.models,
            REGISTRY,
            args.parent,
            args.seed,
            device,
            structural_control=args.parent in STRUCTURAL,
        )

    circuit = build()
    origin = changes(circuit.policy)
    config = Fit(
        seed=seed,
        lr=args.lr,
        chemical_factor=args.chemical_factor,
        tau_factor=args.tau_factor,
        max_delta=args.max_delta,
        pair_weight=0,
    )
    speed = args.speed_control is not None
    if speed and (args.parent != "VO2" or args.anchor != "vo2" or args.every != 48):
        raise ValueError("speed comparison requires VO2 and the paired cadence")
    # The three-vector critic-only u20 is shared in schema. Add bias only for actor steps.
    bias = second == "bias" and bool(args.resume)
    extra_group = SPEED_GROUP if speed else ppo_wave2.BIAS if bias else None
    learner = (
        AdditionalGroup(circuit, config, extra_group)
        if extra_group
        else Plasticity(circuit, config)
    )
    p = learner.p
    if extra_group:
        factor_origin = values(p, extra_group)
    source = restore_vectors(circuit, args.start)
    if ("wave1" in cfg or (second and not _per_parent(cfg))) and (
        source["checkpoint"] != ppo_wave.START
        or source["dynamics"] != ppo_wave.DYNAMICS
        or file_sha256(args.start / "checkpoint.pt") != ppo_wave.START
    ):
        raise ValueError("wrong clean D3 start")
    stage1 = source["identity"]
    if (
        not source["audit"].get("neutral", {}).get("eligible")
        or stage1.get("algorithm")
        or stage1["fit"]["teacher"] != "paper"
        or stage1["chunk"] - stage1["fit"]["burn"] < 64
        or stage1["fit"]["burn"] < 16
        or stage1["fit"]["row_cap"]
        or stage1["fit"]["activity"] != cfg["activity_coef"]
    ):
        raise ValueError("require a signed, long-sequence Stage 1 actor")
    retention = None
    if args.parent == "VO2" or control:
        if not args.baseline or not args.candidate:
            raise ValueError("VO2 and paired PPO require paired Stage 1 development archives")
        if not args.prior_rounds or not args.collections:
            raise ValueError("Stage 1 requires three prior rounds and eight collections")
        evidence = qualified_start(
            circuit,
            source,
            args.baseline,
            args.candidate,
            [*args.prior_rounds, args.start],
            args.collections,
        )
        if not evidence["gate"]["eligible"]:
            raise ValueError(f"rejected before PPO: {evidence['gate']}")
        retention = {k: evidence[k] for k in ("gate", "training", "evidence")}
    stage1_weights = changes(p)
    anchor = anchor_identity(args.anchor, args.parent, circuit.initial_dynamics, source["dynamics"])
    reference = build()
    if anchor["mode"] == "stage1":
        restore_vectors(reference, args.start)
    teacher = reference.policy.requires_grad_(False)
    if (
        reference.parent_digest != circuit.parent_digest
        or fingerprint(stage1_weights) != source["dynamics"]
        or fingerprint(changes(teacher)) != anchor["dynamics"]
        or frozen_fingerprint(teacher) != frozen_fingerprint(p)
    ):
        raise ValueError("wrong reference, Stage 1 or fixed readout")
    print(
        "KL_REFERENCE", anchor["mode"], anchor["dynamics"], "START", source["dynamics"], flush=True
    )
    restrict(learner)
    critic = Critic(CRITIC_FEATURES, cfg["critic_hidden"]).to(device)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"])
    separate(p, teacher, critic, learner.optimizer, speed_study=speed, bias_study=bias)
    generator = torch.Generator().manual_seed(seed ^ 0x0BB0)
    data, probes = training_set(circuit, args.probes, device)
    if set(m["world"] for m in probes) != {"v1compat", "wind"} or any(
        m["sha256"] not in stage1["data"] or m["chunk"] < config.burn + 64 for m in probes
    ):
        raise ValueError("require two-world probes from Stage 1")
    data = {k: v[data["live"][:, config.burn]] for k, v in data.items()}
    labels, weights = target(data, teacher="paper")
    identity = dict(
        world_version=WORLD_VERSION,
        frozen_version=FROZEN_VERSION,
        study="circuit-development",
        algorithm=ppo_wave.ALGORITHM
        if "wave1" in cfg
        else ppo_recovery.ALGORITHM
        if second in ppo_recovery.ARMS
        else ppo_bias3.ALGORITHM
        if "bias3" in cfg
        else ppo_wave2.ALGORITHM
        if second
        else ALGORITHM,
        revision=args.revision,
        variant=p.variant,
        seed=args.seed,
        protocol=file_sha256(DEV),
        parent=circuit.parent_digest,
        warm_start=source["vectors"],
        original=source["dynamics"],
        frozen=frozen_fingerprint(p),
        stage1=file_sha256(args.start / "model_card.json"),
        kl_reference=anchor,
        retention=retention,
        data=[m["sha256"] for m in probes],
        collection_seed=seed,
        config=cfg,
        recipe_sha256=[file_sha256(CONFIG), file_sha256(RECIPE)],
        circuit_limits=asdict(config),
        device=str(device),
        torch=str(torch.__version__),
        critic_features=CRITIC_FEATURES,
    )
    identity.update(restrictions(p.variant))
    if paired:
        identity["matched_main"] = paired
    if retention is not None:
        verify_qualification(identity)
        if _is_a3(cfg) or second == "conflict":
            _verify_pair_identity(identity)
    collector = PPOCollector(p, teacher, cfg, seed, device)
    if second in ppo_recovery.ARMS:
        ppo_recovery.check_worlds(collector)
    if "bias3" in cfg:
        frozen = None
        if cfg["bias3"]["guard"] is not None:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                frozen = ppo_bias3.checked_policy(build, args.bias3_reference, p)
            separate(p, frozen, critic, learner.optimizer, bias_study=bias)
        collector.bias_trial = ppo_bias3.Training(cfg, p, frozen)
    history = []
    elapsed = 0.0
    if speed:
        identity, record, saved = matched_control(build(), args.speed_control, identity)
        prefix = saved["history"]
        if args.resume:
            del saved
    if args.resume:
        if speed:
            record, _, _ = load_study_from_start(circuit, origin, args.resume)
        elif bias and read(args.resume / "model_card.json")["step"] > 20:
            from scripts.v3.wave2_bias import load_bias

            record = load_bias(circuit, args.resume)
        else:
            record = restore_vectors(circuit, args.resume)
        saved = checkpoint(args.resume, record)
        verify_checkpoint(saved, record, identity)
        if speed and saved["history"][: len(prefix)] != prefix:
            raise ValueError("resumed PPO has a different warmup")
    if args.resume or speed:
        critic.load_state_dict(saved["critic"])
        critic_optimizer.load_state_dict(saved["critic_optimizer"])
        # The fork has no actor moments. Its three parameter groups must not
        # overwrite the new fourth group's rate. The schedule sets all rates.
        fork = (speed and not args.resume) or (bias and saved["step"] == 20)
        if not fork:
            learner.optimizer.load_state_dict(saved["optimizer"])
        learner.step = saved["step"]
        history = saved["history"]
        elapsed = record["fit_seconds"]
        generator.set_state(saved["update_rng"])
        collector.restore(saved["collector"])
        if "bias3" in cfg:
            collector.bias_trial.restore(saved["bias3"])
        p.restore_rest_state(saved["rest"])
        teacher.restore_rest_state(saved["teacher_rest"])
        collector.teacher_initial = saved["teacher_rest"].to(device).expand(cfg["rows"], -1).clone()
        if learner.step >= budget:
            raise ValueError("no additional PPO updates")
        if fork:
            weight = learner.params[extra_group]
            weight.requires_grad_(False)
            try:
                audit = Plasticity.audit(learner)
            finally:
                weight.requires_grad_(True)
        else:
            audit = learner.audit()
        if audit != {k: v for k, v in record["audit"].items() if k != "neutral"}:
            raise ValueError("changed actor audit")
        del saved
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while learner.step < budget:
        start = time.monotonic()
        until = min(budget, (learner.step // cadence + 1) * cadence)
        for u in range(learner.step, until):
            row, rollout = learn(
                learner,
                critic,
                critic_optimizer,
                collector,
                generator,
                cfg,
                u,
                checkpoint_diagnostics=u + 1 == until,
            )
            history.append(row)
            check_kl(history, cfg)
            if (u + 1) % 5 == 0 or u + 1 == until:
                print(
                    "PPO",
                    u + 1,
                    round(row["reward_per_step"], 5),
                    round(row.get("approx_kl", 0), 7),
                    round(row["value_loss"], 6),
                    round(row.get("actor_grad_norm", 0), 5),
                    flush=True,
                )
        elapsed += time.monotonic() - start
        with training_distribution(p, cfg):
            separation = check_replay(p, rollout, collector.tags)
        del rollout
        actor, critic_steps = check_history(history, cfg, until)
        if (
            actor != step_count(learner.optimizer)
            or critic_steps != step_count(critic_optimizer)
            or fingerprint(changes(teacher)) != identity["kl_reference"]["dynamics"]
            or fingerprint(stage1_weights) != identity["original"]
            or frozen_fingerprint(teacher) != identity["frozen"]
        ):
            raise ValueError("optimizer or teacher mismatch")
        separate(p, teacher, critic, learner.optimizer, speed_study=speed, bias_study=bias)
        summary = learner.audit()
        summary["neutral"] = quiet(circuit)
        if not summary["neutral"]["eligible"]:
            write_new(args.out / f"unstable-{until}.json", dict(identity=identity, audit=summary))
            raise ValueError("signed quiet-state audit failed")
        rest = p.initial_central_state(1, device).cpu()
        extra_origin = factor_origin[ppo_wave2.BIAS] if bias else None
        test = rollback(circuit, origin, data, config, labels, weights, bias_origin=extra_origin)
        within = rollback(
            circuit, stage1_weights, data, config, labels, weights, bias_origin=extra_origin
        )
        if extra_group:
            factor_replay = replay_arms(learner, data, labels, factor_origin)
        p.restore_rest_state(rest)
        update = values(p, extra_group) if extra_group else changes(p)
        state = dict(
            identity=identity,
            step=until,
            weights=update,
            optimizer=learner.optimizer.state_dict(),
            critic=critic.state_dict(),
            critic_optimizer=critic_optimizer.state_dict(),
            collector=collector.checkpoint(),
            rest=rest,
            teacher_rest=teacher.initial_central_state(1, device).cpu(),
            update_rng=generator.get_state(),
            history=history,
        )
        if "bias3" in cfg:
            state["bias3"] = collector.bias_trial.checkpoint()
        folder = args.out / str(until)
        folder.mkdir(parents=True, exist_ok=False)
        peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
        card = dict(
            identity=identity,
            step=until,
            audit=summary,
            actor_steps=actor,
            critic_steps=critic_steps,
            env_steps=row["env_steps"],
            dynamics=fingerprint(update),
            replay=test,
            stage1_replay=within,
            privilege_check=separation,
            last_update=row,
            fit_seconds=elapsed,
            peak_allocated_mib=peak,
        )
        if extra_group:
            card["factor_replay"] = factor_replay
        verify_checkpoint(state, card, identity)
        vector_sha = save_state(folder / "vectors.pt", update)
        digest = save_state(folder / "checkpoint.pt", state)
        card.update(vectors=vector_sha, checkpoint=digest)
        sha = write_new(folder / "model_card.json", card)
        print(
            "CHECKPOINT",
            until,
            digest,
            sha,
            vector_sha,
            round(elapsed, 2),
            actor,
            critic_steps,
            flush=True,
        )
    return card


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out", "start"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--probes", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline", type=Path, nargs="+")
    parser.add_argument("--candidate", type=Path, nargs="+")
    parser.add_argument("--prior-rounds", type=Path, nargs=3)
    parser.add_argument("--collections", type=Path, nargs=8)
    parser.add_argument("--seed", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--expect-recipe",
        choices=("a3", "conflict"),
        help="Check the selected VO2 or inherited recipe and require u20 before resume.",
    )
    parser.add_argument("--recovery", choices=ppo_recovery.ARMS)
    parser.add_argument("--bias3", choices=ppo_bias3.ARMS)
    parser.add_argument("--bias3-reference", type=Path)
    parser.add_argument(
        "--wave2",
        choices=ppo_wave2.ARMS,
        help="VO2 conflict: seeds 1-5. Other arms: seed 1 only. D3, u20 then resume.",
    )
    parser.add_argument(
        "--wave1",
        choices=ppo_wave.ARMS,
        help="Seed 1 only. --updates, --every and --until use 32-step equivalent units.",
    )
    parser.add_argument(
        "--match-main",
        type=Path,
        help="With a control anchor, inherit the same-seed VO2 recipe.",
    )
    parser.add_argument(
        "--step2",
        choices=ppo_guidance.ARMS,
        help="Original seed-1 D3 only. Add one training loss to the A-3 recipe.",
    )
    parser.add_argument(
        "--stronger-speed-guidance",
        action="store_true",
        help="VO2 seeds 1-5. Raise the auxiliary occlusion speed coefficient from 0.02 to 0.10.",
    )
    parser.add_argument(
        "--small-exploration",
        action="store_true",
        help="Training only: use one eighth of both latent standard deviations for latent PPO.",
    )
    parser.add_argument(
        "--applied-ratio",
        action="store_true",
        help="Score the applied motion in the training loss. Keep the original reward.",
    )
    parser.add_argument(
        "--approach-cost",
        action="store_true",
        help="Training only. Subtract the registered positive increase in near-target risk.",
    )
    parser.add_argument(
        "--speed-control",
        type=Path,
        nargs=2,
        metavar=("CONTROL_306", "WARMUP_20"),
        help="Research only. Fork the paired warmup and learn the two Eq. 10 weights.",
    )
    parser.add_argument("--revision", required=True)
    parser.add_argument("--parent", choices=PRIMARY + STRUCTURAL, default="VO2")
    parser.add_argument(
        "--anchor",
        choices=("stage1", "vo2", "structural-parent", "modality-parent"),
        default="stage1",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for name, val in (
        ("offset", 0),
        ("envs", 40),
        ("updates", 48),
        ("epochs", 4),
        ("minibatches", 8),
        ("every", 20),
        ("until", None),
    ):
        parser.add_argument("--" + name, type=int, default=val)
    for name, val in (
        ("lr", 3e-4),
        ("chemical-factor", 1.0),
        ("tau-factor", 1.0),
        ("max-delta", 0.25),
    ):
        parser.add_argument("--" + name, type=float, default=val)
    args = parser.parse_args(argv)
    if args.parent in ("VO2", *STRUCTURAL, *MODALITIES) and not (
        args.prior_rounds and args.collections
    ):
        parser.error("provide --prior-rounds and --collections for the Stage 1 gate")
    return args


if __name__ == "__main__":
    run(arguments())

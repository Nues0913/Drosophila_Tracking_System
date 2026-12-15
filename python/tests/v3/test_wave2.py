"""Observation-only targets, checkpoint isolation and Wave 2 guardrails."""

from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.train import ppo
from flytrack_v3 import ppo_wave2 as w
from flytrack_v3.ppo_wave import weighted_term

from scripts.v3 import circuit_ppo as runner
from scripts.v3 import wave2_eval
from scripts.v3.circuit_export import completed
from scripts.v3.circuit_factor import EXTRAS
from scripts.v3.wave2_precheck import auc, geometry


def args(arm):
    return dict(
        parent="VO2",
        seed=1,
        anchor="vo2",
        every=96,
        offset=0,
        chemical_factor=1,
        tau_factor=1,
        max_delta=0.25,
        approach_cost=False,
        speed_control=None,
        wave2=arm,
    )


@pytest.mark.parametrize("arm", w.ARMS)
def test_isolated_arm(arm):
    base = runner.parameters(256, 306)
    opts = args(arm)
    cfg = runner.configure_reward(base, SimpleNamespace(**opts))
    assert cfg == w.configure(runner.parameters(256, 306), arm)
    assert cfg["wave2"] == w.recipe(arm)
    orig = dict(base, occlusion_speed=dict(base["occlusion_speed"], coef=0.1))
    if arm == "kl60":
        orig["kickstart"] = dict(base["kickstart"], anneal_fraction=0.6)
    assert dict(orig, wave2=w.recipe(arm)) == cfg
    assert cfg["total_env_steps"] == 10027008
    assert next(j + 1 for j in range(306) if not ppo.schedule(j, cfg).kick_lambda) == (
        193 if arm == "kl60" else 107
    )
    assert EXTRAS[w.BIAS] == (1847, w.BIAS_RATE, w.BIAS_RADIUS)
    assert base == runner.parameters(256, 306)
    for k, v in dict(
        seed=2,
        parent="ER2",
        anchor="stage1",
        every=48,
        step2="gap",
        wave1="r64",
        speed_control=[1],
        approach_cost=True,
        applied_ratio=True,
        small_exploration=True,
        stronger_speed_guidance=True,
        offset=1,
        max_delta=0.3,
        chemical_factor=2,
        tau_factor=2,
    ).items():
        with pytest.raises(ValueError):
            runner.configure_reward(base, SimpleNamespace(**dict(opts, **{k: v})))
    with pytest.raises(ValueError):
        runner.check_history([{}], dict(cfg, wave2=dict(cfg["wave2"], start="wrong")), 1)
    assert set(wave2_eval.PANELS) == {1000, 25000, 47000, 89600}


def sample(t=12, n=2):
    code = torch.zeros(t, n, 298)
    code[..., 296:] = 1
    code[..., 289] = 0.5
    code[..., 293] = 1
    return code, torch.ones(t, n, dtype=torch.uint8), torch.zeros(t, n, dtype=torch.bool)


def test_reacquisition_is_causal_and_never_doubles_conflict():
    x, g, end = sample()
    g[:, 0] = torch.tensor([2, 3, 1, 3, 2, 0, 3, 1, 4, 1, 2, 2])
    end[6, 0] = True
    x[4, 0, 297] = 0
    x[9, 0, 292] = 1
    x[10, 0, 289] = 1.0e-6
    x[11, 0, 296] = 0
    x[:, 1, 292] = 2
    masks, stat = w.masks("conflict", x, g, end, None)
    assert masks[:, 0].tolist() == [2, 1, 2, 1, 2, 1, 1, 2, 1, 1, 1, 1]
    assert masks[:, 1].eq(1).all()
    assert stat == dict(w2_conflict=3, w2_regained=2, w2_selected=4)
    assert not masks.requires_grad
    a, b = w.turn_events(x, g, end)
    x[4:] = torch.nan
    c, d = w.turn_events(x, g, end)
    assert torch.equal(a[:4], c[:4]) and torch.equal(b[:4], d[:4])


def test_only_selected_turn_gradient_is_increased():
    x, g, end = sample(6, 4)
    x[:, 0, 297] = 0
    x[:, 1, 292] = 2
    weights, _ = w.masks("conflict", x, g, end, None)
    pred = torch.full_like(weights, 0.1, requires_grad=True)
    label = torch.zeros_like(pred)
    counts = ppo.speed_group_counts(g)
    old = ppo.occlusion_speed_term(pred, label, g, counts, 0.5)
    new = weighted_term(pred, label, g, counts, 0.5, weights)
    a, b = [torch.autograd.grad(loss, pred)[0] for loss in (old, new)]
    torch.testing.assert_close(b[:, :2], a[:, :2], atol=0, rtol=0)
    torch.testing.assert_close(b[:, 2:], 2 * a[:, 2:], atol=0, rtol=0)


def test_window_masks_walls_loss_reset_and_invalid():
    x, g, end = sample(13, 5)
    g[4, 0] = 0
    g[4, 1] = 3
    x[4, 2, 296] = 0
    end[4, 3] = True
    x[..., 289] = torch.arange(13).view(-1, 1) / 12
    score, ok = w.recent_odor(x, g, end)
    assert not ok[:4].any()
    assert not ok[4:9, :3].any()
    assert ok[4, 3] and not ok[5:9, 3].any()
    assert ok[9:].all() and ok[4:, 4].all()
    torch.testing.assert_close(score[4:, 4], torch.arange(2, 11).float() / 24)
    with pytest.raises(ValueError):
        w.recent_odor(x.requires_grad_(), g, end)


def test_quartiles_have_support_and_do_not_cross_world_or_motion():
    score = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.41, 0.42, 0.42, 0.42, 0.7, 0.73, 0.77, 0.8]])
    valid = torch.ones_like(score, dtype=torch.bool)
    weak, strong = w.tails(score, valid, torch.arange(3).repeat_interleave(4))
    assert weak.nonzero()[:, 1].tolist() == [0, 8]
    assert strong.nonzero()[:, 1].tolist() == [3, 11]
    assert not any(v.any() for v in w.tails(score, ~valid, torch.zeros(12)))
    with pytest.raises(ValueError):
        w.tails(score.requires_grad_(), valid, torch.zeros(12))


def test_contrast_cannot_push_a_uniform_offset_or_use_missing_pairs():
    weak = torch.tensor([[True, False, True, False, False, False]])
    strong = torch.tensor([[False, True, False, True, False, True]])
    mask = w.Contrast(weak, strong, torch.tensor([0, 0, 1, 2, 3, 3]))
    v = torch.tensor(
        [[0.23, 0.225, 0.12, 0.3, 0.21, 0.28]], dtype=torch.float64, requires_grad=True
    )
    rows = torch.arange(6)
    loss, s = w.contrast_loss(v, mask, rows)
    assert float(loss.detach()) == pytest.approx(0.1 * 0.5 * (0.035 / 0.05) ** 2)
    assert s.tolist() == pytest.approx([1, 0.005])
    torch.testing.assert_close(w.contrast_loss(v + 0.13, mask, rows)[0], loss)
    loss.backward()
    assert v.grad.sum() == 0 and v.grad[0, 0] < 0 and v.grad[0, 1] > 0
    assert not v.grad[0, 2:].any()
    assert w.contrast_loss(v[:, 1:], mask, rows[1:])[0] == 0
    v2 = v.detach().clone()
    v2[0, 0] = 0.30
    assert w.contrast_loss(v2, mask, rows)[0] == 0


def test_only_observations_determine_regions_even_if_labels_change():
    x, g, end = sample(9, 8)
    x[:, :, 289] = torch.arange(8) / 8
    tags = torch.zeros(8, 3, dtype=torch.uint8)
    groups, counts = w.masks("speed_contrast", x, g, end, tags)
    assert counts == dict(w2_eligible=40, w2_weak=10, w2_strong=10)
    assert not groups.weak[:4].any() and not groups.strong[:4].any()
    x[:, :, :288] = 1000
    tags[:, 2] = 3
    alt, _ = w.masks("speed_contrast", x, 3 - g, end, tags)
    assert torch.equal(groups.weak, alt.weak) and torch.equal(groups.strong, alt.strong)
    assert not (groups.weak & groups.strong).any()
    with pytest.raises(ValueError):
        w.masks("bias", x, g, end, tags)


def test_precheck_uses_geometry_only_for_measurement():
    assert auc(torch.tensor([0.3, 0.4]), torch.tensor([0.2, 0.3])) == 0.875
    assert auc(torch.tensor([]), torch.tensor([0.0])) is None
    s = torch.tensor([[0.1, 0.9], [0.2, 0.8]])
    g = torch.ones_like(s, dtype=torch.bool)
    geo = torch.tensor([[[1.6, 0.0, -0.1, 0.1], [0.5, 0.0, 0.2, 0.1]]] * 2)
    result = geometry(s, g, s < 0.5, s > 0.5, geo)
    assert result["near"]["episodes"] == 1 and result["step_auc"] == 1
    geo[0, 0, 1] = 1.2
    assert geometry(s, g, s < 0.5, s > 0.5, geo)["far"]["steps"] == 1


def test_unregistered_arms_and_illegal_warm_metrics_rejected():
    base = runner.parameters(256, 306)
    with pytest.raises(ValueError):
        w.configure(base, "readout.speed_weight")
    with pytest.raises(ValueError):
        w.validate_metrics({"w2_selected": 1}, "conflict", False, base)
    with pytest.raises(ValueError):
        w.validate_metrics(
            dict(w2_conflict=5, w2_regained=9, w2_selected=16), "conflict", True, base
        )
    with pytest.raises(ValueError):
        w.validate_metrics(
            dict(
                epochs_run=4,
                w2_weak=3,
                w2_strong=1,
                w2_eligible=3,
                w2_pairs=0,
                w2_loss=0,
                w2_delta_sum=0,
            ),
            "speed_contrast",
            True,
            base,
        )
    assert w.ALGORITHM != runner.ALGORITHM
    with pytest.raises(ValueError):
        completed(
            {"identity": {"algorithm": w.ALGORITHM}, "audit": {"neutral": {"eligible": True}}}
        )


def test_bias_evaluation_binds_actual_bias_and_original_frozen_readout():
    from flytrack_v2.model import build_policy
    from flytrack_v2.train.config import read_yaml
    from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint

    from scripts.v3.circuit_factor import values
    from scripts.v3.circuit_world import evaluation_identity
    from scripts.v3.wave2_bias import evaluation_key

    settings = read_yaml(runner.RECIPE)["stage1"]
    base = {k.removeprefix("model."): v for k, v in settings.items() if k.startswith("model.")}
    base["init_seed"] = 1
    p = build_policy("VO2", base).eval().requires_grad_(False)
    assert p.core.bias.shape == w.BIAS_SHAPE
    c = SimpleNamespace(
        policy=p,
        initial_frozen=frozen_fingerprint(p),
        parent_digest="parent",
        wave2_original_bias=p.core.bias.detach().clone(),
        initial_dynamics=fingerprint(changes(p)),
    )
    with torch.no_grad():
        p.core.bias[0] += 0.002
    cfg = w.configure(runner.parameters(256, 306), "bias")
    nonvector = frozen_fingerprint(p)
    card = dict(
        step=306,
        identity=dict(
            algorithm=w.ALGORITHM,
            config=cfg,
            parent="parent",
            variant="VO2",
            seed=1,
            frozen=c.initial_frozen,
        ),
        dynamics=fingerprint(values(p, w.BIAS)),
        audit=dict(
            neutral=dict(frozen=nonvector, dynamics=c.initial_dynamics),
            actual_nonvector_hash=nonvector,
            frozen_after_factor_removal=c.initial_frozen,
        ),
    )
    assert evaluation_identity(c, record=card) == evaluation_key(c, card)
    assert frozen_fingerprint(p) == nonvector
    with pytest.raises(ValueError):
        evaluation_identity(c)
    with pytest.raises(ValueError):
        evaluation_identity(c, record=dict(card, step=20))
    with torch.no_grad():
        p.readout.speed_weight.add_(0.001)
    with pytest.raises(ValueError):
        evaluation_identity(c, record=card)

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
from scripts.v3.wave2_precheck import calibrate, next_second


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
        seed=6 if arm == "conflict" else 2,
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


def test_brake_strata_interpolation_and_weak_exclusion():
    x, g, end = sample(22, 4)
    tags = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 0, 2], [1, 1, 3]], dtype=torch.uint8)
    levels = torch.tensor(w.LEVELS).mean(-1)
    x[..., 289] = x[..., 291] = levels
    g[19, 1] = 2
    weight, _, score, valid = w.braking(x, g, end, tags, w.empty_tail(4, "cpu"))
    assert not valid[:19].any() and valid[19:].all()
    torch.testing.assert_close(score[-1], levels)
    torch.testing.assert_close(weight[19], torch.tensor([0.5, 0, 0.5, 0.5]))
    torch.testing.assert_close(weight[-1], torch.full((4,), 0.5))
    x[:, :, :288] = 1
    x[:, :, 292:294] = 5
    tags[:, 2] = 7
    assert torch.equal(w.braking(x, g, end, tags, w.empty_tail(4, "cpu"))[0], weight)


def test_brake_resets_truncations_walls_odor_loss_and_invalid_samples():
    x, g, end = sample(45, 6)
    x[..., 289] = x[..., 291] = 0.95
    tags = torch.zeros(6, 3)
    end[19, 0] = True
    g[19, 1:4] = torch.tensor([0, 3, 4])
    x[19, 4, 296] = 0
    wgt, _, _, valid = w.braking(x, g, end, tags, w.empty_tail(6, "cpu"))
    assert valid[19].tolist() == [True, False, False, False, False, True]
    assert wgt[19, 0] == 1
    assert not valid[20:39, :5].any() and not wgt[20:39, :5].any()
    assert wgt[39:].eq(1).all() and wgt[19:, 5].eq(1).all()
    with pytest.raises(ValueError):
        w.braking(x.requires_grad_(), g, end, tags, w.empty_tail(6, "cpu"))


def test_brake_forward_history_and_resume_are_identical(tmp_path):
    x, g, end = sample(96, 8)
    seed = torch.Generator().manual_seed(18)
    x[:, :, 289:292] = torch.rand((96, 8, 3), generator=seed) * 0.4 + 0.5
    end[31, 0] = True
    g[47, 1] = 3
    tags = torch.zeros(8, 3, dtype=torch.uint8)
    whole = w.braking(x, g, end, tags, w.empty_tail(8, "cpu"))
    buf = w.empty_tail(8, "cpu")
    chunks = []
    for sl in (slice(0, 32), slice(32, 64), slice(64, 96)):
        weight, buf, score, ok = w.braking(x[sl], g[sl], end[sl], tags, buf)
        chunks.append((weight, score, ok))
        file = tmp_path / "checkpoint.pt"
        torch.save({"brake_tail": buf}, file)
        saved = torch.load(file, map_location="cpu", weights_only=True)
        w.verify_tail(saved, 8, True)
        buf = saved["brake_tail"]
    assert torch.equal(buf, whole[1])
    for runs, j in zip(zip(*chunks, strict=True), (0, 2, 3), strict=True):
        assert torch.equal(torch.cat(runs), whole[j])
    assert whole[3][32:, 2:].all() and not whole[3][32:51, 0].any()
    x[60:, :, 289:292] = 0
    assert torch.equal(whole[0][:60], w.braking(x, g, end, tags, w.empty_tail(8, "cpu"))[0][:60])


def test_collector_retains_only_training_tail(monkeypatch):
    from flytrack_v3 import ppo_world as module

    monkeypatch.setattr(module.ParentCollector, "checkpoint", lambda self: {"worlds": []})
    monkeypatch.setattr(module.ParentCollector, "restore", lambda self, saved: None)
    monkeypatch.setattr(module, "verify_worlds", lambda saved: None)
    src = object.__new__(module.PPOCollector)
    src.rows, src.device, src.applied = 2, "cpu", False
    orig = src.checkpoint()
    assert "brake_tail" not in orig
    src.brake_tail = w.empty_tail(2, "cpu")
    with pytest.raises(ValueError):
        src.restore(orig)
    src.brake_tail[0, 1] = 0.6
    data = src.checkpoint()
    src.brake_tail.zero_()
    src.restore(data)
    assert src.brake_tail[0, 1] == 0.6
    src.brake_tail.zero_()
    assert data["brake_tail"][0, 1] == 0.6
    del src.brake_tail
    with pytest.raises(ValueError):
        src.restore(data)


def test_brake_corrupt_or_cross_arm_checkpoint_fails_closed():
    for item in [
        None,
        torch.ones(20, 2),
        torch.zeros(19, 2, dtype=torch.float64),
        torch.full((19, 2), -0.3),
        torch.full((19, 2), float("nan")),
        torch.full((19, 2), 1.1),
        torch.ones(19, 2, requires_grad=True),
    ]:
        with pytest.raises(ValueError):
            w.verify_tail({"brake_tail": item}, 2, True)
    with pytest.raises(ValueError):
        w.verify_tail({"brake_tail": w.empty_tail(2, "cpu")}, 2, False)


def test_brake_gradient_is_one_sided_bounded_and_keeps_denominator():
    v = torch.tensor([[0.35, 0.2, 0.1, 0.4, 0.5, 0.5, 0.5]], requires_grad=True)
    label = torch.full_like(v, 0.2)
    group = torch.tensor([[1, 1, 1, 1, 2, 3, 0]])
    weight = torch.tensor([[0.5, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]])
    loss, excess = w.brake_loss(v, label, weight, group)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(0.025 * 0.5 * 2.5 / 4)
    assert float(excess) == pytest.approx(0.075)
    torch.testing.assert_close(v.grad, torch.tensor([[0.0625, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    assert w.brake_loss(v, label, weight, group * 0)[0] == 0
    with pytest.raises(ValueError):
        w.brake_loss(v, label, weight.requires_grad_(), group)


def test_calibration_ranks_only_complete_windows_without_outcomes():
    x, _, _ = sample(20, 4)
    x[..., 289] = x[..., 291] = torch.tensor([0.25, 0.5, 0.75, 1.0])
    valid = torch.ones(20, 4, dtype=torch.bool)
    valid[0, 3] = False
    assert calibrate(x, valid) == (0.625, 0.725)
    with pytest.raises(ValueError):
        calibrate(x, ~torch.ones_like(valid))


def test_event_diagnostic_only_counts_next_second():
    score = torch.zeros(1200, 4)
    valid = torch.zeros_like(score, dtype=torch.bool)
    live = torch.ones_like(valid)
    hit = torch.zeros_like(score)
    score[179, 1] = 0.99
    valid[179, :] = True
    hit[179, 0] = hit[180, 1] = hit[200, 2] = 1
    assert next_second(score, valid, live, hit) == dict(windows=4, hits=1, top=1, top_hits=1)


def test_brake_history_rejects_retired_arm_and_invalid_metrics():
    base = runner.parameters(256, 306)
    with pytest.raises(ValueError):
        w.configure(base, "speed_contrast")
    row = dict(w2_eligible=10, w2_selected=5, w2_mass=3.0, w2_excess=0.09, w2_loss=0.001)
    w.validate_metrics(row, "brake", True, base)
    for key, val in dict(w2_selected=11, w2_mass=5.1, w2_excess=1.6, w2_loss=-0.1).items():
        with pytest.raises(ValueError):
            w.validate_metrics(dict(row, **{key: val}), "brake", True, base)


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

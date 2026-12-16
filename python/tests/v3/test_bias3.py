"""The final development-only comparison must never leak inputs or clip twice."""

from types import SimpleNamespace

import pytest
import torch
from flytrack_v3 import ppo_bias3 as b
from flytrack_v3 import ppo_wave2

from scripts.v3 import circuit_ppo as run
from scripts.v3.bias3_eval import PANELS
from scripts.v3.bias3_gate import eligible
from scripts.v3.circuit_export import completed
from scripts.v3.circuit_world import episode_numbers, settings


def opts(arm):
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
        bias3=arm,
        bias3_reference=None if arm == "split" else "ref",
    )


@pytest.mark.parametrize("arm", b.ARMS)
def test_registration(arm):
    base = run.parameters(256, 306)
    cfg = run.configure_reward(base, SimpleNamespace(**opts(arm)))
    assert cfg == b.configure(base, arm)
    assert {k: v for k, v in cfg.items() if k != "bias3"} == ppo_wave2.configure(base, "bias")
    assert cfg["total_env_steps"] == 10027008
    assert cfg["bias3"]["clip"] == [0.5, 0.5]
    assert (cfg["bias3"]["guard"] is not None) == (arm != "split")
    assert (cfg["bias3"]["conflict"] is not None) == (arm == "combine")
    assert cfg["wave2"]["radius"] == 0.01 and cfg["wave2"]["rate"] == 0.1
    for key, value in dict(
        seed=2,
        parent="RW2",
        anchor="stage1",
        wave1="advisor",
        wave2="bias",
        step2="gap",
        applied_ratio=True,
        approach_cost=True,
        small_exploration=True,
        stronger_speed_guidance=True,
        every=48,
        bias3_reference=("ref" if arm == "split" else None),
    ).items():
        with pytest.raises(ValueError):
            run.configure_reward(base, SimpleNamespace(**{**opts(arm), key: value}))
    with pytest.raises(ValueError):
        run.check_history([{}], dict(cfg, bias3=dict(cfg["bias3"], clip=[1.0, 1.0])), 1)
    with pytest.raises(ValueError, match="incomplete or unverified PPO actor"):
        completed(
            dict(
                identity={"algorithm": b.ALGORITHM, "config": cfg},
                step=306,
                audit={"neutral": {"eligible": True}},
            )
        )


def test_separate_projections_and_displacements_include_the_projected_update():
    sizes = (2, 2, 2, 3)
    params = [torch.nn.Parameter(torch.zeros(n)) for n in sizes]
    original = [x.detach().clone() for x in params]
    optimizer = torch.optim.SGD([dict(params=[x], lr=1.0) for x in params])
    for x in params:
        x.grad = torch.zeros_like(x)
    for i, v in enumerate((3.0, 4.0, 0.0, 1000.0)):
        params[i].grad[0] = v
    optimizer.register_step_post_hook(lambda *_: params[-1].clamp_(-0.01, 0.01))
    norm, r = b.split_step(optimizer, params, original)
    assert norm > 1000 and len(r) == len(b.FIELDS)
    torch.testing.assert_close(r[:4], torch.tensor([5.0, 1000.0, 0.5, 0.5]))
    torch.testing.assert_close(r[8:12], torch.tensor([0.3, 0.4, 0.0, 0.5]))
    assert r[-1].item() == pytest.approx(0.01)
    assert r[15].item() == pytest.approx(0.01)
    assert torch.norm(r[2:4]) > 0.70
    assert params[0][0].item() == pytest.approx(-0.3)
    assert params[3][0].item() == pytest.approx(-0.01)
    packet = dict(columns=list(b.FIELDS), trace=r[None])
    b.validate(dict(bias3=packet), dict(bias3=b.recipe("split")), 1)
    with pytest.raises(ValueError):
        b.validate(dict(bias3=packet), {}, 1)
    packet["trace"][0, 9] *= 0.5
    with pytest.raises(ValueError):
        b.validate(dict(bias3=packet), dict(bias3=b.recipe("split")), 1)


def test_nonfinite_group_or_alias_never_steps():
    p = [torch.nn.Parameter(torch.ones(2)) for _ in range(4)]
    o = torch.optim.Adam([{"params": [x]} for x in p])
    for x in p:
        x.grad = torch.ones_like(x)
    p[-1].grad[1] = torch.inf
    with pytest.raises(ValueError):
        b.split_step(o, p, p)
    with pytest.raises(ValueError):
        b.split_step(o, p[:-1] + [p[0]], p)
    assert not o.state and all(torch.equal(x, torch.ones_like(x)) for x in p)


def test_no_crossing_resets_invalid_strong_lost_wall_or_visible_rows():
    g = torch.full((66, 7), 2, dtype=torch.uint8)
    end = torch.zeros_like(g, dtype=torch.bool)
    valid = ~end
    g[30, 0:4] = torch.tensor([0, 1, 3, 4], dtype=g.dtype)
    valid[30, 4] = False
    end[30, 5] = True
    tail = torch.zeros(9, 7, dtype=torch.bool)
    first = b.eligible_group(g[:32], valid[:32], end[:32], tail)
    second = b.eligible_group(g[32:], valid[32:], end[32:], first[1])
    allframes, final = b.eligible_group(g, valid, end, tail)
    assert torch.equal(allframes, torch.cat([first[0], second[0]])) and torch.equal(
        second[1], final
    )
    assert not allframes[:9].any() and allframes[9:30].all()
    assert allframes[30, 5] and not allframes[30, :5].any()
    assert not allframes[31:40, :6].any() and allframes[40:].all()
    assert allframes[9:, 6].all()


def test_selection_is_not_weak_odor_alone():
    flags = torch.tensor([[True, True, True, True, False]])
    mode = torch.tensor([[[0.232, 0.2], [0.231, 0], [0.24, -0.21], [0.25, 0], [0.25, 0]]])
    assert b.selection(flags, mode).tolist() == [[True, False, False, True, False]]
    with pytest.raises(ValueError):
        b.selection(flags, mode.requires_grad_())


def test_hinge_cannot_reward_speeding_past_reference_or_raise_inactive_speed():
    x = torch.tensor([0.19, 0.19, 0.2385, 0.24, 0.26], requires_grad=True)
    ref = torch.full_like(x, 0.24)
    chosen = torch.tensor([False, True, True, True, True])
    term, delta, h = b.penalty(x, ref, chosen)
    term.backward()
    assert x.grad[1] < 0 and x.grad.nonzero().flatten().tolist() == [1]
    assert int(h) == 1 and delta.item() == pytest.approx(0.048)
    empty = b.penalty(x, ref, ~torch.ones_like(chosen))[0]
    assert empty == 0
    with pytest.raises(ValueError):
        b.penalty(x, ref.requires_grad_(), chosen)


class Reference:
    def forward_code(self, x, state):
        assert not torch.is_grad_enabled() and x.shape[-1] == 298
        y = state + x[:, 0:1]
        return SimpleNamespace(central_state=y, dist=SimpleNamespace(mode=lambda: y.repeat(1, 2)))


def test_frozen_reference_follows_actual_episode_and_reset():
    x = torch.ones((7, 2, 298))
    done = torch.zeros((7, 2), dtype=torch.bool)
    done[3, 1] = True
    initial = torch.full((2, 1), 0.25)
    full, final = b.follow(Reference(), x, done, initial, initial)
    f, state = b.follow(Reference(), x[:3], done[:3], initial, initial)
    s, last = b.follow(Reference(), x[3:], done[3:], state.clone(), initial)
    assert torch.equal(full, torch.cat([f, s])) and torch.equal(last, final)
    assert full[3, 1, 0] == 4.25 and full[4, 1, 0] == 1.25 and full[4, 0, 0] == 5.25
    with pytest.raises(ValueError):
        b.follow(Reference(), x.requires_grad_(), done, initial, initial)


def test_missing_reference_payload_rejected():
    config = dict(bias3=b.recipe("protect"), rows=2)
    packet = dict(
        columns=list(b.FIELDS),
        trace=torch.empty(0, len(b.FIELDS)),
        central=torch.zeros(2, 8792),
        weak=torch.zeros(9, 2, dtype=torch.bool),
        reference=b.REFERENCE,
    )
    b.validate(dict(bias3=packet), config, 0)
    for key in packet:
        with pytest.raises(ValueError):
            b.validate(dict(bias3={k: v for k, v in packet.items() if k != key}), config, 0)


def test_failed_qualification_allows_only_first_arm():
    sample = dict(
        episodes=8,
        steps=200,
        far=0.65,
        aligned_far=0.5,
        near_steps=300,
        near=0.02,
        near_coverage=0.02,
        chase=100,
        chase_gap=0.004,
        contact_steps=100,
        before=2,
    )
    worlds = {
        w: {g: {"eligible": sample.copy()} for g in ("total", "curved", "wander")}
        for w in ("wind", "v1compat")
    }
    assert eligible(worlds)["selection"] == list(b.ARMS)
    for k, bad in dict(
        episodes=7, aligned_far=0.44, near=0.07, chase_gap=0, near_coverage=0.06, before=12
    ).items():
        worlds["wind"]["total"]["eligible"][k] = bad
        assert eligible(worlds)["selection"] == ["split"]
        worlds["wind"]["total"]["eligible"][k] = sample[k]


def test_holdout_and_no_panel_replacement():
    assert sum(map(len, PANELS.values())) == 18 and sorted(PANELS) == [
        1000,
        25000,
        47000,
        89600,
        96700,
    ]
    assert episode_numbers(settings()[0], "development", 1, 96700, 64) == list(
        range(1220196700, 1220196764)
    )


def test_trace_covers_early_epoch_stop_and_rejects_second_clip():
    from scripts.v3.bias3_verify import gradients

    q = torch.zeros(6, len(b.FIELDS))
    q[:2, :4] = torch.tensor([0.25, 11.0, 0.25, 0.5])
    q[2:, :4] = torch.tensor([1.0, 14.0, 0.5, 0.5])
    history = [{}] * 20
    for i, epochs in ((0, 1), (2, 2)):
        history.append(
            dict(
                epochs_run=epochs,
                **{"b3_" + k: v for k, v in zip(b.FIELDS[:4], q[i, :4].tolist(), strict=True)},
            )
        )
    assert gradients(q, history, {"minibatches": 2})["clipped"] == dict(core=4, bias=6)
    with pytest.raises(ValueError, match="exposures"):
        gradients(q[:5], history, {"minibatches": 2})
    q[2:, 2] = 0.4
    history[-1]["b3_core_post"] = 0.4
    with pytest.raises(ValueError, match="second clip"):
        gradients(q, history, {"minibatches": 2})


def test_warm_reference_restore_and_loss_are_student_only():
    trial = b.Training.__new__(b.Training)
    trial.reference = Reference()
    trial.device = torch.device("cpu")
    trial.initial = torch.full((3, 1), 0.24)
    saved = dict(
        central=trial.initial.clone(),
        weak=torch.ones(9, 3, dtype=torch.bool),
        trace=torch.empty(0, len(b.FIELDS)),
    )
    trial.restore(saved)
    trial.central[1, :] = 0.20
    trial.tail[:, 2] = False
    assert saved["weak"].all() and torch.equal(saved["central"], trial.initial)
    code = torch.zeros(1, 3, 298)
    code[..., 296] = 1
    g = torch.full((1, 3), 2)
    flags = torch.zeros_like(g, dtype=torch.bool)

    # Keep the reference's forward speed, with zero angular velocity.
    class Forward(Reference):
        def forward_code(self, *args):
            x = super().forward_code(*args)
            y = x.central_state
            return SimpleNamespace(
                central_state=y, dist=SimpleNamespace(mode=lambda: torch.cat((y, 0 * y), 1))
            )

    trial.reference = Forward()
    trial.observe(SimpleNamespace(terminated=flags, truncated=flags, code=code, speed_group=g))
    assert trial.select.tolist() == [[True, False, False]]
    rows = torch.tensor([2, 0, 1])
    speed = torch.full((1, 3), 0.19, requires_grad=True)
    trial.loss(speed, rows).backward()
    assert speed.grad.nonzero().tolist() == [[0, 1]]
    assert not trial.speed.requires_grad

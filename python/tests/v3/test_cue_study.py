"""Check the pre-encoder interventions and outcome-blind event selection."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.eval.runner import EPISODE_KEYS

from scripts.v3 import cue_study
from scripts.v3.cue_study import ARMS, START, STOP, alter, events, grid


def test_paired_fresh_grid():
    used = set()
    pilots = set()
    for seed in range(1, 6):
        for c in range(4):
            ids, names = grid(seed, c)
            assert ids[:16] == ids[16:] and names == ["occlusion"] * 16 + ["normal"] * 16
            assert not used.intersection(ids)
            used.update(ids)
            pilots.update(grid(seed, c, True)[0])
    assert len(used) == 320 and not used.intersection(pilots)


def test_only_raw_bilateral_values_change_and_puff_is_negative_control():
    n = 2
    obs = dict(
        odor=torch.tensor([[0.3, 0.6], [0.0, 0.0]]).repeat(len(ARMS), 1),
        wind=torch.tensor([[0.8, -0.2], [0.0, 0.0]]).repeat(len(ARMS), 1),
        valid=torch.ones(len(ARMS) * n, 4),
        vision=torch.rand(len(ARMS) * n, 2, 5),
    )
    before = {k: v.clone() for k, v in obs.items()}
    x = alter(obs, n)
    for k in before:
        assert torch.equal(before[k], obs[k])
    assert torch.equal(x["vision"], obs["vision"]) and torch.equal(x["valid"], obs["valid"])
    o = x["odor"].view(len(ARMS), n, 2)
    w = x["wind"].view(len(ARMS), n, 2)
    assert torch.equal(o[0], o[1]) and torch.equal(w[0], w[1])
    assert torch.equal(o[0], o[3]) and torch.equal(w[0], w[2])
    assert torch.equal(o[4], o[2]) and torch.equal(w[4], w[3])
    assert torch.equal(o[2, :, 0], o[0].mean(1)) and torch.equal(o[2, :, 0], o[2, :, 1])
    assert torch.equal(w[3, :, 0], w[0].mean(1)) and torch.equal(w[3, :, 0], w[3, :, 1])
    assert torch.equal(o[5], o[0] / 3) and not o[6].any()
    assert torch.equal(w[0], w[6]) and torch.equal(w[0], w[5])
    assert not w[:, 1].any() and not o[:, 1].any()
    with pytest.raises(ValueError):
        alter(obs, 3)


def test_events_do_not_depend_on_outcome_and_censor_at_first_end():
    d = np.full((1, 1200), 0.6)
    b = np.zeros_like(d)
    v = np.full_like(d, 0.03)
    v[:, 175:180] = -0.03
    d[:, 185:189] = 1.5
    d[:, 190:195] = 1.5
    b[:, 195:204] = np.pi / 2
    b[:, 204:207] = 0
    b[:, 207:211] = np.pi / 2
    live = np.arange(1200)[None, :] < 217
    y = events(dict(d=d, bearing=b, closing=v, live=live))
    assert [(e["kind"], e["t"], e["n"]) for e in y] == [
        ("approach", START, 20),
        ("retreat", 175, 20),
        ("distant", 190, 20),
        ("deviation", 195, 20),
        ("recovery", 211, 6),
    ]


@pytest.mark.parametrize("fault", [None, "live_sensor", "one_arm", "one_scenario"])
def test_early_reset_ignores_only_later_episodes_and_keeps_live_prefix_checks(monkeypatch, fault):
    """Run the actual episode runner, recorder and pairing logic on short synthetic episodes."""
    n = 4
    batch = n * len(ARMS)
    contract = SensorContractV2()
    lengths = torch.full((batch,), START + 6)
    lengths[::2] = 3
    if fault == "one_arm":
        lengths[1] = START  # A collision on action 159 is reported at observation 160.
    if fault == "one_scenario":
        lengths[1::n] = START

    class World:
        num_envs = batch
        device = torch.device("cpu")

        def reset(self, mask, seeds):
            self.seeds = seeds
            self.t = 0
            self.zero = torch.zeros(batch)
            self.inputs = dict(
                vision=torch.zeros(batch, 2, contract.n_ommatidia),
                wind=torch.zeros(batch, 2),
                valid=torch.ones(batch, 4),
            )
            return self.obs()

        def obs(self):
            odor = torch.zeros(batch, 2)
            # Reset episodes have different seeds even within a paired block.
            odor[:, 0] = torch.arange(batch) * (self.t >= lengths)
            if fault == "live_sensor" and self.t == 4:
                odor[1, 0] = 1
            return dict(self.inputs, odor=odor)

        def privileged(self):
            return dict(
                agent_pose=torch.zeros(batch, 3),
                target_pose=torch.tensor([[1.5, 0, 0]]).expand(batch, 3),
                target_velocity=torch.zeros(batch, 2),
                agent_velocity=torch.zeros(batch, 2),
            )

        def step(self, action):
            self.t += 1
            collision = self.t == lengths
            info = dict.fromkeys(EPISODE_KEYS, self.zero)
            info.update(
                episode_seed=self.seeds,
                episode_steps=lengths,
                episode_collision=collision,
                collision=collision,
                tracked=self.zero.bool(),
                contact_code=collision.int(),
                substep_time=self.zero + self.t * 0.05,
                distance_m=self.zero + 1.5,
                score_distance_m=self.zero.double() + 1.5,
                bearing_rad=self.zero,
                occluded=self.zero.bool(),
            )
            return SimpleNamespace(
                terminated=collision,
                truncated=self.zero.bool(),
                final_privileged=self.privileged(),
                info=info,
                obs=self.obs(),
            )

    policy = SimpleNamespace(
        contract=contract,
        encoder=SimpleNamespace(chemical_columns=slice(0, 2)),
        initial_sensory_state=lambda n, d: SimpleNamespace(odor_K=torch.zeros(n, 2, 2)),
        initial_central_state=lambda n, d: torch.zeros(n, 1),
        reset_sensory_state=lambda state, mask: state,
        sense=lambda obs, state: (obs["odor"], state),
        forward_code=lambda code, state: SimpleNamespace(
            central_state=state,
            aux=dict(dn_rates=torch.zeros(batch, 10)),
            dist=SimpleNamespace(mode=lambda: torch.zeros(batch, 2)),
        ),
    )
    monkeypatch.setattr(cue_study, "simulation", lambda *args: World())
    monkeypatch.setattr(cue_study, "decode", lambda p, x: torch.zeros(len(x), 2))
    circuit = SimpleNamespace(policy=policy, parent_digest="test")
    args = SimpleNamespace(smoke=True, device="cpu", revision="test")
    if fault:
        message = "survival differs" if fault == "one_scenario" else "sensor prefix mismatch"
        with pytest.raises(ValueError, match=message):
            cue_study.collect(circuit, 1, 0, args)
        return
    records, checks, traj, _ = cue_study.collect(circuit, 1, 0, args)
    assert checks["exposed_per_group"] == 2
    assert records[0]["steps"] == 3 and records[0]["outcome"] == "target"
    assert not records[0]["live_at_onset"] and not traj["odor"][0, 3:].any()
    assert [e["row"] for e in events(traj)] == [1, 3]


def test_late_events_do_not_mix_visible_and_occluded_intervals():
    shape = (1, 1200)
    d = np.full(shape, 1.0)
    b = np.zeros(shape)
    b[:, STOP - 5 : STOP] = 1.1
    live = np.ones(shape, bool)
    t = dict(d=d, bearing=b, closing=np.zeros(shape), live=live)
    assert events(t) == [dict(row=0, t=STOP - 5, kind="deviation", n=5)]
    b[:, STOP - 5] = np.pi / 4
    assert events(t) == []


def test_left_right_scoring_excludes_weak_odor_and_ties():
    from scripts.v3.cue_report import direction

    assert direction(0.1, -1, False) == "missing"
    assert direction(-0.1, -1, True, False) == "absent"
    assert direction(0.1, -1, True) == "opposite"
    assert direction(-0.1, -1, True) == "same"
    assert direction(0.0, 0.4, True) == "tie"


def test_paired_success_changes_preserve_the_same_net_total():
    from scripts.v3.cue_report import identities, summarize_arm

    rows = []
    for arm in ARMS:
        for j in range(4):
            ok = (j < 2) if arm in ("intact", "sham") else (j in (0, 2))
            rows.append(
                dict(
                    world="wind",
                    train_seed=1,
                    scenario="occlusion",
                    motion="curved",
                    episode_seed=j,
                    intervention=arm,
                    success=ok,
                    outcome="success" if ok else "too_far",
                    intervention_fraction=0.5,
                )
            )
    annotated = identities(rows)
    y = summarize_arm([r for r in annotated if r["intervention"] == "weak"])
    assert (y["gained"], y["lost"], y["success"], y["too_far"]) == (1, 1, 2, 2)
    with pytest.raises(ValueError):
        identities(rows + [rows[0]])


def test_report_rejects_missing_arms_even_if_counts_look_correct():
    from scripts.v3.cue_report import comparisons, identities

    records = [
        dict(
            world="wind",
            scenario="normal",
            episode_seed=123,
            train_seed=1,
            motion="curved",
            intervention=k,
            success=k != "weak",
            outcome="target" if k == "weak" else "success",
            intervention_fraction=0.5,
        )
        for k in ARMS
    ]
    rows = comparisons(identities(records))
    assert len(rows) == 3 * len(ARMS)
    assert all(r["lost"] == 1 for r in rows if r["arm"] == "weak")
    records[-1]["intervention"] = records[-2]["intervention"]
    with pytest.raises(ValueError):
        identities(records)


def test_geometry_pairing_prefers_distance_then_angle_and_excludes_missing_inputs():
    from scripts.v3.cue_report import geometry_pairs

    d = np.ones((1, 270))
    angle = np.zeros_like(d)
    closing = np.zeros_like(d)
    live = np.arange(270)[None] < 260
    valid = np.ones((1, 270, 4))
    d[0, [170, 180, 200, 220, 240, 250, 260]] = [0.52, 1.5, 0.54, 0.53, 0.53, 0.52, 0.52]
    angle[0, 220] = np.deg2rad(4.0)
    closing[0, 170] = 0.04
    closing[0, 200:] = -0.08
    valid[0, 248, 2] = 0
    data = dict(d=d, bearing=angle, closing=closing, live=live, valid=valid)
    assert list(geometry_pairs(data, 0)) == [("distance", 170, 180), ("motion", 170, 240)]
    angle[0, 200:] = np.deg2rad(16)
    assert list(geometry_pairs(data, 0)) == [("distance", 170, 180)]
    live[:] = False
    assert not list(geometry_pairs(data, 0))

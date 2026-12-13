from pathlib import Path

import pytest
import torch
import yaml
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.world.v1compat import V1CompatWorld
from flytrack_v3.actor import SpeedHead, TransferActor, symmetric_features, temporal_features
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.diagnostics import DiagnosticWorld, Recorder, contact_code, kinematics, phase
from flytrack_v3.train import fit, load_head, sha256, speed_targets

ROOT = Path(__file__).resolve().parents[3]


def test_protocol_preserves_task_and_disjoint_seeds():
    cfg = yaml.safe_load((ROOT / "configs/v3/evaluation_protocol.yaml").read_text())
    parent = ROOT / cfg["parent"]
    assert sha256(parent) == cfg["parent_sha256"]
    v2 = yaml.safe_load(parent.read_text())
    for field in ("success_rule", "worlds", "episode_seconds"):
        assert cfg[field] == v2[field]
    ranges = cfg["episode_seeds"]
    seeds = [
        v + s * ranges["stride"]
        for k, v in ranges.items()
        if k != "stride"
        for s in cfg["train_seeds"]
    ]
    assert max(seeds) + ranges["stride"] < v2["episode_seeds"]["pilot_held_out"]["base"]
    assert (
        min(b - a for a, b in zip(sorted(seeds)[:-1], sorted(seeds)[1:], strict=True))
        >= ranges["stride"]
    )


def test_contact_codes_and_boundaries():
    xy = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.9, 0.0], [-1.9, 0.0], [1.8, 0.0]], dtype=torch.float64
    )
    target = torch.tensor(
        [[1.0, 0.0], [0.3, 0.0], [0.0, 0.0], [-1.8, 0.0], [0.0, 0.0]], dtype=torch.float64
    )
    assert contact_code(xy, target, -2, 2, 0.2, 0.1).tolist() == [0, 1, 2, 3, 0]
    assert [phase(t) for t in [7.9999, 8.0, 37.9999, 38.0]] == [
        "before",
        "during",
        "during",
        "after",
    ]


def test_sensor_and_physics_identical_through_first_contact_and_reset():
    contract = SensorContractV2.from_json(ROOT / "configs/v2/sensor_contract.json")
    pair = [
        cls(contract, 3, "normal", {"episode_seconds": 1}, graph=False)
        for cls in (V1CompatWorld, DiagnosticWorld)
    ]
    for world in pair:
        world.reset(episode_seeds=torch.arange(3) + 200)
        state = world._state
        state["pose"][0, :2] = state["target"][0, :2]
        state["pose"][1, 0] = world._hi[0] - world.agent_radius + 0.01
    for step in range(21):
        result, observed = [world.step(torch.zeros(3, 2)) for world in pair]
        if step == 0:
            assert observed.info["contact_code"].tolist() == [1, 2, 0]
            assert (observed.info["substep_time"][:2] < contract.control_dt).all()
            assert observed.terminated.tolist() == [True, True, False]
            assert (pair[1].privileged()["time_s"][:2] == 0).all()
        for key in result._fields:
            a, b = getattr(result, key), getattr(observed, key)
            if key == "info":
                b = {k: b[k] for k in a}
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


def test_recorder_counts_only_live_rows_and_padding():
    recorder = Recorder.__new__(Recorder)
    recorder.trace = [
        {
            "tracked": torch.tensor([True]),
            "end": torch.tensor([i in (161, 163)]),
            "collision": torch.tensor([i == 161]),
            "contact": torch.tensor([int(i == 161)]),
            "time": torch.tensor([i / 20]),
        }
        for i in range(1, 165)
    ]
    rows = [{"scenario": "occlusion", "steps": 161, "tracking_fraction": 1.0, "collision": True}]
    trace = recorder.finish(rows)
    assert rows[0]["fixed_window_tracking"] == 2 / 600
    assert rows[0]["contact_phase"] == "during"
    assert int(trace["tracked"].sum()) == 161
    assert int(trace["live"].sum()) == 161


def test_radial_velocity_sign_and_label_direction():
    truth = {
        "agent_pose": torch.zeros(3, 3),
        "agent_velocity": torch.tensor([[0.2, 0.0]] * 3),
        "target_pose": torch.tensor([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        "target_velocity": torch.tensor([[-0.2, 0.0], [0.2, 0.0], [0.3, 0.0]]),
    }
    d, b, c, _ = kinematics(truth)
    torch.testing.assert_close(c, torch.tensor([0.4, 0.0, -0.1]))
    y, _ = speed_targets(torch.zeros(3, 24), d, b, c)
    assert y[0] < y[1] == 0.25 < y[2]


def test_temporal_reset_symmetry_and_privileged_rejection():
    raw = torch.arange(12.0).reshape(2, 6)
    latent = torch.tensor([[0.2, 0.4], [0.6, -0.1]])
    current = symmetric_features(raw, latent)
    flipped = symmetric_features(
        raw.view(2, 3, 2).flip(2).reshape(2, 6), latent * torch.tensor([1.0, -1.0])
    )
    assert torch.equal(current, flipped)
    history = [torch.zeros_like(current)] * 2
    x, _ = temporal_features(current, history, torch.tensor([True, False]))
    assert (x[0, 8:] == 0).all() and x[1, 8:].abs().sum() > 0
    assert torch.equal(SpeedHead()(x), latent[:, 0])
    with pytest.raises(ValueError, match="contracted"):
        TransferActor(None).act({"agent_pose": torch.ones(2, 3)}, None)


@pytest.mark.parametrize(
    "mode,indices", [("instant", list(range(8, 24))), ("without_dng100", [2, 5, 10, 13, 18, 21])]
)
def test_ablation_masks_history_too(mode, indices):
    model = SpeedHead(mode)
    torch.nn.init.ones_(model.net[-1].weight)
    x = torch.randn(4, 24)
    old = model(x)
    x[:, indices] += 3
    assert torch.equal(old, model(x))


def test_withdrawn_pilot_rejects_training_resume_and_loading(tmp_path):
    gen = torch.Generator().manual_seed(17)
    data = (torch.randn(40, 24, generator=gen), torch.rand(40, generator=gen) / 2, torch.ones(40))
    settings = {"backbone": "x", "hashes": ["a"], "batch": 12}
    run = tmp_path / "pilot"
    for resume in (False, True):
        with pytest.raises(RuntimeError, match="R1.*withdrawn"):
            fit(data, run, epochs=4, resume=resume, **settings)
    with pytest.raises(RuntimeError, match="R1.*withdrawn"):
        fit(data, run, epochs=5, resume=True, seed=999, **settings)
    for backbone in ("x", "wrong"):
        with pytest.raises(RuntimeError, match="R1.*withdrawn"):
            load_head(run, backbone)
    assert not run.exists()


def test_atomic_state_readback_rejects_corruption(tmp_path, monkeypatch):
    from flytrack_v3 import train

    path = tmp_path / "state.pt"
    content = {"sample": torch.arange(4)}
    digest = train.save_state(path, content)
    assert sha256(path) == digest
    assert not path.with_suffix(".partial").exists()
    torch.testing.assert_close(torch.load(path, weights_only=True), content)
    monkeypatch.setattr(train, "sha256", lambda p: "changed" if p == path else sha256(p))
    with pytest.raises(OSError, match="readback"):
        train.save_state(path, content)


def test_cpu_inference_csr_is_opt_in_and_preserves_autograd():
    a = torch.tensor([[0.0, 1.0], [0.5, 0.0]]).to_sparse_csr()
    b = torch.ones(2, 3, requires_grad=True)
    with ScipyInference():
        out = torch.sparse.mm(a, b)
        out.sum().backward()
        with torch.no_grad():
            assert torch.equal(torch.sparse.mm(a, b), out)
    assert b.grad is not None

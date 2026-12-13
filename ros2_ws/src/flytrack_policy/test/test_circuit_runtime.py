"""CPU watchdog tests with an observable two-part recurrent policy state."""

import numpy as np
import pytest
import torch
from flytrack_core.contracts import SensorContract
from flytrack_policy.runtime import PolicyRuntime


class Probe:
    def __init__(self):
        self.calls = []
        self.fail = False

    def initial_state(self, batch, device):
        return (torch.zeros(batch, 1, device=device), torch.zeros(batch, 2, device=device))

    def __call__(self, obs, state):
        self.calls.append(obs)
        sensory, voltage = state
        voltage = voltage + (float("nan") if self.fail else 1)
        return torch.tensor([[0.5, 1.0]]), (sensory + 1, voltage), torch.ones(1, 2)


def arm(runtime):
    eye = np.ones(runtime.contract.n_ommatidia)
    runtime.update_vision(0, eye, 1.0)
    action, activity, valid = runtime.tick(1.0)
    assert valid[0] and not runtime.armed and not action.any() and activity is None
    assert not runtime.policy.calls
    runtime.update_vision(1, eye, 1.01)
    runtime.update_odor(np.ones(2), 1.01)
    if runtime.wind_enabled:
        runtime.update_wind(np.ones(2), 1.01)
    for t in (1.05, 1.1):
        action, activity, valid = runtime.tick(t)
        assert valid.all() and runtime.armed and activity is not None
    assert action[0] > runtime.contract.linear_accel_max * runtime.contract.control_dt


@pytest.mark.parametrize("wind", [False, True])
def test_circuit_advances_once_per_lost_tick_and_stops_immediately(wind):
    runtime = PolicyRuntime(Probe(), SensorContract(), wind=wind, artifact_spec="v3")
    arm(runtime)
    for calls, t in enumerate((1.5, 1.55), start=3):
        command, activity, valid = runtime.tick(t)
        assert not command.any() and not valid.any() and runtime.armed
        assert runtime.last_inference_latency_ms is not None and activity is not None
        assert len(runtime.policy.calls) == calls
        assert all(not value.any() for value in runtime.policy.calls[-1].values())
        assert all((value == calls).all() for value in runtime.state)

    runtime.update_odor(np.ones(2), 1.56)
    command, _, valid = runtime.tick(1.6)
    assert valid.sum() == 1
    assert command[0] == pytest.approx(
        runtime.contract.linear_accel_max * runtime.contract.control_dt
    )
    assert (runtime.state[1] == 5).all()
    # A clock reset disarms, even after a complete sensor loss.
    action, activity, valid = runtime.tick(0.2)
    assert not action.any() and not valid.any() and activity is None and not runtime.armed
    assert not runtime.state[1].any() and len(runtime.policy.calls) == 5


@pytest.mark.parametrize("spec", ["v1", "v2"])
def test_legacy_policy_still_skips_inference_on_total_loss(spec):
    runtime = PolicyRuntime(Probe(), SensorContract(), artifact_spec=spec)
    arm(runtime)
    command, activity, valid = runtime.tick(1.5)
    assert not command.any() and not valid.any() and activity is None
    assert (runtime.state[1] == 2).all() and len(runtime.policy.calls) == 2
    assert runtime.last_inference_latency_ms is None


def test_nonfinite_voltage_on_a_missing_tick_resets_the_circuit():
    runtime = PolicyRuntime(Probe(), SensorContract(), artifact_spec="v3")
    arm(runtime)
    runtime.policy.fail = True
    command, activity, valid = runtime.tick(1.5)
    assert not command.any() and activity is None and not valid.any()
    assert not runtime.armed and not runtime.state[1].any() and not runtime.history

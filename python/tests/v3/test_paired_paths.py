"""Tests with an independently integrated target and no simulator."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.v3.paired_paths import DT, STAT, analyse


def trace(v0, v1, w0, w1, distance=2.8, until=30):
    actions = np.zeros((2, 1, until, 4))
    steps = np.arange(until)
    time = steps * DT
    for i, (v, w) in enumerate([(v0, w0), (v1, w1)]):
        if w == 0:
            travel = v * time
        else:
            travel = (v / w) * (np.sin(w * time) + 1j * (1 - np.cos(w * time)))
        delta = distance - travel
        actions[i, 0, :, 0] = abs(delta)
        actions[i, 0, :, 1] = np.angle(delta * np.exp(-1j * w * time))
        actions[i, 0, :, 2:] = [v, w]
    return actions


def data(c, key="primary"):
    return dict(zip(STAT, analyse(c)[key][0], strict=True))


@pytest.mark.parametrize("before,after", [(0.2, 0.1), (0.15, 0.32), (0.33, 0.05), (0.1, 0.1)])
def test_speed(before, after):
    y = data(trace(before, after, 0.0, 0.0))
    area = DT**2 * (before - after) * sum(range(30))
    assert y["increase"] == pytest.approx(area, abs=1.0e-10)
    for key in ["speed", "speed_original", "speed_alternative", "speed_pre"]:
        assert y[key] == pytest.approx(area, abs=1.0e-10)
    assert abs(y["heading"]) < 1.0e-10


@pytest.mark.parametrize("left,right", [(0.7, -0.7), (0.1, 1.45), (0.0, -0.64), (1.5, -0.5)])
def test_constant_velocity(left, right):
    x = trace(0.26, 0.26, left, right, until=1200)
    y = data(x)
    assert abs(y["speed"]) < 1.0e-10
    assert abs(y["reconstruction"]) < 1.0e-8
    assert y["increase"] == pytest.approx(y["heading"], abs=1.0e-8)
    assert y["heading"] == pytest.approx(
        y["turn_pre"] + y["turn_hide"] + y["turn_return"], abs=1.0e-8
    )
    p = data(x, "through760")
    assert p["turn_return"] == p["speed_return"] == 0.0


@pytest.mark.parametrize("n", [1, 2, 17, 100, 160, 161, 162, 760, 761, 762, 1200])
def test_truncation(n):
    x = trace(0.15, 0.20, 0.4, -0.88, until=1200)
    x[0, :, n:] = 0.0
    a = analyse(x)
    assert a["length"].tolist() == [n - 1]
    if n == 1:
        assert not a["primary"].any()
    else:
        assert np.allclose(a["primary"], analyse(x[:, :, :n])["primary"], atol=1.0e-10)
    if n <= 761:
        assert np.allclose(a["primary"], a["through760"])
    if n <= 161:
        prior = dict(zip(STAT, a["primary"][0], strict=True))
        assert prior["speed_hide"] == prior["turn_hide"] == 0.0


def test_swap_reference_at_multiple_crossings():
    x = trace(0.25, 0.32, 0.45, -0.13, 1.96, until=1200)
    a, b = data(x), data(x[::-1])
    assert abs(a["increase"]) > 0.05
    assert a["old"] == pytest.approx(b["new"])
    for key in STAT[2:12]:
        assert a[key] == pytest.approx(-b[key], abs=1.0e-10)
    assert a["speed_original"] == pytest.approx(-b["speed_alternative"])
    assert a["speed"] == pytest.approx(0.5 * (a["speed_original"] + a["speed_alternative"]))


def test_late_omega_cannot_change_initial_attribution():
    a = trace(0.22, 0.22, 0.0, 0.0, distance=11.0, until=1200)
    b = trace(0.22, 0.22, 0.0, 0.6, 11.0 - 0.22 * DT * 760, until=440)
    a[:, :, 760:] = b
    assert not data(a, "through760")["increase"]
    z = data(a)
    assert z["turn_pre"] == z["turn_hide"] == 0.0
    assert abs(z["turn_return"]) > 0.0


@pytest.mark.parametrize(
    "key,val", [(0, -1.0), (0, 0.0), (1, 5.0), (2, -1.0), (2, 0.51), (3, 1.51), (3, np.nan)]
)
def test_corrupt(key, val):
    x = trace(0.22, 0.24, 0.45, -0.45)
    x[1, 0, 6, key] = val
    with pytest.raises(ValueError):
        analyse(x)


def test_reject_wrong_path():
    x = trace(0.23, 0.24, 0.15, -0.47)
    x[1, 0, 18, 0] += 0.00025
    with pytest.raises(ValueError, match="target path"):
        analyse(x)


@pytest.mark.parametrize(
    "value", [np.zeros((2, 0, 5, 4)), np.zeros((3, 4, 5, 4)), np.empty(0), None]
)
def test_shape(value):
    with pytest.raises(ValueError):
        analyse(value)

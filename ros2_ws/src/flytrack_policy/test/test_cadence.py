from types import SimpleNamespace

import pytest
from flytrack_policy.cadence import MS, SampleBarrier


def build(wait=20, vision=30):
    contract = SimpleNamespace(control_dt=0.05, vision_hz=vision, odor_hz=50)
    return SampleBarrier(wait, contract)


def test_one_job_per_slot_including_clock_overrun():
    barrier = build()
    assert not barrier.ready(0, [0.0] * 4)
    assert not barrier.ready(50 * MS, [0.0, 0.033, 0.040, 0.040])
    assert not barrier.ready(50 * MS, [0.034, 0.034, 0.040, 0.060])
    assert barrier.ready(50 * MS, [0.034, 0.034, 0.040, 0.040])
    assert not barrier.ready(60 * MS, [0.034, 0.034, 0.060, 0.060])
    # No catch-up burst when callbacks resume after a long delay.
    assert barrier.ready(230 * MS, [0.200] * 4)
    assert not barrier.ready(230 * MS, [0.200] * 4)
    assert barrier.ready(250 * MS, [0.234, 0.234, 0.240, 0.240])


def test_bounded_wait_does_not_change_stamps_or_hide_missing_channels():
    barrier = build()
    stamps = [0.067, 0.067, float("nan")]
    before = list(stamps)
    assert not barrier.ready(100 * MS, stamps)
    assert not barrier.ready(119 * MS, stamps)
    assert barrier.ready(120 * MS, stamps)
    assert stamps == before
    assert not barrier.ready(130 * MS, stamps)
    assert not barrier.ready(150 * MS, [0.134, 0.134, 0.120])
    assert barrier.ready(160 * MS, [0.134, 0.134, 0.140])
    barrier.reset(200 * MS)
    assert not barrier.ready(220 * MS, stamps)
    assert barrier.ready(270 * MS, stamps)
    barrier.reset(0)
    assert barrier.ready(50 * MS, [0.034, 0.034, 0.040])


def test_configuration_and_nominal_cadence():
    with pytest.raises(ValueError):
        build(50)
    with pytest.raises(ValueError):
        build(vision=20)
    barrier = build()
    commands = []
    for i in range(1, 1001):
        stamps = [(i * hz // 1000) / hz for hz in (30, 30, 50, 50)]
        if barrier.ready(i * MS, stamps):
            commands.append(i)
    assert commands == list(range(50, 1001, 50))

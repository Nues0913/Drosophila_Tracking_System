"""Offline controls for the optional A-3 factorial replay."""

from collections import namedtuple

import numpy as np
import pytest
import torch

from scripts.v3 import motion_replay as m


def test_replay_rejects_any_channel_outside_tolerance():
    valid = dict(speed=0, turn=m.EPS, dn=0, receptors=0)
    m.guard(valid)
    for key in valid:
        for value in (np.nextafter(m.EPS, np.inf), np.nan, -0.1):
            with pytest.raises(ValueError, match="tolerance"):
                m.guard({**valid, key: value})
    with pytest.raises(ValueError, match="tolerance"):
        m.guard({"speed": 0})


def test_effects_reconstruct_main_terms_and_split_interactions():
    u, v, w = np.indices((2, 2, 2), dtype=float)
    y = 3 * u - 4 * v + 2 * w + 6 * u * v + 9 * u * v * w
    values = np.stack((y, -y), -1)
    signed, absolute = m.cube_parts(values)
    np.testing.assert_allclose(signed[:, 0], [9, 2, 5])
    np.testing.assert_allclose(signed[:, 1], -signed[:, 0])
    np.testing.assert_allclose(absolute[:, 0], [8.25, 5.25, 4.25])
    assert np.allclose(absolute[:, 0], absolute[:, 1])
    with pytest.raises(ValueError, match="incomplete"):
        m.cube_parts(values[:1])


def test_factorial_replay_keeps_tails_and_swaps_only_matched_histories(monkeypatch):
    n = m.N
    s = namedtuple("Sensory", ["frontend", "odor_K"])
    side = torch.arange(2.0).repeat_interleave(n).reshape(-1, 1)
    state = s(torch.zeros(4, 4 * n), side * 10)
    v = side * 100
    frame = (torch.zeros_like(side), side, torch.zeros_like(side), torch.ones_like(side))

    def feed(p, data, sense):
        return data[1] + sense.odor_K, sense

    def advance(p, op, code, voltage):
        num = code + voltage
        return num.expand(-1, 2), num, num.expand(-1, 10)

    monkeypatch.setattr(m, "feed", feed)
    monkeypatch.setattr(m, "advance", advance)
    ref = dict(
        command=(side * 111).view(-1, 1, 1).expand(-1, 1, 2),
        dn=(side * 111).view(-1, 1, 1).expand(-1, 1, 10),
    )
    cmd, dn = m.exchange(None, [frame], (state, v), ref, 1)
    for i, j, k in np.ndindex(2, 2, 2):
        np.testing.assert_array_equal(cmd[i, j, k], i * 100 + j * 10 + k)
        np.testing.assert_array_equal(dn[i, j, k], i * 100 + j * 10 + k)
    bad = {**ref, "command": ref["command"] + 0.01}
    with pytest.raises(ValueError, match="restoration"):
        m.exchange(None, [frame], (state, v), bad, 1)
    state.frontend[0, 0] = 1
    with pytest.raises(ValueError, match="unmatched fork"):
        m.exchange(None, [frame], (state, v), ref, 1)


def test_duplicate_or_unregistered_cuda_tests_do_not_qualify(tmp_path):
    xml = tmp_path / "cuda.xml"
    for names in (["fake"] * 9, [str(i) for i in range(9)]):
        xml.write_text(
            "<testsuite>" + "".join(f'<testcase name="{k}"/>' for k in names) + "</testsuite>"
        )
        with pytest.raises(ValueError, match="nine"):
            m.cuda_gate(xml)


def test_unverified_packet_stops_before_device_access(tmp_path):
    fake = tmp_path / "fake.zip"
    fake.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="unverified replay"):
        m.run(fake, tmp_path / "out", None, tmp_path / "cuda.xml", False)
    assert not (tmp_path / "out").exists()

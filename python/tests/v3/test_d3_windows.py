"""Window ownership, terminal masks and the actual direct-supervision sample budget."""

from types import SimpleNamespace

import pytest
import torch

from scripts.v3.circuit_fit import refresh_starts
from scripts.v3.circuit_windows import D3, overlap_windows, window_plan


def manifest(lengths, world="wind", offset=11000):
    return dict(
        episode_lengths=lengths,
        samples=sum(lengths),
        episodes=list(range(len(lengths))),
        chunk=80,
        steps=1200,
        world=world,
        offset=offset,
    )


def storage(lengths):
    # Simulate raw chunks from both worlds, including padding after a terminal.
    b, r = torch.where(torch.arange(15)[:, None] * 80 < torch.tensor(lengths))
    t = b[:, None] * 80 + torch.arange(80)
    live = t < torch.tensor(lengths)[r, None]
    code = (t + 1 + 2000 * r[:, None]).double().unsqueeze(2)
    return dict(
        row=r,
        block=b,
        live=live,
        world=r % 2,
        code=code,
        initial=torch.full((len(r), 1), -1.0, dtype=torch.float64),
        teacher=torch.cat((code, -code), 2),
        reference=code * 3,
        occluded=(t >= 160) & (t < 760),
        case=live.to(torch.uint8),
    )


def test_direct_losses_tile_every_surviving_step_after_initial_burn():
    lengths = [1200, 16, 17, 80, 81, 160, 161, 175, 176, 760, 761, 1199]
    raw = storage(lengths)
    sources = [
        manifest([length], "wind" if i % 2 == 0 else "v1compat") for i, length in enumerate(lengths)
    ]
    data, order, receipt = overlap_windows(raw, sources, 6201)
    assert order.shape == (96, 64)
    assert receipt["direct_steps"] == sum(max(0, n - 16) for n in lengths)
    assert receipt["direct_steps"] == receipt["sampled_direct_steps"]
    assert data["initial"].eq(0).all()
    assert torch.equal(data["world"], data["row"] % 2)
    for row, n in enumerate(lengths):
        ids = data["row"] == row
        mask = data["live"][ids, 16:]
        assert torch.equal(
            data["code"][ids, 16:, 0][mask].long(), torch.arange(16, max(n, 16)) + 1 + row * 2000
        )
    assert not data["code"][~data["live"]].any()
    assert torch.equal(data["reference"], 3 * data["code"])
    assert torch.equal(data["teacher"][..., 1], -data["code"][..., 0])
    assert (data["block"] * 64 % 16 == 0).all()
    assert data["live"][(data["row"] == 0) & (data["block"] == 18)].sum() == 48
    for tick in (160, 760):
        covered = (data["block"] * 64 + 16 <= tick) & (data["block"] * 64 + 80 > tick)
        first = covered.nonzero()[0, 0]
        at = tick - int(data["block"][first]) * 64
        assert at >= 16
        assert data["occluded"][first, at : at + 16].tolist() == [tick == 160] * 16


def test_rebuilt_start_advances_by_stride_and_reconstructs_history():
    lengths = [1200, 163]
    data, _, _ = overlap_windows(storage(lengths), [manifest(lengths)], 6201)

    class Accumulator:
        log_std = torch.zeros(2)

        def refresh_rest_state(self, full):
            assert full

        def initial_central_state(self, n, device):
            return torch.full((n, 1), 7.0, dtype=torch.float64, device=device)

        def forward_code(self, signal, state):
            return SimpleNamespace(central_state=state + signal)

    refresh_starts(Accumulator(), data, stride=D3["stride"])
    for i, (row, b) in enumerate(zip(data["row"], data["block"], strict=True)):
        n = int(b) * 64
        assert data["initial"][i, 0] == 7 + 2000 * row * n + n * (n + 1) // 2


def test_transition_windows_are_actually_drawn_even_when_budget_is_smaller_than_pool():
    groups = [
        manifest([1200] * 80, w, 11000 + i * 1000) for i in range(4) for w in ("wind", "v1compat")
    ]
    row, block, order, info = window_plan(groups, 6201)
    assert len(row) == 19 * 640 > order.numel()
    assert order.unique().numel() == order.numel() == 6144
    for b in (2, 11):
        assert row[order][block[order] == b].sort().values.tolist() == list(range(640))
    assert all(
        q == dict(live=1280, scheduled=1280)
        for item in info["coverage"]
        for q in item["events"].values()
    )
    # The checkpoint boundary indexes into a fixed plan, independent of global RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.manual_seed(728)
        _, _, resumed, same = window_plan(groups, 6201)
    assert torch.equal(order[48:], resumed[48:]) and info == same
    assert window_plan(groups, 6202)[-1]["sha256"] != info["sha256"]


@pytest.mark.parametrize("change", ["terminal", "duplicate", "gap", "short", "metadata"])
def test_no_crossover_between_episodes(change):
    raw = storage([1200, 200])
    m = manifest([1200, 200])
    if change == "terminal":
        raw["live"][0, 21] = False
    elif change == "duplicate":
        raw["block"][2] = 0
    elif change == "gap":
        raw = {k: torch.cat((x[:2], x[3:])) for k, x in raw.items()}
    elif change == "short":
        raw["teacher"] = raw["teacher"][:, :79]
    elif change == "metadata":
        m["episode_lengths"] = [1200, 201]
    with pytest.raises(ValueError):
        overlap_windows(raw, [m], 6201)

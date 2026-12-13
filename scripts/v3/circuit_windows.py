"""Training-only window layout. No extra actor inputs or persistent neural state."""

import hashlib

import torch

from scripts.v3.circuit_world import settings

D3 = dict(
    version="d3-overlap-v1",
    length=80,
    burn=16,
    stride=64,
    transitions=[160, 760],
    updates=96,
    batch=64,
    sampler="transition-first-permutation",
)


def episode_lengths(manifests):
    lengths = []
    for m in manifests:
        values = m.get("episode_lengths")
        if (
            not isinstance(values, list)
            or len(values) != len(m["episodes"])
            or any(type(x) is not int or not 1 <= x <= 1200 for x in values)
            or sum(values) != m["samples"]
            or (m["chunk"], m["steps"]) != (80, 1200)
        ):
            raise ValueError("missing or invalid first-episode lengths")
        lengths.extend(values)
    if not lengths:
        raise ValueError("empty D3 history")
    return torch.tensor(lengths, dtype=torch.long)


def window_plan(manifests, seed):
    """Regenerate the exact CPU sampling plan for the student and the gate."""
    if settings()[0].get("stage1_windows") != D3:
        raise ValueError("unexpected D3 window registration")
    lengths = episode_lengths(manifests)
    starts = torch.arange(0, 1200, D3["stride"])
    row, block = (starts[None, :] + D3["burn"] < lengths[:, None]).nonzero(as_tuple=True)
    start = starts[block]
    stop = torch.minimum(start + D3["length"], lengths[row])
    first = start + D3["burn"]
    if not len(row) or (stop - first).sum() != (lengths - D3["burn"]).clamp_min(0).sum():
        raise ValueError("lost or duplicate supervision")
    required = torch.zeros_like(row, dtype=torch.bool)
    for tick in D3["transitions"]:
        required |= (first <= tick) & (stop > tick)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    budget = D3["batch"] * D3["updates"]
    must = required.nonzero().flatten()
    if len(must) > budget:
        raise ValueError("transition coverage exceeds training budget")
    pool = (~required).nonzero().flatten()
    take = min(len(pool), budget - len(must))
    rest = pool[torch.randperm(len(pool), generator=rng)[:take]]
    order = torch.cat((must, rest))
    order = order[torch.randperm(len(order), generator=rng)]
    if len(order) < budget:
        repeats = (budget - len(order) + len(row) - 1) // len(row)
        extra = [torch.randperm(len(row), generator=rng) for _ in range(repeats)]
        order = torch.cat([order, *extra])[:budget]
    seen = torch.bincount(order, minlength=len(row)) > 0
    if not seen[required].all():
        raise ValueError("unsampled transition")
    # Count unique live steps, not repeated updates. Report each original source.
    coverage = []
    offset = 0
    for m in manifests:
        end = offset + len(m["episodes"])
        chosen = seen & (row >= offset) & (row < end)
        events = {}
        for tick in D3["transitions"]:
            expected = int((lengths[offset:end] - tick).clamp(0, 16).sum())
            overlap = (stop.clamp(max=tick + 16) - first.clamp(min=tick)).clamp_min(0)
            actual = int(overlap[chosen].sum())
            if actual != expected:
                raise ValueError("transition supervision gap")
            events[str(tick)] = dict(live=expected, scheduled=actual)
        coverage.append(dict(world=m["world"], offset=m["offset"], events=events))
        offset = end
    digest = hashlib.sha256()
    for tensor in (lengths, row, block, order):
        digest.update(tensor.contiguous().numpy().astype("<i8").tobytes())
    receipt = dict(
        specification=D3,
        windows=len(row),
        sampled_windows=int(seen.sum()),
        direct_steps=int((stop - first).sum()),
        sampled_direct_steps=int((stop - first)[seen].sum()),
        coverage=coverage,
        sha256=digest.hexdigest(),
    )
    return row, block, order.view(D3["updates"], D3["batch"]), receipt


def overlap_windows(data, manifests, seed):
    """Gather each time field by (original episode, time), zeroing the dead tail."""
    lengths = episode_lengths(manifests)
    row, block, order, receipt = window_plan(manifests, seed)
    src = data["row"]
    device = src.device
    row, block, lengths = (v.to(device) for v in (row, block, lengths))
    chunk = D3["length"]
    count = 1200 // chunk
    b = data["block"]
    live = data["live"]
    if (
        live.shape != (len(src), chunk)
        or live.dtype != torch.bool
        or src.min() < 0
        or src.max() >= len(lengths)
        or b.min() < 0
        or b.max() >= count
        or (src * count + b).unique().numel() != len(src)
    ):
        raise ValueError("invalid or duplicate storage block")
    if not torch.equal(
        live, b[:, None] * chunk + torch.arange(chunk, device=device) < lengths[src, None]
    ):
        raise ValueError("history crosses a terminal or length mismatch")
    lookup = src.new_full((len(lengths), count + 1), -1)
    lookup[src, b] = torch.arange(len(src), device=device)
    t = block[:, None] * D3["stride"] + torch.arange(chunk, device=device)
    index = lookup[row[:, None], t // chunk]
    valid = t < lengths[row, None]
    if (index[valid] < 0).any():
        raise ValueError("missing live storage block")
    initial = data["initial"]
    result = dict(
        row=row,
        block=block,
        world=data["world"][index[:, 0]],
        initial=initial.new_zeros((len(row), *initial.shape[1:])),
    )
    index = index.clamp_min(0)
    column = t % chunk
    for name, x in data.items():
        if name in result:
            continue
        if x.shape[:2] != live.shape:
            raise ValueError("unaligned training signal")
        field = x[index, column]
        field[~valid] = 0
        result[name] = field
    if not torch.equal(result["live"], valid):
        raise ValueError("wrong D3 live mask")
    return result, order.to(device), receipt

"""Reconstruct trajectories from the current biological circuit, without target information."""

import torch


@torch.no_grad()
def reference(p, data, *, diagnostics=False):
    """Rebuild trajectories without advancing past a previous episode boundary.

    The first axis of returned tensors follows the input's row order. Only
    live steps are meaningful. These outputs are training targets, never inputs.
    """
    p.refresh_rest_state(full=True)
    n = int(data["row"].max()) + 1
    full = p.initial_central_state(n, p.log_std.device)
    active = torch.ones(n, dtype=torch.bool, device=full.device)
    length = data["code"].shape[1]
    result = {"mean": full.new_empty((len(data["row"]), length, 2))}
    if diagnostics:
        result["dn"] = full.new_empty((len(data["row"]), length, 10))
    peak = []
    for b in range(int(data["block"].max()) + 1):
        ids = (data["block"] == b).nonzero().flatten()
        rows = data["row"][ids]
        if (
            not len(ids)
            or len(rows.unique()) != len(rows)
            or not active[rows].all()
            or not data["live"][ids, 0].all()
        ):
            raise ValueError("invalid reference trajectory")
        state = full[rows]
        means, rates = [], []
        for signal in data["code"][ids].unbind(1):
            step = p.forward_code(signal, state)
            state = step.central_state
            means.append(step.dist.mean)
            if diagnostics:
                rates.append(step.aux["dn_rates"])
            peak.append(state.abs().amax())
        result["mean"][ids] = torch.stack(means, 1)
        if diagnostics:
            result["dn"][ids] = torch.stack(rates, 1)
        full[rows] = state
        active.fill_(False)
        active[rows] = data["live"][ids, -1]
    maximum = torch.stack(peak).amax()
    if not maximum.isfinite() or any(not x.isfinite().all() for x in result.values()):
        raise ValueError("nonfinite reference replay")
    return result, float(maximum)

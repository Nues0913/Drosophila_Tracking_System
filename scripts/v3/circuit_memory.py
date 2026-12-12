"""Memory test by transplanting a real pre-occlusion membrane state.

The recipient's entire subsequent encoder stream is held fixed. Donors
are chosen within world and target motion, without inspecting performance.
A neutral-input arm allows a 64 s comparison without episode censoring.
"""

import argparse
import time
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, load_circuit
from flytrack_v3.deterministic import MatchedInference

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import training_set
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV

STEPS = (1, 5, 10, 20, 40, 80, 160, 320, 480, 599, 600, 800, 1000, 1280)


def histories(data, inputs):
    if len(inputs) != 2 or {m["world"] for m in inputs} != {"v1compat", "wind"}:
        raise ValueError("one training input per world")
    n = sum(len(m["episodes"]) for m in inputs)
    if any(m["steps"] != 1200 for m in inputs):
        raise ValueError("require complete runs")
    device = data["row"].device
    chunk = data["code"].shape[1]

    def unfold(key):
        x = data[key]
        y = x.new_zeros((n, 1200 // chunk, *x.shape[1:]))
        y[data["row"], data["block"]] = x
        return y.flatten(1, 2)

    live = unfold("live")
    occluded = unfold("occluded") & live
    ids = occluded.any(1).nonzero().flatten()
    if not len(ids):
        raise ValueError("no pre-occlusion history")
    onsets = occluded[ids].int().argmax(1).unique()
    if len(onsets) != 1 or not 158 <= int(onsets[0]) <= 162:
        raise ValueError("inconsistent sensor timing")
    onset = int(onsets[0])
    world = [m["world"] for m in inputs for _ in m["episodes"]]
    motion = [bool(v) for m in inputs for v in m["motion_wander"]]
    seed = [v for m in inputs for v in m["episodes"]]
    rows = ids.tolist()
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((world[r], motion[r]), []).append(i)
    if len(groups) != 4 or min(map(len, groups.values())) < 2:
        raise ValueError("missing within-stratum donors")
    pair = [None] * len(rows)
    for neighbors in groups.values():
        for i, j in zip(neighbors, neighbors[1:] + neighbors[:1], strict=True):
            pair[i] = j
    matching = [
        dict(world=world[r], wander=motion[r], episode=seed[r], donor=seed[rows[pair[i]]])
        for i, r in enumerate(rows)
    ]
    stream = unfold("code")[ids]
    valid = occluded[ids, onset:].cumprod(1).bool()
    return stream, onset, valid, torch.tensor(pair, device=device), matching


def differences(command, dn, voltage, n, alive):
    result = {}
    for k, v in (("command", command), ("voltage", voltage), ("dn", dn)):
        if not v.isfinite().all() or not torch.equal(v[:n], v[-n:]):
            raise ValueError("invalid state or mismatched sham " + k)
    for i, key in ((1, "donor"), (2, "reset")):

        def diff(x, index=i):
            return (x[:n] - x[n * index : n * (index + 1)])[alive]

        action = diff(command).abs()
        result[key] = dict(
            mean_abs=action.mean(0).tolist(),
            max_abs=action.amax(0).tolist(),
            voltage_rms=float(diff(voltage).square().mean().sqrt()),
            dn_rms=float(diff(dn).square().mean().sqrt()),
        )
    return result


@torch.no_grad()
def protocol(p, inputs):
    stream, onset, valid, pair, matches = inputs
    n = len(pair)
    p.refresh_rest_state(full=True)
    rest = p.initial_central_state(n, stream.device)
    state = rest
    for signal in stream[:, :onset].unbind(1):
        state = p.forward_code(signal, state).central_state
    source = torch.cat((state, state[pair], rest, state.clone()))
    if torch.equal(state, state[pair]):
        raise ValueError("indistinguishable donors")
    blank = p.input_norm.neutral_code().expand(n, -1)
    results = {}
    for name in ("neutral", "recorded"):
        voltage = source.clone()
        summaries = []
        alive = torch.ones(n, dtype=torch.bool, device=stream.device)
        duration = max(STEPS) if name == "neutral" else int(valid.sum(1).max())
        peak = []
        for i in range(duration):
            if name == "recorded":
                alive = valid[:, i]
                signal = stream[:, onset + i]
            else:
                signal = blank
            step = p.forward_code(signal.repeat(4, 1), voltage)
            voltage = step.central_state
            peak.append(voltage.abs().amax())
            if i + 1 in STEPS or i + 1 == duration:
                row = differences(step.dist.mode(), step.aux["dn_rates"], voltage, n, alive)
                summaries.append(
                    dict(step=i + 1, seconds=(i + 1) * 0.05, n=int(alive.sum()), **row)
                )
        high = torch.stack(peak).max()
        if not high.isfinite():
            raise ValueError("nonfinite replay")
        results[name] = dict(steps=duration, peak=float(high), summaries=summaries)
    return results


@torch.no_grad()
def run(args):
    start = time.monotonic()
    torch.set_num_threads(1)
    c = load_circuit(args.models, REGISTRY, "VO2", args.seed, "cuda")
    p = c.policy
    data, manifests = training_set(c, args.data, torch.device("cuda"))
    inputs = histories(data, manifests)
    results = {}
    frozen = frozen_fingerprint(p)
    for folder in (None, *args.vectors):
        if folder:
            restore_vectors(c, folder)
        digest = fingerprint(changes(p))
        key = folder.parent.name + "-" + folder.name if folder else "VO2"
        if key in results:
            raise ValueError("duplicate replay")
        with MatchedInference() as mode:
            values = protocol(p, inputs)
        if not mode.calls or digest != fingerprint(changes(p)) or frozen != frozen_fingerprint(p):
            raise ValueError("unexpected actor change")
        results[key] = dict(dynamics=digest, calls=mode.calls, **values)
        print("DELAY", key, values["recorded"]["summaries"][-1], flush=True)
    return dict(
        protocol=file_sha256(DEV),
        revision=args.revision,
        seed=args.seed,
        data=[m["sha256"] for m in manifests],
        split="collect",
        onset=inputs[1],
        parent=c.parent_digest,
        frozen=frozen,
        matching=inputs[-1],
        results=results,
        seconds=time.monotonic() - start,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("models", "out"):
        cli.add_argument("--" + arg, required=True, type=Path)
    for arg in ("data", "vectors"):
        cli.add_argument("--" + arg, required=True, nargs="+", type=Path)
    cli.add_argument("--seed", type=int, default=1)
    cli.add_argument("--revision", required=True)
    args = cli.parse_args()
    print("MEMORY", write_new(args.out / "memory.json", run(args)))

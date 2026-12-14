"""Matched-pair replay of central memory, receiver history and transmission to the ten DNs."""

import numpy as np
import torch
from flytrack_v2.world.wind import antenna
from flytrack_v3.circuit import fingerprint

from scripts.v3.circuit_intervene import replicate
from scripts.v3.circuit_io import write_file
from scripts.v3.odor_timing import CELLS
from scripts.v3.phase_common import arms, numbers, operator
from scripts.v3.phase_stimulus import fixture, unit

PAIRS = ("strength", "side", "trend", "wind", "motion", "visual", "placebo")


def populations(p):
    g = p.graph
    labels = g.type_names[g.type_index]

    def direct(nodes, condition):
        return np.intersect1d(g.post[np.isin(g.pre, nodes)], np.flatnonzero(condition))

    orn = np.flatnonzero(g.input_mask == 2)
    pn = direct(orn, np.char.find(labels, "PN") >= 0)
    lh = direct(pn, np.char.startswith(labels, "LH"))
    cx = np.flatnonzero(np.isin(labels, ["EPG", "PFNa", "hDeltaC", "FC2B", "PFL3"]))
    dn = p.readout.node_indices.cpu().numpy()
    groups = dict(
        ORN=orn,
        PN=pn,
        LH=lh,
        JO=np.flatnonzero(g.input_mask == 32),
        LC=np.flatnonzero(g.input_mask == 1),
        CX=cx,
        EPG=np.flatnonzero(labels == "EPG"),
        PFL3=np.flatnonzero(labels == "PFL3"),
        DN=dn,
    )
    for name in ("DNp09", "DNb05", "DNa02"):
        groups[name] = np.intersect1d(dn, np.flatnonzero(labels == name))
    if any(len(v) == 0 for v in groups.values()):
        raise ValueError("empty layer")
    direct_edges = {}
    for key, x in groups.items():
        for other, y in groups.items():
            select = np.isin(g.pre, x) & np.isin(g.post, y)
            if select.any():
                direct_edges[key + "->" + other] = [
                    int(select.sum()),
                    int(g.synapse_count[select].sum()),
                ]
    return groups, dict(
        bodies={k: g.node_ids[v].tolist() for k, v in groups.items()}, direct_edges=direct_edges
    )


def advance(p, op, code, voltage):
    if op is not None:
        return op.advance(p, code, voltage)
    r = p.forward_code(code, voltage)
    return r.dist.mode(), r.central_state, r.aux["dn_rates"]


def feed(p, inputs, sensory):
    vision, odor, wind, valid = inputs
    return p.sense(dict(vision=vision, odor=odor, wind=wind, valid=valid), sensory)


def background(x):
    return x["background"], torch.zeros_like(x["wind"]), x["wind"], x["valid"]


def repeat_inputs(inputs, n):
    return tuple(torch.cat([value] * n, 0) for value in inputs)


def paired(x, n):
    return x.reshape(-1, 2, n, *x.shape[1:]).transpose(1, 2)


def store_tensor(x):
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite open-loop data")
    return x.cpu().numpy()


def settle(p, x):
    n = len(x["wind"])
    device = p.log_std.device
    sensory = p.initial_sensory_state(n, device)
    state = p.initial_central_state(n, device)
    inputs = background(x)
    for _ in range(20):
        code, sensory = feed(p, inputs, sensory)
        _, state, _ = advance(p, None, code, state)
    return sensory, state


def memory(p, x, initial, op, detailed):
    n = len(x["wind"])
    sensory, state = replicate(*initial, 2)
    frame = repeat_inputs(background(x), 2)
    image, zero, wind, valid = frame
    history = []
    for vision in x["visible"]:
        code, sensory = feed(p, (vision, x["contrast"], wind, valid), sensory)
        u, state, _ = advance(p, None, code, state)
        history.append(u)
    if torch.equal(state[:n], state[n:]):
        raise ValueError("indistinguishable opposing stimuli")
    # All groups acquire the same intact history. Intervene only after the branch.
    common, _ = replicate(*initial, 2)
    code_stream = []
    result = {}
    voltage = state
    keep = 600 if detailed else 80
    hold = []
    motor = []
    rms = []
    for _ in range(keep):
        code, common = feed(p, frame, common)
        code_stream.append(code)
        u, voltage, rates = advance(p, op, code, voltage)
        hold.append(u)
        motor.append(rates)
        rms.append((voltage[:n] - voltage[n:]).square().mean(1).sqrt())
    codes = torch.stack(code_stream)
    if not torch.equal(codes[:, :n], codes[:, n:]):
        raise ValueError("non-identical hold inputs")

    def convert(data):
        return store_tensor(paired(torch.stack(data, dim=1), n)[0])

    result.update(
        history=convert(history),
        hold=convert(hold),
        hold_dn=convert(motor),
        central_rms=store_tensor(torch.stack(rms, 1)),
    )
    if not detailed:
        return result
    # Swap only the ORN adaptation state or the visual history while the central state is common.
    aligned, initial_voltage = replicate(*initial, 2)
    for name, start, base in (
        ("orn_only", aligned._replace(odor_K=sensory.odor_K), initial_voltage),
        ("vision_only", aligned._replace(frontend=sensory.frontend), initial_voltage),
        ("natural", sensory, state),
        ("null", aligned, initial_voltage),
    ):
        samples = []
        for _ in range(80):
            cue = image, x["contrast"].mean(1, keepdim=True).expand_as(zero), wind, valid
            code, start = feed(p, cue, start)
            u, base, _ = advance(p, None, code, base)
            samples.append(u)
        result[name] = convert(samples)
    if not np.array_equal(result["null"][:, 0], result["null"][:, 1]):
        raise ValueError("null history effect")
    for name in ("brief", "reverse", "congruent"):
        previous, _ = replicate(*initial, 2)
        voltage = state
        commands = []
        for i in range(25):
            flip = name == "reverse" or (name == "brief" and i < 5)
            odor = x["contrast"].flip(1) if flip else x["contrast"]
            code, previous = feed(p, (image, odor, wind, valid), previous)
            u, voltage, _ = advance(p, None, code, voltage)
            commands.append(u)
        result[name] = convert(commands)
    if not np.array_equal(result["brief"][:, :, :5], result["reverse"][:, :, :5]):
        raise ValueError("mismatched distractor prefix")
    return result


def transmission(p, x, initial, groups):
    """Paired sensory contrasts. Never pass geometry labels or outcomes into the circuit."""
    n = len(x["wind"])
    sides = 2 * len(PAIRS)
    sensory, state = replicate(*initial, sides)
    image, zero, wind, valid = repeat_inputs(background(x), 2)
    const = x["contrast"]
    weak = const.min(1, keepdim=True).values.expand_as(const)
    strong = const.max(1, keepdim=True).values.expand_as(const)
    symmetric = (weak + strong) * 0.5
    high_low = torch.cat((strong[:n], weak[n:]))
    # A controlled antenna pair at +/- 45 degrees and the study's physical wind speed.
    test_wind = x["wind"].new_zeros((2 * n, 2))
    if bool(valid[:, 3].all()):
        angle = x["heading"] + torch.pi
        angle = angle.clone()
        angle[:n] += torch.pi / 4
        angle[n:] -= torch.pi / 4
        test_wind = antenna(
            unit(angle) * float(x["wind_speed"][0]),
            x["heading"],
            p.contract.antenna_angle_deg,
            p.contract.wind_reference_m_s,
        ).float()
    indices = [torch.as_tensor(v, device=state.device) for v in groups.values()]
    diffs = []
    readouts = []
    commands = []
    latents = []
    chem = []
    inputs = []
    for i in range(60):
        # Reversed ramps agree exactly at the end of the first second.
        u = min(i / 19, 1.0)
        ramp = high_low * (1.0 - u) + symmetric * u
        target = x["visible"][min(i, 19)] if i < 20 else image
        a = [
            (image, high_low, wind, valid),
            (image, const, wind, valid),
            (image, ramp, wind, valid),
            (image, symmetric, test_wind, valid),
            (x["geometry"][i].repeat(2, 1, 1), x["plume"][i], x["antennae"][i], valid),
            (target, symmetric, wind, valid),
            (image, symmetric, wind, valid),
        ]
        stimuli = tuple(torch.cat(f, 0) for f in zip(*a, strict=True))
        code, sensory = feed(p, stimuli, sensory)
        action, state, dn = advance(p, None, code, state)
        raw = p.core.rates(state)
        r = paired(raw, n)
        diff = (r[:, :, 0] - r[:, :, 1]).square()
        diffs.append(
            torch.stack([diff.index_select(-1, idx).mean(-1).sqrt() for idx in indices], dim=-1)
        )
        readouts.append(paired(dn, n))
        commands.append(paired(action, n))
        latents.append(paired(p.readout(dn), n))
        chem.append(paired(code[:, p.encoder.chemical_columns], n))
        inputs.append(paired(torch.cat(stimuli[1:3], 1), n))
    data = {
        k: store_tensor(torch.stack(v, 2))
        for k, v in dict(
            layers=diffs,
            dn=readouts,
            command=commands,
            latent=latents,
            receptors=chem,
            sensors=inputs,
        ).items()
    }
    for k in ["placebo"] if bool(valid[:, 3].all()) else ["placebo", "wind"]:
        j = PAIRS.index(k)
        if np.any(data["layers"][j]) or not np.array_equal(
            data["command"][j, :, :, 0], data["command"][j, :, :, 1]
        ):
            raise ValueError("spurious differential sensory effect")
    return data


@torch.no_grad()
def probe(p, info, match, cell, block, out, smoke=False):
    world, motion = CELLS[cell]
    seeds = numbers("probe", cell, smoke)
    x = fixture(p.contract, world, motion, seeds, p.log_std.device)
    initial = settle(p, x)
    population, anatomy = populations(p)
    results = {}
    for name in ("intact",) if block == "baseline" else arms(info["model"], block):
        op = operator(p, info["model"], name, match)
        data = memory(p, x, initial, op, block == "baseline")
        results.update({name + "_" + k: v for k, v in data.items()})
    if block == "baseline":
        results.update(transmission(p, x, initial, population))
    for k in (
        "gap",
        "closing",
        "contrast",
        "plume",
        "antennae",
        "bearing",
        "ray",
        "heading",
        "valid",
    ):
        results["fixture_" + k] = store_tensor(x[k])
    for v in results.values():
        if not np.isfinite(v).all():
            raise ValueError("invalid paired probe")
    sha = write_file(out / "probe.npz", lambda s: np.savez_compressed(s, **results))
    return dict(
        cell=cell,
        world=world,
        motion=motion,
        seeds=seeds,
        stimulus=fingerprint(x),
        archive=sha,
        anatomy=anatomy,
        layers=list(population),
        pairs=PAIRS,
    )

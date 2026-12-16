"""Read-only D3 sequences and native A-3 replays for temporal diagnostics.

The D3 collector's policy, trajectory and privileged quantities are never inputs
to the recurrent actor. These are fixed-stimulus replays, not a new evaluation.
"""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, install

from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.odor_timing import START, STOP
from scripts.v3.step2_report import model_for, require
from scripts.v3.wave1_report import identity

CANDIDATES = ("EPG", "PFNa", "hDeltaC", "FC2B", "PFL3")
ARCHIVES = {
    "c1puff": "9e52355528b7e50f0c7ddc6b476fd8a2765c983a279364f431240bd260d35b57",
    "c1wind": "aa1a57dc99ea7d6847302b3839cb1868788b015b69e553b4b7021ae4e0d1b18e",
    "c2puff": "ee684e4ad33e0f4298f5b8d56beb516ac84d53e1970404844b1393f768b3aded",
    "c2wind": "dbadd10e9cd5cf492cc41363d36bf79b6324e8efa634896dd66e5a5361698fcb",
    "c3puff": "c2f58217112592798849f38593bf30b300541b3b29ffbb157903910de7928443",
    "c3wind": "2c64e3692c21b14344d10a9783c0c61b978410beb28dad250a6971d7456e2d96",
    "c4puff": "747b65cc1b01bf18e1f59c26524e4f4c8e30504cd7d1328074ca9c330c8180ba",
    "c4wind": "c5b899e9dd8d0036338f384d79e0efd662b95da5b5c9362a1bbe4efa4c9e5d89",
}


def load_a3(root):
    c = model_for(root)
    dyn, _, vectors = identity(root, "a3", "", c)
    path = root / "inputs/a3-vectors.pt"
    require(file_sha256(path) == vectors, "changed A-3 weights")
    install(c.policy, torch.load(path, map_location="cpu", weights_only=True))
    p = c.policy
    require(
        frozen_fingerprint(p) == c.initial_frozen
        and fingerprint(changes(p)) == dyn
        and not any(x.requires_grad for x in p.parameters()),
        "inconsistent A-3 policy",
    )
    return p


def unpack(x, n):
    """Invert only the collector's time-major chunking, keeping episode identity."""
    return x.unflatten(0, (-1, n)).transpose(1, 2).flatten(0, 1)


def source(clean, key, *, subset=slice(32, 52), stop=STOP):
    import hashlib

    fname = clean / "evidence" / (key + ".zip")
    note = read(clean / "receipts/evidence" / (key + ".zip.json"))
    require(
        note["colab"]
        == note["sha256"]
        == note["drive_readback"]
        == ARCHIVES[key]
        == file_sha256(fname),
        "different D3 evidence",
    )
    with zipfile.ZipFile(fname) as z:
        meta = json.loads(z.read(key + "/manifest.json"))
        payload = z.read(key + "/data.pt")
    n = len(meta["episodes"])
    require(
        hashlib.sha256(payload).hexdigest() == meta["sha256"]
        and meta["seed"] == 1
        and meta["variant"] == "VO2"
        and meta["world"] == ("wind" if key.endswith("wind") else "v1compat")
        and meta["collection"] == "observation-dagger-v1"
        and meta["world_version"] == "v3-world-1"
        and meta["frozen_version"] == "v3-frozen-2"
        and meta["steps"] == 1200
        and meta["chunk"] == 80
        and meta["split"] == "collect"
        and meta["detect"] == 1e-3
        and meta["counts"] == [32, 20, 16, 12]
        and n == len(set(meta["episodes"])) == 80
        and STOP <= stop <= 1200,
        "unregistered D3 collection",
    )
    raw = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    del payload
    live = unpack(raw["live"], n)
    hidden = live & unpack(raw["occluded"], n)
    expected = torch.zeros_like(live)
    expected[START:STOP, 32:52] = True
    require(
        torch.equal(hidden, expected & live)
        and int(hidden.sum()) == meta["occluded"]
        and torch.equal(live, torch.arange(1200)[:, None] < torch.tensor(meta["episode_lengths"])),
        "misaligned D3 histories",
    )
    keys = ("code", "raw_odor", "odor_valid", "kinematics", "live", "occluded", "teacher", "case")
    record = {k: unpack(raw[k], n)[:stop, subset].clone() for k in keys}
    code = record["code"]
    require(
        code.shape[-1] == 298
        and torch.equal(code[..., 296], record["odor_valid"])
        and all(v.isfinite().all() for v in record.values()),
        "invalid D3 observations",
    )
    return meta, record


@torch.no_grad()
def replay(p, code):
    """No collector checkpoint or hidden target labels. Replay from reset."""
    n = code.shape[1]
    state = p.initial_central_state(n, "cpu")
    types = p.graph.type_names[p.graph.type_index]
    indices = {name: torch.from_numpy(np.flatnonzero(types == name)) for name in CANDIDATES}
    buffers = {k: [] for k in ("dn", "action", *indices)}
    for x in code:
        output = p.forward_code(x, state)
        state = output.central_state
        buffers["dn"].append(output.aux["dn_rates"])
        buffers["action"].append(output.dist.mode())
        for name, ids in indices.items():
            buffers[name].append(state.index_select(1, ids))
    data = {k: torch.stack(v) for k, v in buffers.items()}
    require(all(v.isfinite().all() for v in data.values()), "nonfinite neural replay")
    return data


def record_all(root, clean, target):
    torch.set_num_threads(1)
    p = load_a3(root)
    frozen, dynamics = frozen_fingerprint(p), fingerprint(changes(p))
    rest = p.refresh_rest_state(full=True)
    require(rest.isfinite().all() and rest.shape == (1, 8792), "invalid rest")
    target.mkdir(parents=True, exist_ok=False)
    files = {}
    for cycle in (1, 2, 3, 4):
        inputs = {
            f"c{cycle}{world}": source(clean, f"c{cycle}{world}") for world in ("wind", "puff")
        }
        code = torch.cat([record["code"] for _, record in inputs.values()], 1)
        print("replay", cycle, tuple(code.shape), flush=True)
        data = replay(p, code)
        for i, (key, (meta, record)) in enumerate(inputs.items()):
            require(meta["frozen"] == frozen, "unpaired encoder")
            a = slice(i * 20, (i + 1) * 20)
            arrays = {k: v[START:, a].numpy() for k, v in data.items()}
            arrays.update(
                {
                    k: v[START:].numpy()
                    for k, v in record.items()
                    if k not in ("code", "teacher", "case")
                }
            )
            arrays.update(
                sensor=record["code"][START:, :, 288:].numpy(),
                seed=np.array(meta["episodes"][32:52]),
                wander=np.array(meta["motion_wander"][32:52]),
            )
            sha = write_file(
                target / (key + ".npz"), lambda f, entry=arrays: np.savez_compressed(f, **entry)
            )
            files[key] = sha
            print(key, meta["occluded"], sha, flush=True)
    require(
        frozen == frozen_fingerprint(p) and dynamics == fingerprint(changes(p)),
        "changed parameters",
    )
    write_new(
        target / "source.json",
        dict(
            files=files,
            frozen=frozen,
            dynamics=dynamics,
            archives=ARCHIVES,
            columns=p.readout.node_indices.tolist(),
            types=p.graph.type_names[p.graph.type_index[p.readout.node_indices.numpy()]].tolist(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", type=Path)
    parser.add_argument("clean", type=Path)
    parser.add_argument("target", type=Path)
    opts = parser.parse_args()
    record_all(opts.wave, opts.clean, opts.target)

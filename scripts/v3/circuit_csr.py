"""Measure paired GPU summation error and speed against the original implementation."""

import argparse
from functools import partial
from pathlib import Path

import torch
from flytrack_v3.circuit import load_circuit
from flytrack_v3.deterministic import MatchedInference, multiply
from flytrack_v3.ordered import OrderedInference

from scripts.v3.circuit_audit import REGISTRY, audit, identical, stimulus
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new


def latency_ms(fn, steps=50):
    for _ in range(5):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / steps


@torch.no_grad()
def check(circuit, revision):
    torch.set_num_threads(1)
    p = circuit.policy
    eye = p.encoder.frontend.frozen
    rng = torch.Generator(device="cuda").manual_seed(31398)
    matrices = {
        "vision": eye.weight,
        "pool": eye.pooling.coalesce().to_sparse_csr(),
        "core": p.core.csr.matrix(p.core.weight_values()),
    }
    tests = []
    # Empty row, odd width, wide row, non-contiguous activations.
    dense = torch.rand(3, 557, device="cuda", generator=rng)
    dense[0] = 0
    x = torch.rand(69, 557, device="cuda", generator=rng).T
    torch.testing.assert_close(
        multiply(dense.to_sparse_csr(), x),
        (dense.double() @ x.double()).float(),
        atol=1e-6,
        rtol=1e-5,
    )
    for name, matrix in matrices.items():
        for columns in (1, 2, 16, 64, 128):
            x = torch.rand(matrix.size(1), columns, generator=rng, device="cuda")
            y = multiply(matrix, x)
            for _ in range(4):
                identical(y, multiply(matrix, x))
            original = torch.sparse.mm(matrix, x)
            # Float64 reference on the same stored CSR weights.
            expected = torch.sparse.mm(matrix.double(), x.double()).float()
            err = float((y - expected).abs().max())
            native = float((original - expected).abs().max())
            torch.testing.assert_close(y, expected, atol=1e-5, rtol=1e-5)
            result = dict(
                matrix=name,
                columns=columns,
                fixed_error=err,
                native_error=native,
                fixed_ms=latency_ms(partial(multiply, matrix, x)),
                native_ms=latency_ms(partial(torch.sparse.mm, matrix, x)),
            )
            print("ROW", result, flush=True)
            tests.append(result)
    obs = stimulus(circuit, rng, 0)
    with OrderedInference():
        p.refresh_rest_state(full=True)
        ref = circuit(obs, circuit.initial_state(1, "cuda"))
    with MatchedInference() as mode:
        p.refresh_rest_state(full=True)
        second = circuit(obs, circuit.initial_state(1, "cuda"))
        delta = float((ref[0] - second[0]).abs().max())
        torch.testing.assert_close(ref[0], second[0], atol=1e-5, rtol=1e-5)
        integrity = audit(circuit)
    return dict(
        revision=revision,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name(),
        tests=tests,
        action_delta=delta,
        route=integrity,
        calls=mode.calls,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--vectors", type=Path)
    args = parser.parse_args()
    circuit = load_circuit(args.models, REGISTRY, "VO2", 1, "cuda")
    if args.vectors:
        restore_vectors(circuit, args.vectors)
    print("AUDITED", write_new(args.out, check(circuit, args.revision)))

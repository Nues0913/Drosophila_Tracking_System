"""Test the real-arithmetic enclosure, independently of the large model archive."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from types import SimpleNamespace

import pytest
import torch

from scripts.v3.odor_witness import (
    Q,
    advance,
    compare,
    decay,
    enc,
    output,
    rate,
    sigmoid,
    synaptic_rows,
)


@pytest.mark.parametrize("value", [F(-10), F(-1, 3), F(0), F(1, 3), F(2), F(8), F(17), F(35)])
def test_grid_and_nonlinearity(value):
    low, high = enc(value)
    assert F(low, Q) <= value <= F(high, Q)
    assert high - low in (0, 1)
    with localcontext() as context:
        context.prec = 100
        for x in {low, high}:
            z = Decimal(x) / Decimal(Q)
            exact = ((10 * z).exp() + 1).ln() / 10
            a, b = rate(x, False), rate(x, True)
            assert F(a, Q) <= F(exact) <= F(b, Q)
            # Near a grid point the outward decimal endpoints can round
            # to opposite adjacent lattice points. For x=17 softplus(10x)
            # differs from its linear asymptote by less than 1e-70.
            assert 0 <= b - a <= 2
            if b - a == 2:
                assert abs(exact - Decimal(a + 1) / Q) < Decimal("1e-31")
        a, b = sigmoid(value)
        v = Decimal(value.numerator) / Decimal(value.denominator)
        exact = Decimal(1) / (1 + (-v).exp())
        assert a <= F(exact) <= b


@pytest.mark.parametrize("tau", [F(1, 100), F(3, 100), F(1, 5), F(10)])
def test_decay_is_outward(tau):
    low, high = decay(tau)
    with localcontext() as context:
        context.prec = 80
        a = F((-Decimal(tau.denominator) / (100 * tau.numerator)).exp())
    assert F(low, Q) <= a <= F(high, Q)
    assert 0 <= low < high <= Q


def test_interval_control_of_both_signed_edges_and_uncertain_decay():
    weights = [0.2, -0.9, 1.55]
    edges = synaptic_rows([0, 0, 1], [0, 1, 0], weights, 2)
    vals = [(-Q, 2 * Q), (-3 * Q, 4 * Q)]
    rates = ([Q // 2, Q], [2 * Q, 3 * Q])
    offset = [(Q, 2 * Q), (-2 * Q, -Q)]
    d = [(Q // 4, Q // 2), (Q // 10, Q // 5)]
    bounds = advance(vals, rates, offset, edges, d)
    for i in range(2):
        for old in vals[i]:
            for v in d[i]:
                for x in rates:
                    for y in rates:
                        for bias in offset[i]:
                            u = F(bias, Q)
                            if i == 0:
                                u += F(weights[0]) * F(x[0], Q) + F(weights[1]) * F(y[1], Q)
                            else:
                                u += F(weights[-1]) * F(x[0], Q)
                            value = F(v, Q) * F(old, Q) + (1 - F(v, Q)) * u
                            a, b = bounds[i]
                            assert F(a, Q) <= value <= F(b, Q)


def test_negative_projection_reverses_interval_endpoints():
    readout = SimpleNamespace(
        speed_weight=torch.tensor([-1.0]),
        speed_means=torch.tensor([[1.0], [1.0]]),
        speed_bias=torch.tensor(2.0),
        node_indices=torch.tensor([1, 0]),
        rate_mean=torch.tensor([0.0, 1.0]),
        rate_scale=torch.tensor([2.0, 0.25]),
    )
    a = output(readout, ([Q, Q], [Q, Q]), "speed")
    b = output(readout, ([2 * Q, 3 * Q], [4 * Q, 5 * Q]), "speed")
    assert 0 <= b[0] <= b[1] < a[0] <= a[1] <= F(1, 2)
    assert compare(a, b)[1] < 0
    assert compare(b, a)[0] > 0


def test_unexpected_inputs_fail_closed():
    with pytest.raises(ValueError):
        decay(F(0))
    with pytest.raises(ValueError):
        rate(1001 * Q, True)
    with pytest.raises(ValueError):
        compare((F(1), F(0)), (F(0), F(0)))

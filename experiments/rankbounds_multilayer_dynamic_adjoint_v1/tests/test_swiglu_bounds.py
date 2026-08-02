from __future__ import annotations

import itertools

import numpy as np
import pytest

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.swiglu_bounds import (
    AffineForm,
    Interval,
    SoundnessError,
    directional_swiglu_enclosure,
    first_order_swiglu_interval,
    interval_intersection,
    joint_down_directional_enclosure,
    product_interval,
    sigmoid_interval,
    silu_interval,
    silu_prime_interval,
    silu_second_interval,
    swiglu_first_order_enclosure,
    swiglu_affine_enclosure,
    swiglu_interval,
    verify_silu_stationary_bracket,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _silu_prime(x: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def _silu_second(x: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))


def test_stationary_bracket_and_negative_nonmonotonic_silu_interval() -> None:
    assert verify_silu_stationary_bracket()
    interval = silu_interval(Interval(-2.0, -0.5))
    samples = np.linspace(-2.0, -0.5, 100_001)
    values = _silu(samples)
    assert np.all(interval.contains(values))
    assert float(interval.lower) < min(float(_silu(np.array(-2.0))), float(_silu(np.array(-0.5))))
    assert float(interval.lower) <= -0.2784645427610737
    assert float(interval.upper) >= float(np.max(values))


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(-12.0, -3.0), (-2.0, -0.5), (-0.25, 0.25), (0.0, 12.0)],
)
def test_silu_and_sigmoid_intervals_contain_dense_samples(lo: float, hi: float) -> None:
    domain = Interval(lo, hi)
    silu_bound = silu_interval(domain)
    sigmoid_bound = sigmoid_interval(domain)
    samples = np.linspace(lo, hi, 20_001)
    assert np.all(silu_bound.contains(_silu(samples)))
    assert np.all(sigmoid_bound.contains(_sigmoid(samples)))


@pytest.mark.parametrize("lo,hi", [(-9.0, 7.0), (-2.0, -0.5), (0.0, 4.0)])
def test_first_and_second_derivative_bounds(lo: float, hi: float) -> None:
    domain = Interval(lo, hi)
    first = silu_prime_interval(domain, subdivisions=96)
    second = silu_second_interval(domain, subdivisions=96)
    samples = np.linspace(lo, hi, 50_001)
    assert np.all(first.contains(_silu_prime(samples)))
    assert np.all(second.contains(_silu_second(samples)))


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((-3.0, -1.0), (-5.0, -2.0)),
        ((-3.0, -1.0), (2.0, 5.0)),
        ((-3.0, 2.0), (-5.0, 7.0)),
        ((0.0, 3.0), (-2.0, 0.0)),
    ],
)
def test_product_interval_checks_all_endpoint_combinations(
    left: tuple[float, float], right: tuple[float, float]
) -> None:
    result = product_interval(Interval(*left), Interval(*right))
    products = [a * b for a, b in itertools.product(left, right)]
    assert float(result.lower) <= min(products)
    assert float(result.upper) >= max(products)


def test_negative_width_intersection_fails_closed() -> None:
    with pytest.raises(SoundnessError):
        interval_intersection(Interval(-2.0, -1.0), Interval(1.0, 2.0))


def test_first_order_swiglu_encloses_exhaustive_coordinate_grid() -> None:
    gate_center = np.array([-1.25, 0.3, 2.0])
    up_center = np.array([2.5, -1.0, 0.75])
    gate_delta = Interval(
        np.array([-0.4, -0.2, -0.1]), np.array([0.35, 0.3, 0.15])
    )
    up_delta = Interval(
        np.array([-0.5, -0.3, -0.2]), np.array([0.25, 0.4, 0.3])
    )
    result = swiglu_first_order_enclosure(
        gate_center,
        up_center,
        gate_delta,
        up_delta,
        derivative_subdivisions=64,
    )
    assert np.all(result.cross_radius >= 0.0)
    assert np.all(result.silu_curvature_radius >= 0.0)
    assert np.all(result.intersection.lower >= result.direct_interval.lower)
    assert np.all(result.intersection.upper <= result.direct_interval.upper)

    for coordinate in range(gate_center.size):
        gates = np.linspace(
            gate_center[coordinate] + gate_delta.lower[coordinate],
            gate_center[coordinate] + gate_delta.upper[coordinate],
            101,
        )
        ups = np.linspace(
            up_center[coordinate] + up_delta.lower[coordinate],
            up_center[coordinate] + up_delta.upper[coordinate],
            103,
        )
        values = _silu(gates[:, None]) * ups[None, :]
        assert np.all(values >= result.intersection.lower[coordinate])
        assert np.all(values <= result.intersection.upper[coordinate])


def test_tuple_return_facades_match_interval_objects() -> None:
    gate_lo = np.array([-2.0, 0.2])
    gate_hi = np.array([-0.5, 0.8])
    up_lo = np.array([-1.0, 0.3])
    up_hi = np.array([2.0, 1.1])
    direct_lo, direct_hi = swiglu_interval(gate_lo, gate_hi, up_lo, up_hi)
    silu_lo, silu_hi = silu_interval(gate_lo, gate_hi)
    negative_samples = _silu(np.linspace(-2.0, -0.5, 101))
    assert np.all(negative_samples >= silu_lo[0])
    assert np.all(negative_samples <= silu_hi[0])
    assert np.all(direct_lo <= direct_hi)

    first_lo, first_hi = first_order_swiglu_interval(
        np.array([-1.2, 0.5]),
        np.array([0.2, 0.7]),
        gate_lo,
        gate_hi,
        up_lo,
        up_hi,
        derivative_subdivisions=48,
    )
    for coordinate in range(2):
        gates = np.linspace(gate_lo[coordinate], gate_hi[coordinate], 101)
        ups = np.linspace(up_lo[coordinate], up_hi[coordinate], 103)
        values = _silu(gates[:, None]) * ups[None, :]
        assert np.all(values >= first_lo[coordinate])
        assert np.all(values <= first_hi[coordinate])


def test_directional_swiglu_preserves_signs() -> None:
    q = np.array([1.5, -2.0, 0.25])
    gate_center = np.array([-1.4, 0.5, 1.2])
    up_center = np.array([2.0, -0.75, 0.4])
    gate_delta = Interval.from_center_radius([0.03, -0.02, 0.01], [0.1, 0.08, 0.05])
    up_delta = Interval.from_center_radius([-0.02, 0.01, 0.0], [0.04, 0.03, 0.02])
    coordinate, scalar = directional_swiglu_enclosure(
        q, gate_center, up_center, gate_delta, up_delta
    )

    rng = np.random.default_rng(20260730)
    for sample_index in range(5000):
        dg = rng.uniform(gate_delta.lower, gate_delta.upper)
        du = rng.uniform(up_delta.lower, up_delta.upper)
        exact = float(q @ (_silu(gate_center + dg) * (up_center + du)))
        assert bool(scalar.interval.contains(exact))
        # Point-input Taylor evaluations exercise a distinct path but are
        # Decimal-heavy; a deterministic subset is sufficient here.
        if sample_index < 16:
            assert bool(
                directional_swiglu_enclosure(
                    q,
                    gate_center,
                    up_center,
                    Interval(dg, dg),
                    Interval(du, du),
                )[1].interval.contains(exact)
            )
    assert coordinate.signed.radius.shape == gate_center.shape


def test_affine_swiglu_preserves_shared_generator_signs_with_sound_tail() -> None:
    gate = AffineForm(
        center=np.array([-1.1, 0.4, 1.3]),
        generators=np.array(
            [[0.08, -0.03, 0.02], [-0.04, 0.05, 0.01]], dtype=np.float64
        ),
        tail_radius=np.array([0.01, 0.02, 0.005]),
    )
    up = AffineForm(
        center=np.array([0.7, -0.6, 0.25]),
        generators=np.array(
            [[-0.03, 0.02, 0.04], [0.06, 0.01, -0.02]], dtype=np.float64
        ),
        tail_radius=np.array([0.02, 0.01, 0.007]),
    )
    result = swiglu_affine_enclosure(gate, up, derivative_subdivisions=64)
    rng = np.random.default_rng(44)
    for _ in range(5000):
        epsilon = rng.uniform(-1.0, 1.0, size=gate.generator_count)
        gate_tail = rng.uniform(-gate.tail_radius, gate.tail_radius)
        up_tail = rng.uniform(-up.tail_radius, up.tail_radius)
        exact_gate = gate.center + gate.generators.T @ epsilon + gate_tail
        exact_up = up.center + up.generators.T @ epsilon + up_tail
        exact = _silu(exact_gate) * exact_up
        affine_center = result.form.center + result.form.generators.T @ epsilon
        assert np.all(np.abs(exact - affine_center) <= result.form.tail_radius)
        assert np.all(result.form.interval().contains(exact))

    assert np.any(result.form.generators > 0.0)
    assert np.any(result.form.generators < 0.0)
    assert np.all(result.nonlinear_radius >= 0.0)


def test_joint_uncertain_down_weight_and_input_contains_samples() -> None:
    rng = np.random.default_rng(17)
    output_width, input_width = 5, 4
    q = rng.normal(size=output_width)
    weight_center = rng.normal(scale=0.4, size=(output_width, input_width))
    weight_radius = rng.uniform(0.0, 0.08, size=weight_center.shape)
    input_center = rng.normal(size=input_width)
    input_radius = rng.uniform(0.0, 0.2, size=input_width)
    enclosure = joint_down_directional_enclosure(
        q,
        weight_center,
        Interval.from_center_radius(np.zeros_like(weight_center), weight_radius),
        input_center,
        Interval.from_center_radius(np.zeros_like(input_center), input_radius),
    )
    assert float(enclosure.weight_input_interaction.lower) <= 0.0
    assert float(enclosure.weight_input_interaction.upper) >= 0.0

    for _ in range(10_000):
        delta_weight = rng.uniform(-weight_radius, weight_radius)
        delta_input = rng.uniform(-input_radius, input_radius)
        exact = float(
            q
            @ ((weight_center + delta_weight) @ (input_center + delta_input))
        )
        assert bool(enclosure.intersection.contains(exact))


def test_joint_down_interaction_is_required_adversarially() -> None:
    q = np.array([1.0])
    weight_center = np.array([[0.0]])
    input_center = np.array([0.0])
    enclosure = joint_down_directional_enclosure(
        q,
        weight_center,
        Interval(-np.ones((1, 1)), np.ones((1, 1))),
        input_center,
        Interval(-np.ones(1), np.ones(1)),
    )
    # Every linear term is zero, while dW*dx ranges over [-1, 1].
    assert float(enclosure.nominal.lower) <= 0.0 <= float(enclosure.nominal.upper)
    assert float(enclosure.input_linear.lower) <= 0.0 <= float(enclosure.input_linear.upper)
    assert float(enclosure.weight_linear.lower) <= 0.0 <= float(enclosure.weight_linear.upper)
    assert float(enclosure.weight_input_interaction.lower) <= -1.0
    assert float(enclosure.weight_input_interaction.upper) >= 1.0
    assert bool(enclosure.intersection.contains(-1.0))
    assert bool(enclosure.intersection.contains(1.0))

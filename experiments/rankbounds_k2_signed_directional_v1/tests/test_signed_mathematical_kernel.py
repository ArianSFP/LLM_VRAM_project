from __future__ import annotations

import itertools

import numpy as np
import pytest

from experiments.rankbounds_k2_signed_directional_v1.src.affine_uncertainty import (
    AffineUncertainty,
)
from experiments.rankbounds_k2_signed_directional_v1.src.interval_arithmetic import (
    Interval,
    SoundnessError,
    interval_intersection,
)
from experiments.rankbounds_k2_signed_directional_v1.src.signed_down_scalar import (
    block_l2_down_bound,
    block_radii_from_coordinate,
    coordinate_down_bound,
)
from experiments.rankbounds_k2_signed_directional_v1.src.signed_swiglu import (
    affine_swiglu_enclosure,
    signed_swiglu_center,
    signed_swiglu_enclosure,
)
from experiments.rankbounds_k2_signed_directional_v1.src.swiglu_remainder import (
    CURVATURE_TAYLOR_COEFFICIENT,
    MIXED_TAYLOR_COEFFICIENT,
    sigmoid_value,
    silu_interval,
    silu_prime_interval,
    silu_prime_value,
    silu_second_interval,
    silu_second_value,
    silu_value,
    swiglu_remainder_bound,
    verify_silu_stationary_bracket,
)


def direct_swiglu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    return silu_value(gate) * up


def test_silu_value_first_and_second_derivatives() -> None:
    points = np.array([-7.0, -1.2784645427610738, -0.3, 0.0, 1.5, 8.0])
    sigmoid = 1.0 / (1.0 + np.exp(-points))
    expected_value = points * sigmoid
    expected_first = sigmoid * (1.0 + points * (1.0 - sigmoid))
    expected_second = sigmoid * (1.0 - sigmoid) * (
        2.0 + points * (1.0 - 2.0 * sigmoid)
    )
    assert np.allclose(silu_value(points), expected_value, rtol=0.0, atol=2e-16)
    assert np.allclose(silu_prime_value(points), expected_first, rtol=0.0, atol=3e-16)
    assert np.allclose(silu_second_value(points), expected_second, rtol=0.0, atol=3e-16)
    assert float(silu_value(0.0)) == 0.0
    assert float(silu_prime_value(0.0)) == 0.5
    assert float(silu_second_value(0.0)) == 0.5


@pytest.mark.parametrize("lo,hi", [(-8.0, 5.0), (-2.0, -0.5), (-0.2, 0.3), (0.0, 4.0)])
def test_certified_derivative_intervals_contain_dense_values(lo: float, hi: float) -> None:
    domain = Interval(lo, hi)
    first = silu_prime_interval(domain, subdivisions=96)
    second = silu_second_interval(domain, subdivisions=96)
    samples = np.linspace(lo, hi, 20_001)
    assert np.all(first.contains(silu_prime_value(samples)))
    assert np.all(second.contains(silu_second_value(samples)))


def test_negative_nonmonotonic_silu_interval_includes_stationary_minimum() -> None:
    assert verify_silu_stationary_bracket()
    domain = Interval(-2.0, -0.5)
    enclosure = silu_interval(domain)
    samples = np.linspace(-2.0, -0.5, 100_001)
    values = silu_value(samples)
    endpoints = silu_value(np.array([-2.0, -0.5]))
    assert np.all(enclosure.contains(values))
    assert float(enclosure.lower) < float(np.min(endpoints))
    assert float(enclosure.lower) <= -0.2784645427610737


def test_exact_mixed_taylor_coefficient_is_one_not_one_half() -> None:
    assert float(MIXED_TAYLOR_COEFFICIENT) == 1.0
    assert float(CURVATURE_TAYLOR_COEFFICIENT) == 0.5
    gate = np.float64(0.37)
    up = np.float64(-0.8)
    delta_gate = np.float64(0.06)
    delta_up = np.float64(-0.09)
    s0 = float(silu_value(gate))
    s1 = float(silu_prime_value(gate))
    linearized_product = (s0 + s1 * delta_gate) * (up + delta_up)
    correct_expansion = (
        s0 * up
        + up * s1 * delta_gate
        + s0 * delta_up
        + float(MIXED_TAYLOR_COEFFICIENT) * s1 * delta_gate * delta_up
    )
    half_mixed_expansion = correct_expansion - 0.5 * s1 * delta_gate * delta_up
    assert linearized_product == pytest.approx(correct_expansion, abs=2e-16)
    assert abs(linearized_product - half_mixed_expansion) > 1e-4

    remainder = swiglu_remainder_bound(gate, up, 0.1, 0.2, derivative_subdivisions=64)
    assert remainder.mixed_coefficient == 1.0
    assert remainder.curvature_coefficient == 0.5
    assert float(remainder.total_radius) >= float(remainder.mixed_radius)
    assert float(remainder.total_radius) >= float(remainder.curvature_radius)


def test_signed_swiglu_center_and_remainder_contain_exhaustive_grid() -> None:
    gate_base = np.array([-1.3, 0.25, 1.8])
    up_base = np.array([0.7, -0.9, 0.4])
    gate_correction = np.array([0.08, -0.03, 0.04])
    up_correction = np.array([-0.05, 0.02, 0.01])
    gate_radius = np.array([0.15, 0.08, 0.06])
    up_radius = np.array([0.12, 0.05, 0.04])
    center = signed_swiglu_center(
        gate_base, up_base, gate_correction, up_correction
    )
    assert np.allclose(center.gate, gate_base + gate_correction)
    assert np.allclose(center.up, up_base + up_correction)
    assert np.allclose(center.value, direct_swiglu(center.gate, center.up))
    assert np.all(center.value_interval.contains(center.value))

    result = signed_swiglu_enclosure(
        gate_base,
        up_base,
        gate_correction,
        up_correction,
        gate_radius,
        up_radius,
        derivative_subdivisions=64,
    )
    assert np.all(result.intersection.lower >= result.direct_coordinate_interval.lower)
    assert np.all(result.intersection.upper <= result.direct_coordinate_interval.upper)
    for coordinate in range(gate_base.size):
        gates = np.linspace(
            result.center.gate[coordinate] - gate_radius[coordinate],
            result.center.gate[coordinate] + gate_radius[coordinate],
            81,
        )
        ups = np.linspace(
            result.center.up[coordinate] - up_radius[coordinate],
            result.center.up[coordinate] + up_radius[coordinate],
            83,
        )
        values = direct_swiglu(gates[:, None], ups[None, :])
        assert np.all(values >= result.intersection.lower[coordinate])
        assert np.all(values <= result.intersection.upper[coordinate])


def test_product_cross_term_is_required_when_linear_terms_are_zero() -> None:
    bound = coordinate_down_bound(
        np.array([0.0]),
        np.array([0.0]),
        np.array([1.0]),
        np.array([1.0]),
    )
    assert bound.input_linear_radius == 0.0
    assert bound.direction_linear_radius == 0.0
    assert bound.cross_radius >= 1.0
    assert bool(bound.interval.contains(-1.0))
    assert bool(bound.interval.contains(1.0))


def test_coordinate_down_bound_contains_deterministic_samples() -> None:
    rng = np.random.default_rng(20260730)
    ac = rng.normal(size=7)
    xc = rng.normal(size=7)
    ra = rng.uniform(0.0, 0.12, size=7)
    rx = rng.uniform(0.0, 0.2, size=7)
    bound = coordinate_down_bound(ac, xc, ra, rx)
    for _ in range(5000):
        exact = float((ac + rng.uniform(-ra, ra)) @ (xc + rng.uniform(-rx, rx)))
        assert bool(bound.interval.contains(exact))
    assert bound.total_radius >= bound.cross_radius


def _random_in_ball(rng: np.random.Generator, dimension: int, radius: float) -> np.ndarray:
    direction = rng.normal(size=dimension)
    norm = np.linalg.norm(direction)
    if norm == 0.0:
        return np.zeros(dimension)
    return direction / norm * (rng.random() ** (1.0 / dimension)) * radius


def test_block_l2_down_bound_contains_samples_and_charges_each_block() -> None:
    rng = np.random.default_rng(91)
    ac = rng.normal(size=8)
    xc = rng.normal(size=8)
    coordinate_ra = rng.uniform(0.01, 0.1, size=8)
    coordinate_rx = rng.uniform(0.01, 0.15, size=8)
    ra, blocks = block_radii_from_coordinate(coordinate_ra, block_size=3)
    rx, _ = block_radii_from_coordinate(coordinate_rx, blocks=blocks)
    bound = block_l2_down_bound(ac, xc, ra, rx, blocks=blocks)
    assert len(bound.block_terms) == 3
    for _ in range(3000):
        da = np.concatenate(
            [_random_in_ball(rng, stop - start, float(ra[index])) for index, (start, stop) in enumerate(blocks)]
        )
        dx = np.concatenate(
            [_random_in_ball(rng, stop - start, float(rx[index])) for index, (start, stop) in enumerate(blocks)]
        )
        exact = float((ac + da) @ (xc + dx))
        assert bool(bound.interval.contains(exact))
    assert bound.cross_radius > 0.0


def test_affine_swiglu_preserves_shared_generator_identity() -> None:
    gate = AffineUncertainty(
        center=np.array([-1.0, 0.4, 1.2]),
        generator_ids=("shared", "gate_only"),
        generators=np.array([[0.08, -0.03, 0.02], [-0.02, 0.04, 0.01]]),
        independent_tail_radius=np.array([0.01, 0.02, 0.005]),
    )
    up = AffineUncertainty(
        center=np.array([0.6, -0.5, 0.3]),
        generator_ids=("shared", "up_only"),
        generators=np.array([[-0.04, 0.02, 0.05], [0.03, 0.01, -0.02]]),
        independent_tail_radius=np.array([0.02, 0.01, 0.007]),
    )
    result = affine_swiglu_enclosure(gate, up, derivative_subdivisions=64)
    assert result.form.generator_ids == ("shared", "gate_only", "up_only")
    assert result.form.generator_ids.count("shared") == 1
    rng = np.random.default_rng(44)
    for _ in range(3000):
        symbols = {identity: rng.uniform(-1.0, 1.0) for identity in result.form.generator_ids}
        gate_tail = rng.uniform(-gate.independent_tail_radius, gate.independent_tail_radius)
        up_tail = rng.uniform(-up.independent_tail_radius, up.independent_tail_radius)
        exact_gate = gate.sample(symbols, gate_tail)
        exact_up = up.sample(symbols, up_tail)
        exact = direct_swiglu(exact_gate, exact_up)
        affine_center = result.form.sample(symbols, np.zeros(gate.dimension))
        assert np.all(np.abs(exact - affine_center) <= result.form.independent_tail_radius)
        assert np.all(result.form.interval().contains(exact))


def test_independent_tails_and_distinct_generators_never_false_cancel() -> None:
    shared_left = AffineUncertainty(
        np.array([0.0]), ("z",), np.array([[1.0]]), np.array([0.4])
    )
    shared_right = AffineUncertainty(
        np.array([0.0]), ("z",), np.array([[-1.0]]), np.array([0.6])
    )
    shared_sum = shared_left.add(shared_right)
    assert shared_sum.generator_ids == ("z",)
    assert abs(float(shared_sum.generators[0, 0])) <= np.finfo(np.float64).tiny
    assert float(shared_sum.independent_tail_radius[0]) >= 1.0
    assert bool(shared_sum.interval().contains(-1.0))
    assert bool(shared_sum.interval().contains(1.0))

    independent_left = AffineUncertainty(
        np.array([0.0]), ("left",), np.array([[1.0]]), np.array([0.0])
    )
    independent_right = AffineUncertainty(
        np.array([0.0]), ("right",), np.array([[-1.0]]), np.array([0.0])
    )
    independent_sum = independent_left.add(independent_right)
    assert independent_sum.generator_ids == ("left", "right")
    assert float(independent_sum.coordinate_radius()[0]) >= 2.0
    assert bool(independent_sum.interval().contains(-2.0))
    assert bool(independent_sum.interval().contains(2.0))


def test_fail_closed_on_invalid_intersection_and_radius() -> None:
    with pytest.raises(SoundnessError):
        interval_intersection(Interval(-2.0, -1.0), Interval(1.0, 2.0))
    with pytest.raises(ValueError):
        swiglu_remainder_bound(0.0, 1.0, -0.1, 0.2)
    with pytest.raises(ValueError):
        coordinate_down_bound([0.0], [0.0], [np.nan], [0.0])

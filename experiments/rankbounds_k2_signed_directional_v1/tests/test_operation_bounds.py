"""Deterministic containment tests for controlled simple-operation bounds."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.rankbounds_k2_signed_directional_v1.src.affine_uncertainty import (
    generator_box,
)
from experiments.rankbounds_k2_signed_directional_v1.src.interval_arithmetic import (
    Interval,
)
from experiments.rankbounds_k2_signed_directional_v1.src.operation_bounds import (
    BlockL2Uncertainty,
    UnsupportedOperationError,
    affine_elementwise_product,
    affine_residual_add,
    block_l2_fixed_linear,
    ensure_supported_operation,
    interval_elementwise_product,
    interval_fixed_linear,
    interval_residual_add,
    interval_rmsnorm,
)


def test_interval_add_linear_and_product_contain_corner_samples() -> None:
    left = Interval(np.array([-2.0, 0.5]), np.array([1.0, 1.5]))
    right = Interval(np.array([3.0, -4.0]), np.array([4.0, -2.0]))
    added = interval_residual_add(left, right)
    product = interval_elementwise_product(left, right)
    for x0 in (-2.0, 1.0):
        for x1 in (0.5, 1.5):
            for y0 in (3.0, 4.0):
                for y1 in (-4.0, -2.0):
                    x = np.array([x0, x1])
                    y = np.array([y0, y1])
                    assert np.all(added.contains(x + y))
                    assert np.all(product.contains(x * y))
    matrix = np.array([[1.25, -0.5], [-2.0, 3.0]])
    linear = interval_fixed_linear(matrix, left)
    for x0 in np.linspace(-2.0, 1.0, 11):
        for x1 in np.linspace(0.5, 1.5, 9):
            assert np.all(linear.contains(matrix @ np.array([x0, x1])))


def test_affine_add_preserves_cancellation_and_product_contains_shared_symbols() -> None:
    left = generator_box(
        np.array([1.5, -0.25]),
        ("shared", "left_only"),
        np.array([[0.4, -0.2], [0.1, 0.3]]),
        np.array([0.02, 0.01]),
    )
    cancelled = affine_residual_add(left, left.negate())
    assert np.array_equal(cancelled.generators, np.zeros_like(cancelled.generators))
    right = generator_box(
        np.array([-0.75, 2.0]),
        ("shared", "right_only"),
        np.array([[0.2, 0.5], [-0.3, 0.1]]),
        np.array([0.01, 0.03]),
    )
    bounded = affine_elementwise_product(left, right)
    assert bounded.generator_ids == ("shared", "left_only", "right_only")
    rng = np.random.default_rng(20260730)
    for _ in range(500):
        symbols = {
            "shared": float(rng.uniform(-1.0, 1.0)),
            "left_only": float(rng.uniform(-1.0, 1.0)),
            "right_only": float(rng.uniform(-1.0, 1.0)),
        }
        left_tail = rng.uniform(-1.0, 1.0, 2) * left.independent_tail_radius
        right_tail = rng.uniform(-1.0, 1.0, 2) * right.independent_tail_radius
        actual = left.sample(symbols, left_tail) * right.sample(symbols, right_tail)
        assert np.all(bounded.interval().contains(actual))


def test_blockwise_l2_linear_bound_contains_independent_block_samples() -> None:
    state = BlockL2Uncertainty(
        center=np.array([1.0, -2.0, 0.5, 3.0]),
        block_starts=(0, 2),
        block_stops=(2, 4),
        block_radii=np.array([0.4, 0.7]),
    )
    matrix = np.array([[1.0, -2.0, 0.5, 3.0], [-4.0, 0.25, 1.5, -0.5]])
    bound = block_l2_fixed_linear(matrix, state)
    rng = np.random.default_rng(71)
    for _ in range(500):
        deltas = []
        for radius in state.block_radii:
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction)
            deltas.append(direction * float(radius) * float(rng.uniform(0.0, 0.99)))
        actual = matrix @ state.sample(deltas)
        assert np.all(bound.output_interval.contains(actual))


def test_rmsnorm_interval_contains_negative_region_and_dependency_samples() -> None:
    state = Interval(
        np.array([-2.0, -0.25, 0.1]),
        np.array([1.0, 0.75, 2.5]),
    )
    weight = np.array([1.25, -0.5, 2.0])
    epsilon = 1e-6
    bound = interval_rmsnorm(state, weight, epsilon)
    rng = np.random.default_rng(42)
    for _ in range(1000):
        sample = rng.uniform(state.lower, state.upper)
        actual = weight * sample / np.sqrt(np.mean(sample * sample) + epsilon)
        assert np.all(bound.contains(actual))


def test_operation_bounds_fail_closed_on_bad_shapes_and_unsupported_operation() -> None:
    with pytest.raises(UnsupportedOperationError, match="no nominal fallback"):
        ensure_supported_operation("gdn_recurrence_without_bound")
    with pytest.raises(ValueError, match="partition"):
        BlockL2Uncertainty(
            np.zeros(4), (0, 3), (2, 4), np.ones(2)
        )
    with pytest.raises(ValueError, match="epsilon"):
        interval_rmsnorm(Interval.point(np.ones(3)), np.ones(3), 0.0)

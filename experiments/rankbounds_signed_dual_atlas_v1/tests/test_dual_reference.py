from __future__ import annotations

from fractions import Fraction

import numpy as np

from dual_reference import (
    IntervalVector,
    aggregate_weighted_intervals,
    audit_direct_coordinates,
    block_l2_dot_radius,
    block_l2_radii,
    direct_pair_reference,
    exact_dyadic_direct_coefficient,
    interval_dot,
    separate_pair_reference,
)


def _case(seed: int = 20260730) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    residual = rng.integers(-63, 64, size=(32, 16)).astype(np.float64)
    residual *= np.float64(2.0**-7)
    candidate = rng.integers(-127, 128, size=32).astype(np.float64) * 2.0**-9
    competitor = rng.integers(-127, 128, size=32).astype(np.float64) * 2.0**-9
    return residual, candidate, competitor


def test_direct_d_matches_separate_t_with_containment() -> None:
    residual, candidate, competitor = _case()
    direct = direct_pair_reference(residual, candidate, competitor)
    separate = separate_pair_reference(residual, candidate, competitor)
    assert np.all(
        np.abs(direct.center - separate.center)
        <= direct.radius + separate.radius
    )


def test_integer_superaccumulator_is_contained() -> None:
    residual, candidate, competitor = _case()
    interval = direct_pair_reference(residual, candidate, competitor)
    for coordinate in (0, 3, 7, 15):
        exact = exact_dyadic_direct_coefficient(
            residual[:, coordinate], candidate, competitor
        ).as_fraction()
        assert Fraction.from_float(float(interval.lower[coordinate])) <= exact
        assert exact <= Fraction.from_float(float(interval.upper[coordinate]))


def test_independent_decimal_audit() -> None:
    residual, candidate, competitor = _case()
    rows = audit_direct_coordinates(
        residual, candidate, competitor, (0, 1, 8, 15)
    )
    assert all(row["contained"] for row in rows)
    assert all(row["decimal_agrees"] for row in rows)


def test_negative_and_sign_changing_coefficients() -> None:
    residual, candidate, competitor = _case(11)
    interval = direct_pair_reference(residual, candidate, competitor)
    assert np.any(interval.center < 0)
    assert np.any(interval.center > 0)
    assert np.all(interval.radius >= 0)


def test_blockwise_dot_containment() -> None:
    residual, candidate, competitor = _case(12)
    coefficient = direct_pair_reference(residual, candidate, competitor)
    x = np.linspace(-2.0, 3.0, coefficient.center.size)
    centre, radius = interval_dot(coefficient, x)
    exact = sum(
        (
            exact_dyadic_direct_coefficient(
                residual[:, coordinate], candidate, competitor
            ).as_fraction()
            * Fraction.from_float(float(x[coordinate]))
        )
        for coordinate in range(x.size)
    )
    assert Fraction.from_float(centre - radius) <= exact
    assert exact <= Fraction.from_float(centre + radius)

    block_radius = block_l2_radii(coefficient.radius, 4)
    l2_radius = block_l2_dot_radius(block_radius, x, 4)
    propagated = float(np.sum(coefficient.radius * np.abs(x)))
    assert l2_radius >= propagated


def test_no_false_cancellation_between_uncertainties() -> None:
    left = IntervalVector(
        np.array([1.0, -1.0]), np.array([0.25, 0.5]), "left"
    )
    right = IntervalVector(
        np.array([-1.0, 1.0]), np.array([0.25, 0.5]), "right"
    )
    combined = aggregate_weighted_intervals([left, right], [1.0, 1.0])
    assert np.all(combined.radius >= np.array([0.5, 1.0]))

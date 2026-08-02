from __future__ import annotations

from fractions import Fraction

import numpy as np

from dual_reference import IntervalVector
from pair_difference import (
    add_intervals,
    bilinear_dot_interval,
    direct_pair_from_folded_intervals,
    dual_from_folded_interval,
    folded_binary_product_row_exact,
    folded_output_row,
    routed_pair_margin_interval,
    separate_pair_from_folded_intervals,
    subtract_intervals,
)


def _fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def test_folded_output_product_contains_exact_dyadics() -> None:
    row = np.array([-3.5, 0.0, 2.0**-100, 127.0 * 2.0**-14])
    gamma = np.array([1.25, -2.0, 3.0, 0.75])
    folded = folded_output_row(row, gamma)
    for index in range(row.size):
        exact = _fraction(row[index]) * _fraction(gamma[index])
        assert _fraction(folded.lower[index]) <= exact
        assert exact <= _fraction(folded.upper[index])


def test_exact_dyadic_folded_product_has_zero_radius() -> None:
    row = np.array([-127.0 * 2.0**-14, 0.0, 2.0**-24, 31.5])
    gamma = np.array([1.25, -2.0, 3.0 * 2.0**-20, 0.75])
    folded = folded_binary_product_row_exact(row, gamma)
    assert np.all(folded.radius == 0.0)
    assert np.all(folded.lower == folded.upper)


def test_direct_d_and_separate_t_both_contain_exact_pair() -> None:
    rng = np.random.default_rng(20260730)
    residual = rng.integers(-64, 64, size=(8, 4)).astype(np.float64) * 2.0**-7
    candidate = folded_output_row(
        rng.integers(-40, 40, size=8).astype(np.float64) * 2.0**-9,
        rng.integers(-20, 20, size=8).astype(np.float64) * 2.0**-8,
    )
    competitor = folded_output_row(
        rng.integers(-40, 40, size=8).astype(np.float64) * 2.0**-9,
        rng.integers(-20, 20, size=8).astype(np.float64) * 2.0**-8,
    )
    direct = direct_pair_from_folded_intervals(
        residual, candidate, competitor
    )
    separate = separate_pair_from_folded_intervals(
        residual, candidate, competitor
    )
    for coordinate in range(residual.shape[1]):
        exact = sum(
            _fraction(residual[row, coordinate])
            * (
                _fraction(candidate.center[row])
                - _fraction(competitor.center[row])
            )
            for row in range(residual.shape[0])
        )
        # The chosen folded products are exactly representable here; both
        # independently constructed enclosures must contain the same dyadic.
        assert _fraction(direct.lower[coordinate]) <= exact
        assert exact <= _fraction(direct.upper[coordinate])
        assert _fraction(separate.lower[coordinate]) <= exact
        assert exact <= _fraction(separate.upper[coordinate])


def test_exact_final_score_dual_identity() -> None:
    rng = np.random.default_rng(91)
    base = rng.integers(-16, 16, size=6).astype(np.float64) * 2.0**-5
    residual = rng.integers(-16, 16, size=(6, 4)).astype(np.float64) * 2.0**-6
    activation = rng.integers(-16, 16, size=4).astype(np.float64) * 2.0**-5
    weight = 0.625
    candidate = folded_output_row(
        rng.integers(-8, 8, size=6).astype(np.float64) * 2.0**-4,
        np.ones(6),
    )
    competitor = folded_output_row(
        rng.integers(-8, 8, size=6).astype(np.float64) * 2.0**-4,
        np.ones(6),
    )
    d_row = direct_pair_from_folded_intervals(
        residual, candidate, competitor
    )
    base_interval = IntervalVector(base, np.zeros_like(base), "exact_base")
    center, radius = routed_pair_margin_interval(
        base_interval,
        candidate,
        competitor,
        [(weight, d_row, activation)],
    )
    hidden = base + weight * (residual @ activation)
    exact = (candidate.center - competitor.center) @ hidden
    assert center - radius <= exact <= center + radius


def test_bilinear_uncertainties_do_not_cancel() -> None:
    left = IntervalVector(
        np.array([1.0, -1.0]),
        np.array([0.25, 0.25]),
        "left",
    )
    right = IntervalVector(
        np.array([1.0, 1.0]),
        np.array([0.5, 0.5]),
        "right",
    )
    center, radius = bilinear_dot_interval(left, right)
    assert center == 0.0
    # Independent uncertainty extrema are retained despite nominal
    # cancellation of the two centre products.
    assert radius >= 1.25


def test_interval_add_and_subtract_sign_changes() -> None:
    left = IntervalVector(
        np.array([-1.0, 0.0, 1.0]),
        np.array([2.0, 0.5, 2.0]),
        "left",
    )
    right = IntervalVector(
        np.array([1.0, 0.0, -1.0]),
        np.array([2.0, 0.5, 2.0]),
        "right",
    )
    for result in (add_intervals(left, right), subtract_intervals(left, right)):
        assert np.all(result.lower <= result.upper)
        assert np.all(result.radius >= left.radius + right.radius)


def test_dual_from_interval_propagates_input_radius() -> None:
    residual = np.eye(3)
    folded = IntervalVector(
        np.array([1.0, -2.0, 3.0]),
        np.array([0.1, 0.2, 0.3]),
        "folded",
    )
    dual = dual_from_folded_interval(residual, folded)
    assert np.all(dual.lower <= folded.lower)
    assert np.all(dual.upper >= folded.upper)

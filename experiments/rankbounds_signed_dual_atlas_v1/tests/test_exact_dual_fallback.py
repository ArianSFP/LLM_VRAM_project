from __future__ import annotations

from fractions import Fraction

import numpy as np

from exact_dual_fallback import (
    EndpointDualRow,
    ExactDyadicRow,
    build_exact_direct_pair_row,
    directed_endpoint_dot,
    exact_dyadic_dot,
    fraction_to_binary64_endpoints,
)


SOURCE_SHA = "c" * 64


def test_exact_direct_pair_row_and_dot_match_rational_identity() -> None:
    residual = np.array(
        [
            [0.5, -0.25, 0.125],
            [0.75, 0.5, -0.375],
            [-0.25, 0.125, 0.625],
        ],
        dtype=np.float64,
    )
    candidate = np.array([1.0, -0.5, 0.25], dtype=np.float64)
    competitor = np.array([-0.25, 0.75, -0.5], dtype=np.float64)
    row = build_exact_direct_pair_row(residual, candidate, competitor)
    expected_coefficients = []
    for column in range(residual.shape[1]):
        expected_coefficients.append(
            sum(
                Fraction.from_float(float(residual[index, column]))
                * (
                    Fraction.from_float(float(candidate[index]))
                    - Fraction.from_float(float(competitor[index]))
                )
                for index in range(residual.shape[0])
            )
        )
    assert [
        row.coefficient(index).as_fraction() for index in range(row.dimension)
    ] == expected_coefficients

    activation = np.array([1.5, -0.75, 0.5], dtype=np.float64)
    result = exact_dyadic_dot(row, activation)
    expected_dot = sum(
        coefficient * Fraction.from_float(float(value))
        for coefficient, value in zip(
            expected_coefficients, activation, strict=True
        )
    )
    assert result.exact.as_fraction() == expected_dot
    assert result.endpoints.contains_fraction(expected_dot)


def test_nonrepresentable_dyadic_row_uses_adjacent_endpoints() -> None:
    # 1 + 2^-54 lies strictly between 1.0 and its next binary64 neighbour.
    row = ExactDyadicRow(
        (2**54 + 1, -(2**54 + 1)),
        (-54, -55),
        "synthetic_nonrepresentable_coefficients",
    )
    endpoint_row = row.to_endpoint_row()
    assert endpoint_row.lower[0] == 1.0
    assert endpoint_row.upper[0] == np.nextafter(1.0, np.inf)
    for index in range(row.dimension):
        exact = row.coefficient(index).as_fraction()
        assert Fraction.from_float(float(endpoint_row.lower[index])) <= exact
        assert exact <= Fraction.from_float(float(endpoint_row.upper[index]))


def test_directed_endpoint_dot_contains_every_sign_selected_extreme() -> None:
    row = EndpointDualRow(
        np.array([1.0, -2.0], dtype=np.float64),
        np.array([1.5, -1.5], dtype=np.float64),
        SOURCE_SHA,
        "synthetic_interval_row",
    )
    activation = np.array([-2.0, 3.0], dtype=np.float64)
    result = directed_endpoint_dot(row, activation)
    exact_lower = Fraction(-9, 1)
    exact_upper = Fraction(-13, 2)
    assert result.contains_fraction(exact_lower)
    assert result.contains_fraction(exact_upper)
    assert Fraction.from_float(result.lower) <= exact_lower
    assert exact_upper <= Fraction.from_float(result.upper)


def test_exact_dot_endpoints_cover_rounded_product_and_cancellation() -> None:
    row = ExactDyadicRow.from_binary64(
        np.array([0.1, -0.1, np.nextafter(0.0, 1.0)]),
    )
    activation = np.array([0.1, 0.1, 1.0], dtype=np.float64)
    result = exact_dyadic_dot(row, activation)
    exact = sum(
        row.coefficient(index).as_fraction()
        * Fraction.from_float(float(activation[index]))
        for index in range(row.dimension)
    )
    assert result.exact.as_fraction() == exact
    assert result.endpoints.contains_fraction(exact)


def test_verified_endpoint_conversion_handles_exact_and_inexact_values() -> None:
    exact = fraction_to_binary64_endpoints(Fraction(3, 8))
    assert exact.exact
    assert exact.lower == 0.375
    inexact = fraction_to_binary64_endpoints(Fraction(1, 10))
    assert not inexact.exact
    assert inexact.contains_fraction(Fraction(1, 10))
    assert np.nextafter(inexact.lower, np.inf) == inexact.upper

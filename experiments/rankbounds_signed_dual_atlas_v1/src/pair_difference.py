"""Outward-safe folded rows, pair differences, and signed margin identities."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from dual_reference import (
    IntervalVector,
    adjacent_rounding_radius,
    aggregate_weighted_intervals,
    interval_dot,
    transpose_matvec_interval,
)


def _finite_vector(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite vector")
    return array


def _outward_add_nonnegative(*terms: np.ndarray) -> np.ndarray:
    if not terms:
        raise ValueError("at least one term is required")
    result = np.zeros_like(np.asarray(terms[0], dtype=np.float64))
    for term in terms:
        value = np.asarray(term, dtype=np.float64)
        if value.shape != result.shape or np.any(value < 0.0):
            raise ValueError("nonnegative radius shapes differ")
        exact_zero = (result == 0.0) & (value == 0.0)
        result = np.nextafter(result + value, np.inf)
        result = np.where(exact_zero, 0.0, result)
    return result


def folded_output_row(
    output_row: np.ndarray,
    rms_weight: np.ndarray,
) -> IntervalVector:
    """Enclose ``g_j = gamma .* u_j`` from exact binary input values."""

    row = _finite_vector(output_row, "output row")
    gamma = _finite_vector(rms_weight, "RMS weight")
    if row.shape != gamma.shape:
        raise ValueError("output row and RMS weight shapes differ")
    center = np.asarray(row * gamma, dtype=np.float64)
    radius = adjacent_rounding_radius(center)
    radius = np.where((row == 0.0) | (gamma == 0.0), 0.0, radius)
    return IntervalVector(center, radius, "folded_row_product_outward")


def folded_binary_product_row_exact(
    output_row: np.ndarray,
    rms_weight: np.ndarray,
) -> IntervalVector:
    """Return a zero-radius folded row after exact dyadic-product verification.

    This is suitable for the model's widened Q8_0 values (binary16 scale
    times int8 code) and widened F32 RMS weights.  Every coordinate is checked
    with integer ratios; any binary64 product that is not exactly the real
    dyadic product blocks construction.
    """

    row = _finite_vector(output_row, "output row")
    gamma = _finite_vector(rms_weight, "RMS weight")
    if row.shape != gamma.shape:
        raise ValueError("output row and RMS weight shapes differ")
    center = np.asarray(row * gamma, dtype=np.float64)
    if not np.all(np.isfinite(center)):
        raise OverflowError("folded row product is not finite")
    for index, (left, right, result) in enumerate(
        zip(row, gamma, center, strict=True)
    ):
        if left == 0.0 or right == 0.0:
            if result != 0.0:
                raise AssertionError("zero folded factor produced nonzero")
            continue
        left_n, left_d = float(left).as_integer_ratio()
        right_n, right_d = float(right).as_integer_ratio()
        result_n, result_d = float(result).as_integer_ratio()
        if left_n * right_n * result_d != result_n * left_d * right_d:
            raise ValueError(
                f"folded product is not binary64-exact at coordinate {index}"
            )
    return IntervalVector(
        center,
        np.zeros_like(center),
        "exact_dyadic_q8_f32_folded_product",
    )


def subtract_intervals(
    left: IntervalVector,
    right: IntervalVector,
    *,
    method: str = "interval_subtraction_outward",
) -> IntervalVector:
    if left.center.shape != right.center.shape:
        raise ValueError("interval shapes differ")
    center = np.asarray(left.center - right.center, dtype=np.float64)
    rounding = adjacent_rounding_radius(center)
    rounding = np.where(
        (left.center == right.center), 0.0, rounding
    )
    radius = _outward_add_nonnegative(
        left.radius, right.radius, rounding
    )
    return IntervalVector(center, radius, method)


def add_intervals(
    left: IntervalVector,
    right: IntervalVector,
    *,
    method: str = "interval_addition_outward",
) -> IntervalVector:
    if left.center.shape != right.center.shape:
        raise ValueError("interval shapes differ")
    center = np.asarray(left.center + right.center, dtype=np.float64)
    rounding = adjacent_rounding_radius(center)
    rounding = np.where(
        (left.center == 0.0) | (right.center == 0.0), 0.0, rounding
    )
    radius = _outward_add_nonnegative(
        left.radius, right.radius, rounding
    )
    return IntervalVector(center, radius, method)


def dual_from_folded_interval(
    residual: np.ndarray,
    folded: IntervalVector,
    *,
    method: str = "T_from_folded_interval",
) -> IntervalVector:
    matrix = np.asarray(residual, dtype=np.float64)
    if matrix.ndim != 2 or folded.center.shape != (matrix.shape[0],):
        raise ValueError("residual/folded-row dimensions differ")
    return transpose_matvec_interval(
        matrix,
        folded.center,
        folded.radius,
        method=method,
    )


def direct_pair_from_folded_intervals(
    residual: np.ndarray,
    candidate: IntervalVector,
    competitor: IntervalVector,
) -> IntervalVector:
    direction = subtract_intervals(
        candidate,
        competitor,
        method="folded_candidate_minus_competitor_outward",
    )
    return dual_from_folded_interval(
        residual,
        direction,
        method="direct_D_from_folded_intervals",
    )


def separate_pair_from_folded_intervals(
    residual: np.ndarray,
    candidate: IntervalVector,
    competitor: IntervalVector,
) -> IntervalVector:
    candidate_t = dual_from_folded_interval(
        residual, candidate, method="candidate_T_outward"
    )
    competitor_t = dual_from_folded_interval(
        residual, competitor, method="competitor_T_outward"
    )
    return subtract_intervals(
        candidate_t,
        competitor_t,
        method="separate_T_candidate_minus_competitor_outward",
    )


def exact_input_matvec_interval(
    matrix: np.ndarray,
    vector: np.ndarray,
    *,
    method: str,
) -> IntervalVector:
    """Enclose ``matrix @ vector`` for exact binary input values."""

    weights = np.asarray(matrix, dtype=np.float64)
    x = _finite_vector(vector, "matvec input")
    if weights.ndim != 2 or weights.shape[1] != x.size:
        raise ValueError("matrix/input dimensions differ")
    return transpose_matvec_interval(
        weights.T,
        x,
        method=method,
    )


def weighted_route_sum(
    rows: Iterable[IntervalVector],
    routing_weights: Iterable[float],
    *,
    method: str,
) -> IntervalVector:
    result = aggregate_weighted_intervals(rows, routing_weights)
    return IntervalVector(result.center, result.radius, method)


def bilinear_dot_interval(
    left: IntervalVector,
    right: IntervalVector,
    *,
    method: str = "bilinear_dot_outward",
) -> tuple[float, float]:
    """Enclose the dot product of two componentwise intervals."""

    if left.center.shape != right.center.shape or left.center.ndim != 1:
        raise ValueError("bilinear interval shapes differ")
    center, arithmetic = interval_dot(
        IntervalVector(
            left.center,
            np.zeros_like(left.radius),
            "left_centre_only",
        ),
        right.center,
    )
    # |(a+da)(b+db)-ab| <= |a||db|+|b||da|+|da||db|.
    product_terms: list[np.ndarray] = []
    for first, second in (
        (np.abs(left.center), right.radius),
        (np.abs(right.center), left.radius),
        (left.radius, right.radius),
    ):
        product = np.nextafter(first * second, np.inf)
        product = np.where(
            (first == 0.0) | (second == 0.0),
            0.0,
            product,
        )
        if not np.all(np.isfinite(product)):
            raise OverflowError("bilinear uncertainty product overflowed")
        product_terms.append(product)
    terms = _outward_add_nonnegative(*product_terms)
    propagated_center, propagated_radius = interval_dot(
        IntervalVector(
            terms,
            np.zeros_like(terms),
            "nonnegative_bilinear_uncertainties",
        ),
        np.ones(terms.size, dtype=np.float64),
    )
    propagated = float(
        np.nextafter(
            max(0.0, propagated_center) + propagated_radius,
            np.inf,
        )
    )
    radius = float(np.nextafter(arithmetic + propagated, np.inf))
    if not math.isfinite(center) or not math.isfinite(radius):
        raise ValueError(f"{method} produced a nonfinite interval")
    return center, radius


def scalar_interval_sum(
    centers: Iterable[float],
    radii: Iterable[float],
) -> tuple[float, float]:
    center_values = np.asarray(list(centers), dtype=np.float64)
    radius_values = np.asarray(list(radii), dtype=np.float64)
    if (
        center_values.ndim != 1
        or center_values.size == 0
        or radius_values.shape != center_values.shape
        or np.any(radius_values < 0.0)
    ):
        raise ValueError("invalid scalar intervals")
    return interval_dot(
        IntervalVector(
            center_values,
            radius_values,
            "independent_scalar_intervals",
        ),
        np.ones(center_values.size, dtype=np.float64),
    )


def routed_pair_margin_interval(
    base_state: IntervalVector,
    candidate_folded: IntervalVector,
    competitor_folded: IntervalVector,
    routed_rows: Iterable[tuple[float, IntervalVector, np.ndarray]],
) -> tuple[float, float]:
    """Enclose the complete signed pair-margin dual identity."""

    direction = subtract_intervals(
        candidate_folded,
        competitor_folded,
        method="pair_folded_direction",
    )
    base_center, base_radius = bilinear_dot_interval(direction, base_state)
    centers = [base_center]
    radii = [base_radius]
    for weight, row, activation in routed_rows:
        route_weight = float(weight)
        if not math.isfinite(route_weight):
            raise ValueError("routing weight is not finite")
        dot_center, dot_radius = interval_dot(row, activation)
        product_center = float(route_weight * dot_center)
        product_rounding = (
            0.0
            if route_weight == 0.0 or dot_center == 0.0
            else float(
                adjacent_rounding_radius(
                    np.asarray([product_center], dtype=np.float64)
                )[0]
            )
        )
        product_radius = float(
            np.nextafter(
                abs(route_weight) * dot_radius + product_rounding,
                np.inf,
            )
        )
        centers.append(product_center)
        radii.append(product_radius)
    return scalar_interval_sum(centers, radii)

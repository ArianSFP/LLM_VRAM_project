"""Outward-safe reference construction for signed dual and pair rows.

The source Q8 values, binary16 scales, and F32 norm weights are all binary
rationals.  This module treats their widened binary64 representations as exact
inputs and encloses every subsequent subtraction, product, and reduction.
Ordinary BLAS output is therefore only an interval centre, never an unchecked
claim of exactness.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import math
from typing import Iterable, Sequence

import numpy as np


UNIT_ROUNDOFF = 2.0**-53
MIN_SUBNORMAL = float(np.nextafter(np.float64(0.0), np.float64(1.0)))


@dataclass(frozen=True)
class IntervalVector:
    """Componentwise binary64 centre and nonnegative absolute radius."""

    center: np.ndarray
    radius: np.ndarray
    method: str

    @property
    def lower(self) -> np.ndarray:
        nominal = self.center - self.radius
        return np.where(
            self.radius == 0.0,
            self.center,
            np.nextafter(nominal, -np.inf),
        )

    @property
    def upper(self) -> np.ndarray:
        nominal = self.center + self.radius
        return np.where(
            self.radius == 0.0,
            self.center,
            np.nextafter(nominal, np.inf),
        )

    def contains(self, values: np.ndarray) -> np.ndarray:
        exact = np.asarray(values, dtype=np.float64)
        return (exact >= self.lower) & (exact <= self.upper)


@dataclass(frozen=True)
class Dyadic:
    """Exact value ``numerator * 2**exponent``."""

    numerator: int
    exponent: int

    def as_fraction(self) -> Fraction:
        if self.exponent >= 0:
            return Fraction(self.numerator << self.exponent, 1)
        return Fraction(self.numerator, 1 << (-self.exponent))

    def as_float(self) -> float:
        return math.ldexp(float(self.numerator), self.exponent)

    def as_decimal(self, precision: int = 120) -> Decimal:
        with localcontext() as context:
            context.prec = precision
            return Decimal(self.numerator) * (Decimal(2) ** self.exponent)


def _require_finite(*arrays: np.ndarray) -> None:
    for array in arrays:
        if not np.all(np.isfinite(array)):
            raise ValueError("dual construction requires finite inputs")


def gamma(operations: int) -> float:
    """Higham's ``gamma_n`` for binary64, rounded upward."""

    if operations < 0:
        raise ValueError("operation count must be nonnegative")
    product = operations * UNIT_ROUNDOFF
    if product >= 1.0:
        raise ValueError("operation count is too large for gamma_n")
    return float(np.nextafter(product / (1.0 - product), np.inf))


def adjacent_rounding_radius(center: np.ndarray) -> np.ndarray:
    """One-ulp enclosure for an IEEE-754 correctly rounded operation."""

    value = np.asarray(center, dtype=np.float64)
    _require_finite(value)
    lower_gap = value - np.nextafter(value, -np.inf)
    upper_gap = np.nextafter(value, np.inf) - value
    return np.maximum(lower_gap, upper_gap)


def subtract_exact_floats(left: np.ndarray, right: np.ndarray) -> IntervalVector:
    """Enclose the exact-real subtraction of two binary64 input values."""

    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("subtraction shapes differ")
    _require_finite(a, b)
    centre = np.asarray(a - b, dtype=np.float64)
    _require_finite(centre)
    radius = adjacent_rounding_radius(centre)
    exact_zero = a == b
    radius = np.where(exact_zero, 0.0, radius)
    return IntervalVector(centre, radius, "ieee_adjacent_subtraction")


def _nonnegative_sum_upper(values: np.ndarray, axis: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if np.any(array < 0) or not np.all(np.isfinite(array)):
        raise ValueError("expected finite nonnegative terms")
    count = array.shape[axis]
    if count == 0:
        shape = list(array.shape)
        del shape[axis]
        return np.zeros(shape, dtype=np.float64)
    nominal = np.sum(array, axis=axis, dtype=np.float64)
    reduction = gamma(max(count - 1, 0))
    # If nominal = exact * (1 + delta), |delta| <= gamma, then
    # exact <= nominal / (1 - gamma). Add an underflow allowance.
    upper = np.nextafter(nominal / (1.0 - reduction), np.inf)
    upper = np.nextafter(upper + count * MIN_SUBNORMAL, np.inf)
    return upper


def _sum_abs_products_upper(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Upper bound ``sum_i |matrix[i,k] vector[i]|`` for every column."""

    m = np.asarray(matrix, dtype=np.float64)
    v = np.asarray(vector, dtype=np.float64)
    if m.ndim != 2 or v.shape != (m.shape[0],):
        raise ValueError("matrix/vector shape mismatch")
    _require_finite(m, v)
    product = np.abs(m) * np.abs(v)[:, None]
    if not np.all(np.isfinite(product)):
        raise OverflowError("absolute-product bound overflowed")
    product = np.nextafter(product, np.inf)
    exact_zero = (m == 0.0) | (v[:, None] == 0.0)
    product = np.where(exact_zero, 0.0, product)
    return _nonnegative_sum_upper(product, axis=0)


def transpose_matvec_interval(
    matrix: np.ndarray,
    vector_center: np.ndarray,
    vector_radius: np.ndarray | None = None,
    *,
    method: str = "float64_blas_with_outward_error",
) -> IntervalVector:
    """Enclose ``matrix.T @ vector`` with componentwise input intervals."""

    m = np.asarray(matrix, dtype=np.float64)
    center = np.asarray(vector_center, dtype=np.float64)
    if m.ndim != 2 or center.shape != (m.shape[0],):
        raise ValueError("matrix/vector shape mismatch")
    radius_in = (
        np.zeros_like(center)
        if vector_radius is None
        else np.asarray(vector_radius, dtype=np.float64)
    )
    if radius_in.shape != center.shape or np.any(radius_in < 0):
        raise ValueError("invalid input radius")
    _require_finite(m, center, radius_in)

    result = np.asarray(m.T @ center, dtype=np.float64)
    _require_finite(result)
    absolute_center_dot = _sum_abs_products_upper(m, center)
    # One rounded product and one rounded accumulation per term is a
    # conservative BLAS-order-independent operation count.
    arithmetic = gamma(2 * m.shape[0] + 1) * absolute_center_dot
    arithmetic = np.nextafter(
        arithmetic + (2 * m.shape[0] + 1) * MIN_SUBNORMAL, np.inf
    )
    propagated = _sum_abs_products_upper(m, radius_in)
    total = np.nextafter(arithmetic + propagated, np.inf)
    exact_zero = np.all((m == 0.0) | (center[:, None] == 0.0), axis=0)
    if not np.any(radius_in):
        total = np.where(exact_zero, 0.0, total)
    return IntervalVector(result, total, method)


def dual_row_reference(residual: np.ndarray, folded_row: np.ndarray) -> IntervalVector:
    """Reference ``T = R.T @ g``."""

    return transpose_matvec_interval(
        residual, folded_row, method="separate_T_float64_outward"
    )


def direct_pair_reference(
    residual: np.ndarray,
    candidate_folded_row: np.ndarray,
    competitor_folded_row: np.ndarray,
) -> IntervalVector:
    """Reference ``D = R.T @ (g_d - g_j)`` computed directly."""

    difference = subtract_exact_floats(candidate_folded_row, competitor_folded_row)
    return transpose_matvec_interval(
        residual,
        difference.center,
        difference.radius,
        method="direct_D_float64_outward",
    )


def separate_pair_reference(
    residual: np.ndarray,
    candidate_folded_row: np.ndarray,
    competitor_folded_row: np.ndarray,
) -> IntervalVector:
    """Reference ``D`` obtained by subtracting two separately built ``T`` rows."""

    candidate = dual_row_reference(residual, candidate_folded_row)
    competitor = dual_row_reference(residual, competitor_folded_row)
    difference = subtract_exact_floats(candidate.center, competitor.center)
    radius = np.nextafter(
        candidate.radius + competitor.radius + difference.radius, np.inf
    )
    return IntervalVector(
        difference.center, radius, "separate_T_then_subtract_outward"
    )


def interval_dot(
    coefficient: IntervalVector,
    activation: np.ndarray,
) -> tuple[float, float]:
    """Enclose a signed row dot exact binary64 activation values."""

    x = np.asarray(activation, dtype=np.float64)
    if coefficient.center.shape != x.shape:
        raise ValueError("coefficient/activation shape mismatch")
    wrapped = transpose_matvec_interval(
        coefficient.center[:, None],
        x,
        np.zeros_like(x),
        method="interval_row_dot",
    )
    propagated = float(_sum_abs_products_upper(
        coefficient.radius[:, None], x
    )[0])
    return float(wrapped.center[0]), float(
        np.nextafter(wrapped.radius[0] + propagated, np.inf)
    )


def block_l2_radii(radius: np.ndarray, block_size: int) -> np.ndarray:
    """Outward L2 norm of componentwise radii for contiguous blocks."""

    values = np.asarray(radius, dtype=np.float64)
    if values.ndim != 1 or block_size <= 0 or values.size % block_size:
        raise ValueError("invalid block partition")
    blocks = values.reshape(-1, block_size)
    scale = np.max(np.abs(blocks), axis=1)
    result = np.zeros(blocks.shape[0], dtype=np.float64)
    nonzero = scale > 0.0
    if np.any(nonzero):
        normalized = np.nextafter(
            np.abs(blocks[nonzero]) / scale[nonzero, None],
            np.inf,
        )
        normalized = np.where(blocks[nonzero] == 0.0, 0.0, normalized)
        square = np.nextafter(normalized * normalized, np.inf)
        square = np.where(normalized == 0.0, 0.0, square)
        summed = _nonnegative_sum_upper(square, axis=1)
        norm = np.nextafter(np.sqrt(summed), np.inf)
        result[nonzero] = np.nextafter(scale[nonzero] * norm, np.inf)
    return result


def block_l2_dot_radius(
    coefficient_block_radii: np.ndarray,
    activation: np.ndarray,
    block_size: int,
) -> float:
    x = np.asarray(activation, dtype=np.float64)
    radii = np.asarray(coefficient_block_radii, dtype=np.float64)
    if x.ndim != 1 or block_size <= 0 or x.size % block_size:
        raise ValueError("invalid activation partition")
    if radii.shape != (x.size // block_size,):
        raise ValueError("block radius count mismatch")
    x_norm = block_l2_radii(np.abs(x), block_size)
    products = np.nextafter(radii * x_norm, np.inf)
    products = np.where((radii == 0.0) | (x_norm == 0.0), 0.0, products)
    return float(_nonnegative_sum_upper(products, axis=0))


def _float_dyadic(value: float) -> tuple[int, int]:
    if not math.isfinite(value):
        raise ValueError("dyadic audit requires finite values")
    numerator, denominator = float(value).as_integer_ratio()
    exponent = -(denominator.bit_length() - 1)
    if denominator != 1 << (-exponent):
        raise AssertionError("binary64 denominator is not a power of two")
    return numerator, exponent


def _add_dyadic(
    total_numerator: int,
    total_exponent: int,
    numerator: int,
    exponent: int,
) -> tuple[int, int]:
    if numerator == 0:
        return total_numerator, total_exponent
    if total_numerator == 0:
        return numerator, exponent
    if exponent < total_exponent:
        total_numerator <<= total_exponent - exponent
        total_exponent = exponent
    elif exponent > total_exponent:
        numerator <<= exponent - total_exponent
    return total_numerator + numerator, total_exponent


def exact_dyadic_direct_coefficient(
    residual_column: np.ndarray,
    candidate_folded_row: np.ndarray,
    competitor_folded_row: np.ndarray,
) -> Dyadic:
    """Integer-superaccumulator audit of one direct-D coefficient."""

    r = np.asarray(residual_column, dtype=np.float64)
    candidate = np.asarray(candidate_folded_row, dtype=np.float64)
    competitor = np.asarray(competitor_folded_row, dtype=np.float64)
    if r.ndim != 1 or candidate.shape != r.shape or competitor.shape != r.shape:
        raise ValueError("dyadic coefficient shapes differ")
    _require_finite(r, candidate, competitor)
    total_numerator = 0
    total_exponent = 0
    for rv, cv, jv in zip(r, candidate, competitor, strict=True):
        rn, re = _float_dyadic(float(rv))
        for sign, value in ((1, float(cv)), (-1, float(jv))):
            vn, ve = _float_dyadic(value)
            total_numerator, total_exponent = _add_dyadic(
                total_numerator,
                total_exponent,
                sign * rn * vn,
                re + ve,
            )
    return Dyadic(total_numerator, total_exponent)


def decimal_direct_coefficient(
    residual_column: np.ndarray,
    candidate_folded_row: np.ndarray,
    competitor_folded_row: np.ndarray,
    *,
    precision: int = 120,
) -> Decimal:
    """Independent Decimal accumulation from exact binary64 inputs."""

    r = np.asarray(residual_column, dtype=np.float64)
    candidate = np.asarray(candidate_folded_row, dtype=np.float64)
    competitor = np.asarray(competitor_folded_row, dtype=np.float64)
    if r.ndim != 1 or candidate.shape != r.shape or competitor.shape != r.shape:
        raise ValueError("Decimal coefficient shapes differ")
    with localcontext() as context:
        context.prec = precision
        total = Decimal(0)
        for rv, cv, jv in zip(r, candidate, competitor, strict=True):
            total += Decimal.from_float(float(rv)) * (
                Decimal.from_float(float(cv)) - Decimal.from_float(float(jv))
            )
        return +total


def audit_direct_coordinates(
    residual: np.ndarray,
    candidate_folded_row: np.ndarray,
    competitor_folded_row: np.ndarray,
    coordinates: Sequence[int],
) -> list[dict[str, object]]:
    """Compare outward reference, integer superaccumulator, and Decimal."""

    reference = direct_pair_reference(
        residual, candidate_folded_row, competitor_folded_row
    )
    rows: list[dict[str, object]] = []
    for coordinate in coordinates:
        if not 0 <= coordinate < residual.shape[1]:
            raise IndexError(coordinate)
        dyadic = exact_dyadic_direct_coefficient(
            residual[:, coordinate],
            candidate_folded_row,
            competitor_folded_row,
        )
        decimal = decimal_direct_coefficient(
            residual[:, coordinate],
            candidate_folded_row,
            competitor_folded_row,
        )
        exact_fraction = dyadic.as_fraction()
        lower = Fraction.from_float(float(reference.lower[coordinate]))
        upper = Fraction.from_float(float(reference.upper[coordinate]))
        contained = lower <= exact_fraction <= upper
        decimal_agrees = decimal == dyadic.as_decimal(precision=120)
        rows.append(
            {
                "coordinate": int(coordinate),
                "center": float(reference.center[coordinate]),
                "radius": float(reference.radius[coordinate]),
                "lower": float(reference.lower[coordinate]),
                "upper": float(reference.upper[coordinate]),
                "dyadic_numerator": str(dyadic.numerator),
                "dyadic_exponent": int(dyadic.exponent),
                "dyadic_float": dyadic.as_float(),
                "decimal": str(decimal),
                "contained": bool(contained),
                "decimal_agrees": bool(decimal_agrees),
            }
        )
    return rows


def aggregate_weighted_intervals(
    intervals: Iterable[IntervalVector],
    weights: Iterable[float],
) -> IntervalVector:
    """Fail-closed aggregation; independent radii are never cancelled."""

    rows = list(intervals)
    route_weights = [float(value) for value in weights]
    if len(rows) != len(route_weights) or not rows:
        raise ValueError("interval/weight counts differ or are empty")
    shape = rows[0].center.shape
    if any(row.center.shape != shape for row in rows):
        raise ValueError("interval shapes differ")
    centre_terms: list[np.ndarray] = []
    radius_terms: list[np.ndarray] = []
    for weight, row in zip(route_weights, rows, strict=True):
        if not math.isfinite(weight):
            raise ValueError("interval weight is not finite")
        product = np.asarray(weight * row.center, dtype=np.float64)
        _require_finite(product)
        product_round = adjacent_rounding_radius(product)
        product_round = np.where(
            (weight == 0.0) | (row.center == 0.0),
            0.0,
            product_round,
        )
        propagated = np.nextafter(abs(weight) * row.radius, np.inf)
        propagated = np.where(
            (weight == 0.0) | (row.radius == 0.0),
            0.0,
            propagated,
        )
        centre_terms.append(product)
        combined_radius = np.nextafter(
            propagated + product_round, np.inf
        )
        combined_radius = np.where(
            (propagated == 0.0) & (product_round == 0.0),
            0.0,
            combined_radius,
        )
        radius_terms.append(combined_radius)
    centres = np.vstack(centre_terms)
    radii = np.vstack(radius_terms)
    centre = np.sum(centres, axis=0, dtype=np.float64)
    centre_round = gamma(len(rows)) * _nonnegative_sum_upper(
        np.abs(centres), axis=0
    )
    radius = np.nextafter(
        _nonnegative_sum_upper(radii, axis=0) + centre_round, np.inf
    )
    return IntervalVector(centre, radius, "weighted_independent_intervals")

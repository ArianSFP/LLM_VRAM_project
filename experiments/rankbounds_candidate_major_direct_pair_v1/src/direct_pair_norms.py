"""Outward-rounded direct-pair residual norms.

The routines in this module treat every supplied finite binary floating-point
value as an exact real number.  Returned radii are rounded toward ``+inf`` in
the requested storage/arithmetic format.  The implementation deliberately
uses serial nonnegative reductions: this is slower than an unchecked BLAS
norm, but its rounding contract is simple and reproducible.

Only IEEE binary32 and binary64 are supported.  Positive overflow fails
closed to ``+inf``; NaNs and negative radii are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

import numpy as np


SUPPORTED_DTYPES: Final[tuple[np.dtype, ...]] = (
    np.dtype(np.float32),
    np.dtype(np.float64),
)


class BoundArithmeticError(ValueError):
    """Raised when an operand cannot participate in a sound radius bound."""


def normalise_float_dtype(dtype: object = np.float64) -> np.dtype:
    """Return a supported IEEE floating dtype."""

    resolved = np.dtype(dtype)
    if resolved not in SUPPORTED_DTYPES:
        raise TypeError("outward arithmetic supports only float32 and float64")
    return resolved


def _scalar_or_array(value: np.ndarray) -> float | np.ndarray:
    if value.ndim == 0:
        return float(value)
    return value


def _as_finite_float64(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise BoundArithmeticError(f"{name} must contain only finite values")
    return result


def cast_nonnegative_upper(
    value: object, dtype: object = np.float64
) -> float | np.ndarray:
    """Cast a nonnegative binary64 value upward to ``dtype``.

    A finite value that exceeds binary32 range becomes ``+inf``, which is a
    valid fail-closed upper bound.
    """

    target_dtype = normalise_float_dtype(dtype)
    source = np.asarray(value, dtype=np.float64)
    if np.any(np.isnan(source)) or np.any(source < 0.0):
        raise BoundArithmeticError("upper-bound operands must be nonnegative")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        cast = source.astype(target_dtype)
    cast_as_f64 = cast.astype(np.float64)
    needs_increment = np.isfinite(source) & (cast_as_f64 < source)
    if np.any(needs_increment):
        toward = np.asarray(np.inf, dtype=target_dtype)
        incremented = np.nextafter(cast, toward)
        cast = np.where(needs_increment, incremented, cast).astype(
            target_dtype, copy=False
        )
    return _scalar_or_array(np.asarray(cast))


def _next_up_nonnegative(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    result = np.asarray(value, dtype=dtype)
    toward = np.asarray(np.inf, dtype=dtype)
    return np.nextafter(result, toward).astype(dtype, copy=False)


def _next_down_nonnegative(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    result = np.asarray(value, dtype=dtype)
    toward = np.asarray(-np.inf, dtype=dtype)
    stepped = np.nextafter(result, toward)
    return np.maximum(stepped, np.asarray(0.0, dtype=dtype)).astype(
        dtype, copy=False
    )


def nonnegative_add_upper(
    left: object, right: object, dtype: object = np.float64
) -> float | np.ndarray:
    """Outward upper bound for a nonnegative addition."""

    target_dtype = normalise_float_dtype(dtype)
    a = np.asarray(cast_nonnegative_upper(left, target_dtype), dtype=target_dtype)
    b = np.asarray(cast_nonnegative_upper(right, target_dtype), dtype=target_dtype)
    exact_zero = (a == 0.0) & (b == 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rounded = np.add(a, b, dtype=target_dtype)
    upper = _next_up_nonnegative(rounded, target_dtype)
    upper = np.where(exact_zero, np.asarray(0.0, dtype=target_dtype), upper)
    return _scalar_or_array(upper)


def nonnegative_multiply_upper(
    left: object, right: object, dtype: object = np.float64
) -> float | np.ndarray:
    """Outward upper bound for a nonnegative multiplication."""

    target_dtype = normalise_float_dtype(dtype)
    a = np.asarray(cast_nonnegative_upper(left, target_dtype), dtype=target_dtype)
    b = np.asarray(cast_nonnegative_upper(right, target_dtype), dtype=target_dtype)
    zero = (a == 0.0) | (b == 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rounded = np.multiply(a, b, dtype=target_dtype)
    rounded = np.where(zero, np.asarray(0.0, dtype=target_dtype), rounded)
    upper = _next_up_nonnegative(rounded, target_dtype)
    upper = np.where(zero, np.asarray(0.0, dtype=target_dtype), upper)
    return _scalar_or_array(upper)


def _nonnegative_multiply_lower(
    left: np.ndarray, right: np.ndarray, dtype: np.dtype
) -> np.ndarray:
    """Directed lower product used to verify monotone root enclosures."""

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rounded = np.multiply(left, right, dtype=dtype)
    zero = (left == 0.0) | (right == 0.0)
    rounded = np.where(zero, np.asarray(0.0, dtype=dtype), rounded)
    return _next_down_nonnegative(rounded, dtype)


def sum_nonnegative_upper(
    value: object,
    *,
    axis: int | None = None,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Serial outward sum of nonnegative values."""

    target_dtype = normalise_float_dtype(dtype)
    array = np.asarray(
        cast_nonnegative_upper(value, target_dtype), dtype=target_dtype
    )
    if axis is None:
        terms = array.reshape(-1)
        total = np.asarray(0.0, dtype=target_dtype)
        for term in terms:
            total = np.asarray(
                nonnegative_add_upper(total, term, target_dtype),
                dtype=target_dtype,
            )
        return float(total)
    resolved_axis = int(axis)
    if resolved_axis < 0:
        resolved_axis += array.ndim
    if resolved_axis < 0 or resolved_axis >= array.ndim:
        raise ValueError(f"axis {axis} is out of range for ndim {array.ndim}")
    moved = np.moveaxis(array, resolved_axis, -1)
    total = np.zeros(moved.shape[:-1], dtype=target_dtype)
    for index in range(moved.shape[-1]):
        total = np.asarray(
            nonnegative_add_upper(total, moved[..., index], target_dtype),
            dtype=target_dtype,
        )
    return _scalar_or_array(total)


def sqrt_upper(value: object, dtype: object = np.float64) -> float | np.ndarray:
    """Verified outward square root of a nonnegative upper operand.

    The libm result is only a starting point.  A directed-lower square proves
    that each returned value is above the exact root.  If eight adjacent-float
    corrections do not establish that proof, the element becomes ``+inf``.
    """

    target_dtype = normalise_float_dtype(dtype)
    source = np.asarray(
        cast_nonnegative_upper(value, target_dtype), dtype=target_dtype
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        candidate = np.sqrt(source).astype(target_dtype, copy=False)
    candidate = _next_up_nonnegative(candidate, target_dtype)
    finite_positive = np.isfinite(source) & (source > 0.0)
    unresolved = finite_positive.copy()
    toward = np.asarray(np.inf, dtype=target_dtype)
    for _ in range(8):
        square_lower = _nonnegative_multiply_lower(
            candidate, candidate, target_dtype
        )
        unresolved = finite_positive & (square_lower < source)
        if not np.any(unresolved):
            break
        candidate = np.where(
            unresolved, np.nextafter(candidate, toward), candidate
        ).astype(target_dtype, copy=False)
    if np.any(unresolved):
        candidate = np.where(unresolved, toward, candidate).astype(
            target_dtype, copy=False
        )
    candidate = np.where(source == 0.0, source, candidate)
    candidate = np.where(np.isposinf(source), source, candidate)
    return _scalar_or_array(candidate)


def cube_root_upper(
    value: object, dtype: object = np.float64
) -> float | np.ndarray:
    """Verified outward cube root for nonnegative operands."""

    target_dtype = normalise_float_dtype(dtype)
    source = np.asarray(
        cast_nonnegative_upper(value, target_dtype), dtype=target_dtype
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        candidate = np.asarray(np.cbrt(source), dtype=target_dtype)
    candidate = _next_up_nonnegative(candidate, target_dtype)
    finite_positive = np.isfinite(source) & (source > 0.0)
    unresolved = finite_positive.copy()
    toward = np.asarray(np.inf, dtype=target_dtype)
    for _ in range(8):
        square_lower = _nonnegative_multiply_lower(
            candidate, candidate, target_dtype
        )
        cube_lower = _nonnegative_multiply_lower(
            square_lower, candidate, target_dtype
        )
        unresolved = finite_positive & (cube_lower < source)
        if not np.any(unresolved):
            break
        candidate = np.where(
            unresolved, np.nextafter(candidate, toward), candidate
        ).astype(target_dtype, copy=False)
    if np.any(unresolved):
        candidate = np.where(unresolved, toward, candidate).astype(
            target_dtype, copy=False
        )
    candidate = np.where(source == 0.0, source, candidate)
    candidate = np.where(np.isposinf(source), source, candidate)
    return _scalar_or_array(candidate)


def lp_norms_upper(
    value: object,
    p: float,
    *,
    axis: int = -1,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Outward Lp norms for p in {1, 4/3, 2, 4, infinity}.

    For p=4/3, component cube roots are first proven upward, after which only
    nonnegative outward products, sums, and square roots are used.
    """

    target_dtype = normalise_float_dtype(dtype)
    source = np.asarray(value, dtype=np.float64)
    if np.any(np.isnan(source)):
        raise BoundArithmeticError("value must not contain NaN")
    if source.ndim == 0:
        raise BoundArithmeticError("a norm operand must have an axis")
    resolved_axis = int(axis)
    if resolved_axis < 0:
        resolved_axis += source.ndim
    if resolved_axis < 0 or resolved_axis >= source.ndim:
        raise ValueError(f"axis {axis} is out of range for ndim {source.ndim}")
    magnitude = np.asarray(
        cast_nonnegative_upper(np.abs(source), target_dtype), dtype=target_dtype
    )
    if p == 1 or p == 1.0:
        return sum_nonnegative_upper(
            magnitude, axis=resolved_axis, dtype=target_dtype
        )
    if math.isinf(float(p)) and float(p) > 0:
        result = np.max(magnitude, axis=resolved_axis)
        return _scalar_or_array(np.asarray(result, dtype=target_dtype))
    if p == 2 or p == 2.0:
        squares = np.asarray(
            nonnegative_multiply_upper(magnitude, magnitude, target_dtype),
            dtype=target_dtype,
        )
        total = sum_nonnegative_upper(
            squares, axis=resolved_axis, dtype=target_dtype
        )
        return sqrt_upper(total, target_dtype)
    if p == 4 or p == 4.0:
        squares = np.asarray(
            nonnegative_multiply_upper(magnitude, magnitude, target_dtype),
            dtype=target_dtype,
        )
        fourth = np.asarray(
            nonnegative_multiply_upper(squares, squares, target_dtype),
            dtype=target_dtype,
        )
        total = sum_nonnegative_upper(
            fourth, axis=resolved_axis, dtype=target_dtype
        )
        return sqrt_upper(sqrt_upper(total, target_dtype), target_dtype)
    if math.isclose(float(p), 4.0 / 3.0, rel_tol=0.0, abs_tol=1e-15):
        roots = np.asarray(cube_root_upper(magnitude, target_dtype))
        squares = np.asarray(
            nonnegative_multiply_upper(roots, roots, target_dtype),
            dtype=target_dtype,
        )
        fourth = np.asarray(
            nonnegative_multiply_upper(squares, squares, target_dtype),
            dtype=target_dtype,
        )
        total = sum_nonnegative_upper(
            fourth, axis=resolved_axis, dtype=target_dtype
        )
        fourth_root = sqrt_upper(sqrt_upper(total, target_dtype), target_dtype)
        square = nonnegative_multiply_upper(
            fourth_root, fourth_root, target_dtype
        )
        return nonnegative_multiply_upper(square, fourth_root, target_dtype)
    raise ValueError("p must be one of 1, 4/3, 2, 4, or infinity")


@dataclass(frozen=True)
class PairDifference:
    """Nominal pair centre and a componentwise absolute enclosure."""

    centre: np.ndarray
    absolute_upper: np.ndarray
    dtype: str


def _broadcast_radius(radius: object | None, shape: tuple[int, ...], name: str) -> np.ndarray:
    if radius is None:
        return np.zeros(shape, dtype=np.float64)
    value = np.asarray(radius, dtype=np.float64)
    if np.any(np.isnan(value)) or np.any(value < 0.0):
        raise BoundArithmeticError(f"{name} must be nonnegative and non-NaN")
    try:
        return np.broadcast_to(value, shape)
    except ValueError as error:
        raise BoundArithmeticError(f"{name} cannot broadcast to row shape") from error


def direct_pair_difference(
    candidate: object,
    competitors: object,
    *,
    candidate_radius: object | None = None,
    competitor_radius: object | None = None,
    dtype: object = np.float64,
) -> PairDifference:
    """Enclose ``candidate - competitors`` component by component.

    ``candidate`` has shape ``[D]``.  ``competitors`` may have shape ``[D]``
    or ``[..., D]``.  Optional radii describe componentwise uncertainty in
    the supplied row centres.
    """

    target_dtype = normalise_float_dtype(dtype)
    row = _as_finite_float64(candidate, name="candidate")
    others = _as_finite_float64(competitors, name="competitors")
    if row.ndim != 1 or others.ndim < 1 or others.shape[-1] != row.shape[0]:
        raise BoundArithmeticError("candidate/competitor row shapes differ")
    broadcast_row = np.broadcast_to(row, others.shape)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        centre = np.subtract(broadcast_row, others, dtype=np.float64)
    exact_zero = broadcast_row == others
    lower = np.nextafter(centre, -np.inf)
    upper = np.nextafter(centre, np.inf)
    lower = np.where(exact_zero, 0.0, lower)
    upper = np.where(exact_zero, 0.0, upper)
    magnitude = np.maximum(np.abs(lower), np.abs(upper))

    candidate_uncertainty = _broadcast_radius(
        candidate_radius, row.shape, "candidate_radius"
    )
    candidate_uncertainty = np.broadcast_to(candidate_uncertainty, others.shape)
    competitor_uncertainty = _broadcast_radius(
        competitor_radius, others.shape, "competitor_radius"
    )
    uncertainty = np.asarray(
        nonnegative_add_upper(
            candidate_uncertainty, competitor_uncertainty, np.float64
        ),
        dtype=np.float64,
    )
    magnitude = np.asarray(
        nonnegative_add_upper(magnitude, uncertainty, np.float64),
        dtype=np.float64,
    )
    magnitude = np.asarray(
        cast_nonnegative_upper(magnitude, target_dtype), dtype=target_dtype
    )
    return PairDifference(
        centre=np.ascontiguousarray(centre),
        absolute_upper=np.ascontiguousarray(magnitude),
        dtype=target_dtype.name,
    )


def direct_pair_l2_norms_upper(
    candidate: object,
    competitors: object,
    *,
    candidate_radius: object | None = None,
    competitor_radius: object | None = None,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Return direct-pair L2 norm upper bounds for one or many rows."""

    pair = direct_pair_difference(
        candidate,
        competitors,
        candidate_radius=candidate_radius,
        competitor_radius=competitor_radius,
        dtype=dtype,
    )
    return lp_norms_upper(pair.absolute_upper, 2.0, dtype=dtype)


def direct_pair_l2_norm_upper(
    candidate: object,
    competitor: object,
    **kwargs: object,
) -> float:
    """Singular-row convenience wrapper for ``direct_pair_l2_norms_upper``."""

    value = np.asarray(
        direct_pair_l2_norms_upper(candidate, competitor, **kwargs),
        dtype=np.float64,
    )
    if value.ndim != 0:
        raise BoundArithmeticError("singular direct-pair wrapper received a batch")
    return float(value)


def rowwise_triangle_l2_norms_upper(
    candidate: object,
    competitors: object,
    *,
    candidate_radius: object | None = None,
    competitor_radius: object | None = None,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Return ``||candidate||_2 + ||competitor||_2`` upper bounds."""

    target_dtype = normalise_float_dtype(dtype)
    row = _as_finite_float64(candidate, name="candidate")
    others = _as_finite_float64(competitors, name="competitors")
    if row.ndim != 1 or others.ndim < 1 or others.shape[-1] != row.size:
        raise BoundArithmeticError("candidate/competitor row shapes differ")
    row_radius = _broadcast_radius(candidate_radius, row.shape, "candidate_radius")
    other_radius = _broadcast_radius(
        competitor_radius, others.shape, "competitor_radius"
    )
    row_magnitude = np.asarray(
        nonnegative_add_upper(np.abs(row), row_radius, np.float64)
    )
    other_magnitude = np.asarray(
        nonnegative_add_upper(np.abs(others), other_radius, np.float64)
    )
    row_norm = lp_norms_upper(row_magnitude, 2.0, dtype=target_dtype)
    other_norm = lp_norms_upper(other_magnitude, 2.0, dtype=target_dtype)
    return nonnegative_add_upper(row_norm, other_norm, target_dtype)


def direct_pair_l2_dot_bound(
    candidate: object,
    competitors: object,
    activation: object,
    *,
    candidate_radius: object | None = None,
    competitor_radius: object | None = None,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Cauchy bound for direct-pair residual dots."""

    target_dtype = normalise_float_dtype(dtype)
    pair_norm = direct_pair_l2_norms_upper(
        candidate,
        competitors,
        candidate_radius=candidate_radius,
        competitor_radius=competitor_radius,
        dtype=target_dtype,
    )
    x = _as_finite_float64(activation, name="activation")
    if x.ndim != 1 or x.size != np.asarray(candidate).size:
        raise BoundArithmeticError("activation shape differs from row shape")
    x_norm = lp_norms_upper(x, 2.0, dtype=target_dtype)
    return nonnegative_multiply_upper(pair_norm, x_norm, target_dtype)


__all__ = [
    "BoundArithmeticError",
    "PairDifference",
    "SUPPORTED_DTYPES",
    "cast_nonnegative_upper",
    "cube_root_upper",
    "direct_pair_difference",
    "direct_pair_l2_dot_bound",
    "direct_pair_l2_norm_upper",
    "direct_pair_l2_norms_upper",
    "lp_norms_upper",
    "nonnegative_add_upper",
    "nonnegative_multiply_upper",
    "normalise_float_dtype",
    "rowwise_triangle_l2_norms_upper",
    "sqrt_upper",
    "sum_nonnegative_upper",
]

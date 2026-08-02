"""Exact rounding-cell tests for IEEE float16 and float32 targets."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np


SUPPORTED_DTYPES = (np.dtype(np.float16), np.dtype(np.float32))


def target_dtype(value: str | np.dtype | type) -> np.dtype:
    dtype = np.dtype(value)
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError("target dtype must be float16 or float32")
    return dtype


def round_to_target(values: np.ndarray | float, dtype: str | np.dtype) -> np.ndarray:
    return np.asarray(values, dtype=target_dtype(dtype))


def same_target_bits(
    left: np.ndarray | float,
    right: np.ndarray | float,
    dtype: str | np.dtype,
) -> np.ndarray:
    """Compare target values by IEEE payload bits, including signed zero."""

    dt = target_dtype(dtype)
    unsigned = np.uint16 if dt == np.dtype(np.float16) else np.uint32
    left_values, right_values = np.broadcast_arrays(
        np.asarray(left, dtype=dt), np.asarray(right, dtype=dt)
    )
    return left_values.view(unsigned) == right_values.view(unsigned)


def _raw_even(value: np.generic, dtype: np.dtype) -> bool:
    if dtype == np.dtype(np.float16):
        bits = np.asarray(value, dtype=dtype).view(np.uint16).item()
    else:
        bits = np.asarray(value, dtype=dtype).view(np.uint32).item()
    return (int(bits) & 1) == 0


def _finite_overflow_boundary(sign: int, dtype: np.dtype) -> float:
    finfo = np.finfo(dtype)
    maximum = float(finfo.max)
    previous = float(
        np.nextafter(np.asarray(finfo.max, dtype=dtype), np.asarray(0, dtype=dtype))
    )
    boundary = maximum + 0.5 * (maximum - previous)
    return boundary if sign > 0 else -boundary


@dataclass(frozen=True)
class RoundingCell:
    value: float
    lower: float
    upper: float
    lower_closed: bool
    upper_closed: bool

    def contains_interval(self, lower: float, upper: float) -> bool:
        if np.isnan(lower) or np.isnan(upper) or lower > upper:
            return False
        lower_ok = lower > self.lower or (
            lower == self.lower and self.lower_closed
        )
        upper_ok = upper < self.upper or (
            upper == self.upper and self.upper_closed
        )
        return bool(lower_ok and upper_ok)


def rounding_cell(value: float | np.generic, dtype: str | np.dtype) -> RoundingCell:
    """Return the exact real interval rounding to one target value.

    Midpoints are exactly representable in float64 for float16/float32 target
    values.  Overflow boundaries use the hypothetical next finite spacing.
    """

    dt = target_dtype(dtype)
    z_t = np.asarray(value, dtype=dt)[()]
    z = float(z_t)
    if np.isnan(z):
        raise ValueError("NaN has no unique rounding cell")

    if np.isposinf(z):
        lower = _finite_overflow_boundary(1, dt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lower_closed = bool(np.asarray(lower, dtype=dt)[()] == z_t)
        return RoundingCell(z, lower, np.inf, lower_closed, True)
    if np.isneginf(z):
        upper = _finite_overflow_boundary(-1, dt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            upper_closed = bool(np.asarray(upper, dtype=dt)[()] == z_t)
        return RoundingCell(z, -np.inf, upper, True, upper_closed)

    # Signed zero needs a split cell when exact target bits matter. A
    # mathematical exact zero rounds to +0; strictly negative values that
    # underflow round to -0. Treating both zeros as one cell could falsely
    # certify an output bit pattern.
    if z == 0.0:
        smallest = float(
            np.nextafter(
                np.asarray(0.0, dtype=dt),
                np.asarray(np.inf, dtype=dt),
                dtype=dt,
            )
        )
        if bool(np.signbit(z_t)):
            return RoundingCell(z, -0.5 * smallest, -0.0, True, False)
        return RoundingCell(z, 0.0, 0.5 * smallest, True, True)

    neg_inf = np.asarray(-np.inf, dtype=dt)
    pos_inf = np.asarray(np.inf, dtype=dt)
    previous_t = np.nextafter(z_t, neg_inf, dtype=dt)
    next_t = np.nextafter(z_t, pos_inf, dtype=dt)
    previous = float(previous_t)
    following = float(next_t)

    if np.isneginf(previous):
        lower = _finite_overflow_boundary(-1, dt)
    else:
        lower = previous + 0.5 * (z - previous)
    if np.isposinf(following):
        upper = _finite_overflow_boundary(1, dt)
    else:
        upper = z + 0.5 * (following - z)

    even = _raw_even(z_t, dt)
    lower_closed = even
    upper_closed = even

    if np.isneginf(previous):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lower_closed = bool(np.asarray(lower, dtype=dt)[()] == z_t)
    if np.isposinf(following):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            upper_closed = bool(np.asarray(upper, dtype=dt)[()] == z_t)

    return RoundingCell(z, lower, upper, lower_closed, upper_closed)


@dataclass(frozen=True)
class RoundingCellArrays:
    """Vectorized exact rounding cells for already-declared target values."""

    value: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    lower_closed: np.ndarray
    upper_closed: np.ndarray

    def contains_points(self, values: np.ndarray) -> np.ndarray:
        points = np.broadcast_to(
            np.asarray(values, dtype=np.float64), self.value.shape
        )
        lower_ok = (points > self.lower) | (
            (points == self.lower) & self.lower_closed
        )
        upper_ok = (points < self.upper) | (
            (points == self.upper) & self.upper_closed
        )
        return (
            np.isfinite(points)
            & ~np.isnan(self.value)
            & lower_ok
            & upper_ok
        )


def rounding_cells(
    values: np.ndarray,
    dtype: str | np.dtype,
) -> RoundingCellArrays:
    """Return exact rounding-cell endpoints for an array of target values.

    This is the vector counterpart of :func:`rounding_cell`.  It preserves
    signed-zero cells and the tie-to-even open/closed endpoint semantics.
    """

    dt = target_dtype(dtype)
    targets = np.asarray(values, dtype=dt)
    if np.any(np.isnan(targets)):
        raise ValueError("NaN has no unique rounding cell")
    z = targets.astype(np.float64)
    negative_infinity = np.asarray(-np.inf, dtype=dt)
    positive_infinity = np.asarray(np.inf, dtype=dt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        previous_t = np.nextafter(
            targets, negative_infinity, dtype=dt
        )
        following_t = np.nextafter(
            targets, positive_infinity, dtype=dt
        )
    previous = previous_t.astype(np.float64)
    following = following_t.astype(np.float64)
    lower = previous + 0.5 * (z - previous)
    upper = z + 0.5 * (following - z)
    unsigned = np.uint16 if dt == np.dtype(np.float16) else np.uint32
    even = (targets.view(unsigned) & 1) == 0
    lower_closed = even.copy()
    upper_closed = even.copy()

    normal = np.isfinite(z) & (z != 0.0)
    previous_infinite = normal & np.isneginf(previous)
    following_infinite = normal & np.isposinf(following)
    negative_boundary = _finite_overflow_boundary(-1, dt)
    positive_boundary = _finite_overflow_boundary(1, dt)
    lower = np.where(previous_infinite, negative_boundary, lower)
    upper = np.where(following_infinite, positive_boundary, upper)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lower_overflow_rounds_here = (
            np.asarray(lower, dtype=dt) == targets
        )
        upper_overflow_rounds_here = (
            np.asarray(upper, dtype=dt) == targets
        )
    lower_closed = np.where(
        previous_infinite, lower_overflow_rounds_here, lower_closed
    )
    upper_closed = np.where(
        following_infinite, upper_overflow_rounds_here, upper_closed
    )

    zero = np.isfinite(z) & (z == 0.0)
    negative_zero = zero & np.signbit(targets)
    positive_zero = zero & ~np.signbit(targets)
    smallest = float(
        np.nextafter(
            np.asarray(0.0, dtype=dt),
            positive_infinity,
            dtype=dt,
        )
    )
    lower = np.where(negative_zero, -0.5 * smallest, lower)
    upper = np.where(negative_zero, -0.0, upper)
    lower_closed = np.where(negative_zero, True, lower_closed)
    upper_closed = np.where(negative_zero, False, upper_closed)
    lower = np.where(positive_zero, 0.0, lower)
    upper = np.where(positive_zero, 0.5 * smallest, upper)
    lower_closed = np.where(positive_zero, True, lower_closed)
    upper_closed = np.where(positive_zero, True, upper_closed)

    positive_inf = np.isposinf(z)
    negative_inf = np.isneginf(z)
    lower = np.where(positive_inf, positive_boundary, lower)
    upper = np.where(positive_inf, np.inf, upper)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        positive_inf_lower_closed = (
            np.asarray(positive_boundary, dtype=dt)
            == np.asarray(np.inf, dtype=dt)
        )
        negative_inf_upper_closed = (
            np.asarray(negative_boundary, dtype=dt)
            == np.asarray(-np.inf, dtype=dt)
        )
    lower_closed = np.where(
        positive_inf, positive_inf_lower_closed, lower_closed
    )
    upper_closed = np.where(positive_inf, True, upper_closed)
    lower = np.where(negative_inf, -np.inf, lower)
    upper = np.where(negative_inf, negative_boundary, upper)
    lower_closed = np.where(negative_inf, True, lower_closed)
    upper_closed = np.where(
        negative_inf, negative_inf_upper_closed, upper_closed
    )
    return RoundingCellArrays(
        value=z,
        lower=np.asarray(lower, dtype=np.float64),
        upper=np.asarray(upper, dtype=np.float64),
        lower_closed=np.asarray(lower_closed, dtype=bool),
        upper_closed=np.asarray(upper_closed, dtype=bool),
    )


def local_ulps(
    values: np.ndarray,
    dtype: str | np.dtype,
) -> np.ndarray:
    """Return the smaller adjacent target spacing for every finite value."""

    dt = target_dtype(dtype)
    targets = np.asarray(values, dtype=dt)
    negative_infinity = np.asarray(-np.inf, dtype=dt)
    positive_infinity = np.asarray(np.inf, dtype=dt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        previous = np.nextafter(
            targets, negative_infinity, dtype=dt
        ).astype(np.float64)
        following = np.nextafter(
            targets, positive_infinity, dtype=dt
        ).astype(np.float64)
    z = targets.astype(np.float64)
    previous_distance = z - previous
    following_distance = following - z
    previous_distance = np.where(
        np.isfinite(previous_distance) & (previous_distance > 0.0),
        previous_distance,
        np.inf,
    )
    following_distance = np.where(
        np.isfinite(following_distance) & (following_distance > 0.0),
        following_distance,
        np.inf,
    )
    return np.minimum(previous_distance, following_distance)


def local_ulp(value: float | np.generic, dtype: str | np.dtype) -> float:
    dt = target_dtype(dtype)
    z = np.asarray(value, dtype=dt)[()]
    if not np.isfinite(z):
        return np.inf
    previous = float(np.nextafter(z, np.asarray(-np.inf, dtype=dt), dtype=dt))
    following = float(np.nextafter(z, np.asarray(np.inf, dtype=dt), dtype=dt))
    zf = float(z)
    distances = [
        distance
        for distance in (zf - previous, following - zf)
        if np.isfinite(distance) and distance > 0
    ]
    return min(distances) if distances else np.inf


@dataclass(frozen=True)
class SealResult:
    sealed: np.ndarray
    rounded: np.ndarray
    clearance: np.ndarray
    radius_ulps: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def seal_intervals(
    centre: np.ndarray,
    radius: np.ndarray,
    dtype: str | np.dtype = np.float32,
    *,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> SealResult:
    """Seal inclusive intervals only when one exact rounding cell contains it."""

    dt = target_dtype(dtype)
    c = np.asarray(centre, dtype=np.float64)
    r = np.asarray(radius, dtype=np.float64)
    c, r = np.broadcast_arrays(c, r)
    if np.any(r < 0):
        raise ValueError("interval radii must be nonnegative")

    if lower is None:
        nominal_lower = c - r
        lo = np.where(
            r == 0.0,
            nominal_lower,
            np.nextafter(nominal_lower, -np.inf),
        )
    else:
        lo = np.broadcast_to(np.asarray(lower, dtype=np.float64), c.shape)
    if upper is None:
        nominal_upper = c + r
        hi = np.where(
            r == 0.0,
            nominal_upper,
            np.nextafter(nominal_upper, np.inf),
        )
    else:
        hi = np.broadcast_to(np.asarray(upper, dtype=np.float64), c.shape)

    rounded = np.asarray(c, dtype=dt)
    sealed = np.zeros(c.shape, dtype=bool)
    clearance = np.full(c.shape, -np.inf, dtype=np.float64)
    radius_ulps = np.full(c.shape, np.inf, dtype=np.float64)

    # Construct every exact target rounding cell in vector form.  The scalar
    # ``rounding_cell`` routine remains the readable reference for endpoint
    # semantics; this branch applies the same rules without a Python loop for
    # every projection row and rank.
    z = rounded.astype(np.float64)
    negative_infinity = np.asarray(-np.inf, dtype=dt)
    positive_infinity = np.asarray(np.inf, dtype=dt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        previous_t = np.nextafter(rounded, negative_infinity, dtype=dt)
        following_t = np.nextafter(rounded, positive_infinity, dtype=dt)
    previous = previous_t.astype(np.float64)
    following = following_t.astype(np.float64)
    cell_lower = previous + 0.5 * (z - previous)
    cell_upper = z + 0.5 * (following - z)
    unsigned = np.uint16 if dt == np.dtype(np.float16) else np.uint32
    even = (rounded.view(unsigned) & 1) == 0
    lower_closed = even.copy()
    upper_closed = even.copy()

    normal = np.isfinite(z) & (z != 0.0)
    previous_infinite = normal & np.isneginf(previous)
    following_infinite = normal & np.isposinf(following)
    negative_boundary = _finite_overflow_boundary(-1, dt)
    positive_boundary = _finite_overflow_boundary(1, dt)
    cell_lower = np.where(
        previous_infinite, negative_boundary, cell_lower
    )
    cell_upper = np.where(
        following_infinite, positive_boundary, cell_upper
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lower_overflow_rounds_here = (
            np.asarray(cell_lower, dtype=dt) == rounded
        )
        upper_overflow_rounds_here = (
            np.asarray(cell_upper, dtype=dt) == rounded
        )
    lower_closed = np.where(
        previous_infinite, lower_overflow_rounds_here, lower_closed
    )
    upper_closed = np.where(
        following_infinite, upper_overflow_rounds_here, upper_closed
    )

    zero = np.isfinite(z) & (z == 0.0)
    negative_zero = zero & np.signbit(rounded)
    positive_zero = zero & ~np.signbit(rounded)
    smallest = float(
        np.nextafter(
            np.asarray(0.0, dtype=dt),
            positive_infinity,
            dtype=dt,
        )
    )
    cell_lower = np.where(negative_zero, -0.5 * smallest, cell_lower)
    cell_upper = np.where(negative_zero, -0.0, cell_upper)
    lower_closed = np.where(negative_zero, True, lower_closed)
    upper_closed = np.where(negative_zero, False, upper_closed)
    cell_lower = np.where(positive_zero, 0.0, cell_lower)
    cell_upper = np.where(positive_zero, 0.5 * smallest, cell_upper)
    lower_closed = np.where(positive_zero, True, lower_closed)
    upper_closed = np.where(positive_zero, True, upper_closed)

    positive_inf = np.isposinf(z)
    negative_inf = np.isneginf(z)
    cell_lower = np.where(positive_inf, positive_boundary, cell_lower)
    cell_upper = np.where(positive_inf, np.inf, cell_upper)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        positive_inf_lower_closed = (
            np.asarray(positive_boundary, dtype=dt)
            == np.asarray(np.inf, dtype=dt)
        )
        negative_inf_upper_closed = (
            np.asarray(negative_boundary, dtype=dt)
            == np.asarray(-np.inf, dtype=dt)
        )
    lower_closed = np.where(
        positive_inf, positive_inf_lower_closed, lower_closed
    )
    upper_closed = np.where(positive_inf, True, upper_closed)
    cell_lower = np.where(negative_inf, -np.inf, cell_lower)
    cell_upper = np.where(negative_inf, negative_boundary, cell_upper)
    lower_closed = np.where(negative_inf, True, lower_closed)
    upper_closed = np.where(
        negative_inf, negative_inf_upper_closed, upper_closed
    )

    valid = (
        np.isfinite(c)
        & np.isfinite(r)
        & np.isfinite(lo)
        & np.isfinite(hi)
        & (lo <= hi)
        & ~np.isnan(z)
    )
    lower_ok = (lo > cell_lower) | (
        (lo == cell_lower) & lower_closed
    )
    upper_ok = (hi < cell_upper) | (
        (hi == cell_upper) & upper_closed
    )
    sealed[valid] = (lower_ok & upper_ok)[valid]
    distance = np.minimum(c - cell_lower, cell_upper - c)
    clearance[valid] = (distance - r)[valid]

    previous_distance = z - previous
    following_distance = following - z
    previous_distance = np.where(
        np.isfinite(previous_distance) & (previous_distance > 0),
        previous_distance,
        np.inf,
    )
    following_distance = np.where(
        np.isfinite(following_distance) & (following_distance > 0),
        following_distance,
        np.inf,
    )
    ulp = np.minimum(previous_distance, following_distance)
    finite_ulp = valid & np.isfinite(ulp) & (ulp > 0)
    radius_ulps[finite_ulp] = r[finite_ulp] / ulp[finite_ulp]

    return SealResult(sealed, rounded, clearance, radius_ulps, lo, hi)

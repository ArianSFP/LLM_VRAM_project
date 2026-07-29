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
        lo = np.nextafter(c - r, -np.inf)
    else:
        lo = np.broadcast_to(np.asarray(lower, dtype=np.float64), c.shape)
    if upper is None:
        hi = np.nextafter(c + r, np.inf)
    else:
        hi = np.broadcast_to(np.asarray(upper, dtype=np.float64), c.shape)

    rounded = np.asarray(c, dtype=dt)
    sealed = np.zeros(c.shape, dtype=bool)
    clearance = np.full(c.shape, -np.inf, dtype=np.float64)
    radius_ulps = np.full(c.shape, np.inf, dtype=np.float64)

    for index in np.ndindex(c.shape):
        if not (
            np.isfinite(c[index])
            and np.isfinite(r[index])
            and np.isfinite(lo[index])
            and np.isfinite(hi[index])
        ):
            continue
        cell = rounding_cell(rounded[index], dt)
        sealed[index] = cell.contains_interval(float(lo[index]), float(hi[index]))
        distance = min(c[index] - cell.lower, cell.upper - c[index])
        clearance[index] = distance - r[index]
        ulp = local_ulp(rounded[index], dt)
        if np.isfinite(ulp) and ulp > 0:
            radius_ulps[index] = r[index] / ulp

    return SealResult(sealed, rounded, clearance, radius_ulps, lo, hi)

"""Small fail-closed binary64 interval kernel used by signed MoE proofs.

Inputs are finite IEEE-754 binary64 values interpreted as exact reals.  Every
basic operation expands its result with ``nextafter``.  Reductions additionally
include a standard ``gamma_n`` roundoff allowance.  This module deliberately
contains no model or trace access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


FLOAT64_EPS = np.finfo(np.float64).eps


class SoundnessError(RuntimeError):
    """A purported enclosure became invalid and must fail closed."""


def as_float64(value: object) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def require_finite(*values: object, what: str = "value") -> None:
    arrays = (as_float64(value) for value in values)
    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError(f"{what} must contain finite binary64 values")


def round_down(value: object) -> np.ndarray:
    array = as_float64(value)
    if np.any(np.isnan(array)):
        raise SoundnessError("cannot round NaN downward")
    return np.nextafter(array, -np.inf)


def round_up(value: object) -> np.ndarray:
    array = as_float64(value)
    if np.any(np.isnan(array)):
        raise SoundnessError("cannot round NaN upward")
    return np.nextafter(array, np.inf)


def upper_nonnegative(value: object) -> np.ndarray:
    """Round a known nonnegative quantity upward, retaining exact zero."""

    array = as_float64(value)
    if np.any(np.isnan(array)) or np.any(array < 0.0):
        raise SoundnessError("nonnegative bound became negative or NaN")
    return np.where(array == 0.0, 0.0, np.nextafter(array, np.inf))


def upper_add(*values: object) -> np.ndarray:
    if not values:
        return np.asarray(0.0, dtype=np.float64)
    broadcast = np.broadcast_arrays(*(as_float64(value) for value in values))
    result = np.zeros(broadcast[0].shape, dtype=np.float64)
    for term in broadcast:
        if np.any(term < 0.0) or np.any(np.isnan(term)):
            raise SoundnessError("upper sum requires nonnegative finite terms")
        result = upper_nonnegative(result + term)
    return result


def upper_product(*values: object) -> np.ndarray:
    if not values:
        return np.asarray(1.0, dtype=np.float64)
    broadcast = np.broadcast_arrays(*(as_float64(value) for value in values))
    result = np.ones(broadcast[0].shape, dtype=np.float64)
    for factor in broadcast:
        if np.any(factor < 0.0) or np.any(np.isnan(factor)):
            raise SoundnessError("upper product requires nonnegative finite factors")
        result = upper_nonnegative(result * factor)
    return result


@dataclass(frozen=True)
class Interval:
    """Closed, elementwise interval with outward-rounded endpoints."""

    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        lower, upper = np.broadcast_arrays(as_float64(self.lower), as_float64(self.upper))
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise ValueError("interval endpoints may not be NaN")
        if np.any(lower > upper):
            raise SoundnessError("negative-width interval")
        object.__setattr__(self, "lower", np.array(lower, dtype=np.float64, copy=True))
        object.__setattr__(self, "upper", np.array(upper, dtype=np.float64, copy=True))

    @classmethod
    def point(cls, value: object) -> "Interval":
        array = as_float64(value)
        require_finite(array, what="point interval")
        return cls(array, array)

    @classmethod
    def from_center_radius(cls, center: object, radius: object) -> "Interval":
        center_array, radius_array = np.broadcast_arrays(
            as_float64(center), as_float64(radius)
        )
        require_finite(center_array, radius_array, what="center/radius interval")
        if np.any(radius_array < 0.0):
            raise ValueError("interval radius must be nonnegative")
        lower = np.where(
            radius_array == 0.0,
            center_array,
            round_down(center_array - radius_array),
        )
        upper = np.where(
            radius_array == 0.0,
            center_array,
            round_up(center_array + radius_array),
        )
        return cls(lower, upper)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.lower.shape

    def contains(self, value: object) -> np.ndarray:
        array = as_float64(value)
        return (array >= self.lower) & (array <= self.upper)

    def max_abs(self) -> np.ndarray:
        return upper_nonnegative(np.maximum(np.abs(self.lower), np.abs(self.upper)))

    def midpoint(self) -> np.ndarray:
        require_finite(self.lower, self.upper, what="interval midpoint")
        return self.lower + np.float64(0.5) * (self.upper - self.lower)

    def center_radius(self) -> tuple[np.ndarray, np.ndarray]:
        center = self.midpoint()
        radius = upper_nonnegative(
            np.maximum(center - self.lower, self.upper - center)
        )
        return center, radius


def interval_add(left: Interval, right: Interval) -> Interval:
    lo_left, lo_right = np.broadcast_arrays(left.lower, right.lower)
    hi_left, hi_right = np.broadcast_arrays(left.upper, right.upper)
    return Interval(round_down(lo_left + lo_right), round_up(hi_left + hi_right))


def interval_neg(value: Interval) -> Interval:
    return Interval(-value.upper, -value.lower)


def interval_sub(left: Interval, right: Interval) -> Interval:
    return interval_add(left, interval_neg(right))


def interval_mul(left: Interval, right: Interval) -> Interval:
    a_lo, b_lo = np.broadcast_arrays(left.lower, right.lower)
    a_hi, b_hi = np.broadcast_arrays(left.upper, right.upper)
    require_finite(a_lo, a_hi, b_lo, b_hi, what="interval product")
    products = np.stack(
        (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi), axis=0
    )
    if np.any(np.isnan(products)):
        raise SoundnessError("interval product generated NaN")
    return Interval(
        np.min(round_down(products), axis=0),
        np.max(round_up(products), axis=0),
    )


def interval_scale(value: Interval, coefficient: object) -> Interval:
    return interval_mul(value, Interval.point(coefficient))


def _sum_roundoff_radius(values: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    if isinstance(axis, tuple):
        count = int(np.prod([values.shape[index] for index in axis]))
    else:
        count = values.shape[axis]
    shape = np.sum(values, axis=axis, dtype=np.float64).shape
    if count <= 1:
        return np.zeros(shape, dtype=np.float64)
    denominator = 1.0 - (count - 1) * FLOAT64_EPS
    if denominator <= 0.0:
        raise SoundnessError("reduction is too long for the gamma_n model")
    gamma = ((count - 1) * FLOAT64_EPS) / denominator
    magnitude = np.sum(np.abs(values), axis=axis, dtype=np.float64)
    return upper_nonnegative(gamma * magnitude)


def interval_sum(value: Interval, axis: int | tuple[int, ...] = 0) -> Interval:
    require_finite(value.lower, value.upper, what="interval reduction")
    lower_nominal = np.sum(value.lower, axis=axis, dtype=np.float64)
    upper_nominal = np.sum(value.upper, axis=axis, dtype=np.float64)
    lower_error = _sum_roundoff_radius(value.lower, axis)
    upper_error = _sum_roundoff_radius(value.upper, axis)
    return Interval(
        round_down(lower_nominal - lower_error),
        round_up(upper_nominal + upper_error),
    )


def interval_dot(left: Interval, right: Interval) -> Interval:
    if left.shape != right.shape:
        raise ValueError(f"dot shapes differ: {left.shape} versus {right.shape}")
    if left.lower.ndim != 1:
        raise ValueError("interval dot requires one-dimensional operands")
    return interval_sum(interval_mul(left, right), axis=0)


def interval_intersection(*values: Interval) -> Interval:
    if not values:
        raise ValueError("at least one interval is required")
    lowers = np.broadcast_arrays(*(value.lower for value in values))
    uppers = np.broadcast_arrays(*(value.upper for value in values))
    lower = np.maximum.reduce(lowers)
    upper = np.minimum.reduce(uppers)
    if np.any(lower > upper):
        raise SoundnessError("sound interval intersection has negative width")
    return Interval(lower, upper)


def interval_hull(*values: Interval) -> Interval:
    if not values:
        raise ValueError("at least one interval is required")
    lowers = np.broadcast_arrays(*(value.lower for value in values))
    uppers = np.broadcast_arrays(*(value.upper for value in values))
    return Interval(np.minimum.reduce(lowers), np.maximum.reduce(uppers))


def symmetric_interval(radius: object) -> Interval:
    radius_array = as_float64(radius)
    require_finite(radius_array, what="symmetric radius")
    if np.any(radius_array < 0.0):
        raise ValueError("symmetric radius must be nonnegative")
    return Interval.from_center_radius(np.zeros_like(radius_array), radius_array)


def l2_norm_upper(value: object) -> np.float64:
    vector = as_float64(value)
    if vector.ndim != 1:
        raise ValueError("L2 norm requires a one-dimensional vector")
    require_finite(vector, what="L2 norm input")
    if vector.size == 0:
        return np.float64(0.0)
    squares = interval_mul(Interval.point(vector), Interval.point(vector))
    square_sum = interval_sum(squares, axis=0)
    if float(square_sum.upper) < 0.0:
        raise SoundnessError("sum of squares became negative")
    root = np.sqrt(np.float64(max(0.0, float(square_sum.upper))))
    return np.float64(upper_nonnegative(root))


def sum_nonnegative_upper(values: Iterable[object]) -> np.ndarray:
    materialized = list(values)
    if not materialized:
        return np.asarray(0.0, dtype=np.float64)
    return upper_add(*materialized)


__all__ = [
    "FLOAT64_EPS",
    "Interval",
    "SoundnessError",
    "as_float64",
    "interval_add",
    "interval_dot",
    "interval_hull",
    "interval_intersection",
    "interval_mul",
    "interval_neg",
    "interval_scale",
    "interval_sub",
    "interval_sum",
    "l2_norm_upper",
    "require_finite",
    "round_down",
    "round_up",
    "sum_nonnegative_upper",
    "symmetric_interval",
    "upper_add",
    "upper_nonnegative",
    "upper_product",
]

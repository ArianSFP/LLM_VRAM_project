"""Intersection of independently sound scalar and vector margin intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


class EmptyIntersectionError(ArithmeticError):
    """Raised when claimed sound intervals have negative overlap."""


@dataclass(frozen=True)
class MarginInterval:
    lower: float
    upper: float
    source: str

    def __post_init__(self) -> None:
        if np.isnan(self.lower) or np.isnan(self.upper):
            raise ValueError("margin interval contains NaN")
        if self.lower > self.upper:
            raise ValueError("margin interval has negative width")
        if not self.source:
            raise ValueError("margin interval source cannot be empty")

    def contains(self, value: float) -> bool:
        return self.lower <= float(value) <= self.upper


def interval_from_centre_radius(
    centre: float,
    radius: float,
    *,
    source: str,
) -> MarginInterval:
    if not np.isfinite(centre) or np.isnan(radius) or radius < 0.0:
        raise ValueError("centre/radius is invalid")
    if np.isinf(radius):
        return MarginInterval(-np.inf, np.inf, str(source))
    return MarginInterval(
        float(np.nextafter(centre - radius, -np.inf)),
        float(np.nextafter(centre + radius, np.inf)),
        str(source),
    )


@dataclass(frozen=True)
class IntervalIntersection:
    interval: MarginInterval
    active_lower_source: str
    active_upper_source: str


def intersect_intervals(
    intervals: Sequence[MarginInterval],
    *,
    source: str = "intersection",
) -> IntervalIntersection:
    values = tuple(intervals)
    if not values:
        raise ValueError("at least one interval is required")
    lower_index = max(range(len(values)), key=lambda index: values[index].lower)
    upper_index = min(range(len(values)), key=lambda index: values[index].upper)
    lower = values[lower_index].lower
    upper = values[upper_index].upper
    if lower > upper:
        raise EmptyIntersectionError(
            f"negative-width intersection: {lower} from {values[lower_index].source} "
            f"> {upper} from {values[upper_index].source}"
        )
    return IntervalIntersection(
        MarginInterval(lower, upper, str(source)),
        values[lower_index].source,
        values[upper_index].source,
    )


@dataclass(frozen=True)
class ArrayIntervalIntersection:
    lower: np.ndarray
    upper: np.ndarray
    active_lower_source: np.ndarray
    active_upper_source: np.ndarray
    sources: tuple[str, ...]

    def contains(self, exact: object) -> np.ndarray:
        value = np.asarray(exact, dtype=np.float64)
        if value.shape != self.lower.shape:
            raise ValueError("exact array has the wrong shape")
        return (self.lower <= value) & (value <= self.upper)


def intersect_interval_arrays(
    intervals: Mapping[str, tuple[object, object]],
) -> ArrayIntervalIntersection:
    if not intervals:
        raise ValueError("at least one interval array is required")
    sources = tuple(map(str, intervals.keys()))
    lower_rows: list[np.ndarray] = []
    upper_rows: list[np.ndarray] = []
    shape: tuple[int, ...] | None = None
    for name, (raw_lower, raw_upper) in intervals.items():
        lower = np.asarray(raw_lower, dtype=np.float64)
        upper = np.asarray(raw_upper, dtype=np.float64)
        if lower.shape != upper.shape:
            raise ValueError(f"interval {name!r} endpoints differ in shape")
        if shape is None:
            shape = lower.shape
        elif lower.shape != shape:
            raise ValueError("interval arrays differ in shape")
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
            raise ValueError(f"source interval {name!r} is invalid")
        lower_rows.append(lower)
        upper_rows.append(upper)
    lower_stack = np.stack(lower_rows)
    upper_stack = np.stack(upper_rows)
    lower_choice = np.argmax(lower_stack, axis=0)
    upper_choice = np.argmin(upper_stack, axis=0)
    lower = np.take_along_axis(lower_stack, lower_choice[None, ...], axis=0)[0]
    upper = np.take_along_axis(upper_stack, upper_choice[None, ...], axis=0)[0]
    invalid = lower > upper
    if np.any(invalid):
        first = tuple(map(int, np.argwhere(invalid)[0]))
        raise EmptyIntersectionError(
            f"negative-width array intersection at {first}: {lower[first]} > {upper[first]}"
        )
    labels = np.asarray(sources, dtype=object)
    return ArrayIntervalIntersection(
        np.ascontiguousarray(lower),
        np.ascontiguousarray(upper),
        labels[lower_choice],
        labels[upper_choice],
        sources,
    )


def strict_survivors(
    lower_margin: object,
    competitor_ids: Sequence[int],
) -> tuple[int, ...]:
    """Retain equality as ambiguous; only ``lower > 0`` eliminates a row."""

    lower = np.asarray(lower_margin, dtype=np.float64)
    ids = tuple(map(int, competitor_ids))
    if lower.ndim != 1 or lower.size != len(ids) or np.any(np.isnan(lower)):
        raise ValueError("lower margin/competitor IDs are invalid")
    if len(set(ids)) != len(ids):
        raise ValueError("competitor IDs must be unique")
    return tuple(ids[index] for index in np.flatnonzero(lower <= 0.0))


__all__ = [
    "ArrayIntervalIntersection",
    "EmptyIntersectionError",
    "IntervalIntersection",
    "MarginInterval",
    "intersect_interval_arrays",
    "intersect_intervals",
    "interval_from_centre_radius",
    "strict_survivors",
]

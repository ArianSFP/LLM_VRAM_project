"""Sound intersections of independently valid margin intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from residual_pairs import next_down, next_up


class EmptyIntersectionError(ArithmeticError):
    """Raised when independently claimed intervals have negative overlap."""


@dataclass(frozen=True)
class MarginInterval:
    lower: float
    upper: float
    source: str

    def __post_init__(self) -> None:
        if math_is_nan(self.lower) or math_is_nan(self.upper):
            raise ValueError("margin interval contains NaN")
        if self.lower > self.upper:
            raise ValueError("margin interval has negative width")

    def contains(self, value: float) -> bool:
        return self.lower <= float(value) <= self.upper


def math_is_nan(value: float) -> bool:
    return bool(np.isnan(np.float64(value)))


def interval_from_center_radius(
    center: float, radius: float, *, source: str
) -> MarginInterval:
    center_value = float(center)
    radius_value = float(radius)
    if not np.isfinite(center_value):
        raise ValueError("interval center must be finite")
    if np.isnan(radius_value) or radius_value < 0.0:
        raise ValueError("interval radius must be nonnegative")
    if radius_value == math_inf():
        return MarginInterval(-math_inf(), math_inf(), str(source))
    lower = float(next_down(np.float64(center_value - radius_value)))
    upper = float(next_up(np.float64(center_value + radius_value)))
    return MarginInterval(lower, upper, str(source))


def math_inf() -> float:
    return float(np.inf)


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
    """Intersect scalar intervals; equality is retained as ambiguous."""

    values = tuple(intervals)
    if not values:
        raise ValueError("at least one interval is required")
    lower_index = max(range(len(values)), key=lambda index: values[index].lower)
    upper_index = min(range(len(values)), key=lambda index: values[index].upper)
    lower = values[lower_index].lower
    upper = values[upper_index].upper
    if lower > upper:
        raise EmptyIntersectionError(
            "negative-width interval intersection: "
            f"lower={lower!r} from {values[lower_index].source!r}, "
            f"upper={upper!r} from {values[upper_index].source!r}"
        )
    return IntervalIntersection(
        interval=MarginInterval(lower, upper, str(source)),
        active_lower_source=values[lower_index].source,
        active_upper_source=values[upper_index].source,
    )


@dataclass(frozen=True)
class ArrayIntervalIntersection:
    lower: np.ndarray
    upper: np.ndarray
    active_lower_source: np.ndarray
    active_upper_source: np.ndarray
    sources: tuple[str, ...]


def intersect_interval_arrays(
    intervals: Mapping[str, tuple[object, object]],
) -> ArrayIntervalIntersection:
    """Intersect equally shaped interval arrays and retain active sources."""

    if not intervals:
        raise ValueError("at least one interval array is required")
    sources = tuple(map(str, intervals.keys()))
    lower_rows: list[np.ndarray] = []
    upper_rows: list[np.ndarray] = []
    shape: tuple[int, ...] | None = None
    for key in intervals:
        lower_raw, upper_raw = intervals[key]
        lower = np.asarray(lower_raw, dtype=np.float64)
        upper = np.asarray(upper_raw, dtype=np.float64)
        if lower.shape != upper.shape:
            raise ValueError(f"interval {key!r} lower/upper shapes differ")
        if shape is None:
            shape = lower.shape
        elif lower.shape != shape:
            raise ValueError("interval arrays do not share one shape")
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise ValueError(f"interval {key!r} contains NaN")
        if np.any(lower > upper):
            first = tuple(np.argwhere(lower > upper)[0])
            raise ValueError(
                f"source interval {key!r} has negative width at {first}"
            )
        lower_rows.append(lower)
        upper_rows.append(upper)
    lower_stack = np.stack(lower_rows, axis=0)
    upper_stack = np.stack(upper_rows, axis=0)
    active_lower = np.argmax(lower_stack, axis=0)
    active_upper = np.argmin(upper_stack, axis=0)
    lower = np.take_along_axis(
        lower_stack, active_lower[np.newaxis, ...], axis=0
    )[0]
    upper = np.take_along_axis(
        upper_stack, active_upper[np.newaxis, ...], axis=0
    )[0]
    invalid = lower > upper
    if np.any(invalid):
        first = tuple(np.argwhere(invalid)[0])
        lower_source = sources[int(active_lower[first])]
        upper_source = sources[int(active_upper[first])]
        raise EmptyIntersectionError(
            "negative-width array intersection at "
            f"{first}: lower={lower[first]!r} from {lower_source!r}, "
            f"upper={upper[first]!r} from {upper_source!r}"
        )
    source_values = np.asarray(sources, dtype=object)
    return ArrayIntervalIntersection(
        lower=np.ascontiguousarray(lower),
        upper=np.ascontiguousarray(upper),
        active_lower_source=source_values[active_lower],
        active_upper_source=source_values[active_upper],
        sources=sources,
    )


__all__ = [
    "ArrayIntervalIntersection",
    "EmptyIntersectionError",
    "IntervalIntersection",
    "MarginInterval",
    "intersect_interval_arrays",
    "intersect_intervals",
    "interval_from_center_radius",
]

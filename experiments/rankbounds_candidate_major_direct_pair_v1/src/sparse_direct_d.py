"""Sparse signed correction streams over a D4 direct-D centre."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from progressive_direct_d import (
    DirectDContainmentError,
    ProgressiveDirectDRow,
    ensure_deployable_inputs,
    outward_add_intervals,
    outward_interval_dot,
)


def _vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector")
    return np.ascontiguousarray(result)


def _freeze(value: object, *, name: str) -> np.ndarray:
    result = np.array(_vector(value, name=name), dtype=np.float64, copy=True)
    result.flags.writeable = False
    return result


def _up(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def _down(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def _sum_nonnegative_up(values: np.ndarray) -> float:
    total = np.float64(0.0)
    for value in np.asarray(values, dtype=np.float64):
        if value < 0.0 or not math.isfinite(float(value)):
            raise ValueError("outward nonnegative sum received an invalid value")
        total = np.nextafter(total + value, np.inf)
    return float(total)


def deterministic_coordinate_order(magnitude: object) -> np.ndarray:
    """Magnitude descending with coordinate ID as the stable tie-break."""

    values = _vector(magnitude, name="magnitude")
    if np.any(values < 0.0):
        values = np.abs(values)
    return np.lexsort((np.arange(values.size, dtype=np.int64), -values)).astype(
        np.int64
    )


def remaining_tail_bound(
    magnitude_upper: object,
    activation: object,
    unseen_coordinates: Sequence[int],
    *,
    family: str = "best",
) -> tuple[float, str]:
    """Return a sound unsigned tail bound using runtime-known activation."""

    magnitude = _vector(magnitude_upper, name="magnitude_upper")
    x = _vector(activation, name="activation")
    if magnitude.shape != x.shape or np.any(magnitude < 0.0):
        raise ValueError("tail magnitude/activation geometry is invalid")
    indices = np.asarray(tuple(map(int, unseen_coordinates)), dtype=np.int64)
    if indices.ndim != 1 or len(set(map(int, indices))) != indices.size:
        raise ValueError("unseen coordinates must be unique")
    if np.any(indices < 0) or np.any(indices >= magnitude.size):
        raise ValueError("unseen coordinate is outside the row")
    if indices.size == 0:
        return 0.0, "exact"
    r = magnitude[indices]
    q = np.abs(x[indices])
    products = _up(r * q)
    width1 = _sum_nonnegative_up(products)
    r2 = _sum_nonnegative_up(_up(r * r))
    q2 = _sum_nonnegative_up(_up(q * q))
    l2 = float(np.nextafter(np.sqrt(np.nextafter(r2 * q2, np.inf)), np.inf))
    bounds = {"width1": width1, "l2": l2}
    if family == "best":
        selected = min(bounds, key=lambda key: (bounds[key], key))
    elif family in bounds:
        selected = family
    else:
        raise ValueError("unknown sparse tail family")
    return bounds[selected], selected


@dataclass(frozen=True)
class SparseDirectDRecord:
    dense_centre: np.ndarray
    residual_centre: np.ndarray
    residual_lower: np.ndarray
    residual_upper: np.ndarray
    magnitude_upper: np.ndarray
    order: np.ndarray

    def __post_init__(self) -> None:
        dense = _freeze(self.dense_centre, name="dense_centre")
        centre = _freeze(self.residual_centre, name="residual_centre")
        lower = _freeze(self.residual_lower, name="residual_lower")
        upper = _freeze(self.residual_upper, name="residual_upper")
        magnitude = _freeze(self.magnitude_upper, name="magnitude_upper")
        order = np.asarray(self.order, dtype=np.int64)
        if not (
            dense.shape == centre.shape == lower.shape == upper.shape == magnitude.shape
        ):
            raise ValueError("sparse direct-D arrays differ in width")
        if np.any(lower > upper) or np.any(centre < lower) or np.any(centre > upper):
            raise DirectDContainmentError("sparse residual interval is invalid")
        required = np.maximum(np.abs(lower), np.abs(upper))
        if np.any(magnitude < required):
            raise DirectDContainmentError("sparse magnitude underestimates residual")
        if order.shape != (dense.size,) or set(map(int, order)) != set(range(dense.size)):
            raise ValueError("sparse coordinate order is not a permutation")
        order = np.array(order, copy=True)
        order.flags.writeable = False
        object.__setattr__(self, "dense_centre", dense)
        object.__setattr__(self, "residual_centre", centre)
        object.__setattr__(self, "residual_lower", lower)
        object.__setattr__(self, "residual_upper", upper)
        object.__setattr__(self, "magnitude_upper", magnitude)
        object.__setattr__(self, "order", order)

    @property
    def width(self) -> int:
        return int(self.dense_centre.size)


def build_sparse_record(
    direct_d: ProgressiveDirectDRow,
    *,
    order: Sequence[int] | None = None,
    deployment_inputs: Mapping[str, Any] | None = None,
) -> SparseDirectDRecord:
    """Build a signed residual stream relative to the D4 stored centre."""

    ensure_deployable_inputs(deployment_inputs)
    d4 = direct_d.stage("D4")
    exact = direct_d.stage("DEXACT")
    lower = np.where(
        exact.lower == d4.centre,
        0.0,
        _down(exact.lower - d4.centre),
    )
    upper = np.where(
        exact.upper == d4.centre,
        0.0,
        _up(exact.upper - d4.centre),
    )
    centre = lower + (upper - lower) * 0.5
    centre = np.minimum(np.maximum(centre, lower), upper)
    magnitude = np.maximum(np.abs(lower), np.abs(upper))
    magnitude = np.where(magnitude == 0.0, 0.0, _up(magnitude))
    resolved = (
        deterministic_coordinate_order(magnitude)
        if order is None
        else np.asarray(tuple(map(int, order)), dtype=np.int64)
    )
    return SparseDirectDRecord(d4.centre, centre, lower, upper, magnitude, resolved)


@dataclass(frozen=True)
class SparseDStep:
    corrections: int
    centre: float
    lower: float
    upper: float
    tail_radius: float
    tail_family: str
    incremental_payload_bytes: int
    cumulative_payload_bytes: int

    @property
    def clears(self) -> bool:
        return self.lower > 0.0


def progressive_sparse_direct_d(
    record: SparseDirectDRecord,
    activation: object,
    correction_counts: Sequence[int],
    *,
    base_margin_interval: tuple[float, float] = (0.0, 0.0),
    tail_family: str = "best",
    bytes_per_correction: int = 20,
    deployment_inputs: Mapping[str, Any] | None = None,
) -> tuple[SparseDStep, ...]:
    """Apply fetched signed coordinates and bound every unseen coordinate."""

    ensure_deployable_inputs(deployment_inputs)
    x = _vector(activation, name="activation")
    if x.size != record.width:
        raise ValueError("activation width differs from sparse direct-D row")
    counts = tuple(map(int, correction_counts))
    if not counts or tuple(sorted(set(counts))) != counts:
        raise ValueError("correction counts must be nonempty, unique and ascending")
    if counts[0] < 0 or counts[-1] > record.width:
        raise ValueError("correction count is outside the row width")
    if int(bytes_per_correction) <= 0:
        raise ValueError("bytes_per_correction must be positive")
    base = (float(base_margin_interval[0]), float(base_margin_interval[1]))
    if not all(map(math.isfinite, base)) or base[0] > base[1]:
        raise DirectDContainmentError("base margin interval is invalid")
    active = (-math.inf, math.inf)
    previous_count = 0
    cumulative = 0
    output: list[SparseDStep] = []
    for count in counts:
        loaded = record.order[:count]
        unseen = record.order[count:]
        radius, family = remaining_tail_bound(
            record.magnitude_upper, x, unseen, family=tail_family
        )
        dense_dot = outward_interval_dot(
            record.dense_centre, record.dense_centre, x
        )
        loaded_dot = outward_interval_dot(
            record.residual_lower[loaded],
            record.residual_upper[loaded],
            x[loaded],
        )
        signed_loaded = outward_add_intervals(dense_dot, loaded_dot)
        with_tail = outward_add_intervals(signed_loaded, (-radius, radius))
        raw = outward_add_intervals(
            base,
            with_tail,
        )
        active = (max(active[0], raw[0]), min(active[1], raw[1]))
        if active[0] > active[1]:
            raise DirectDContainmentError(
                f"negative-width sparse intersection at {count} corrections"
            )
        dense_and_loaded = record.dense_centre.copy()
        dense_and_loaded[loaded] += record.residual_centre[loaded]
        centre = float(np.dot(dense_and_loaded, x) + 0.5 * (base[0] + base[1]))
        incremental = (count - previous_count) * int(bytes_per_correction)
        cumulative += incremental
        output.append(
            SparseDStep(
                count,
                centre,
                active[0],
                active[1],
                radius,
                family,
                incremental,
                cumulative,
            )
        )
        previous_count = count
    return tuple(output)


__all__ = [
    "SparseDStep",
    "SparseDirectDRecord",
    "build_sparse_record",
    "deterministic_coordinate_order",
    "progressive_sparse_direct_d",
    "remaining_tail_bound",
]

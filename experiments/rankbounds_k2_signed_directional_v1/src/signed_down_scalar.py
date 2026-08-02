"""Certified signed down-direction/input scalar interaction bounds.

For ``a = ac + ea`` and ``x = xc + ex`` this module preserves the signed
center ``ac.T @ xc`` and explicitly charges

``ac.T ex + ea.T xc + ea.T ex``.

The last product is never omitted, even when both linear terms vanish.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .interval_arithmetic import (
    Interval,
    as_float64,
    interval_add,
    interval_dot,
    l2_norm_upper,
    require_finite,
    symmetric_interval,
    upper_add,
    upper_product,
)


@dataclass(frozen=True)
class DownScalarBound:
    method: str
    nominal: Interval
    center: float
    input_linear_radius: float
    direction_linear_radius: float
    cross_radius: float
    total_radius: float
    interval: Interval
    block_terms: tuple[dict[str, float | int], ...] = ()

    @property
    def centre(self) -> float:
        return self.center


@dataclass(frozen=True)
class SignedDownEnclosure:
    direction_center: np.ndarray
    input_center: np.ndarray
    direction_radius: np.ndarray
    input_radius: np.ndarray
    coordinate: DownScalarBound
    block_l2: DownScalarBound


def _vectors(
    direction_center: object,
    input_center: object,
) -> tuple[np.ndarray, np.ndarray]:
    direction = as_float64(direction_center)
    value = as_float64(input_center)
    if direction.ndim != 1 or value.ndim != 1 or direction.shape != value.shape:
        raise ValueError("down direction and input centers must be aligned vectors")
    require_finite(direction, value, what="down scalar centers")
    return direction, value


def _radii(
    direction_radius: object,
    input_radius: object,
    shape: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    direction, value = np.broadcast_arrays(
        as_float64(direction_radius), as_float64(input_radius)
    )
    direction = np.broadcast_to(direction, shape)
    value = np.broadcast_to(value, shape)
    require_finite(direction, value, what="down scalar radii")
    if np.any(direction < 0.0) or np.any(value < 0.0):
        raise ValueError("down scalar radii must be nonnegative")
    return direction, value


def _assemble(
    method: str,
    nominal: Interval,
    input_linear: object,
    direction_linear: object,
    cross: object,
    block_terms: tuple[dict[str, float | int], ...] = (),
) -> DownScalarBound:
    input_value = float(as_float64(input_linear))
    direction_value = float(as_float64(direction_linear))
    cross_value = float(as_float64(cross))
    total = float(upper_add(input_value, direction_value, cross_value))
    result = interval_add(nominal, symmetric_interval(total))
    center, _ = nominal.center_radius()
    return DownScalarBound(
        method=method,
        nominal=nominal,
        center=float(center),
        input_linear_radius=input_value,
        direction_linear_radius=direction_value,
        cross_radius=cross_value,
        total_radius=total,
        interval=result,
        block_terms=block_terms,
    )


def _nonnegative_dot_upper(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("nonnegative dot operands must be aligned vectors")
    if np.any(left < 0.0) or np.any(right < 0.0):
        raise ValueError("nonnegative dot received a negative operand")
    terms = upper_product(left, right)
    return upper_add(*(terms[index] for index in range(terms.size)))


def coordinate_down_bound(
    direction_center: object,
    input_center: object,
    direction_radius: object,
    input_radius: object,
) -> DownScalarBound:
    """Coordinate absolute bound ``|ac|.rx + ra.|xc| + ra.rx``."""

    ac, xc = _vectors(direction_center, input_center)
    ra, rx = _radii(direction_radius, input_radius, ac.shape)
    nominal = interval_dot(Interval.point(ac), Interval.point(xc))
    input_linear = _nonnegative_dot_upper(np.abs(ac), rx)
    direction_linear = _nonnegative_dot_upper(ra, np.abs(xc))
    cross = _nonnegative_dot_upper(ra, rx)
    return _assemble(
        "coordinate_absolute",
        nominal,
        input_linear,
        direction_linear,
        cross,
    )


def _partition(
    dimension: int,
    *,
    block_size: int | None,
    blocks: Sequence[tuple[int, int]] | None,
) -> tuple[tuple[int, int], ...]:
    if (block_size is None) == (blocks is None):
        raise ValueError("specify exactly one of block_size or blocks")
    if block_size is not None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        result = tuple(
            (start, min(dimension, start + block_size))
            for start in range(0, dimension, block_size)
        )
    else:
        result = tuple((int(start), int(stop)) for start, stop in blocks or ())
    cursor = 0
    for start, stop in result:
        if start != cursor or stop <= start or stop > dimension:
            raise ValueError("blocks must be an ordered, gap-free partition")
        cursor = stop
    if cursor != dimension:
        raise ValueError("blocks do not cover the complete vector")
    return result


def block_radii_from_coordinate(
    coordinate_radius: object,
    *,
    block_size: int | None = None,
    blocks: Sequence[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    radius = as_float64(coordinate_radius)
    if radius.ndim != 1 or np.any(radius < 0.0) or not np.all(np.isfinite(radius)):
        raise ValueError("coordinate radii must be a finite nonnegative vector")
    partition = _partition(radius.size, block_size=block_size, blocks=blocks)
    return (
        np.asarray([l2_norm_upper(radius[start:stop]) for start, stop in partition]),
        partition,
    )


def block_l2_down_bound(
    direction_center: object,
    input_center: object,
    direction_block_l2_radius: object,
    input_block_l2_radius: object,
    *,
    block_size: int | None = None,
    blocks: Sequence[tuple[int, int]] | None = None,
) -> DownScalarBound:
    """Blockwise Cauchy-Schwarz counterpart of the coordinate bound."""

    ac, xc = _vectors(direction_center, input_center)
    partition = _partition(ac.size, block_size=block_size, blocks=blocks)
    ra = as_float64(direction_block_l2_radius)
    rx = as_float64(input_block_l2_radius)
    if ra.shape != (len(partition),) or rx.shape != (len(partition),):
        raise ValueError("one L2 radius is required per block")
    require_finite(ra, rx, what="block L2 radii")
    if np.any(ra < 0.0) or np.any(rx < 0.0):
        raise ValueError("block L2 radii must be nonnegative")

    nominal = interval_dot(Interval.point(ac), Interval.point(xc))
    input_terms: list[np.ndarray] = []
    direction_terms: list[np.ndarray] = []
    cross_terms: list[np.ndarray] = []
    audit: list[dict[str, float | int]] = []
    for index, (start, stop) in enumerate(partition):
        ac_norm = l2_norm_upper(ac[start:stop])
        xc_norm = l2_norm_upper(xc[start:stop])
        input_term = upper_product(ac_norm, rx[index])
        direction_term = upper_product(ra[index], xc_norm)
        cross_term = upper_product(ra[index], rx[index])
        input_terms.append(input_term)
        direction_terms.append(direction_term)
        cross_terms.append(cross_term)
        audit.append(
            {
                "block": index,
                "start": start,
                "stop": stop,
                "direction_center_l2_upper": float(ac_norm),
                "input_center_l2_upper": float(xc_norm),
                "direction_radius_l2": float(ra[index]),
                "input_radius_l2": float(rx[index]),
                "input_linear_radius": float(input_term),
                "direction_linear_radius": float(direction_term),
                "cross_radius": float(cross_term),
            }
        )
    return _assemble(
        "block_l2",
        nominal,
        upper_add(*input_terms),
        upper_add(*direction_terms),
        upper_add(*cross_terms),
        tuple(audit),
    )


def _signed_sum(base: np.ndarray, correction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    enclosed = interval_add(Interval.point(base), Interval.point(correction))
    center, radius = enclosed.center_radius()
    exact_identity = correction == 0.0
    return np.where(exact_identity, base, center), np.where(exact_identity, 0.0, radius)


def signed_down_enclosure(
    direction_base: object,
    direction_signed_correction: object,
    input_base: object,
    input_signed_correction: object,
    direction_unresolved_radius: object,
    input_unresolved_radius: object,
    *,
    block_size: int = 64,
) -> SignedDownEnclosure:
    a0, da, x0, dx = np.broadcast_arrays(
        as_float64(direction_base),
        as_float64(direction_signed_correction),
        as_float64(input_base),
        as_float64(input_signed_correction),
    )
    if a0.ndim != 1:
        raise ValueError("signed down vectors must be one-dimensional")
    require_finite(a0, da, x0, dx, what="signed down center")
    ac, a_rounding = _signed_sum(a0, da)
    xc, x_rounding = _signed_sum(x0, dx)
    ra, rx = _radii(direction_unresolved_radius, input_unresolved_radius, ac.shape)
    effective_ra = upper_add(ra, a_rounding)
    effective_rx = upper_add(rx, x_rounding)
    coordinate = coordinate_down_bound(ac, xc, effective_ra, effective_rx)
    ra_blocks, partition = block_radii_from_coordinate(
        effective_ra, block_size=block_size
    )
    rx_blocks, _ = block_radii_from_coordinate(
        effective_rx, blocks=partition
    )
    block = block_l2_down_bound(
        ac,
        xc,
        ra_blocks,
        rx_blocks,
        blocks=partition,
    )
    return SignedDownEnclosure(
        direction_center=ac,
        input_center=xc,
        direction_radius=effective_ra,
        input_radius=effective_rx,
        coordinate=coordinate,
        block_l2=block,
    )


def evaluate_down_scalar(direction: object, value: object) -> float:
    left, right = _vectors(direction, value)
    return float(left @ right)


__all__ = [
    "DownScalarBound",
    "SignedDownEnclosure",
    "block_l2_down_bound",
    "block_radii_from_coordinate",
    "coordinate_down_bound",
    "evaluate_down_scalar",
    "signed_down_enclosure",
]

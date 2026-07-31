"""Nested power-of-two progressive intervals for signed dual rows.

Every stage is an outward grid enclosure of the same reference interval.
Because later grid steps are exact power-of-two refinements of earlier steps,
coefficient intervals are nested by construction.  Runtime refinement adds a
signed centre correction and never needs to reread an earlier payload.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np

from dual_reference import (
    IntervalVector,
    adjacent_rounding_radius,
    block_l2_dot_radius,
    block_l2_radii,
    interval_dot,
)


DEFAULT_STAGES = (4, 6, 8, 10, 12, 16, 24, 32)


@dataclass(frozen=True)
class ProgressiveStage:
    bits: int
    lower: np.ndarray
    upper: np.ndarray
    center: np.ndarray
    coefficient_radius: np.ndarray
    block_l2_radius: np.ndarray
    center_correction: np.ndarray
    incremental_payload_bytes: int
    cumulative_payload_bytes: int
    exact_fallback: bool = False

    def contains(self, reference: IntervalVector) -> np.ndarray:
        return (self.lower <= reference.lower) & (self.upper >= reference.upper)


@dataclass(frozen=True)
class ProgressiveEncoding:
    reference: IntervalVector
    block_size: int
    scale_exponents: np.ndarray
    stages: tuple[ProgressiveStage, ...]
    scale_bytes: int
    metadata_bytes: int
    representation: str = "nested_power2_outward_grid_v1"

    def stage(self, bits: int) -> ProgressiveStage:
        for stage in self.stages:
            if stage.bits == bits and not stage.exact_fallback:
                return stage
        raise KeyError(bits)

    @property
    def exact_stage(self) -> ProgressiveStage:
        return self.stages[-1]


def _ceil_log2_positive(value: float) -> int:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("expected positive finite value")
    mantissa, exponent = math.frexp(value)
    return exponent - 1 if mantissa == 0.5 else exponent


def _float_integer_exponent(value: float) -> tuple[int, int]:
    numerator, denominator = float(value).as_integer_ratio()
    exponent = -(denominator.bit_length() - 1)
    return numerator, exponent


def _floor_power2_grid(value: float, step_exponent: int) -> int:
    numerator, exponent = _float_integer_exponent(value)
    shift = exponent - step_exponent
    if shift >= 0:
        return numerator << shift
    return numerator // (1 << (-shift))


def _ceil_power2_grid(value: float, step_exponent: int) -> int:
    return -_floor_power2_grid(-float(value), step_exponent)


def _grid_value(index: int, exponent: int) -> float:
    result = math.ldexp(float(index), exponent)
    if not math.isfinite(result):
        raise OverflowError("progressive grid endpoint overflowed")
    return result


def _block_scale_exponents(
    reference: IntervalVector, block_size: int
) -> np.ndarray:
    lower = reference.lower
    upper = reference.upper
    if lower.ndim != 1 or lower.size % block_size:
        raise ValueError("invalid progressive block partition")
    result = np.empty(lower.size // block_size, dtype=np.int32)
    for block in range(result.size):
        start = block * block_size
        stop = start + block_size
        maximum = float(
            np.max(np.maximum(np.abs(lower[start:stop]), np.abs(upper[start:stop])))
        )
        # Zero blocks need no payload; exponent zero is a deterministic marker.
        result[block] = 0 if maximum == 0.0 else _ceil_log2_positive(maximum)
    return result


def _enclose_on_grid(
    reference: IntervalVector,
    scale_exponents: np.ndarray,
    bits: int,
    block_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    if bits <= 0:
        raise ValueError("precision bits must be positive")
    lower = np.empty_like(reference.center)
    upper = np.empty_like(reference.center)
    reference_lower = reference.lower
    reference_upper = reference.upper
    for block, scale_exponent_raw in enumerate(scale_exponents):
        start = block * block_size
        stop = start + block_size
        if np.all(reference_lower[start:stop] == 0.0) and np.all(
            reference_upper[start:stop] == 0.0
        ):
            lower[start:stop] = 0.0
            upper[start:stop] = 0.0
            continue
        step_exponent = int(scale_exponent_raw) - bits + 1
        for coordinate in range(start, stop):
            low_index = _floor_power2_grid(
                float(reference_lower[coordinate]), step_exponent
            )
            high_index = _ceil_power2_grid(
                float(reference_upper[coordinate]), step_exponent
            )
            lower[coordinate] = _grid_value(low_index, step_exponent)
            upper[coordinate] = _grid_value(high_index, step_exponent)
    return lower, upper


def _make_stage(
    bits: int,
    lower: np.ndarray,
    upper: np.ndarray,
    previous_center: np.ndarray,
    block_size: int,
    incremental_payload_bytes: int,
    cumulative_payload_bytes: int,
    *,
    exact_fallback: bool = False,
) -> ProgressiveStage:
    target_center = np.asarray(
        lower + (upper - lower) * 0.5, dtype=np.float64
    )
    correction = np.asarray(
        target_center - previous_center, dtype=np.float64
    )
    # Runtime applies the signed correction in binary64.  Make that actual
    # reconstructed value the stage centre and inflate the radius around it;
    # this avoids assuming an unrepresentable exact addition.
    center = np.asarray(previous_center + correction, dtype=np.float64)
    coefficient_radius = np.maximum(center - lower, upper - center)
    coefficient_radius = np.nextafter(coefficient_radius, np.inf)
    coefficient_radius = np.where(lower == upper, 0.0, coefficient_radius)
    return ProgressiveStage(
        bits=bits,
        lower=np.asarray(lower, dtype=np.float64),
        upper=np.asarray(upper, dtype=np.float64),
        center=center,
        coefficient_radius=coefficient_radius,
        block_l2_radius=block_l2_radii(coefficient_radius, block_size),
        center_correction=correction,
        incremental_payload_bytes=int(incremental_payload_bytes),
        cumulative_payload_bytes=int(cumulative_payload_bytes),
        exact_fallback=exact_fallback,
    )


def encode_progressive(
    reference: IntervalVector,
    *,
    block_size: int = 16,
    stages: Sequence[int] = DEFAULT_STAGES,
    include_exact: bool = True,
) -> ProgressiveEncoding:
    """Build nested stages and an interval-complete final fallback."""

    if reference.center.ndim != 1:
        raise ValueError("progressive rows must be one-dimensional")
    if block_size <= 0 or reference.center.size % block_size:
        raise ValueError("invalid block size")
    ordered = tuple(int(value) for value in stages)
    if not ordered or any(value <= 0 for value in ordered):
        raise ValueError("at least one positive precision stage is required")
    if tuple(sorted(set(ordered))) != ordered:
        raise ValueError("precision stages must be strictly increasing")
    if np.any(reference.radius < 0):
        raise ValueError("reference radii must be nonnegative")

    exponents = _block_scale_exponents(reference, block_size)
    rows: list[ProgressiveStage] = []
    previous_lower: np.ndarray | None = None
    previous_upper: np.ndarray | None = None
    previous_center = np.zeros_like(reference.center)
    cumulative = 0
    previous_bits = 0
    for bits in ordered:
        lower, upper = _enclose_on_grid(
            reference, exponents, bits, block_size
        )
        if previous_lower is not None:
            if np.any(lower < previous_lower) or np.any(upper > previous_upper):
                raise AssertionError("later progressive interval widened")
        incremental = (
            reference.center.size * (bits - previous_bits) + 7
        ) // 8
        cumulative += incremental
        stage = _make_stage(
            bits,
            lower,
            upper,
            previous_center,
            block_size,
            incremental,
            cumulative,
        )
        if not np.all(stage.contains(reference)):
            raise AssertionError("progressive stage failed containment")
        rows.append(stage)
        previous_lower = lower
        previous_upper = upper
        previous_center = stage.center
        previous_bits = bits

    if include_exact:
        exact_lower = reference.lower
        exact_upper = reference.upper
        # Two binary64 endpoints per coefficient.  Earlier bitplanes are not
        # reread; this is the interval-complete fallback payload.
        incremental = reference.center.size * 16
        cumulative += incremental
        exact = _make_stage(
            64,
            exact_lower,
            exact_upper,
            previous_center,
            block_size,
            incremental,
            cumulative,
            exact_fallback=True,
        )
        if previous_lower is not None and (
            np.any(exact.lower < previous_lower)
            or np.any(exact.upper > previous_upper)
        ):
            raise AssertionError("exact fallback widened a prior interval")
        rows.append(exact)

    block_count = reference.center.size // block_size
    return ProgressiveEncoding(
        reference=reference,
        block_size=block_size,
        scale_exponents=exponents,
        stages=tuple(rows),
        scale_bytes=block_count * 2,
        # Per-block outward L2 radius at each stage, stored as binary64 in the
        # pilot. Immutable shard/checksum/index overhead is accounted elsewhere.
        metadata_bytes=block_count * 8 * len(rows),
    )


def difference_of_encoded_t_stages(
    candidate: ProgressiveStage,
    competitor: ProgressiveStage,
    block_size: int,
) -> ProgressiveStage:
    """Pair interval from separately encoded T candidate/competitor rows."""

    if candidate.bits != competitor.bits:
        raise ValueError("T stages use different precision")
    if candidate.center.shape != competitor.center.shape:
        raise ValueError("T stage shapes differ")
    lower = np.nextafter(candidate.lower - competitor.upper, -np.inf)
    upper = np.nextafter(candidate.upper - competitor.lower, np.inf)
    zeros = np.zeros_like(candidate.center)
    return _make_stage(
        candidate.bits,
        lower,
        upper,
        zeros,
        block_size,
        candidate.incremental_payload_bytes
        + competitor.incremental_payload_bytes,
        candidate.cumulative_payload_bytes
        + competitor.cumulative_payload_bytes,
        exact_fallback=candidate.exact_fallback and competitor.exact_fallback,
    )


def first_clearing_stage(
    base_margin: float,
    encodings: Iterable[tuple[ProgressiveEncoding, float, np.ndarray]],
    *,
    base_radius: float = 0.0,
) -> tuple[int | str | None, float, float]:
    """Return first stage clearing one pair across routed expert rows.

    Each tuple is ``(D_encoding, routing_weight, exact_activation)``.
    Independent coefficient intervals are aggregated with absolute weights.
    """

    routed = list(encodings)
    if not math.isfinite(base_margin) or not math.isfinite(base_radius):
        raise ValueError("base margin interval must be finite")
    if base_radius < 0.0:
        raise ValueError("base margin radius must be nonnegative")
    if not routed:
        lower = (
            base_margin
            if base_radius == 0.0
            else float(np.nextafter(base_margin - base_radius, -np.inf))
        )
        return (
            "base_only" if lower > 0.0 else None,
            base_margin,
            base_radius,
        )
    stage_count = len(routed[0][0].stages)
    if any(len(encoding.stages) != stage_count for encoding, _, _ in routed):
        raise ValueError("progressive schedules differ")
    for ordinal in range(stage_count):
        term_centres = [float(base_margin)]
        term_radii = [float(base_radius)]
        for encoding, weight, activation in routed:
            stage = encoding.stages[ordinal]
            x = np.asarray(activation, dtype=np.float64)
            if x.shape != stage.center.shape or not np.all(np.isfinite(x)):
                raise ValueError("invalid activation for progressive row")
            route_weight = float(weight)
            if not math.isfinite(route_weight):
                raise ValueError("routing weight must be finite")
            dot_centre, dot_rounding_radius = interval_dot(
                IntervalVector(
                    stage.center,
                    np.zeros_like(stage.center),
                    "progressive_stage_centre",
                ),
                x,
            )
            coefficient_radius = block_l2_dot_radius(
                stage.block_l2_radius,
                x,
                encoding.block_size,
            )
            dot_radius = float(
                np.nextafter(dot_rounding_radius + coefficient_radius, np.inf)
            )
            weighted_centre = float(route_weight * dot_centre)
            product_rounding = (
                0.0
                if route_weight == 0.0 or dot_centre == 0.0
                else float(adjacent_rounding_radius(
                    np.asarray([weighted_centre], dtype=np.float64)
                )[0])
            )
            weighted_radius = float(
                np.nextafter(
                    abs(route_weight) * dot_radius + product_rounding,
                    np.inf,
                )
            )
            term_centres.append(weighted_centre)
            term_radii.append(weighted_radius)

        centre, radius = interval_dot(
            IntervalVector(
                np.asarray(term_centres, dtype=np.float64),
                np.asarray(term_radii, dtype=np.float64),
                "independent_progressive_margin_terms",
            ),
            np.ones(len(term_centres), dtype=np.float64),
        )
        if centre - radius > 0.0:
            label: int | str = (
                "exact_interval" if routed[0][0].stages[ordinal].exact_fallback
                else routed[0][0].stages[ordinal].bits
            )
            return label, centre, radius
    final = routed[0][0].stages[-1]
    return None, centre, radius

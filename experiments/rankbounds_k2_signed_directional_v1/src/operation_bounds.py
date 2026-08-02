"""Sound controlled bounds for simple operations in the observed suffix graph.

These routines are mathematical building blocks, not genuine-model evidence.
They use outward-rounded binary64 intervals, preserve affine generator
identities for additions and first-order products, and place every unresolved
term in an explicit nonnegative tail.  Unsupported operations fail closed;
there is deliberately no nominal-Jacobian fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Sequence

import numpy as np

from .affine_uncertainty import AffineUncertainty
from .interval_arithmetic import (
    Interval,
    as_float64,
    interval_add,
    interval_dot,
    interval_mul,
    interval_sum,
    l2_norm_upper,
    require_finite,
    round_down,
    round_up,
    upper_add,
    upper_nonnegative,
    upper_product,
)


CONTROLLED_EVIDENCE: Final[str] = "controlled_mathematical_bound_test_only"
SUPPORTED_SIMPLE_OPERATIONS: Final[tuple[str, ...]] = (
    "residual_add",
    "fixed_linear",
    "elementwise_product",
    "rmsnorm",
)


class UnsupportedOperationError(RuntimeError):
    """Raised instead of silently replacing an operation with a Jacobian."""


@dataclass(frozen=True)
class BlockL2Uncertainty:
    """A centre plus independent L2 balls over a complete block partition."""

    center: np.ndarray
    block_starts: tuple[int, ...]
    block_stops: tuple[int, ...]
    block_radii: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE

    def __post_init__(self) -> None:
        center = as_float64(self.center)
        radii = as_float64(self.block_radii)
        starts = tuple(int(value) for value in self.block_starts)
        stops = tuple(int(value) for value in self.block_stops)
        if center.ndim != 1 or center.size == 0:
            raise ValueError("block-L2 center must be a nonempty vector")
        if radii.ndim != 1 or radii.size != len(starts) or len(starts) != len(stops):
            raise ValueError("one radius is required for every block")
        require_finite(center, radii, what="block-L2 uncertainty")
        if np.any(radii < 0.0):
            raise ValueError("block-L2 radii must be nonnegative")
        cursor = 0
        for start, stop in zip(starts, stops):
            if start != cursor or stop <= start or stop > center.size:
                raise ValueError("blocks must be a contiguous, nonempty partition")
            cursor = stop
        if cursor != center.size:
            raise ValueError("blocks must cover the complete vector")
        if self.evidence != CONTROLLED_EVIDENCE:
            raise ValueError("operation-bound evidence label is immutable")
        object.__setattr__(self, "center", np.array(center, copy=True))
        object.__setattr__(self, "block_starts", starts)
        object.__setattr__(self, "block_stops", stops)
        object.__setattr__(self, "block_radii", np.array(radii, copy=True))

    @property
    def dimension(self) -> int:
        return int(self.center.size)

    def sample(self, block_deltas: Sequence[object]) -> np.ndarray:
        if len(block_deltas) != self.block_radii.size:
            raise ValueError("one sample delta is required for every block")
        result = self.center.copy()
        for index, (start, stop, value) in enumerate(
            zip(self.block_starts, self.block_stops, block_deltas)
        ):
            delta = as_float64(value)
            if delta.shape != (stop - start,):
                raise ValueError("block sample shape mismatch")
            require_finite(delta, what="block-L2 sample")
            if float(l2_norm_upper(delta)) > float(self.block_radii[index]):
                raise ValueError("block sample exceeds its certified L2 radius")
            result[start:stop] += delta
        return result


@dataclass(frozen=True)
class LinearBlockL2Bound:
    center_interval: Interval
    coordinate_radius: np.ndarray
    output_interval: Interval
    evidence: str = CONTROLLED_EVIDENCE


def ensure_supported_operation(name: str) -> str:
    normalized = str(name).strip().lower()
    if normalized not in SUPPORTED_SIMPLE_OPERATIONS:
        raise UnsupportedOperationError(
            f"unsupported observed operation {name!r}; no nominal fallback is allowed"
        )
    return normalized


def interval_residual_add(left: Interval, right: Interval) -> Interval:
    ensure_supported_operation("residual_add")
    if left.shape != right.shape:
        raise ValueError("residual operands must have identical shapes")
    return interval_add(left, right)


def affine_residual_add(
    left: AffineUncertainty, right: AffineUncertainty
) -> AffineUncertainty:
    ensure_supported_operation("residual_add")
    return left.add(right)


def interval_fixed_linear(matrix: object, state: Interval) -> Interval:
    """Coordinate enclosure of ``matrix @ state``."""

    ensure_supported_operation("fixed_linear")
    transform = as_float64(matrix)
    if transform.ndim != 2 or state.lower.ndim != 1:
        raise ValueError("linear bound expects a matrix and vector interval")
    if transform.shape[1] != state.lower.size:
        raise ValueError("linear input dimension mismatch")
    require_finite(transform, what="fixed linear matrix")
    lower = np.empty(transform.shape[0], dtype=np.float64)
    upper = np.empty(transform.shape[0], dtype=np.float64)
    for output, row in enumerate(transform):
        enclosed = interval_dot(Interval.point(row), state)
        lower[output] = float(enclosed.lower)
        upper[output] = float(enclosed.upper)
    return Interval(lower, upper)


def block_l2_fixed_linear(
    matrix: object, state: BlockL2Uncertainty
) -> LinearBlockL2Bound:
    """Bound a fixed linear map with a sum of safe blockwise L2 terms."""

    ensure_supported_operation("fixed_linear")
    transform = as_float64(matrix)
    if transform.ndim != 2 or transform.shape[1] != state.dimension:
        raise ValueError("linear matrix must have shape [output, block-L2 dimension]")
    require_finite(transform, what="fixed linear matrix")
    centers: list[float] = []
    center_lowers: list[float] = []
    center_uppers: list[float] = []
    radii: list[float] = []
    for row in transform:
        center_interval = interval_dot(Interval.point(row), Interval.point(state.center))
        center_lowers.append(float(center_interval.lower))
        center_uppers.append(float(center_interval.upper))
        centers.append(float(center_interval.midpoint()))
        terms: list[np.ndarray] = []
        for start, stop, radius in zip(
            state.block_starts, state.block_stops, state.block_radii
        ):
            terms.append(upper_product(l2_norm_upper(row[start:stop]), radius))
        radii.append(float(upper_add(*terms)))
    center_enclosure = Interval(np.asarray(center_lowers), np.asarray(center_uppers))
    # Expanding the complete centre interval by the L2 radius avoids treating
    # its floating-point midpoint as exact.
    radius_array = np.asarray(radii, dtype=np.float64)
    output = Interval(
        round_down(center_enclosure.lower - radius_array),
        round_up(center_enclosure.upper + radius_array),
    )
    return LinearBlockL2Bound(
        center_interval=center_enclosure,
        coordinate_radius=radius_array,
        output_interval=output,
    )


def interval_elementwise_product(left: Interval, right: Interval) -> Interval:
    ensure_supported_operation("elementwise_product")
    if left.shape != right.shape:
        raise ValueError("elementwise-product operands must have identical shapes")
    return interval_mul(left, right)


def affine_elementwise_product(
    left: AffineUncertainty, right: AffineUncertainty
) -> AffineUncertainty:
    """First-order affine product with every nonlinear term in the tail.

    For ``x = xc + X eps + tx`` and ``y = yc + Y eps + ty``, the retained
    coefficients are ``yc X + xc Y``.  The bound additionally charges both
    independent linear tails and ``|x-xc| |y-yc|``.  Shared generator IDs are
    aligned; independent tails never receive a shared identity.
    """

    ensure_supported_operation("elementwise_product")
    if left.dimension != right.dimension:
        raise ValueError("affine product dimensions differ")
    identities = left.generator_ids + tuple(
        identity for identity in right.generator_ids if identity not in left.generator_ids
    )
    left_generators = left.aligned_generators(identities)
    right_generators = right.aligned_generators(identities)

    center_product = interval_mul(Interval.point(left.center), Interval.point(right.center))
    center, center_rounding = center_product.center_radius()
    generators = np.empty_like(left_generators)
    coefficient_rounding = np.zeros(left.dimension, dtype=np.float64)
    for index in range(len(identities)):
        first = interval_mul(
            Interval.point(left_generators[index]), Interval.point(right.center)
        )
        second = interval_mul(
            Interval.point(right_generators[index]), Interval.point(left.center)
        )
        coefficient = interval_add(first, second)
        generators[index], rounding = coefficient.center_radius()
        coefficient_rounding = upper_add(coefficient_rounding, rounding)

    left_generator_radius = left.generator_radius()
    right_generator_radius = right.generator_radius()
    left_total_delta = upper_add(left_generator_radius, left.independent_tail_radius)
    right_total_delta = upper_add(right_generator_radius, right.independent_tail_radius)
    left_tail_linear = upper_product(np.abs(right.center), left.independent_tail_radius)
    right_tail_linear = upper_product(np.abs(left.center), right.independent_tail_radius)
    nonlinear_cross = upper_product(left_total_delta, right_total_delta)
    tail = upper_add(
        center_rounding,
        coefficient_rounding,
        left_tail_linear,
        right_tail_linear,
        nonlinear_cross,
    )
    return AffineUncertainty(center, identities, generators, tail)


def _square_interval(value: Interval) -> Interval:
    require_finite(value.lower, value.upper, what="RMSNorm input")
    max_abs = np.maximum(np.abs(value.lower), np.abs(value.upper))
    crosses_zero = (value.lower <= 0.0) & (value.upper >= 0.0)
    min_abs = np.minimum(np.abs(value.lower), np.abs(value.upper))
    lower_nominal = np.where(crosses_zero, 0.0, min_abs * min_abs)
    upper_nominal = max_abs * max_abs
    lower = np.where(lower_nominal == 0.0, 0.0, round_down(lower_nominal))
    return Interval(lower, round_up(upper_nominal))


def interval_rmsnorm(state: Interval, weight: object, epsilon: float) -> Interval:
    """Coordinate interval for ``weight*x/sqrt(mean(x^2)+epsilon)``.

    Dependency between numerator and denominator is intentionally not used;
    the resulting enclosure is conservative but sound.
    """

    ensure_supported_operation("rmsnorm")
    if state.lower.ndim != 1 or state.lower.size == 0:
        raise ValueError("RMSNorm requires a nonempty vector interval")
    scale = as_float64(weight)
    if scale.shape != state.shape:
        raise ValueError("RMSNorm weight shape mismatch")
    eps = np.float64(epsilon)
    require_finite(scale, eps, what="RMSNorm parameters")
    if eps <= 0.0:
        raise ValueError("RMSNorm epsilon must be strictly positive")
    squares = _square_interval(state)
    sum_squares = interval_sum(squares, axis=0)
    n = np.float64(state.lower.size)
    reciprocal_n = np.float64(1.0) / n
    mean_squares = interval_mul(
        sum_squares,
        Interval(round_down(reciprocal_n), round_up(reciprocal_n)),
    )
    variance = interval_add(mean_squares, Interval.point(eps))
    if float(variance.lower) <= 0.0 or not np.all(np.isfinite(variance.upper)):
        raise FloatingPointError("RMSNorm denominator is not finite and positive")
    root_lower = round_down(np.sqrt(variance.lower))
    root_upper = round_up(np.sqrt(variance.upper))
    if float(root_lower) <= 0.0:
        raise FloatingPointError("RMSNorm denominator lower bound is not positive")
    reciprocal = Interval(
        round_down(np.float64(1.0) / root_upper),
        round_up(np.float64(1.0) / root_lower),
    )
    normalized = interval_mul(state, reciprocal)
    return interval_mul(normalized, Interval.point(scale))


__all__ = [
    "BlockL2Uncertainty",
    "CONTROLLED_EVIDENCE",
    "LinearBlockL2Bound",
    "SUPPORTED_SIMPLE_OPERATIONS",
    "UnsupportedOperationError",
    "affine_elementwise_product",
    "affine_residual_add",
    "block_l2_fixed_linear",
    "ensure_supported_operation",
    "interval_elementwise_product",
    "interval_fixed_linear",
    "interval_residual_add",
    "interval_rmsnorm",
]

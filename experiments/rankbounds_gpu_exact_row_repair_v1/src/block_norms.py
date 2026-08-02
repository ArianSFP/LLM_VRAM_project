"""Directed-float64 blockwise residual bounds for 512-wide DOWN rows.

All nonnegative multiplications, additions, and square roots are rounded one
float64 step toward +infinity.  The resulting values enclose the corresponding
real operations on the supplied finite binary64 inputs.  Encoded norm helpers
similarly guarantee that decoded float32/float16 values never underestimate
their float64 references.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Iterable

import numpy as np


DOWN_WIDTH: Final[int] = 512
SUPPORTED_BLOCK_WIDTHS: Final[tuple[int, ...]] = (
    512, 256, 128, 64, 32, 16, 8, 4, 2, 1
)


class BoundError(ValueError):
    """Raised when a bound input violates shape/finite/nonnegative rules."""


def _next_up(value: float) -> float:
    if math.isnan(value):
        raise BoundError("NaN in outward arithmetic")
    if value == math.inf:
        return value
    return float(np.nextafter(np.float64(value), np.float64(np.inf)))


def _next_down(value: float) -> float:
    if math.isnan(value):
        raise BoundError("NaN in outward arithmetic")
    if value == -math.inf:
        return value
    return float(np.nextafter(np.float64(value), np.float64(-np.inf)))


def multiply_nonnegative_up(left: float, right: float) -> float:
    """Directed upper product of two finite nonnegative binary64 numbers."""

    a, b = float(left), float(right)
    if not (math.isfinite(a) and math.isfinite(b) and a >= 0.0 and b >= 0.0):
        raise BoundError("upper multiplication requires finite nonnegative inputs")
    if a == 0.0 or b == 0.0:
        return 0.0
    product = a * b
    return math.inf if math.isinf(product) else _next_up(product)


def add_nonnegative_up(left: float, right: float) -> float:
    """Directed upper sum of two nonnegative values."""

    a, b = float(left), float(right)
    if math.isnan(a) or math.isnan(b) or a < 0.0 or b < 0.0:
        raise BoundError("upper addition requires nonnegative non-NaN inputs")
    if math.isinf(a) or math.isinf(b):
        return math.inf
    if a == 0.0:
        return b
    if b == 0.0:
        return a
    return _next_up(a + b)


def sum_nonnegative_up(values: Iterable[float]) -> float:
    total = 0.0
    for value in values:
        total = add_nonnegative_up(total, float(value))
    return total


def l2_norm_upper(vector: np.ndarray | Iterable[float]) -> float:
    """Outward binary64 L2 norm of one finite vector."""

    values = np.asarray(vector, dtype=np.float64).reshape(-1)
    if np.any(~np.isfinite(values)):
        raise BoundError("norm input must be finite")
    squared = sum_nonnegative_up(
        multiply_nonnegative_up(abs(float(value)), abs(float(value))) for value in values
    )
    if squared == 0.0:
        return 0.0
    root = math.sqrt(squared)
    return math.inf if math.isinf(root) else _next_up(root)


def validate_block_width(block_width: int, dimension: int = DOWN_WIDTH) -> int:
    if isinstance(block_width, bool) or not isinstance(block_width, (int, np.integer)):
        raise BoundError("block width must be an integer")
    width = int(block_width)
    if dimension <= 0 or width <= 0 or dimension % width:
        raise BoundError("block width must be a positive divisor of the row width")
    if dimension == DOWN_WIDTH and width not in SUPPORTED_BLOCK_WIDTHS:
        raise BoundError(f"512-wide rows require one of {SUPPORTED_BLOCK_WIDTHS}")
    return width


def block_slices(block_width: int, dimension: int = DOWN_WIDTH) -> tuple[slice, ...]:
    width = validate_block_width(block_width, dimension)
    return tuple(slice(start, start + width) for start in range(0, dimension, width))


def block_l2_norms_upper(values: np.ndarray, block_width: int) -> np.ndarray:
    """Return outward L2 norms for every leading row and final-axis block."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 1 or np.any(~np.isfinite(array)):
        raise BoundError("block norm input must be a finite array")
    width = validate_block_width(block_width, array.shape[-1])
    rows = array.reshape(-1, array.shape[-1])
    blocks = block_slices(width, array.shape[-1])
    output = np.empty((rows.shape[0], len(blocks)), dtype=np.float64)
    for row_index, row in enumerate(rows):
        for block_index, block in enumerate(blocks):
            output[row_index, block_index] = l2_norm_upper(row[block])
    return output.reshape(*array.shape[:-1], len(blocks))


def encode_norms_upward(reference: np.ndarray, dtype: object) -> np.ndarray:
    """Encode norms so widening the encoded value never underestimates input."""

    target = np.dtype(dtype)
    if target not in (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64)):
        raise BoundError("norm encoding dtype must be float16, float32, or float64")
    values = np.asarray(reference, dtype=np.float64)
    if np.any(np.isnan(values)) or np.any(values < 0.0):
        raise BoundError("norm references must be nonnegative and not NaN")
    with np.errstate(over="ignore", invalid="ignore"):
        encoded = values.astype(target)
    decoded = encoded.astype(np.float64)
    underestimated = decoded < values
    if np.any(underestimated):
        direction = np.asarray(np.inf, dtype=target)
        encoded[underestimated] = np.nextafter(
            encoded[underestimated], direction, dtype=target
        )
    if np.any(encoded.astype(np.float64) < values):  # pragma: no cover - invariant
        raise AssertionError("upward norm encoding underestimated its reference")
    return encoded


@dataclass(frozen=True)
class ResidualBound:
    """Blockwise Cauchy components and routed aggregate row radii."""

    block_width: int
    row_block_norms: np.ndarray
    activation_block_norms: np.ndarray
    unweighted_block_bounds: np.ndarray
    weighted_block_bounds: np.ndarray
    expert_row_radii: np.ndarray
    aggregate_row_radii: np.ndarray
    arithmetic: str = "float64-directed-upward"


def residual_block_bound(
    residual_rows: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    block_width: int,
) -> ResidualBound:
    """Compute ``sum_e |rho_e| sum_b ||R_eib||2 ||x_eb||2``.

    ``residual_rows`` has shape ``[experts, rows, width]`` and activations
    ``[experts, width]``.  The returned expert radii are unweighted; aggregate
    radii include absolute routing weights.
    """

    residual = np.asarray(residual_rows, dtype=np.float64)
    x = np.asarray(activations, dtype=np.float64)
    rho = np.asarray(routing_weights, dtype=np.float64)
    if residual.ndim != 3 or x.ndim != 2 or rho.ndim != 1:
        raise BoundError("expected residual [E,O,K], activations [E,K], routing [E]")
    experts, rows, dimension = residual.shape
    if x.shape != (experts, dimension) or rho.shape != (experts,):
        raise BoundError("expert/activation/routing shapes disagree")
    if np.any(~np.isfinite(residual)) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(rho)):
        raise BoundError("residual bound inputs must be finite")
    width = validate_block_width(block_width, dimension)
    row_norms = block_l2_norms_upper(residual, width)
    activation_norms = block_l2_norms_upper(x, width)
    blocks = row_norms.shape[-1]
    unweighted = np.empty((experts, rows, blocks), dtype=np.float64)
    weighted = np.empty_like(unweighted)
    expert_radius = np.empty((experts, rows), dtype=np.float64)
    aggregate = np.zeros(rows, dtype=np.float64)
    for expert in range(experts):
        route_abs = abs(float(rho[expert]))
        for row in range(rows):
            for block in range(blocks):
                bound = multiply_nonnegative_up(
                    float(row_norms[expert, row, block]),
                    float(activation_norms[expert, block]),
                )
                unweighted[expert, row, block] = bound
                weighted[expert, row, block] = multiply_nonnegative_up(route_abs, bound)
            expert_radius[expert, row] = sum_nonnegative_up(unweighted[expert, row])
            aggregate[row] = add_nonnegative_up(
                aggregate[row], sum_nonnegative_up(weighted[expert, row])
            )
    return ResidualBound(
        block_width=width,
        row_block_norms=row_norms,
        activation_block_norms=activation_norms,
        unweighted_block_bounds=unweighted,
        weighted_block_bounds=weighted,
        expert_row_radii=expert_radius,
        aggregate_row_radii=aggregate,
    )


def outward_symmetric_interval(
    centre: np.ndarray | float, radius: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Outward endpoints for exact binary64 centre/radius inputs."""

    c, r = np.broadcast_arrays(
        np.asarray(centre, dtype=np.float64), np.asarray(radius, dtype=np.float64)
    )
    if np.any(~np.isfinite(c)) or np.any(np.isnan(r)) or np.any(r < 0.0):
        raise BoundError("centre must be finite and radius nonnegative/non-NaN")
    lower = c - r
    upper = c + r
    nonzero = r != 0.0
    lower = np.where(nonzero, np.nextafter(lower, -np.inf), lower)
    upper = np.where(nonzero, np.nextafter(upper, np.inf), upper)
    return lower, upper


def signed_dot_interval(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Directed enclosure of the real dot of finite binary64 vectors."""

    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise BoundError("dot operands must be equal finite vectors")
    lower = 0.0
    upper = 0.0
    for av, bv in zip(a, b):
        if av == 0.0 or bv == 0.0:
            product_lower = product_upper = 0.0
        else:
            product = float(av) * float(bv)
            if not math.isfinite(product):
                return -math.inf, math.inf
            product_lower, product_upper = _next_down(product), _next_up(product)
        if product_lower != 0.0:
            lower = _next_down(lower + product_lower)
        if product_upper != 0.0:
            upper = _next_up(upper + product_upper)
    return lower, upper


def scale_interval(lower: float, upper: float, scalar: float) -> tuple[float, float]:
    """Outward multiplication of a real interval by a finite scalar."""

    if lower > upper or not math.isfinite(scalar) or math.isnan(lower) or math.isnan(upper):
        raise BoundError("invalid interval/scalar")
    if scalar == 0.0:
        return 0.0, 0.0
    products = (lower * scalar, upper * scalar)
    lo, hi = min(products), max(products)
    return _next_down(lo), _next_up(hi)


__all__ = [
    "BoundError",
    "DOWN_WIDTH",
    "ResidualBound",
    "SUPPORTED_BLOCK_WIDTHS",
    "add_nonnegative_up",
    "block_l2_norms_upper",
    "block_slices",
    "encode_norms_upward",
    "l2_norm_upper",
    "multiply_nonnegative_up",
    "outward_symmetric_interval",
    "residual_block_bound",
    "scale_interval",
    "signed_dot_interval",
    "sum_nonnegative_up",
    "validate_block_width",
]

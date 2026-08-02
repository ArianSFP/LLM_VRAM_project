"""Proof-safe blockwise direct-pair L2 bounds for 512-wide D rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Mapping

import numpy as np

try:  # Support both package and WORK_DIR/src-on-sys.path execution.
    from .direct_pair_norms import (
        BoundArithmeticError,
        direct_pair_difference,
        lp_norms_upper,
        nonnegative_multiply_upper,
        normalise_float_dtype,
        sum_nonnegative_upper,
    )
except ImportError:  # pragma: no cover - exercised by script-style consumers.
    from direct_pair_norms import (
        BoundArithmeticError,
        direct_pair_difference,
        lp_norms_upper,
        nonnegative_multiply_upper,
        normalise_float_dtype,
        sum_nonnegative_upper,
    )


ROW_WIDTH: Final[int] = 512
SUPPORTED_BLOCK_WIDTHS: Final[tuple[int, ...]] = (
    512,
    256,
    128,
    64,
    32,
    16,
    8,
    4,
    2,
    1,
)


@dataclass(frozen=True)
class BlockwiseBoundResult:
    """One block schedule and its outward dot radius."""

    block_width: int
    pair_block_norms: np.ndarray
    activation_block_norms: np.ndarray
    radius_upper: float | np.ndarray
    dtype: str


def validate_block_width(block_width: int, dimension: int = ROW_WIDTH) -> int:
    if isinstance(block_width, bool) or int(block_width) != block_width:
        raise ValueError("block width must be an integer")
    width = int(block_width)
    if dimension <= 0 or width <= 0 or dimension % width:
        raise ValueError("block width must be a positive divisor of the dimension")
    if dimension == ROW_WIDTH and width not in SUPPORTED_BLOCK_WIDTHS:
        raise ValueError(
            f"512-wide rows require one of {SUPPORTED_BLOCK_WIDTHS}"
        )
    return width


def block_slices(
    block_width: int, dimension: int = ROW_WIDTH
) -> tuple[slice, ...]:
    width = validate_block_width(block_width, dimension)
    return tuple(slice(start, start + width) for start in range(0, dimension, width))


def block_l2_norms_from_absolute_upper(
    absolute_upper: object,
    block_width: int,
    *,
    dtype: object = np.float64,
) -> np.ndarray:
    """Return one outward L2 norm per coordinate block.

    The input may be ``[512]`` or ``[..., 512]`` and must already upper-bound
    every component magnitude.
    """

    target_dtype = normalise_float_dtype(dtype)
    magnitude = np.asarray(absolute_upper, dtype=np.float64)
    if magnitude.ndim < 1 or magnitude.shape[-1] != ROW_WIDTH:
        raise BoundArithmeticError("pair magnitudes must end in width 512")
    if np.any(np.isnan(magnitude)) or np.any(magnitude < 0.0):
        raise BoundArithmeticError("pair magnitudes must be nonnegative")
    width = validate_block_width(block_width)
    values = [
        np.asarray(
            lp_norms_upper(
                magnitude[..., block], 2.0, axis=-1, dtype=target_dtype
            ),
            dtype=target_dtype,
        )
        for block in block_slices(width)
    ]
    return np.stack(values, axis=-1)


def activation_block_l2_norms_upper(
    activation: object,
    block_width: int,
    *,
    dtype: object = np.float64,
) -> np.ndarray:
    """Outward L2 activation norm for every coordinate block."""

    x = np.asarray(activation, dtype=np.float64)
    if x.ndim != 1 or x.shape != (ROW_WIDTH,) or not np.all(np.isfinite(x)):
        raise BoundArithmeticError("activation must be one finite width-512 row")
    return block_l2_norms_from_absolute_upper(
        np.abs(x), block_width, dtype=dtype
    )


def blockwise_l2_bound_from_norms(
    pair_block_norms: object,
    activation_block_norms: object,
    *,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Sum blockwise Cauchy products with outward arithmetic."""

    target_dtype = normalise_float_dtype(dtype)
    pair = np.asarray(pair_block_norms, dtype=np.float64)
    activation = np.asarray(activation_block_norms, dtype=np.float64)
    if pair.ndim < 1 or activation.ndim != 1 or pair.shape[-1] != activation.size:
        raise BoundArithmeticError("pair and activation block schedules differ")
    if (
        np.any(np.isnan(pair))
        or np.any(pair < 0.0)
        or np.any(np.isnan(activation))
        or np.any(activation < 0.0)
    ):
        raise BoundArithmeticError("block norms must be nonnegative")
    products = nonnegative_multiply_upper(pair, activation, target_dtype)
    return sum_nonnegative_upper(products, axis=-1, dtype=target_dtype)


def blockwise_direct_pair_bound(
    candidate: object,
    competitors: object,
    activation: object,
    block_width: int,
    *,
    candidate_radius: object | None = None,
    competitor_radius: object | None = None,
    dtype: object = np.float64,
) -> BlockwiseBoundResult:
    """Build the direct pair and bound its signed dot block by block."""

    target_dtype = normalise_float_dtype(dtype)
    pair = direct_pair_difference(
        candidate,
        competitors,
        candidate_radius=candidate_radius,
        competitor_radius=competitor_radius,
        dtype=target_dtype,
    )
    pair_norms = block_l2_norms_from_absolute_upper(
        pair.absolute_upper, block_width, dtype=target_dtype
    )
    x_norms = activation_block_l2_norms_upper(
        activation, block_width, dtype=target_dtype
    )
    bound = blockwise_l2_bound_from_norms(
        pair_norms, x_norms, dtype=target_dtype
    )
    return BlockwiseBoundResult(
        block_width=int(block_width),
        pair_block_norms=pair_norms,
        activation_block_norms=x_norms,
        radius_upper=bound,
        dtype=target_dtype.name,
    )


def width_one_absolute_product_bound(
    candidate: object,
    competitors: object,
    activation: object,
    *,
    candidate_radius: object | None = None,
    competitor_radius: object | None = None,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Return ``sum_i upper(|v_i|) upper(|x_i|)``.

    This is the width-one member of the blockwise L2 family.  It is still an
    unsigned radius, not the exact signed dot.
    """

    return blockwise_direct_pair_bound(
        candidate,
        competitors,
        activation,
        1,
        candidate_radius=candidate_radius,
        competitor_radius=competitor_radius,
        dtype=dtype,
    ).radius_upper


def all_blockwise_direct_pair_bounds(
    candidate: object,
    competitors: object,
    activation: object,
    *,
    widths: tuple[int, ...] = SUPPORTED_BLOCK_WIDTHS,
    candidate_radius: object | None = None,
    competitor_radius: object | None = None,
    dtype: object = np.float64,
) -> Mapping[int, BlockwiseBoundResult]:
    """Evaluate a deterministic schedule of independently valid widths."""

    if len(set(widths)) != len(widths):
        raise ValueError("block-width schedule contains duplicates")
    return {
        validate_block_width(width): blockwise_direct_pair_bound(
            candidate,
            competitors,
            activation,
            width,
            candidate_radius=candidate_radius,
            competitor_radius=competitor_radius,
            dtype=dtype,
        )
        for width in widths
    }


def combine_weighted_expert_bounds(
    expert_pair_bounds: object,
    absolute_routing_weights: object,
    *,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Outward ``sum_e |w_e| B_e`` over the final expert axis."""

    target_dtype = normalise_float_dtype(dtype)
    bounds = np.asarray(expert_pair_bounds, dtype=np.float64)
    weights = np.asarray(absolute_routing_weights, dtype=np.float64)
    if bounds.ndim < 1 or weights.ndim != 1 or bounds.shape[-1] != weights.size:
        raise BoundArithmeticError("expert bounds and routing weights differ")
    if (
        np.any(np.isnan(bounds))
        or np.any(bounds < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
    ):
        raise BoundArithmeticError("expert radii/weights must be nonnegative")
    products = nonnegative_multiply_upper(bounds, weights, target_dtype)
    return sum_nonnegative_upper(products, axis=-1, dtype=target_dtype)


__all__ = [
    "BlockwiseBoundResult",
    "ROW_WIDTH",
    "SUPPORTED_BLOCK_WIDTHS",
    "activation_block_l2_norms_upper",
    "all_blockwise_direct_pair_bounds",
    "block_l2_norms_from_absolute_upper",
    "block_slices",
    "blockwise_direct_pair_bound",
    "blockwise_l2_bound_from_norms",
    "combine_weighted_expert_bounds",
    "validate_block_width",
    "width_one_absolute_product_bound",
]

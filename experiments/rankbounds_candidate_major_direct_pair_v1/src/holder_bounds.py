"""Hölder residual-bound library and sound bound intersections."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Mapping

import numpy as np

try:  # Support package and script-style imports.
    from .blockwise_bounds import ROW_WIDTH, block_slices, validate_block_width
    from .direct_pair_norms import (
        BoundArithmeticError,
        cast_nonnegative_upper,
        direct_pair_difference,
        lp_norms_upper,
        nonnegative_multiply_upper,
        normalise_float_dtype,
        sum_nonnegative_upper,
    )
except ImportError:  # pragma: no cover
    from blockwise_bounds import ROW_WIDTH, block_slices, validate_block_width
    from direct_pair_norms import (
        BoundArithmeticError,
        cast_nonnegative_upper,
        direct_pair_difference,
        lp_norms_upper,
        nonnegative_multiply_upper,
        normalise_float_dtype,
        sum_nonnegative_upper,
    )


@dataclass(frozen=True)
class HolderPair:
    label: str
    p: float
    q: float


HOLDER_PAIRS: Final[tuple[HolderPair, ...]] = (
    HolderPair("p1_qinf", 1.0, math.inf),
    HolderPair("p4over3_q4", 4.0 / 3.0, 4.0),
    HolderPair("p2_q2", 2.0, 2.0),
    HolderPair("p4_q4over3", 4.0, 4.0 / 3.0),
    HolderPair("pinf_q1", math.inf, 1.0),
)


@dataclass(frozen=True)
class BoundSelection:
    """Pointwise minimum of independently sound nonnegative radii."""

    value_upper: float | np.ndarray
    winner: str | np.ndarray
    runner_up: str | np.ndarray


@dataclass(frozen=True)
class HolderEvaluation:
    bounds: Mapping[str, float | np.ndarray]
    selection: BoundSelection


@dataclass(frozen=True)
class PerBlockHolderResult:
    block_width: int
    radius_upper: float | np.ndarray
    block_bounds: np.ndarray
    winning_pair: np.ndarray
    dtype: str


def _pair_by_label(label: str) -> HolderPair:
    for pair in HOLDER_PAIRS:
        if pair.label == label:
            return pair
    raise ValueError(f"unknown Hölder pair {label!r}")


def minimum_of_valid_bounds(
    bounds: Mapping[str, object],
    *,
    dtype: object = np.float64,
) -> BoundSelection:
    """Take a pointwise minimum without weakening any source bound.

    Every input must already be a valid nonnegative upper radius.  A lower
    precision request first casts each source *upward* before selecting.
    Deterministic ties follow mapping insertion order.
    """

    if not bounds:
        raise ValueError("at least one valid bound is required")
    target_dtype = normalise_float_dtype(dtype)
    labels = tuple(bounds)
    arrays = [
        np.asarray(cast_nonnegative_upper(bounds[label], target_dtype))
        for label in labels
    ]
    try:
        broadcast = np.broadcast_arrays(*arrays)
    except ValueError as error:
        raise BoundArithmeticError("valid bounds do not share a shape") from error
    stacked = np.stack(broadcast, axis=0).astype(target_dtype, copy=False)
    if np.any(np.isnan(stacked)) or np.any(stacked < 0.0):
        raise BoundArithmeticError("valid bounds must be nonnegative")
    order = np.argsort(stacked, axis=0, kind="stable")
    winner_index = order[0]
    runner_index = order[1] if len(labels) > 1 else order[0]
    selected = np.take_along_axis(stacked, winner_index[None, ...], axis=0)[0]
    label_array = np.asarray(labels, dtype=object)
    winner = label_array[winner_index]
    runner = label_array[runner_index]
    if selected.ndim == 0:
        return BoundSelection(float(selected), str(winner), str(runner))
    return BoundSelection(selected, winner, runner)


def holder_bound_from_absolute_upper(
    pair_absolute_upper: object,
    activation: object,
    pair: HolderPair,
    *,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Global ``upper(||v||_p) upper(||x||_q)``."""

    target_dtype = normalise_float_dtype(dtype)
    magnitude = np.asarray(pair_absolute_upper, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if magnitude.ndim < 1 or x.ndim != 1 or magnitude.shape[-1] != x.size:
        raise BoundArithmeticError("pair and activation dimensions differ")
    if (
        np.any(np.isnan(magnitude))
        or np.any(magnitude < 0.0)
        or not np.all(np.isfinite(x))
    ):
        raise BoundArithmeticError("invalid Hölder operands")
    v_norm = lp_norms_upper(magnitude, pair.p, dtype=target_dtype)
    x_norm = lp_norms_upper(x, pair.q, dtype=target_dtype)
    return nonnegative_multiply_upper(v_norm, x_norm, target_dtype)


def global_holder_bounds_from_absolute_upper(
    pair_absolute_upper: object,
    activation: object,
    *,
    pairs: tuple[HolderPair, ...] = HOLDER_PAIRS,
    dtype: object = np.float64,
) -> HolderEvaluation:
    """Evaluate and intersect all requested global Hölder pairs."""

    if not pairs or len({pair.label for pair in pairs}) != len(pairs):
        raise ValueError("Hölder-pair schedule must be nonempty and unique")
    results = {
        pair.label: holder_bound_from_absolute_upper(
            pair_absolute_upper, activation, pair, dtype=dtype
        )
        for pair in pairs
    }
    return HolderEvaluation(
        bounds=results,
        selection=minimum_of_valid_bounds(results, dtype=dtype),
    )


def global_direct_pair_holder_bounds(
    candidate: object,
    competitors: object,
    activation: object,
    *,
    candidate_radius: object | None = None,
    competitor_radius: object | None = None,
    pairs: tuple[HolderPair, ...] = HOLDER_PAIRS,
    dtype: object = np.float64,
) -> HolderEvaluation:
    """Construct direct differences and evaluate the global library."""

    difference = direct_pair_difference(
        candidate,
        competitors,
        candidate_radius=candidate_radius,
        competitor_radius=competitor_radius,
        dtype=dtype,
    )
    return global_holder_bounds_from_absolute_upper(
        difference.absolute_upper,
        activation,
        pairs=pairs,
        dtype=dtype,
    )


def blockwise_holder_bound_from_absolute_upper(
    pair_absolute_upper: object,
    activation: object,
    block_width: int,
    pair: HolderPair,
    *,
    dtype: object = np.float64,
) -> float | np.ndarray:
    """Apply the same Hölder pair independently to every block."""

    target_dtype = normalise_float_dtype(dtype)
    magnitude = np.asarray(pair_absolute_upper, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if magnitude.ndim < 1 or magnitude.shape[-1] != ROW_WIDTH:
        raise BoundArithmeticError("pair magnitudes must end in width 512")
    if x.shape != (ROW_WIDTH,) or not np.all(np.isfinite(x)):
        raise BoundArithmeticError("activation must be one finite width-512 row")
    width = validate_block_width(block_width)
    contributions = []
    for block in block_slices(width):
        v_norm = lp_norms_upper(
            magnitude[..., block], pair.p, dtype=target_dtype
        )
        x_norm = lp_norms_upper(x[block], pair.q, dtype=target_dtype)
        contributions.append(
            np.asarray(
                nonnegative_multiply_upper(v_norm, x_norm, target_dtype),
                dtype=target_dtype,
            )
        )
    stacked = np.stack(contributions, axis=-1)
    return sum_nonnegative_upper(stacked, axis=-1, dtype=target_dtype)


def blockwise_holder_library_from_absolute_upper(
    pair_absolute_upper: object,
    activation: object,
    block_width: int,
    *,
    pairs: tuple[HolderPair, ...] = HOLDER_PAIRS,
    dtype: object = np.float64,
) -> HolderEvaluation:
    """Evaluate fixed-p blockwise Hölder bounds and select the best."""

    results = {
        pair.label: blockwise_holder_bound_from_absolute_upper(
            pair_absolute_upper,
            activation,
            block_width,
            pair,
            dtype=dtype,
        )
        for pair in pairs
    }
    return HolderEvaluation(
        bounds=results,
        selection=minimum_of_valid_bounds(results, dtype=dtype),
    )


def per_block_best_holder_bound_from_absolute_upper(
    pair_absolute_upper: object,
    activation: object,
    block_width: int,
    *,
    pairs: tuple[HolderPair, ...] = HOLDER_PAIRS,
    dtype: object = np.float64,
) -> PerBlockHolderResult:
    """Choose p independently per block, then outward-sum contributions."""

    target_dtype = normalise_float_dtype(dtype)
    magnitude = np.asarray(pair_absolute_upper, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if magnitude.ndim < 1 or magnitude.shape[-1] != ROW_WIDTH:
        raise BoundArithmeticError("pair magnitudes must end in width 512")
    if x.shape != (ROW_WIDTH,) or not np.all(np.isfinite(x)):
        raise BoundArithmeticError("activation must be one finite width-512 row")
    if not pairs or len({pair.label for pair in pairs}) != len(pairs):
        raise ValueError("Hölder-pair schedule must be nonempty and unique")
    width = validate_block_width(block_width)
    selected_contributions = []
    winners = []
    for block in block_slices(width):
        candidates = {
            pair.label: nonnegative_multiply_upper(
                lp_norms_upper(
                    magnitude[..., block], pair.p, dtype=target_dtype
                ),
                lp_norms_upper(x[block], pair.q, dtype=target_dtype),
                target_dtype,
            )
            for pair in pairs
        }
        selection = minimum_of_valid_bounds(candidates, dtype=target_dtype)
        selected_contributions.append(
            np.asarray(selection.value_upper, dtype=target_dtype)
        )
        winners.append(np.asarray(selection.winner, dtype=object))
    block_bounds = np.stack(selected_contributions, axis=-1)
    winning_pair = np.stack(winners, axis=-1)
    total = sum_nonnegative_upper(block_bounds, axis=-1, dtype=target_dtype)
    return PerBlockHolderResult(
        block_width=width,
        radius_upper=total,
        block_bounds=block_bounds,
        winning_pair=winning_pair,
        dtype=target_dtype.name,
    )


def holder_pair(label: str) -> HolderPair:
    """Public deterministic lookup for a tested conjugate pair."""

    return _pair_by_label(label)


best_valid_bound = minimum_of_valid_bounds


__all__ = [
    "BoundSelection",
    "HOLDER_PAIRS",
    "HolderEvaluation",
    "HolderPair",
    "PerBlockHolderResult",
    "blockwise_holder_bound_from_absolute_upper",
    "blockwise_holder_library_from_absolute_upper",
    "global_direct_pair_holder_bounds",
    "global_holder_bounds_from_absolute_upper",
    "holder_bound_from_absolute_upper",
    "holder_pair",
    "best_valid_bound",
    "minimum_of_valid_bounds",
    "per_block_best_holder_bound_from_absolute_upper",
]

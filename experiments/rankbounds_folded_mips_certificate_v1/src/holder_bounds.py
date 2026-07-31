"""Outward Hölder residual bounds.

The p=4/3 norm is enclosed through the log-convex interpolation inequality

    ||z||_(4/3) <= sqrt(||z||_1 ||z||_2),

which avoids trusting a fractional-power libm call.  This may be looser than
the exact norm, but it is a mathematical upper bound and therefore remains
eligible for fail-closed intersection with the other families.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from residual_pairs import (
    block_slices,
    direct_pair,
    nonnegative_add_upper,
    nonnegative_divide_upper,
    nonnegative_multiply_upper,
    sqrt_upper,
    sum_nonnegative_upper,
)


HOLDER_PAIRS: tuple[tuple[float, float], ...] = (
    (1.0, math.inf),
    (4.0 / 3.0, 4.0),
    (2.0, 2.0),
    (4.0, 4.0 / 3.0),
    (math.inf, 1.0),
)


def _finite_vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector")
    return np.ascontiguousarray(result)


def _absolute_upper(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (
        result.ndim != 1
        or np.any(np.isnan(result))
        or np.any(result < 0.0)
    ):
        raise ValueError(f"{name} must be a nonnegative vector")
    return np.ascontiguousarray(result)


def _stable_even_norm(absolute: np.ndarray, power: int) -> float:
    if power not in (2, 4):
        raise ValueError("only powers 2 and 4 are supported")
    if absolute.size == 0 or np.all(absolute == 0.0):
        return 0.0
    if np.any(np.isposinf(absolute)):
        return math.inf
    scale = float(np.max(absolute))
    normalized = np.asarray(
        nonnegative_divide_upper(absolute, scale), dtype=np.float64
    )
    square = np.asarray(
        nonnegative_multiply_upper(normalized, normalized), dtype=np.float64
    )
    powered = (
        square
        if power == 2
        else np.asarray(
            nonnegative_multiply_upper(square, square), dtype=np.float64
        )
    )
    summed = float(sum_nonnegative_upper(powered))
    root = float(sqrt_upper(summed))
    if power == 4:
        root = float(sqrt_upper(root))
    return float(nonnegative_multiply_upper(scale, root))


def lp_norm_upper_from_absolute(absolute_upper: object, p: float) -> float:
    """Upper bound for an Lp norm from componentwise magnitude bounds."""

    absolute = _absolute_upper(absolute_upper, name="absolute_upper")
    if p == 1.0:
        return float(sum_nonnegative_upper(absolute))
    if p == 2.0:
        return _stable_even_norm(absolute, 2)
    if p == 4.0:
        return _stable_even_norm(absolute, 4)
    if p == math.inf:
        return float(np.max(absolute, initial=0.0))
    if p == 4.0 / 3.0:
        l1 = lp_norm_upper_from_absolute(absolute, 1.0)
        l2 = lp_norm_upper_from_absolute(absolute, 2.0)
        product = float(nonnegative_multiply_upper(l1, l2))
        return float(sqrt_upper(product))
    raise ValueError("p must be one of 1, 4/3, 2, 4, infinity")


def lp_norm_upper(vector: object, p: float) -> float:
    source = _finite_vector(vector, name="vector")
    return lp_norm_upper_from_absolute(np.abs(source), p)


def conjugate_exponent(p: float) -> float:
    for first, second in HOLDER_PAIRS:
        if p == first:
            return second
    raise ValueError("p must be one of the configured Hölder exponents")


def holder_bound(vector: object, activation: object, p: float) -> float:
    """Return ``||vector||_p ||activation||_q`` with outward arithmetic."""

    v = _finite_vector(vector, name="vector")
    x = _finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("vector and activation dimensions differ")
    q = conjugate_exponent(p)
    return float(
        nonnegative_multiply_upper(
            lp_norm_upper(v, p), lp_norm_upper(x, q)
        )
    )


def pair_holder_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    p: float,
) -> float:
    """Hölder bound using a direct outward pair subtraction."""

    pair = direct_pair(row_candidate, row_competitor)
    x = _finite_vector(activation, name="activation")
    if pair.absolute_upper.shape != x.shape:
        raise ValueError("pair and activation dimensions differ")
    q = conjugate_exponent(p)
    return float(
        nonnegative_multiply_upper(
            lp_norm_upper_from_absolute(pair.absolute_upper, p),
            lp_norm_upper(x, q),
        )
    )


def holder_family_bounds(
    vector: object, activation: object
) -> dict[tuple[float, float], float]:
    return {
        (p, q): holder_bound(vector, activation, p)
        for p, q in HOLDER_PAIRS
    }


@dataclass(frozen=True)
class HolderSelection:
    bound: float
    p: float
    q: float
    all_bounds: Mapping[tuple[float, float], float]


def best_holder_bound(vector: object, activation: object) -> HolderSelection:
    values = holder_family_bounds(vector, activation)
    winner = min(HOLDER_PAIRS, key=lambda pair: values[pair])
    return HolderSelection(
        bound=float(values[winner]),
        p=winner[0],
        q=winner[1],
        all_bounds=values,
    )


def blockwise_holder_bound(
    vector: object, activation: object, block_width: int, p: float
) -> float:
    v = _finite_vector(vector, name="vector")
    x = _finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("vector and activation dimensions differ")
    total = 0.0
    for block in block_slices(v.size, block_width):
        total = float(
            nonnegative_add_upper(
                total, holder_bound(v[block], x[block], p)
            )
        )
    return total


@dataclass(frozen=True)
class BlockHolderSelection:
    bound: float
    block_width: int
    winners: tuple[tuple[float, float], ...]
    block_bounds: tuple[float, ...]


def per_block_best_holder_bound(
    vector: object, activation: object, block_width: int
) -> BlockHolderSelection:
    """Choose p independently per block before adding block radii."""

    v = _finite_vector(vector, name="vector")
    x = _finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("vector and activation dimensions differ")
    total = 0.0
    winners: list[tuple[float, float]] = []
    bounds: list[float] = []
    for block in block_slices(v.size, block_width):
        selection = best_holder_bound(v[block], x[block])
        total = float(nonnegative_add_upper(total, selection.bound))
        winners.append((selection.p, selection.q))
        bounds.append(selection.bound)
    return BlockHolderSelection(
        bound=total,
        block_width=int(block_width),
        winners=tuple(winners),
        block_bounds=tuple(bounds),
    )


def per_block_best_pair_holder_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    block_width: int,
) -> BlockHolderSelection:
    pair = direct_pair(row_candidate, row_competitor)
    x = _finite_vector(activation, name="activation")
    if pair.centre.shape != x.shape:
        raise ValueError("pair and activation dimensions differ")
    # Use componentwise upper magnitudes as a nonnegative representative.
    return per_block_best_holder_bound(
        pair.absolute_upper, x, block_width
    )


__all__ = [
    "BlockHolderSelection",
    "HOLDER_PAIRS",
    "HolderSelection",
    "best_holder_bound",
    "blockwise_holder_bound",
    "conjugate_exponent",
    "holder_bound",
    "holder_family_bounds",
    "lp_norm_upper",
    "lp_norm_upper_from_absolute",
    "pair_holder_bound",
    "per_block_best_holder_bound",
    "per_block_best_pair_holder_bound",
]

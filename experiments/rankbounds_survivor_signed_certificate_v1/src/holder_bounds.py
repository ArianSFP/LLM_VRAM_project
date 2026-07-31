"""Outward Hölder residual-bound library.

Each member is independently valid; selecting the smallest returned radius is
therefore fail-closed.  The supported exponent pairs are fixed by the
experiment contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from expert_side_factor import guard_deployment_inputs
from residual_bounds import (
    add_nonnegative_upper,
    block_slices,
    direct_pair,
    divide_nonnegative_upper,
    finite_matrix,
    finite_vector,
    multiply_nonnegative_upper,
    nonnegative,
    sum_nonnegative_upper,
)


HOLDER_PAIRS: tuple[tuple[float, float], ...] = (
    (1.0, math.inf),
    (4.0 / 3.0, 4.0),
    (2.0, 2.0),
    (4.0, 4.0 / 3.0),
    (math.inf, 1.0),
)


def _pow_upper(base: object, exponent: float) -> np.ndarray:
    source = nonnegative(base, name="base")
    if not np.isfinite(exponent) or exponent <= 0.0:
        raise ValueError("power exponent must be finite and positive")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        nominal = np.power(source, np.float64(exponent))
    if np.any(np.isnan(nominal)):
        raise ValueError("indeterminate nonnegative power")
    # Pad by two representable values.  This is deliberately conservative for
    # the platform libm power operation as well as its final binary64 rounding.
    result = np.nextafter(np.nextafter(nominal, np.inf), np.inf)
    result = np.where(source == 0.0, 0.0, result)
    return np.asarray(result, dtype=np.float64)


def conjugate_exponent(p: float) -> float:
    if p == 1.0:
        return math.inf
    if math.isinf(p) and p > 0:
        return 1.0
    if not np.isfinite(p) or p <= 1.0:
        raise ValueError("p must be at least one")
    return float(p / (p - 1.0))


def lp_norm_upper_from_absolute(absolute_upper: object, p: float) -> float:
    values = nonnegative(absolute_upper, name="absolute_upper")
    if values.ndim != 1:
        raise ValueError("absolute_upper must be a vector")
    if values.size == 0 or np.all(values == 0.0):
        return 0.0
    if p == math.inf:
        return float(np.max(values))
    if not np.isfinite(p) or p < 1.0:
        raise ValueError("p must lie in [1, infinity]")
    if p == 1.0:
        return float(sum_nonnegative_upper(values))
    if np.any(np.isposinf(values)):
        return math.inf
    scale = float(np.max(values))
    normalized = np.asarray(divide_nonnegative_upper(values, scale), dtype=np.float64)
    powers = _pow_upper(normalized, p)
    powered_sum = float(sum_nonnegative_upper(powers))
    root = float(_pow_upper(np.asarray(powered_sum), 1.0 / p))
    return float(multiply_nonnegative_upper(scale, root))


def lp_norm_upper(vector: object, p: float) -> float:
    return lp_norm_upper_from_absolute(np.abs(finite_vector(vector)), p)


def holder_bound(vector: object, activation: object, p: float, q: float | None = None) -> float:
    v = finite_vector(vector, name="vector")
    x = finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("vector and activation dimensions differ")
    expected_q = conjugate_exponent(float(p))
    selected_q = expected_q if q is None else float(q)
    if not (
        (math.isinf(selected_q) and math.isinf(expected_q))
        # ``4/3`` is not exactly representable, so evaluating p/(p-1)
        # differs from the declared q=4 by a few binary64 ulps.
        or np.isclose(selected_q, expected_q, rtol=0.0, atol=4e-15)
    ):
        raise ValueError("p and q are not conjugate")
    return float(
        multiply_nonnegative_upper(
            lp_norm_upper(v, float(p)), lp_norm_upper(x, selected_q)
        )
    )


def pair_holder_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    p: float,
    q: float | None = None,
) -> float:
    pair = direct_pair(row_candidate, row_competitor)
    # Componentwise upper magnitudes monotonically enlarge every p norm.
    return holder_bound(pair.absolute_upper, activation, p, q)


@dataclass(frozen=True)
class HolderSelection:
    bound: float
    p: float
    q: float
    per_pair: tuple[tuple[float, float, float], ...]


def holder_family_bounds(vector: object, activation: object) -> tuple[tuple[float, float, float], ...]:
    return tuple(
        (p, q, holder_bound(vector, activation, p, q)) for p, q in HOLDER_PAIRS
    )


def best_holder_bound(vector: object, activation: object) -> HolderSelection:
    family = holder_family_bounds(vector, activation)
    winner = min(family, key=lambda item: (item[2], item[0]))
    return HolderSelection(
        bound=winner[2], p=winner[0], q=winner[1], per_pair=family
    )


def best_pair_holder_bound(
    row_candidate: object, row_competitor: object, activation: object
) -> HolderSelection:
    pair = direct_pair(row_candidate, row_competitor)
    return best_holder_bound(pair.absolute_upper, activation)


def blockwise_holder_bound(
    vector: object,
    activation: object,
    p: float,
    block_width: int,
    q: float | None = None,
) -> float:
    v = finite_vector(vector, name="vector")
    x = finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("vector and activation dimensions differ")
    total = 0.0
    for block in block_slices(v.size, block_width):
        total = float(
            add_nonnegative_upper(total, holder_bound(v[block], x[block], p, q))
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
    v = finite_vector(vector, name="vector")
    x = finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("vector and activation dimensions differ")
    total = 0.0
    winners: list[tuple[float, float]] = []
    bounds: list[float] = []
    for block in block_slices(v.size, block_width):
        selection = best_holder_bound(v[block], x[block])
        total = float(add_nonnegative_upper(total, selection.bound))
        winners.append((selection.p, selection.q))
        bounds.append(selection.bound)
    return BlockHolderSelection(total, int(block_width), tuple(winners), tuple(bounds))


def per_block_best_pair_holder_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    block_width: int,
) -> BlockHolderSelection:
    pair = direct_pair(row_candidate, row_competitor)
    return per_block_best_holder_bound(pair.absolute_upper, activation, block_width)


def expert_best_holder_bound(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
    *,
    block_width: int | None = None,
    deployment_inputs: Mapping[str, object] | None = None,
) -> float:
    """Sum independently selected valid Hölder radii over experts."""

    guard_deployment_inputs(deployment_inputs)
    weights = finite_vector(routing_weights, name="routing_weights")
    x = finite_matrix(activations, name="activations")
    if not residuals or len(residuals) != weights.size or x.shape[0] != weights.size:
        raise ValueError("expert counts differ")
    total = 0.0
    common_shape: tuple[int, int] | None = None
    for expert, value in enumerate(residuals):
        matrix = finite_matrix(value, name=f"residuals[{expert}]")
        if common_shape is None:
            common_shape = matrix.shape
        elif matrix.shape != common_shape:
            raise ValueError("residual matrix shapes differ")
        if not 0 <= candidate < matrix.shape[0] or not 0 <= competitor < matrix.shape[0]:
            raise IndexError("candidate or competitor outside vocabulary")
        if matrix.shape[1] != x.shape[1]:
            raise ValueError("residual and activation widths differ")
        pair = direct_pair(matrix[candidate], matrix[competitor])
        if block_width is None:
            local = best_holder_bound(pair.absolute_upper, x[expert]).bound
        else:
            local = per_block_best_holder_bound(
                pair.absolute_upper, x[expert], block_width
            ).bound
        term = multiply_nonnegative_upper(abs(weights[expert]), local)
        total = float(add_nonnegative_upper(total, term))
    return total


__all__ = [
    "BlockHolderSelection",
    "HOLDER_PAIRS",
    "HolderSelection",
    "best_holder_bound",
    "best_pair_holder_bound",
    "blockwise_holder_bound",
    "conjugate_exponent",
    "expert_best_holder_bound",
    "holder_bound",
    "holder_family_bounds",
    "lp_norm_upper",
    "lp_norm_upper_from_absolute",
    "pair_holder_bound",
    "per_block_best_holder_bound",
    "per_block_best_pair_holder_bound",
]

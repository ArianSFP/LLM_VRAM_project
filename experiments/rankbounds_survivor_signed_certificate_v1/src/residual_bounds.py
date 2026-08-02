"""Outward-conservative residual bounds for the true expert-side contract.

Binary64 model rows and activations are treated as exact input reals.  Every
operation contributing to an upper radius is rounded towards ``+inf``.  Signed
reference dot products are available only through explicitly audit-prefixed
functions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from expert_side_factor import guard_deployment_inputs


POS_INF = np.float64(np.inf)
NEG_INF = np.float64(-np.inf)


def _as_scalar_or_array(value: np.ndarray) -> float | np.ndarray:
    return float(value) if value.ndim == 0 else value


def _f64(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if np.any(np.isnan(result)):
        raise ValueError(f"{name} contains NaN")
    return result


def finite_vector(value: object, *, name: str = "vector") -> np.ndarray:
    result = _f64(value, name=name)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector")
    return np.ascontiguousarray(result)


def finite_matrix(value: object, *, name: str = "matrix") -> np.ndarray:
    result = _f64(value, name=name)
    if result.ndim != 2 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite matrix")
    return np.ascontiguousarray(result)


def nonnegative(value: object, *, name: str = "value") -> np.ndarray:
    result = _f64(value, name=name)
    if np.any(result < 0.0):
        raise ValueError(f"{name} must be nonnegative")
    return result


def next_up(value: object) -> float | np.ndarray:
    result = _f64(value, name="value")
    return _as_scalar_or_array(np.nextafter(result, POS_INF))


def next_down(value: object) -> float | np.ndarray:
    result = _f64(value, name="value")
    return _as_scalar_or_array(np.nextafter(result, NEG_INF))


def add_nonnegative_upper(left: object, right: object) -> float | np.ndarray:
    a, b = np.broadcast_arrays(
        nonnegative(left, name="left"), nonnegative(right, name="right")
    )
    with np.errstate(over="ignore"):
        nominal = a + b
    result = np.nextafter(nominal, POS_INF)
    result = np.where((a == 0.0) & (b == 0.0), 0.0, result)
    return _as_scalar_or_array(np.asarray(result, dtype=np.float64))


def multiply_nonnegative_upper(left: object, right: object) -> float | np.ndarray:
    a, b = np.broadcast_arrays(
        nonnegative(left, name="left"), nonnegative(right, name="right")
    )
    exact_zero = (a == 0.0) | (b == 0.0)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        nominal = a * b
    nominal = np.where(exact_zero, 0.0, nominal)
    if np.any(np.isnan(nominal)):
        raise ValueError("indeterminate nonnegative product")
    result = np.nextafter(nominal, POS_INF)
    result = np.where(exact_zero, 0.0, result)
    return _as_scalar_or_array(np.asarray(result, dtype=np.float64))


def divide_nonnegative_upper(numerator: object, denominator: object) -> float | np.ndarray:
    a, b = np.broadcast_arrays(
        nonnegative(numerator, name="numerator"),
        nonnegative(denominator, name="denominator"),
    )
    if np.any(b <= 0.0):
        raise ValueError("denominator must be strictly positive")
    exact_zero = a == 0.0
    with np.errstate(over="ignore", under="ignore"):
        nominal = a / b
    result = np.nextafter(nominal, POS_INF)
    result = np.where(exact_zero, 0.0, result)
    return _as_scalar_or_array(np.asarray(result, dtype=np.float64))


def sqrt_upper(value: object) -> float | np.ndarray:
    source = nonnegative(value)
    nominal = np.sqrt(source)
    result = np.nextafter(nominal, POS_INF)
    result = np.where(source == 0.0, 0.0, result)
    return _as_scalar_or_array(np.asarray(result, dtype=np.float64))


def sum_nonnegative_upper(values: object, *, axis: int | None = None) -> float | np.ndarray:
    """Sequential directed sum, independent of NumPy's reduction tree."""

    source = nonnegative(values, name="values")
    if axis is None:
        moved = source.reshape(-1)
        total = np.float64(0.0)
        for term in moved:
            total = np.float64(add_nonnegative_upper(total, term))
        return float(total)
    normalized_axis = np.core.numeric.normalize_axis_index(axis, source.ndim)
    moved = np.moveaxis(source, normalized_axis, -1)
    total = np.zeros(moved.shape[:-1], dtype=np.float64)
    for index in range(moved.shape[-1]):
        total = np.asarray(
            add_nonnegative_upper(total, moved[..., index]), dtype=np.float64
        )
    return _as_scalar_or_array(total)


def absolute_difference_upper(left: object, right: object) -> np.ndarray:
    """Componentwise upper enclosure of ``abs(left-right)``."""

    a = finite_vector(left, name="left")
    b = finite_vector(right, name="right")
    if a.shape != b.shape:
        raise ValueError("vectors have different shapes")
    with np.errstate(over="ignore"):
        nominal = a - b
    lower = np.nextafter(nominal, NEG_INF)
    upper = np.nextafter(nominal, POS_INF)
    result = np.maximum(np.abs(lower), np.abs(upper))
    result = np.where(a == b, 0.0, result)
    return np.ascontiguousarray(result, dtype=np.float64)


def l2_norm_upper_from_absolute(absolute_upper: object) -> float:
    magnitude = nonnegative(absolute_upper, name="absolute_upper")
    if magnitude.ndim != 1:
        raise ValueError("absolute_upper must be a vector")
    if magnitude.size == 0 or np.all(magnitude == 0.0):
        return 0.0
    if np.any(np.isposinf(magnitude)):
        return math.inf
    scale = float(np.max(magnitude))
    normalized = np.asarray(divide_nonnegative_upper(magnitude, scale), dtype=np.float64)
    squares = np.asarray(
        multiply_nonnegative_upper(normalized, normalized), dtype=np.float64
    )
    root = float(sqrt_upper(sum_nonnegative_upper(squares)))
    return float(multiply_nonnegative_upper(scale, root))


def l2_norm_upper(vector: object) -> float:
    return l2_norm_upper_from_absolute(np.abs(finite_vector(vector)))


@dataclass(frozen=True)
class PairDifference:
    nominal: np.ndarray
    absolute_upper: np.ndarray


def direct_pair(row_candidate: object, row_competitor: object) -> PairDifference:
    candidate = finite_vector(row_candidate, name="row_candidate")
    competitor = finite_vector(row_competitor, name="row_competitor")
    if candidate.shape != competitor.shape:
        raise ValueError("pair rows have different shapes")
    nominal = np.ascontiguousarray(candidate - competitor, dtype=np.float64)
    return PairDifference(
        nominal=nominal,
        absolute_upper=absolute_difference_upper(candidate, competitor),
    )


def direct_pair_l2_norm_upper(row_candidate: object, row_competitor: object) -> float:
    return l2_norm_upper_from_absolute(
        direct_pair(row_candidate, row_competitor).absolute_upper
    )


def rowwise_triangle_norm_upper(row_candidate: object, row_competitor: object) -> float:
    return float(
        add_nonnegative_upper(
            l2_norm_upper(row_candidate), l2_norm_upper(row_competitor)
        )
    )


def direct_pair_l2_bound(
    row_candidate: object, row_competitor: object, activation: object
) -> float:
    x = finite_vector(activation, name="activation")
    pair = direct_pair(row_candidate, row_competitor)
    if x.shape != pair.nominal.shape:
        raise ValueError("pair and activation dimensions differ")
    return float(
        multiply_nonnegative_upper(
            l2_norm_upper_from_absolute(pair.absolute_upper), l2_norm_upper(x)
        )
    )


def rowwise_l2_bound(
    row_candidate: object, row_competitor: object, activation: object
) -> float:
    x = finite_vector(activation, name="activation")
    candidate = finite_vector(row_candidate, name="row_candidate")
    competitor = finite_vector(row_competitor, name="row_competitor")
    if x.shape != candidate.shape or x.shape != competitor.shape:
        raise ValueError("row and activation dimensions differ")
    return float(
        multiply_nonnegative_upper(
            rowwise_triangle_norm_upper(candidate, competitor), l2_norm_upper(x)
        )
    )


def block_slices(length: int, block_width: int) -> tuple[slice, ...]:
    if isinstance(block_width, bool) or int(block_width) != block_width:
        raise ValueError("block_width must be an integer")
    width = int(block_width)
    if width <= 0:
        raise ValueError("block_width must be positive")
    return tuple(slice(start, min(start + width, length)) for start in range(0, length, width))


def blockwise_pair_l2_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    block_width: int,
) -> float:
    pair = direct_pair(row_candidate, row_competitor)
    x = finite_vector(activation, name="activation")
    if x.shape != pair.nominal.shape:
        raise ValueError("pair and activation dimensions differ")
    total = 0.0
    for block in block_slices(x.size, block_width):
        term = multiply_nonnegative_upper(
            l2_norm_upper_from_absolute(pair.absolute_upper[block]),
            l2_norm_upper(x[block]),
        )
        total = float(add_nonnegative_upper(total, term))
    return total


def width_one_bound(
    row_candidate: object, row_competitor: object, activation: object
) -> float:
    return blockwise_pair_l2_bound(row_candidate, row_competitor, activation, 1)


# Descriptive compatibility aliases used by the preceding experiment.  They
# retain the corrected expert-side semantics: callers still pass an explicit
# residual row pair and the corresponding expert activation, never an
# activation-contracted hidden correction.
direct_pair_l2_radius = direct_pair_l2_bound
rowwise_l2_radius = rowwise_l2_bound
blockwise_pair_l2_radius = blockwise_pair_l2_bound
width_one_absolute_product_radius = width_one_bound


def dot_interval(left: object, right: object) -> tuple[float, float]:
    """Outward interval for a signed dot product of binary64 input reals."""

    a = finite_vector(left, name="left")
    b = finite_vector(right, name="right")
    if a.shape != b.shape:
        raise ValueError("dot vectors have different shapes")
    lower = np.float64(0.0)
    upper = np.float64(0.0)
    for first, second in zip(a, b, strict=True):
        if first == 0.0 or second == 0.0:
            product_lower = product_upper = np.float64(0.0)
        else:
            nominal = np.float64(first * second)
            product_lower = np.nextafter(nominal, NEG_INF)
            product_upper = np.nextafter(nominal, POS_INF)
        lower = np.nextafter(np.float64(lower + product_lower), NEG_INF)
        upper = np.nextafter(np.float64(upper + product_upper), POS_INF)
    return float(lower), float(upper)


def _validated_expert_family(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    weights = finite_vector(routing_weights, name="routing_weights")
    x = finite_matrix(activations, name="activations")
    if not residuals or len(residuals) != weights.size or x.shape[0] != weights.size:
        raise ValueError("expert counts differ")
    matrices = tuple(
        finite_matrix(value, name=f"residuals[{expert}]")
        for expert, value in enumerate(residuals)
    )
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        raise ValueError("residual matrix shapes differ")
    if x.shape[1] != shape[1]:
        raise ValueError("residual and activation widths differ")
    if not 0 <= int(candidate) < shape[0] or not 0 <= int(competitor) < shape[0]:
        raise IndexError("candidate or competitor is outside the vocabulary")
    return matrices, weights, x


def _aggregate_expert_bound(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
    local_bound,
    *,
    deployment_inputs: Mapping[str, object] | None = None,
) -> float:
    guard_deployment_inputs(deployment_inputs)
    matrices, weights, x = _validated_expert_family(
        residuals, routing_weights, activations, candidate, competitor
    )
    total = 0.0
    for expert, matrix in enumerate(matrices):
        local = float(local_bound(matrix[candidate], matrix[competitor], x[expert]))
        weighted = multiply_nonnegative_upper(abs(weights[expert]), local)
        total = float(add_nonnegative_upper(total, weighted))
    return total


def expert_direct_pair_l2_bound(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
    *,
    deployment_inputs: Mapping[str, object] | None = None,
) -> float:
    return _aggregate_expert_bound(
        residuals,
        routing_weights,
        activations,
        candidate,
        competitor,
        direct_pair_l2_bound,
        deployment_inputs=deployment_inputs,
    )


def expert_rowwise_l2_bound(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
    *,
    deployment_inputs: Mapping[str, object] | None = None,
) -> float:
    return _aggregate_expert_bound(
        residuals,
        routing_weights,
        activations,
        candidate,
        competitor,
        rowwise_l2_bound,
        deployment_inputs=deployment_inputs,
    )


def expert_blockwise_l2_bound(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
    block_width: int,
    *,
    deployment_inputs: Mapping[str, object] | None = None,
) -> float:
    return _aggregate_expert_bound(
        residuals,
        routing_weights,
        activations,
        candidate,
        competitor,
        lambda row_d, row_j, activation: blockwise_pair_l2_bound(
            row_d, row_j, activation, block_width
        ),
        deployment_inputs=deployment_inputs,
    )


def expert_width_one_bound(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
    *,
    deployment_inputs: Mapping[str, object] | None = None,
) -> float:
    return _aggregate_expert_bound(
        residuals,
        routing_weights,
        activations,
        candidate,
        competitor,
        width_one_bound,
        deployment_inputs=deployment_inputs,
    )


@dataclass(frozen=True)
class BoundSelection:
    bound: float
    family: str
    runner_up: str | None
    all_bounds: tuple[tuple[str, float], ...]


def minimum_valid_bounds(bounds: Mapping[str, float]) -> BoundSelection:
    """Take the minimum of independently valid nonnegative upper radii."""

    if not bounds:
        raise ValueError("bound collection is empty")
    checked: list[tuple[str, float]] = []
    for name, value in bounds.items():
        number = float(value)
        if np.isnan(number) or number < 0.0:
            raise ValueError(f"bound {name!r} is invalid")
        checked.append((str(name), number))
    ordered = sorted(checked, key=lambda item: (item[1], item[0]))
    return BoundSelection(
        bound=ordered[0][1],
        family=ordered[0][0],
        runner_up=ordered[1][0] if len(ordered) > 1 else None,
        all_bounds=tuple(checked),
    )


def margin_interval(center: float, radius: float) -> tuple[float, float]:
    if not np.isfinite(center):
        raise ValueError("center must be finite")
    checked = float(nonnegative(radius, name="radius"))
    lower = np.nextafter(np.float64(center) - np.float64(checked), NEG_INF)
    upper = np.nextafter(np.float64(center) + np.float64(checked), POS_INF)
    return float(lower), float(upper)


def audit_exact_expert_residual_margin(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
) -> float:
    """Post-hoc exact-residual diagnostic; never a deployment input."""

    matrices, weights, x = _validated_expert_family(
        residuals, routing_weights, activations, candidate, competitor
    )
    total = 0.0
    for expert, matrix in enumerate(matrices):
        total += float(weights[expert]) * float(
            np.dot(matrix[candidate] - matrix[competitor], x[expert])
        )
    return float(total)


__all__ = [
    "BoundSelection",
    "PairDifference",
    "absolute_difference_upper",
    "add_nonnegative_upper",
    "audit_exact_expert_residual_margin",
    "block_slices",
    "blockwise_pair_l2_bound",
    "direct_pair",
    "direct_pair_l2_bound",
    "direct_pair_l2_radius",
    "direct_pair_l2_norm_upper",
    "divide_nonnegative_upper",
    "dot_interval",
    "expert_blockwise_l2_bound",
    "expert_direct_pair_l2_bound",
    "expert_rowwise_l2_bound",
    "expert_width_one_bound",
    "finite_matrix",
    "finite_vector",
    "l2_norm_upper",
    "l2_norm_upper_from_absolute",
    "margin_interval",
    "minimum_valid_bounds",
    "multiply_nonnegative_upper",
    "next_down",
    "next_up",
    "rowwise_l2_bound",
    "rowwise_l2_radius",
    "rowwise_triangle_norm_upper",
    "sqrt_upper",
    "sum_nonnegative_upper",
    "width_one_bound",
    "width_one_absolute_product_radius",
    "blockwise_pair_l2_radius",
]

"""Fail-closed numerical envelopes for the a-priori Gate-A1 contract.

This module has no model, trace, or historical-run access.  It implements the
small deterministic arithmetic foundation used to freeze operation-specific
replay envelopes before a genuine replay decision is read.

The analytical linear-product contract is deliberately explicit.  Nominal
operands are finite binary64 arrays representing the declared real inputs.
Each supplied operand-radius array bounds an independent absolute input error.
For a dot product, the returned radius contains

``gamma_k * sum_i (|a_i| + r_ai) (|b_i| + r_bi)``

plus the exact first-order and cross terms induced by the combined input,
dequantization, and cache-conversion radii, plus an explicitly supplied
underflow/FTZ allowance.  ``k`` is the declared number of rounded operations;
the conservative default for an unfused length-``n`` dot is ``2*n - 1``.
Callers that know the pinned reduction topology should pass its operation
count directly.  No finite observed replay discrepancy is promoted here to a
universal backend bound.

The controlled-fixture helper constructs an empirical envelope from the
maximum normalized fixture error and a predeclared safety factor.  Its source
tag remains ``controlled_fixture`` so downstream code cannot mistake it for
an analytical or universal backend certificate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt
from typing import Mapping, Sequence

import numpy as np


FLOAT32_UNIT_ROUNDOFF = np.float64(2.0**-24)
FLOAT32_TINY = np.float64(np.finfo(np.float32).tiny)
FLOAT16_TINY = np.float64(np.finfo(np.float16).tiny)
Q8_0_BLOCK_SIZE = 32


class EnvelopeContractError(ValueError):
    """An envelope assumption is missing, invalid, or numerically unsafe."""


def _finite_float64(
    value: object,
    *,
    label: str,
    allow_empty: bool = False,
) -> np.ndarray:
    original = np.asarray(value)
    if not (
        np.issubdtype(original.dtype, np.number)
        and not np.issubdtype(original.dtype, np.complexfloating)
        and not np.issubdtype(original.dtype, np.bool_)
    ):
        raise EnvelopeContractError(f"{label} must be a real numeric array")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(original, dtype=np.float64)
    if array.size == 0 and not allow_empty:
        raise EnvelopeContractError(f"{label} may not be empty")
    if not np.all(np.isfinite(array)):
        raise EnvelopeContractError(f"{label} must contain finite values")
    return array


def _nonnegative_float64(value: object, *, label: str) -> np.ndarray:
    array = _finite_float64(value, label=label)
    if np.any(array < 0.0):
        raise EnvelopeContractError(f"{label} must be nonnegative")
    return array


def _readonly_copy(value: object) -> np.ndarray:
    array = np.array(value, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


def _upper_nonnegative(value: object, *, label: str) -> np.ndarray:
    """Round a known nonnegative binary64 quantity outward.

    This extra binary64 step accounts for arithmetic performed by the bound
    calculator itself.  Exact zero remains exact zero.  Overflow fails closed.
    """

    array = _nonnegative_float64(value, label=label)
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.where(array == 0.0, 0.0, np.nextafter(array, np.inf))
    if not np.all(np.isfinite(result)):
        raise EnvelopeContractError(f"{label} overflowed while rounding outward")
    return result


def _upper_add(*values: object, label: str) -> np.ndarray:
    if not values:
        return np.asarray(0.0, dtype=np.float64)
    arrays = np.broadcast_arrays(
        *(_nonnegative_float64(value, label=label) for value in values)
    )
    result = np.zeros(arrays[0].shape, dtype=np.float64)
    for term in arrays:
        with np.errstate(over="ignore", invalid="ignore"):
            result = result + term
        result = _upper_nonnegative(result, label=label)
    return result


def _upper_multiply(left: object, right: object, *, label: str) -> np.ndarray:
    lhs, rhs = np.broadcast_arrays(
        _nonnegative_float64(left, label=label),
        _nonnegative_float64(right, label=label),
    )
    with np.errstate(over="ignore", invalid="ignore"):
        product = lhs * rhs
    return _upper_nonnegative(product, label=label)


def _normalize_axis_index(axis: int, ndim: int) -> int:
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise EnvelopeContractError("axis must be an integer")
    if ndim <= 0:
        raise EnvelopeContractError("axis normalization requires a non-scalar array")
    normalized = int(axis)
    if normalized < 0:
        normalized += ndim
    if normalized < 0 or normalized >= ndim:
        raise EnvelopeContractError(f"axis {axis} is invalid for {ndim} dimensions")
    return normalized


def _sum_nonnegative_up(value: object, *, axis: int) -> np.ndarray:
    array = _nonnegative_float64(value, label="nonnegative reduction")
    if array.ndim == 0:
        raise EnvelopeContractError("a reduction requires at least one dimension")
    normalized_axis = _normalize_axis_index(axis, array.ndim)
    moved = np.moveaxis(array, normalized_axis, 0)
    result = np.zeros(moved.shape[1:], dtype=np.float64)
    for term in moved:
        result = _upper_add(result, term, label="nonnegative reduction")
    return result


def _broadcast_radius(value: object, shape: tuple[int, ...], *, label: str) -> np.ndarray:
    radius = _nonnegative_float64(value, label=label)
    try:
        broadcast = np.broadcast_to(radius, shape)
    except ValueError as error:
        raise EnvelopeContractError(
            f"{label} shape {radius.shape} does not broadcast to {shape}"
        ) from error
    return np.array(broadcast, dtype=np.float64, copy=True)


def gamma_n(
    rounded_operation_count: int,
    *,
    unit_roundoff: float = float(FLOAT32_UNIT_ROUNDOFF),
) -> float:
    """Return the standard ``gamma_n = n*u/(1-n*u)`` upper bound.

    ``unit_roundoff`` is ``2**-24`` for round-to-nearest binary32.  The model
    is invalid when ``n*u >= 1`` and fails closed rather than returning an
    infinite or negative allowance.
    """

    if isinstance(rounded_operation_count, bool) or not isinstance(
        rounded_operation_count, (int, np.integer)
    ):
        raise EnvelopeContractError("rounded operation count must be an integer")
    count = int(rounded_operation_count)
    if count < 0:
        raise EnvelopeContractError("rounded operation count must be nonnegative")
    u = float(unit_roundoff)
    if not np.isfinite(u) or not (0.0 < u < 1.0):
        raise EnvelopeContractError("unit roundoff must be finite and in (0, 1)")
    product = count * u
    if not np.isfinite(product) or product >= 1.0:
        raise EnvelopeContractError("n*u must be strictly less than one")
    if count == 0:
        return 0.0
    value = np.float64(product / (1.0 - product))
    return float(_upper_nonnegative(value, label="gamma_n"))


@dataclass(frozen=True)
class LinearProductErrorBound:
    """Coordinatewise absolute error bound for dot/matvec/matmul outputs."""

    total_radius: np.ndarray
    rounding_radius: np.ndarray
    input_radius: np.ndarray
    dequantization_radius: np.ndarray
    cache_conversion_radius: np.ndarray
    other_radius: np.ndarray
    underflow_ftz_radius: np.ndarray
    product_magnitude_sum: np.ndarray
    rounded_operation_count: int
    gamma: float
    reduction_length: int
    reduction_topology: str
    underflow_ftz_policy: str = "explicit_coordinatewise_radius"

    def __post_init__(self) -> None:
        fields = (
            "total_radius",
            "rounding_radius",
            "input_radius",
            "dequantization_radius",
            "cache_conversion_radius",
            "other_radius",
            "underflow_ftz_radius",
            "product_magnitude_sum",
        )
        expected_shape: tuple[int, ...] | None = None
        for name in fields:
            array = _nonnegative_float64(getattr(self, name), label=name)
            if expected_shape is None:
                expected_shape = array.shape
            elif array.shape != expected_shape:
                raise EnvelopeContractError("linear-bound component shapes differ")
            object.__setattr__(self, name, _readonly_copy(array))
        if self.reduction_length <= 0:
            raise EnvelopeContractError("reduction length must be positive")
        if self.rounded_operation_count < 0:
            raise EnvelopeContractError("rounded operation count must be nonnegative")
        if not np.isfinite(self.gamma) or self.gamma < 0.0:
            raise EnvelopeContractError("gamma must be finite and nonnegative")
        if not self.reduction_topology.strip():
            raise EnvelopeContractError("reduction topology must be documented")
        if self.underflow_ftz_policy != "explicit_coordinatewise_radius":
            raise EnvelopeContractError("underflow/FTZ policy must remain explicit")

    @property
    def maximum_radius(self) -> float:
        return float(np.max(self.total_radius))


_RADIUS_COMPONENTS = (
    "input",
    "dequantization",
    "cache_conversion",
    "other",
)


def _linear_product_bound_from_terms(
    left_terms: np.ndarray,
    right_terms: np.ndarray,
    *,
    reduction_axis: int,
    component_radii: Mapping[str, tuple[np.ndarray, np.ndarray]],
    rounded_operation_count: int | None,
    reduction_topology: str,
    underflow_ftz_radius: object,
) -> LinearProductErrorBound:
    if left_terms.shape != right_terms.shape or left_terms.size == 0:
        raise EnvelopeContractError("linear-product term arrays must align and be nonempty")
    axis = _normalize_axis_index(reduction_axis, left_terms.ndim)
    reduction_length = int(left_terms.shape[axis])
    if reduction_length <= 0:
        raise EnvelopeContractError("linear-product reduction may not be empty")
    count = 2 * reduction_length - 1 if rounded_operation_count is None else rounded_operation_count
    gamma = gamma_n(count)

    absolute_left = np.abs(left_terms)
    absolute_right = np.abs(right_terms)
    accumulated_left = np.zeros(left_terms.shape, dtype=np.float64)
    accumulated_right = np.zeros(right_terms.shape, dtype=np.float64)
    component_outputs: dict[str, np.ndarray] = {}

    # Telescoping decomposition of
    # |b|*r_a + |a|*r_b + r_a*r_b.  It preserves every cross term while
    # assigning each incremental source exactly once in the declared order.
    for component in _RADIUS_COMPONENTS:
        add_left, add_right = component_radii[component]
        term_1 = _upper_multiply(absolute_right, add_left, label=f"{component} term")
        term_2 = _upper_multiply(absolute_left, add_right, label=f"{component} term")
        term_3 = _upper_multiply(add_left, accumulated_right, label=f"{component} term")
        term_4 = _upper_multiply(accumulated_left, add_right, label=f"{component} term")
        term_5 = _upper_multiply(add_left, add_right, label=f"{component} term")
        per_product = _upper_add(
            term_1,
            term_2,
            term_3,
            term_4,
            term_5,
            label=f"{component} propagation",
        )
        component_outputs[component] = _sum_nonnegative_up(per_product, axis=axis)
        accumulated_left = _upper_add(
            accumulated_left, add_left, label="combined left operand radius"
        )
        accumulated_right = _upper_add(
            accumulated_right, add_right, label="combined right operand radius"
        )

    left_magnitude = _upper_add(
        absolute_left, accumulated_left, label="left operand magnitude"
    )
    right_magnitude = _upper_add(
        absolute_right, accumulated_right, label="right operand magnitude"
    )
    product_magnitudes = _upper_multiply(
        left_magnitude, right_magnitude, label="linear product magnitude"
    )
    magnitude_sum = _sum_nonnegative_up(product_magnitudes, axis=axis)
    rounding = _upper_multiply(gamma, magnitude_sum, label="linear rounding radius")
    output_shape = magnitude_sum.shape
    underflow = _broadcast_radius(
        underflow_ftz_radius, output_shape, label="underflow/FTZ radius"
    )
    total = _upper_add(
        rounding,
        *(component_outputs[name] for name in _RADIUS_COMPONENTS),
        underflow,
        label="total linear-product radius",
    )
    return LinearProductErrorBound(
        total_radius=total,
        rounding_radius=rounding,
        input_radius=component_outputs["input"],
        dequantization_radius=component_outputs["dequantization"],
        cache_conversion_radius=component_outputs["cache_conversion"],
        other_radius=component_outputs["other"],
        underflow_ftz_radius=underflow,
        product_magnitude_sum=magnitude_sum,
        rounded_operation_count=int(count),
        gamma=gamma,
        reduction_length=reduction_length,
        reduction_topology=reduction_topology,
    )


def dot_product_error_bound(
    left: object,
    right: object,
    *,
    left_input_radius: object = 0.0,
    right_input_radius: object = 0.0,
    left_dequantization_radius: object = 0.0,
    right_dequantization_radius: object = 0.0,
    left_cache_radius: object = 0.0,
    right_cache_radius: object = 0.0,
    left_other_radius: object = 0.0,
    right_other_radius: object = 0.0,
    rounded_operation_count: int | None = None,
    reduction_topology: str = "unfused_sequential_multiply_then_add",
    underflow_ftz_radius: object,
) -> LinearProductErrorBound:
    """Bound one dot product under the documented binary32 gamma model."""

    lhs = _finite_float64(left, label="left dot operand")
    rhs = _finite_float64(right, label="right dot operand")
    if lhs.ndim != 1 or rhs.ndim != 1 or lhs.shape != rhs.shape:
        raise EnvelopeContractError("dot operands must be aligned one-dimensional arrays")
    shape = lhs.shape
    components = {
        "input": (
            _broadcast_radius(left_input_radius, shape, label="left input radius"),
            _broadcast_radius(right_input_radius, shape, label="right input radius"),
        ),
        "dequantization": (
            _broadcast_radius(
                left_dequantization_radius, shape, label="left dequantization radius"
            ),
            _broadcast_radius(
                right_dequantization_radius, shape, label="right dequantization radius"
            ),
        ),
        "cache_conversion": (
            _broadcast_radius(left_cache_radius, shape, label="left cache radius"),
            _broadcast_radius(right_cache_radius, shape, label="right cache radius"),
        ),
        "other": (
            _broadcast_radius(left_other_radius, shape, label="left other radius"),
            _broadcast_radius(right_other_radius, shape, label="right other radius"),
        ),
    }
    return _linear_product_bound_from_terms(
        lhs,
        rhs,
        reduction_axis=0,
        component_radii=components,
        rounded_operation_count=rounded_operation_count,
        reduction_topology=reduction_topology,
        underflow_ftz_radius=underflow_ftz_radius,
    )


def matvec_error_bound(
    matrix: object,
    vector: object,
    *,
    matrix_input_radius: object = 0.0,
    vector_input_radius: object = 0.0,
    matrix_dequantization_radius: object = 0.0,
    vector_dequantization_radius: object = 0.0,
    matrix_cache_radius: object = 0.0,
    vector_cache_radius: object = 0.0,
    matrix_other_radius: object = 0.0,
    vector_other_radius: object = 0.0,
    rounded_operation_count: int | None = None,
    reduction_topology: str = "independent_unfused_sequential_row_dots",
    underflow_ftz_radius: object,
) -> LinearProductErrorBound:
    """Return a coordinatewise analytical bound for a matrix-vector product."""

    lhs = _finite_float64(matrix, label="matvec matrix")
    rhs = _finite_float64(vector, label="matvec vector")
    if lhs.ndim != 2 or rhs.ndim != 1 or lhs.shape[1] != rhs.size:
        raise EnvelopeContractError("matvec requires matrix [m,n] and vector [n]")
    left_shape = lhs.shape
    right_shape = rhs.shape

    def left_radius(value: object, label: str) -> np.ndarray:
        return _broadcast_radius(value, left_shape, label=label)

    def right_radius(value: object, label: str) -> np.ndarray:
        base = _broadcast_radius(value, right_shape, label=label)
        return np.broadcast_to(base, left_shape)

    rhs_terms = np.broadcast_to(rhs, left_shape)
    components = {
        "input": (
            left_radius(matrix_input_radius, "matrix input radius"),
            right_radius(vector_input_radius, "vector input radius"),
        ),
        "dequantization": (
            left_radius(matrix_dequantization_radius, "matrix dequantization radius"),
            right_radius(vector_dequantization_radius, "vector dequantization radius"),
        ),
        "cache_conversion": (
            left_radius(matrix_cache_radius, "matrix cache radius"),
            right_radius(vector_cache_radius, "vector cache radius"),
        ),
        "other": (
            left_radius(matrix_other_radius, "matrix other radius"),
            right_radius(vector_other_radius, "vector other radius"),
        ),
    }
    return _linear_product_bound_from_terms(
        lhs,
        rhs_terms,
        reduction_axis=1,
        component_radii=components,
        rounded_operation_count=rounded_operation_count,
        reduction_topology=reduction_topology,
        underflow_ftz_radius=underflow_ftz_radius,
    )


def matmul_error_bound(
    left: object,
    right: object,
    *,
    left_input_radius: object = 0.0,
    right_input_radius: object = 0.0,
    left_dequantization_radius: object = 0.0,
    right_dequantization_radius: object = 0.0,
    left_cache_radius: object = 0.0,
    right_cache_radius: object = 0.0,
    left_other_radius: object = 0.0,
    right_other_radius: object = 0.0,
    rounded_operation_count: int | None = None,
    reduction_topology: str = "independent_unfused_sequential_output_dots",
    underflow_ftz_radius: object,
) -> LinearProductErrorBound:
    """Return coordinatewise bounds for NumPy-compatible batched matmul."""

    lhs = _finite_float64(left, label="matmul left operand")
    rhs = _finite_float64(right, label="matmul right operand")
    if lhs.ndim < 2 or rhs.ndim < 2 or lhs.shape[-1] != rhs.shape[-2]:
        raise EnvelopeContractError("matmul operands require [...,m,k] and [...,k,n]")
    try:
        batch = np.broadcast_shapes(lhs.shape[:-2], rhs.shape[:-2])
    except ValueError as error:
        raise EnvelopeContractError("matmul batch dimensions do not broadcast") from error
    lhs_shape = batch + lhs.shape[-2:]
    rhs_shape = batch + rhs.shape[-2:]
    lhs_b = np.broadcast_to(lhs, lhs_shape)
    rhs_b = np.broadcast_to(rhs, rhs_shape)
    terms_shape = batch + (lhs.shape[-2], lhs.shape[-1], rhs.shape[-1])
    lhs_terms = np.broadcast_to(lhs_b[..., :, :, None], terms_shape)
    rhs_terms = np.broadcast_to(rhs_b[..., None, :, :], terms_shape)

    def lhs_radius(value: object, label: str) -> np.ndarray:
        base = _broadcast_radius(value, lhs.shape, label=label)
        expanded = np.broadcast_to(base, lhs_shape)[..., :, :, None]
        return np.broadcast_to(expanded, terms_shape)

    def rhs_radius(value: object, label: str) -> np.ndarray:
        base = _broadcast_radius(value, rhs.shape, label=label)
        expanded = np.broadcast_to(base, rhs_shape)[..., None, :, :]
        return np.broadcast_to(expanded, terms_shape)

    components = {
        "input": (
            lhs_radius(left_input_radius, "left matmul input radius"),
            rhs_radius(right_input_radius, "right matmul input radius"),
        ),
        "dequantization": (
            lhs_radius(left_dequantization_radius, "left matmul dequantization radius"),
            rhs_radius(right_dequantization_radius, "right matmul dequantization radius"),
        ),
        "cache_conversion": (
            lhs_radius(left_cache_radius, "left matmul cache radius"),
            rhs_radius(right_cache_radius, "right matmul cache radius"),
        ),
        "other": (
            lhs_radius(left_other_radius, "left matmul other radius"),
            rhs_radius(right_other_radius, "right matmul other radius"),
        ),
    }
    return _linear_product_bound_from_terms(
        lhs_terms,
        rhs_terms,
        reduction_axis=-2,
        component_radii=components,
        rounded_operation_count=rounded_operation_count,
        reduction_topology=reduction_topology,
        underflow_ftz_radius=underflow_ftz_radius,
    )


@dataclass(frozen=True)
class ElementwiseErrorBound:
    total_radius: np.ndarray
    propagated_input_radius: np.ndarray
    rounding_radius: np.ndarray
    underflow_ftz_radius: np.ndarray
    operation: str

    def __post_init__(self) -> None:
        expected: tuple[int, ...] | None = None
        for name in (
            "total_radius",
            "propagated_input_radius",
            "rounding_radius",
            "underflow_ftz_radius",
        ):
            array = _nonnegative_float64(getattr(self, name), label=name)
            if expected is None:
                expected = array.shape
            elif array.shape != expected:
                raise EnvelopeContractError("elementwise-bound component shapes differ")
            object.__setattr__(self, name, _readonly_copy(array))
        if self.operation not in {"float32_add", "float32_multiply"}:
            raise EnvelopeContractError("unsupported elementwise operation")


def elementwise_add_error_bound(
    left: object,
    right: object,
    *,
    left_radius: object = 0.0,
    right_radius: object = 0.0,
    underflow_ftz_radius: object,
) -> ElementwiseErrorBound:
    """Bound binary32 elementwise addition with uncertain operands."""

    lhs, rhs = np.broadcast_arrays(
        _finite_float64(left, label="left add operand"),
        _finite_float64(right, label="right add operand"),
    )
    shape = lhs.shape
    radius_left = _broadcast_radius(left_radius, shape, label="left add radius")
    radius_right = _broadcast_radius(right_radius, shape, label="right add radius")
    propagated = _upper_add(radius_left, radius_right, label="add input propagation")
    magnitude = _upper_add(
        np.abs(lhs),
        np.abs(rhs),
        radius_left,
        radius_right,
        label="add magnitude",
    )
    rounding = _upper_multiply(gamma_n(1), magnitude, label="add rounding")
    underflow = _broadcast_radius(
        underflow_ftz_radius, shape, label="add underflow/FTZ radius"
    )
    total = _upper_add(
        propagated, rounding, underflow, label="total add error radius"
    )
    return ElementwiseErrorBound(total, propagated, rounding, underflow, "float32_add")


def elementwise_multiply_error_bound(
    left: object,
    right: object,
    *,
    left_radius: object = 0.0,
    right_radius: object = 0.0,
    underflow_ftz_radius: object,
) -> ElementwiseErrorBound:
    """Bound binary32 elementwise multiplication with uncertain operands."""

    lhs, rhs = np.broadcast_arrays(
        _finite_float64(left, label="left multiply operand"),
        _finite_float64(right, label="right multiply operand"),
    )
    shape = lhs.shape
    radius_left = _broadcast_radius(left_radius, shape, label="left multiply radius")
    radius_right = _broadcast_radius(right_radius, shape, label="right multiply radius")
    propagated = _upper_add(
        _upper_multiply(np.abs(rhs), radius_left, label="multiply propagation"),
        _upper_multiply(np.abs(lhs), radius_right, label="multiply propagation"),
        _upper_multiply(radius_left, radius_right, label="multiply propagation"),
        label="multiply input propagation",
    )
    magnitude = _upper_multiply(
        _upper_add(np.abs(lhs), radius_left, label="left multiply magnitude"),
        _upper_add(np.abs(rhs), radius_right, label="right multiply magnitude"),
        label="multiply result magnitude",
    )
    rounding = _upper_multiply(gamma_n(1), magnitude, label="multiply rounding")
    underflow = _broadcast_radius(
        underflow_ftz_radius, shape, label="multiply underflow/FTZ radius"
    )
    total = _upper_add(
        propagated, rounding, underflow, label="total multiply error radius"
    )
    return ElementwiseErrorBound(
        total, propagated, rounding, underflow, "float32_multiply"
    )


def q8_0_dequantized_values(codes: object, binary16_scales: object) -> np.ndarray:
    """Expand exact Q8_0 codes and stored binary16 block scales to binary64.

    ``codes`` must be shaped ``[..., block, 32]`` and have dtype ``int8``.
    ``binary16_scales`` must have the matching ``[..., block]`` shape and
    dtype ``float16``.  The returned values represent the exact real product
    of each signed code and the exactly decoded stored scale.
    """

    code_array = np.asarray(codes)
    scale_array = np.asarray(binary16_scales)
    if code_array.dtype != np.int8:
        raise EnvelopeContractError("Q8_0 codes must have exact int8 dtype")
    if scale_array.dtype != np.float16:
        raise EnvelopeContractError("Q8_0 scales must have exact float16 dtype")
    if code_array.ndim < 2 or code_array.shape[-1] != Q8_0_BLOCK_SIZE:
        raise EnvelopeContractError("Q8_0 codes require final block width 32")
    if scale_array.shape != code_array.shape[:-1]:
        raise EnvelopeContractError("Q8_0 scale shape must match code blocks")
    if not np.all(np.isfinite(scale_array)):
        raise EnvelopeContractError("Q8_0 scales must be finite")
    result = code_array.astype(np.float64) * scale_array.astype(np.float64)[..., None]
    if not np.all(np.isfinite(result)):
        raise EnvelopeContractError("Q8_0 dequantized values became nonfinite")
    return result


def q8_0_float32_dequantization_radius(
    codes: object, binary16_scales: object
) -> np.ndarray:
    """Bound the cast/product discrepancy from exact Q8_0 values to float32."""

    exact = q8_0_dequantized_values(codes, binary16_scales)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        materialized = exact.astype(np.float32).astype(np.float64)
    if not np.all(np.isfinite(materialized)):
        raise EnvelopeContractError("Q8_0 float32 materialization overflowed")
    return _upper_nonnegative(
        np.abs(materialized - exact), label="Q8_0 dequantization radius"
    )


def binary16_cache_conversion_radius(
    values: object,
    *,
    flush_subnormals: bool = False,
) -> np.ndarray:
    """Return the exact current-row float16 store/load discrepancy as a radius.

    This is a forward-alignment term, not a derivative through the cast and
    not a straight-through estimator.  When ``flush_subnormals`` is true, the
    declared policy additionally maps stored binary16 subnormals to signed
    zero before loading them as binary64.
    """

    source = _finite_float64(values, label="cache-conversion input")
    if not isinstance(flush_subnormals, (bool, np.bool_)):
        raise EnvelopeContractError("flush_subnormals must be boolean")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        stored = source.astype(np.float16)
    if not np.all(np.isfinite(stored)):
        raise EnvelopeContractError("binary16 cache conversion overflowed")
    if flush_subnormals:
        subnormal = (np.abs(stored.astype(np.float64)) < FLOAT16_TINY) & (stored != 0)
        stored = np.where(subnormal, np.copysign(np.float16(0.0), stored), stored).astype(
            np.float16
        )
    restored = stored.astype(np.float64)
    return _upper_nonnegative(
        np.abs(restored - source), label="binary16 cache-conversion radius"
    )


def _ordered_float32_keys(value: object) -> np.ndarray:
    original = np.asarray(value)
    if not np.issubdtype(original.dtype, np.floating):
        raise EnvelopeContractError("float32 ULP inputs must have floating dtype")
    if not np.all(np.isfinite(original)):
        raise EnvelopeContractError("float32 ULP inputs must be finite")
    with np.errstate(over="ignore", invalid="ignore"):
        array = original.astype(np.float32)
    if not np.all(np.isfinite(array)):
        raise EnvelopeContractError("float32 ULP cast overflowed")
    raw = array.view(np.uint32)
    sign = np.uint32(0x80000000)
    magnitude = raw & np.uint32(0x7FFFFFFF)
    ordered = np.where(
        (raw & sign) != 0,
        sign - magnitude,
        sign + magnitude,
    )
    return ordered


def float32_ulp_distances(left: object, right: object) -> np.ndarray:
    """Return monotone IEEE-754 binary32 ULP distances; +/-0 are identical."""

    lhs = np.asarray(left)
    rhs = np.asarray(right)
    if lhs.shape != rhs.shape or lhs.size == 0:
        raise EnvelopeContractError("float32 ULP arrays must align and be nonempty")
    left_keys = _ordered_float32_keys(lhs).astype(np.int64)
    right_keys = _ordered_float32_keys(rhs).astype(np.int64)
    return np.abs(left_keys - right_keys).astype(np.uint64)


def _stable_l2_norm(value: object) -> float:
    array = _finite_float64(value, label="L2 input", allow_empty=False).reshape(-1)
    absolute = np.abs(array)
    scale = float(np.max(absolute))
    if scale == 0.0:
        return 0.0
    scaled = absolute / scale
    with np.errstate(over="ignore", invalid="ignore"):
        norm = scale * sqrt(float(np.sum(scaled * scaled, dtype=np.float64)))
    if not np.isfinite(norm):
        raise EnvelopeContractError("stable L2 norm overflowed")
    return float(norm)


def _percentile(value: np.ndarray, probability: float) -> float:
    result = float(np.percentile(value, probability))
    if not np.isfinite(result):
        raise EnvelopeContractError("error percentile became nonfinite")
    return result


@dataclass(frozen=True)
class ErrorMetrics:
    element_count: int
    normalization_scale: float
    relative_floor: float
    reference_l2_norm: float
    observed_l2_norm: float
    error_l2_norm: float
    absolute_error_mean: float
    absolute_error_p50: float
    absolute_error_p90: float
    absolute_error_p99: float
    absolute_error_max: float
    relative_error_mean: float
    relative_error_p50: float
    relative_error_p90: float
    relative_error_p99: float
    relative_error_max: float
    relative_l2_error: float | None
    relative_l2_error_defined: bool
    normalized_rms_error: float
    float32_ulp_p50: float
    float32_ulp_p90: float
    float32_ulp_p99: float
    float32_ulp_max: int

    def to_mapping(self) -> dict[str, object]:
        return asdict(self)


def compute_error_metrics(
    reference: object,
    observed: object,
    *,
    normalization_scale: float | None = None,
    relative_floor: float = float(FLOAT32_TINY),
) -> ErrorMetrics:
    """Compute stable replay-error telemetry under an explicit scale contract.

    Componentwise relative error uses the symmetric denominator
    ``max(|reference|, |observed|, relative_floor)``.  Relative L2 error uses
    the reference L2 norm and is explicitly unavailable when that norm is
    zero.  Normalized RMS uses the caller-supplied operation scale.  If omitted,
    the recorded fallback is ``max(RMS(reference), RMS(observed), f32_tiny)``;
    Gate-A1 callers should normally supply their predeclared operation scale.
    """

    reference_original = np.asarray(reference)
    observed_original = np.asarray(observed)
    if not np.issubdtype(reference_original.dtype, np.floating) or not np.issubdtype(
        observed_original.dtype, np.floating
    ):
        raise EnvelopeContractError("error metrics require floating arrays")
    if reference_original.shape != observed_original.shape or reference_original.size == 0:
        raise EnvelopeContractError("reference/observed arrays must align and be nonempty")
    reference64 = _finite_float64(reference_original, label="metric reference")
    observed64 = _finite_float64(observed_original, label="metric observation")
    with np.errstate(over="ignore", invalid="ignore"):
        absolute = np.abs(observed64 - reference64)
    if not np.all(np.isfinite(absolute)):
        raise EnvelopeContractError("absolute error overflowed")
    floor = float(relative_floor)
    if not np.isfinite(floor) or floor <= 0.0:
        raise EnvelopeContractError("relative floor must be finite and positive")
    denominator = np.maximum.reduce(
        (np.abs(reference64), np.abs(observed64), np.full(reference64.shape, floor))
    )
    relative = absolute / denominator
    if not np.all(np.isfinite(relative)):
        raise EnvelopeContractError("relative error became nonfinite")

    reference_l2 = _stable_l2_norm(reference64)
    observed_l2 = _stable_l2_norm(observed64)
    error_l2 = _stable_l2_norm(absolute)
    root_count = sqrt(float(reference64.size))
    reference_rms = reference_l2 / root_count
    observed_rms = observed_l2 / root_count
    error_rms = error_l2 / root_count
    if normalization_scale is None:
        scale = max(reference_rms, observed_rms, float(FLOAT32_TINY))
    else:
        scale = float(normalization_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise EnvelopeContractError(
                "normalization scale must be finite and strictly positive"
            )
    normalized_rms = error_rms / scale
    if not np.isfinite(normalized_rms):
        raise EnvelopeContractError("normalized RMS error became nonfinite")
    relative_l2_defined = reference_l2 > 0.0
    relative_l2 = error_l2 / reference_l2 if relative_l2_defined else None
    if relative_l2 is not None and not np.isfinite(relative_l2):
        raise EnvelopeContractError("relative L2 error became nonfinite")
    ulps = float32_ulp_distances(reference_original, observed_original)
    return ErrorMetrics(
        element_count=int(reference64.size),
        normalization_scale=scale,
        relative_floor=floor,
        reference_l2_norm=reference_l2,
        observed_l2_norm=observed_l2,
        error_l2_norm=error_l2,
        absolute_error_mean=float(np.mean(absolute)),
        absolute_error_p50=_percentile(absolute, 50.0),
        absolute_error_p90=_percentile(absolute, 90.0),
        absolute_error_p99=_percentile(absolute, 99.0),
        absolute_error_max=float(np.max(absolute)),
        relative_error_mean=float(np.mean(relative)),
        relative_error_p50=_percentile(relative, 50.0),
        relative_error_p90=_percentile(relative, 90.0),
        relative_error_p99=_percentile(relative, 99.0),
        relative_error_max=float(np.max(relative)),
        relative_l2_error=float(relative_l2) if relative_l2 is not None else None,
        relative_l2_error_defined=relative_l2_defined,
        normalized_rms_error=float(normalized_rms),
        float32_ulp_p50=_percentile(ulps, 50.0),
        float32_ulp_p90=_percentile(ulps, 90.0),
        float32_ulp_p99=_percentile(ulps, 99.0),
        float32_ulp_max=int(np.max(ulps)),
    )


@dataclass(frozen=True)
class ControlledFixtureEnvelope:
    operation_class: str
    fixture_count: int
    safety_factor: float
    absolute_floor: float
    maximum_fixture_normalized_error: float
    normalized_limit: float
    construction_rule: str = (
        "absolute_floor + safety_factor * max_fixture(error / scale) * runtime_scale"
    )
    authorization_scope: str = "empirical_alignment_only_not_universal_backend_bound"

    def __post_init__(self) -> None:
        if not self.operation_class.strip():
            raise EnvelopeContractError("fixture operation class must be nonempty")
        if self.fixture_count <= 0:
            raise EnvelopeContractError("fixture count must be positive")
        for name in (
            "safety_factor",
            "absolute_floor",
            "maximum_fixture_normalized_error",
            "normalized_limit",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise EnvelopeContractError(f"{name} must be finite and nonnegative")
        if self.safety_factor < 1.0:
            raise EnvelopeContractError("fixture safety factor must be at least one")

    def radius(self, operation_scale: object) -> np.ndarray:
        scale = _nonnegative_float64(operation_scale, label="fixture operation scale")
        scaled = _upper_multiply(
            self.normalized_limit, scale, label="fixture scaled envelope"
        )
        return _upper_add(
            self.absolute_floor, scaled, label="fixture absolute envelope"
        )


def build_controlled_fixture_envelope(
    operation_class: str,
    absolute_errors: object,
    normalization_scales: object,
    *,
    safety_factor: float,
    absolute_floor: float = 0.0,
    minimum_fixture_count: int = 1,
) -> ControlledFixtureEnvelope:
    """Freeze a deterministic max-error fixture envelope with no quantile fit."""

    errors = _nonnegative_float64(absolute_errors, label="fixture absolute errors")
    scales = _finite_float64(normalization_scales, label="fixture scales")
    if errors.shape != scales.shape:
        raise EnvelopeContractError("fixture errors and scales must have identical shape")
    if np.any(scales <= 0.0):
        raise EnvelopeContractError("fixture scales must be strictly positive")
    if isinstance(minimum_fixture_count, bool) or not isinstance(
        minimum_fixture_count, (int, np.integer)
    ):
        raise EnvelopeContractError("minimum fixture count must be an integer")
    if minimum_fixture_count <= 0 or errors.size < minimum_fixture_count:
        raise EnvelopeContractError("controlled fixture inventory is incomplete")
    factor = float(safety_factor)
    floor = float(absolute_floor)
    if not np.isfinite(factor) or factor < 1.0:
        raise EnvelopeContractError("fixture safety factor must be finite and >= 1")
    if not np.isfinite(floor) or floor < 0.0:
        raise EnvelopeContractError("fixture absolute floor must be finite and nonnegative")
    normalized = _upper_nonnegative(
        errors / scales, label="fixture normalized errors"
    )
    if not np.all(np.isfinite(normalized)):
        raise EnvelopeContractError("fixture normalized errors became nonfinite")
    maximum = float(np.max(normalized))
    limit = float(
        _upper_multiply(maximum, factor, label="fixture normalized safety limit")
    )
    return ControlledFixtureEnvelope(
        operation_class=operation_class,
        fixture_count=int(errors.size),
        safety_factor=factor,
        absolute_floor=floor,
        maximum_fixture_normalized_error=maximum,
        normalized_limit=limit,
    )


@dataclass(frozen=True)
class OperationEnvelope:
    operation_class: str
    absolute_radius: np.ndarray
    normalization_scale: float
    source: str
    assumptions: tuple[str, ...]
    relative_l2_limit: float | None = None
    normalized_rms_limit: float | None = None
    float32_ulp_limit: int | None = None

    def __post_init__(self) -> None:
        if not self.operation_class.strip():
            raise EnvelopeContractError("operation class must be nonempty")
        radius = _nonnegative_float64(self.absolute_radius, label="operation radius")
        object.__setattr__(self, "absolute_radius", _readonly_copy(radius))
        scale = float(self.normalization_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise EnvelopeContractError("operation normalization scale must be positive")
        if self.source not in {"analytical", "controlled_fixture"}:
            raise EnvelopeContractError("operation envelope source is invalid")
        if (
            not isinstance(self.assumptions, tuple)
            or not self.assumptions
            or any(
                not isinstance(item, str) or not item.strip()
                for item in self.assumptions
            )
        ):
            raise EnvelopeContractError("operation envelope assumptions must be documented")
        for name in ("relative_l2_limit", "normalized_rms_limit"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value < 0.0):
                raise EnvelopeContractError(f"{name} must be finite and nonnegative")
        if self.float32_ulp_limit is not None:
            if isinstance(self.float32_ulp_limit, bool) or not isinstance(
                self.float32_ulp_limit, (int, np.integer)
            ) or self.float32_ulp_limit < 0:
                raise EnvelopeContractError("float32 ULP limit must be a nonnegative integer")


@dataclass(frozen=True)
class EnvelopeEvaluation:
    operation_class: str
    source: str
    passed: bool
    failure_reasons: tuple[str, ...]
    absolute_violation_count: int
    zero_radius_violation_count: int
    maximum_absolute_excess: float
    maximum_absolute_ratio: float | None
    metrics: ErrorMetrics

    def to_mapping(self) -> dict[str, object]:
        result = asdict(self)
        return result


def evaluate_operation_envelope(
    reference: object,
    observed: object,
    envelope: OperationEnvelope,
    *,
    relative_floor: float = float(FLOAT32_TINY),
) -> EnvelopeEvaluation:
    """Evaluate every declared operation-specific criterion without widening it."""

    if not isinstance(envelope, OperationEnvelope):
        raise EnvelopeContractError("envelope must be an OperationEnvelope")
    reference_array = np.asarray(reference)
    observed_array = np.asarray(observed)
    metrics = compute_error_metrics(
        reference_array,
        observed_array,
        normalization_scale=envelope.normalization_scale,
        relative_floor=relative_floor,
    )
    reference64 = _finite_float64(reference_array, label="envelope reference")
    observed64 = _finite_float64(observed_array, label="envelope observation")
    try:
        radius = np.broadcast_to(envelope.absolute_radius, reference64.shape)
    except ValueError as error:
        raise EnvelopeContractError(
            "operation radius does not broadcast to boundary shape"
        ) from error
    absolute = _upper_nonnegative(
        np.abs(observed64 - reference64), label="observed absolute discrepancy"
    )
    violations = absolute > radius
    zero_radius_violations = violations & (radius == 0.0)
    excess = np.maximum(absolute - radius, 0.0)
    reasons: list[str] = []
    if np.any(violations):
        reasons.append("coordinatewise_absolute_envelope_exceeded")
    if envelope.relative_l2_limit is not None:
        if metrics.relative_l2_error is None:
            reasons.append("relative_l2_error_undefined")
        elif metrics.relative_l2_error > envelope.relative_l2_limit:
            reasons.append("relative_l2_limit_exceeded")
    if (
        envelope.normalized_rms_limit is not None
        and metrics.normalized_rms_error > envelope.normalized_rms_limit
    ):
        reasons.append("normalized_rms_limit_exceeded")
    if (
        envelope.float32_ulp_limit is not None
        and metrics.float32_ulp_max > envelope.float32_ulp_limit
    ):
        reasons.append("float32_ulp_limit_exceeded")
    positive = radius > 0.0
    finite_ratios = absolute[positive] / radius[positive]
    maximum_ratio: float | None
    if np.any(zero_radius_violations):
        maximum_ratio = None
    elif finite_ratios.size:
        maximum_ratio = float(np.max(finite_ratios))
    else:
        maximum_ratio = 0.0
    return EnvelopeEvaluation(
        operation_class=envelope.operation_class,
        source=envelope.source,
        passed=not reasons,
        failure_reasons=tuple(reasons),
        absolute_violation_count=int(np.count_nonzero(violations)),
        zero_radius_violation_count=int(np.count_nonzero(zero_radius_violations)),
        maximum_absolute_excess=float(np.max(excess)),
        maximum_absolute_ratio=maximum_ratio,
        metrics=metrics,
    )


def controlled_fixture_operation_envelope(
    fixture: ControlledFixtureEnvelope,
    *,
    operation_scale: object,
    normalization_scale: float,
    assumptions: Sequence[str],
    relative_l2_limit: float | None = None,
    normalized_rms_limit: float | None = None,
    float32_ulp_limit: int | None = None,
) -> OperationEnvelope:
    if not isinstance(fixture, ControlledFixtureEnvelope):
        raise EnvelopeContractError("fixture must be a ControlledFixtureEnvelope")
    return OperationEnvelope(
        operation_class=fixture.operation_class,
        absolute_radius=fixture.radius(operation_scale),
        normalization_scale=normalization_scale,
        source="controlled_fixture",
        assumptions=tuple(str(item) for item in assumptions),
        relative_l2_limit=relative_l2_limit,
        normalized_rms_limit=normalized_rms_limit,
        float32_ulp_limit=float32_ulp_limit,
    )


def stable_softmax_float64(scores: object, *, axis: int = -1) -> np.ndarray:
    """Evaluate the declared stable float64 softmax from exact input scores."""

    values = _finite_float64(scores, label="softmax scores")
    normalized_axis = _normalize_axis_index(axis, values.ndim)
    maximum = np.max(values, axis=normalized_axis, keepdims=True)
    shifted = values - maximum
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        exponentials = np.exp(shifted)
        denominator = np.sum(exponentials, axis=normalized_axis, keepdims=True)
        probabilities = exponentials / denominator
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(denominator <= 0.0)
        or np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
    ):
        raise EnvelopeContractError("stable softmax evaluation became invalid")
    return probabilities


@dataclass(frozen=True)
class SoftmaxExactInputAudit:
    axis: int
    exact_input: bool
    reference_probability_sum_max_error: float
    observed_probability_sum_max_error: float
    metrics: ErrorMetrics
    envelope_evaluation: EnvelopeEvaluation | None
    full_replay_score_reset_authorized: bool = False

    @property
    def passed(self) -> bool | None:
        return (
            None
            if self.envelope_evaluation is None
            else self.envelope_evaluation.passed
        )


def softmax_exact_input_audit(
    exact_scores: object,
    observed_probabilities: object,
    *,
    axis: int = -1,
    envelope: OperationEnvelope | None = None,
    normalization_scale: float | None = None,
) -> SoftmaxExactInputAudit:
    """Audit softmax alone from the exact captured score boundary.

    This diagnostic deliberately does not authorize replacing propagated
    scores by captured scores inside the full replay.
    """

    reference = stable_softmax_float64(exact_scores, axis=axis)
    observed_original = np.asarray(observed_probabilities)
    if not np.issubdtype(observed_original.dtype, np.floating):
        raise EnvelopeContractError("observed softmax probabilities must be floating")
    if observed_original.shape != reference.shape:
        raise EnvelopeContractError("observed softmax shape differs from exact-input result")
    observed = _finite_float64(observed_original, label="observed softmax probabilities")
    if np.any(observed < 0.0) or np.any(observed > 1.0):
        raise EnvelopeContractError("observed softmax probabilities lie outside [0,1]")
    normalized_axis = _normalize_axis_index(axis, reference.ndim)
    reference_sum_error = float(
        np.max(np.abs(np.sum(reference, axis=normalized_axis) - 1.0))
    )
    observed_sum_error = float(
        np.max(np.abs(np.sum(observed, axis=normalized_axis) - 1.0))
    )
    if not np.isfinite(reference_sum_error) or not np.isfinite(observed_sum_error):
        raise EnvelopeContractError("softmax probability-sum audit became nonfinite")
    evaluation = None
    if envelope is not None:
        evaluation = evaluate_operation_envelope(reference, observed_original, envelope)
        metrics = evaluation.metrics
    else:
        metrics = compute_error_metrics(
            reference,
            observed_original,
            normalization_scale=normalization_scale,
        )
    return SoftmaxExactInputAudit(
        axis=normalized_axis,
        exact_input=True,
        reference_probability_sum_max_error=reference_sum_error,
        observed_probability_sum_max_error=observed_sum_error,
        metrics=metrics,
        envelope_evaluation=evaluation,
    )


__all__ = [
    "ControlledFixtureEnvelope",
    "ElementwiseErrorBound",
    "EnvelopeContractError",
    "EnvelopeEvaluation",
    "ErrorMetrics",
    "FLOAT16_TINY",
    "FLOAT32_TINY",
    "FLOAT32_UNIT_ROUNDOFF",
    "LinearProductErrorBound",
    "OperationEnvelope",
    "Q8_0_BLOCK_SIZE",
    "SoftmaxExactInputAudit",
    "binary16_cache_conversion_radius",
    "build_controlled_fixture_envelope",
    "compute_error_metrics",
    "controlled_fixture_operation_envelope",
    "dot_product_error_bound",
    "elementwise_add_error_bound",
    "elementwise_multiply_error_bound",
    "evaluate_operation_envelope",
    "float32_ulp_distances",
    "gamma_n",
    "matmul_error_bound",
    "matvec_error_bound",
    "q8_0_dequantized_values",
    "q8_0_float32_dequantization_radius",
    "softmax_exact_input_audit",
    "stable_softmax_float64",
]

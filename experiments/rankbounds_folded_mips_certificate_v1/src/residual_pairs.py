"""Fail-closed residual-pair bounds and upper-radius encodings.

The routines in this module treat their binary64 inputs as exact real
numbers.  Every arithmetic operation that contributes to an upper bound is
rounded towards positive infinity with :func:`numpy.nextafter`; signed dot
products are accumulated as explicit outward intervals.

The implementation is intentionally independent of a particular
factorisation.  A caller may pass rows of any explicit residual matrix
``E_e`` and an activation ``x_e``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


POSITIVE_INFINITY = np.float64(np.inf)
NEGATIVE_INFINITY = np.float64(-np.inf)


def _scalar_or_array(value: np.ndarray) -> float | np.ndarray:
    return float(value) if value.ndim == 0 else value


def _float64(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if np.any(np.isnan(result)):
        raise ValueError(f"{name} contains NaN")
    return result


def _finite_vector(value: object, *, name: str) -> np.ndarray:
    result = _float64(value, name=name)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return np.ascontiguousarray(result)


def _nonnegative(value: object, *, name: str) -> np.ndarray:
    result = _float64(value, name=name)
    if np.any(result < 0.0):
        raise ValueError(f"{name} must be nonnegative")
    return result


def next_up(value: object) -> float | np.ndarray:
    """Return the adjacent binary64 value towards positive infinity."""

    result = _float64(value, name="value")
    return _scalar_or_array(np.nextafter(result, POSITIVE_INFINITY))


def next_down(value: object) -> float | np.ndarray:
    """Return the adjacent binary64 value towards negative infinity."""

    result = _float64(value, name="value")
    return _scalar_or_array(np.nextafter(result, NEGATIVE_INFINITY))


def signed_add_upper(left: object, right: object) -> float | np.ndarray:
    """Upper endpoint for the real sum of two binary64 values."""

    a, b = np.broadcast_arrays(
        _float64(left, name="left"), _float64(right, name="right")
    )
    with np.errstate(over="ignore", invalid="ignore"):
        nominal = a + b
    if np.any(np.isnan(nominal)):
        raise ValueError("indeterminate signed addition")
    result = np.nextafter(nominal, POSITIVE_INFINITY)
    result = np.where((a == 0.0) & (b == 0.0), 0.0, result)
    return _scalar_or_array(np.asarray(result, dtype=np.float64))


def signed_add_lower(left: object, right: object) -> float | np.ndarray:
    """Lower endpoint for the real sum of two binary64 values."""

    a, b = np.broadcast_arrays(
        _float64(left, name="left"), _float64(right, name="right")
    )
    with np.errstate(over="ignore", invalid="ignore"):
        nominal = a + b
    if np.any(np.isnan(nominal)):
        raise ValueError("indeterminate signed addition")
    result = np.nextafter(nominal, NEGATIVE_INFINITY)
    result = np.where((a == 0.0) & (b == 0.0), 0.0, result)
    return _scalar_or_array(np.asarray(result, dtype=np.float64))


def nonnegative_add_upper(left: object, right: object) -> float | np.ndarray:
    """Upper endpoint for a sum of nonnegative binary64 values."""

    a, b = np.broadcast_arrays(
        _nonnegative(left, name="left"), _nonnegative(right, name="right")
    )
    with np.errstate(over="ignore"):
        nominal = a + b
    result = np.nextafter(nominal, POSITIVE_INFINITY)
    result = np.where((a == 0.0) & (b == 0.0), 0.0, result)
    return _scalar_or_array(np.asarray(result, dtype=np.float64))


def nonnegative_multiply_upper(
    left: object, right: object
) -> float | np.ndarray:
    """Upper endpoint for a product of nonnegative binary64 values."""

    a, b = np.broadcast_arrays(
        _nonnegative(left, name="left"), _nonnegative(right, name="right")
    )
    exact_zero = (a == 0.0) | (b == 0.0)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        nominal = a * b
    nominal = np.where(exact_zero, 0.0, nominal)
    if np.any(np.isnan(nominal)):
        raise ValueError("indeterminate nonnegative multiplication")
    result = np.nextafter(nominal, POSITIVE_INFINITY)
    result = np.where(exact_zero, 0.0, result)
    return _scalar_or_array(np.asarray(result, dtype=np.float64))


def nonnegative_divide_upper(
    numerator: object, denominator: object
) -> float | np.ndarray:
    """Upper endpoint for ``numerator / denominator``.

    The numerator must be nonnegative and every denominator must be strictly
    positive.
    """

    a, b = np.broadcast_arrays(
        _nonnegative(numerator, name="numerator"),
        _nonnegative(denominator, name="denominator"),
    )
    if np.any(b <= 0.0):
        raise ValueError("denominator must be strictly positive")
    exact_zero = a == 0.0
    with np.errstate(over="ignore", under="ignore"):
        nominal = a / b
    result = np.nextafter(nominal, POSITIVE_INFINITY)
    result = np.where(exact_zero, 0.0, result)
    return _scalar_or_array(np.asarray(result, dtype=np.float64))


def sqrt_upper(value: object) -> float | np.ndarray:
    """Upper endpoint for the square root of a nonnegative value."""

    source = _nonnegative(value, name="value")
    nominal = np.sqrt(source)
    result = np.nextafter(nominal, POSITIVE_INFINITY)
    result = np.where(source == 0.0, 0.0, result)
    return _scalar_or_array(np.asarray(result, dtype=np.float64))


def sum_nonnegative_upper(
    values: object, *, axis: int | None = None
) -> float | np.ndarray:
    """Outward sum of nonnegative values.

    Sequential directed additions avoid relying on an undocumented NumPy
    reduction tree.  The loop is over the reduced coordinate only; all other
    dimensions remain vectorised.
    """

    source = _nonnegative(values, name="values")
    if axis is None:
        moved = source.reshape(-1)
        target_shape: tuple[int, ...] = ()
    else:
        normalized_axis = np.core.numeric.normalize_axis_index(axis, source.ndim)
        moved = np.moveaxis(source, normalized_axis, -1)
        target_shape = moved.shape[:-1]
    total = np.zeros(target_shape, dtype=np.float64)
    for index in range(moved.shape[-1] if moved.ndim else 1):
        term = moved[index] if axis is None else moved[..., index]
        total = np.asarray(nonnegative_add_upper(total, term), dtype=np.float64)
    return _scalar_or_array(total)


def _l2_from_absolute_upper(absolute_upper: object) -> float:
    """L2 upper bound from componentwise nonnegative magnitude bounds."""

    magnitude = _nonnegative(absolute_upper, name="absolute_upper")
    if magnitude.ndim != 1:
        raise ValueError("absolute_upper must be one-dimensional")
    if magnitude.size == 0 or np.all(magnitude == 0.0):
        return 0.0
    if np.any(np.isposinf(magnitude)):
        return math.inf
    scale = float(np.max(magnitude))
    normalized = np.asarray(
        nonnegative_divide_upper(magnitude, scale), dtype=np.float64
    )
    squares = np.asarray(
        nonnegative_multiply_upper(normalized, normalized), dtype=np.float64
    )
    square_sum = float(sum_nonnegative_upper(squares))
    root = float(sqrt_upper(square_sum))
    return float(nonnegative_multiply_upper(scale, root))


@dataclass(frozen=True)
class PairResidual:
    """Rounded pair centre plus a componentwise exact-magnitude enclosure."""

    centre: np.ndarray
    absolute_upper: np.ndarray


def direct_pair(row_candidate: object, row_competitor: object) -> PairResidual:
    """Enclose ``row_candidate - row_competitor`` component by component."""

    candidate = _finite_vector(row_candidate, name="row_candidate")
    competitor = _finite_vector(row_competitor, name="row_competitor")
    if candidate.shape != competitor.shape:
        raise ValueError("pair rows have different shapes")
    with np.errstate(over="ignore"):
        centre = candidate - competitor
    exact_zero = candidate == competitor
    lower = np.nextafter(centre, NEGATIVE_INFINITY)
    upper = np.nextafter(centre, POSITIVE_INFINITY)
    absolute = np.maximum(np.abs(lower), np.abs(upper))
    absolute = np.where(exact_zero, 0.0, absolute)
    return PairResidual(
        centre=np.ascontiguousarray(centre),
        absolute_upper=np.ascontiguousarray(absolute),
    )


def l2_norm_upper(vector: object) -> float:
    """Outward L2 norm of a binary64 vector."""

    source = _finite_vector(vector, name="vector")
    return _l2_from_absolute_upper(np.abs(source))


def direct_pair_l2_norm_upper(
    row_candidate: object, row_competitor: object
) -> float:
    """Direct pair norm ``||row_candidate-row_competitor||_2``."""

    return _l2_from_absolute_upper(
        direct_pair(row_candidate, row_competitor).absolute_upper
    )


def rowwise_l2_triangle_upper(
    row_candidate: object, row_competitor: object
) -> float:
    """Rowwise triangle bound ``||candidate||_2 + ||competitor||_2``."""

    return float(
        nonnegative_add_upper(
            l2_norm_upper(row_candidate), l2_norm_upper(row_competitor)
        )
    )


def direct_pair_l2_radius(
    row_candidate: object, row_competitor: object, activation: object
) -> float:
    """Cauchy radius using a direct pair norm."""

    pair_norm = direct_pair_l2_norm_upper(row_candidate, row_competitor)
    x_norm = l2_norm_upper(activation)
    return float(nonnegative_multiply_upper(pair_norm, x_norm))


def rowwise_l2_radius(
    row_candidate: object, row_competitor: object, activation: object
) -> float:
    """Cauchy radius using the rowwise triangle norm."""

    pair_norm = rowwise_l2_triangle_upper(row_candidate, row_competitor)
    x_norm = l2_norm_upper(activation)
    return float(nonnegative_multiply_upper(pair_norm, x_norm))


def block_slices(length: int, block_width: int) -> tuple[slice, ...]:
    if isinstance(block_width, bool) or int(block_width) != block_width:
        raise ValueError("block_width must be an integer")
    width = int(block_width)
    if width <= 0:
        raise ValueError("block_width must be positive")
    if length < 0:
        raise ValueError("length must be nonnegative")
    return tuple(
        slice(start, min(start + width, length))
        for start in range(0, length, width)
    )


def blockwise_pair_l2_radius(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    block_width: int,
) -> float:
    """Sum direct-pair Cauchy bounds independently over coordinate blocks."""

    pair = direct_pair(row_candidate, row_competitor)
    x = _finite_vector(activation, name="activation")
    if pair.centre.shape != x.shape:
        raise ValueError("pair and activation dimensions differ")
    total = 0.0
    for block in block_slices(x.size, block_width):
        v_norm = _l2_from_absolute_upper(pair.absolute_upper[block])
        x_norm = l2_norm_upper(x[block])
        product = float(nonnegative_multiply_upper(v_norm, x_norm))
        total = float(nonnegative_add_upper(total, product))
    return total


def width_one_absolute_product_radius(
    row_candidate: object, row_competitor: object, activation: object
) -> float:
    """Width-one block bound ``sum_i |(a_i-b_i) x_i|``."""

    return blockwise_pair_l2_radius(
        row_candidate, row_competitor, activation, 1
    )


def dot_interval(left: object, right: object) -> tuple[float, float]:
    """Outward interval for a signed binary64 dot product."""

    a = _finite_vector(left, name="left")
    b = _finite_vector(right, name="right")
    if a.shape != b.shape:
        raise ValueError("dot-product vectors have different shapes")
    lower = 0.0
    upper = 0.0
    for first, second in zip(a, b, strict=True):
        exact_zero = first == 0.0 or second == 0.0
        with np.errstate(over="ignore", under="ignore"):
            nominal = np.float64(first * second)
        if exact_zero:
            product_lower = product_upper = 0.0
        elif np.isnan(nominal):
            raise ValueError("indeterminate dot-product term")
        else:
            product_lower = float(np.nextafter(nominal, NEGATIVE_INFINITY))
            product_upper = float(np.nextafter(nominal, POSITIVE_INFINITY))
        lower = float(signed_add_lower(lower, product_lower))
        upper = float(signed_add_upper(upper, product_upper))
    return lower, upper


def distance_formula_pair_l2_upper(
    row_candidate: object, row_competitor: object
) -> float:
    """Pair norm via ``||a||² + ||b||² - 2 aᵀb`` with outward arithmetic."""

    a = _finite_vector(row_candidate, name="row_candidate")
    b = _finite_vector(row_competitor, name="row_competitor")
    if a.shape != b.shape:
        raise ValueError("pair rows have different shapes")
    a_sq = np.asarray(
        nonnegative_multiply_upper(np.abs(a), np.abs(a)), dtype=np.float64
    )
    b_sq = np.asarray(
        nonnegative_multiply_upper(np.abs(b), np.abs(b)), dtype=np.float64
    )
    a_sq_sum = float(sum_nonnegative_upper(a_sq))
    b_sq_sum = float(sum_nonnegative_upper(b_sq))
    dot_lower, _dot_upper = dot_interval(a, b)
    with np.errstate(over="ignore", invalid="ignore"):
        negative_twice_dot = np.float64(-2.0 * dot_lower)
    if np.isnan(negative_twice_dot):
        raise ValueError("indeterminate distance-formula dot term")
    negative_twice_dot_upper = float(
        np.nextafter(negative_twice_dot, POSITIVE_INFINITY)
    )
    if dot_lower == 0.0:
        negative_twice_dot_upper = 0.0
    square_upper = float(signed_add_upper(a_sq_sum, b_sq_sum))
    square_upper = float(
        signed_add_upper(square_upper, negative_twice_dot_upper)
    )
    if square_upper < 0.0:
        raise ArithmeticError("outward distance-formula square became negative")
    return float(sqrt_upper(square_upper))


def weighted_radius_sum(
    per_expert_radii: object, routing_weights: object
) -> float:
    """Return ``sum_e |w_e| radius_e`` with outward arithmetic."""

    radii = _nonnegative(per_expert_radii, name="per_expert_radii")
    weights = _float64(routing_weights, name="routing_weights")
    if radii.ndim != 1 or weights.ndim != 1 or radii.shape != weights.shape:
        raise ValueError("radii and routing weights must be equal-length vectors")
    if not np.all(np.isfinite(weights)):
        raise ValueError("routing_weights must be finite")
    products = np.asarray(
        nonnegative_multiply_upper(radii, np.abs(weights)), dtype=np.float64
    )
    return float(sum_nonnegative_upper(products))


def encode_upper_float(values: object, dtype: object) -> np.ndarray:
    """Round nonnegative radii upward into float32 or binary16."""

    source = _nonnegative(values, name="values")
    target = np.dtype(dtype)
    if target not in (np.dtype(np.float32), np.dtype(np.float16)):
        raise ValueError("upper float encoding supports only float32 or float16")
    with np.errstate(over="ignore", under="ignore"):
        encoded = source.astype(target)
    decoded = encoded.astype(np.float64)
    needs_increment = decoded < source
    if np.any(needs_increment):
        with np.errstate(over="ignore", invalid="ignore"):
            following = np.nextafter(
                encoded,
                np.asarray(np.inf, dtype=target),
                dtype=target,
            )
        encoded = np.where(needs_increment, following, encoded).astype(
            target, copy=False
        )
    if np.any(encoded.astype(np.float64) < source):
        raise ArithmeticError("float upper encoding failed containment")
    return encoded


def decode_upper_float(encoded: object) -> np.ndarray:
    values = np.asarray(encoded)
    if values.dtype not in (np.dtype(np.float32), np.dtype(np.float16)):
        raise ValueError("encoded radii must be float32 or float16")
    result = values.astype(np.float64)
    if np.any(np.isnan(result)) or np.any(result < 0.0):
        raise ValueError("encoded radii are invalid")
    return result


@dataclass(frozen=True)
class LogRadiusEncoding:
    """Array-major uint16 logarithmic upper-radius representation.

    Code 0 denotes exact zero and 65535 denotes positive infinity.  Finite
    positive codes 1..65534 represent an evenly spaced log2 grid.
    """

    codes: np.ndarray
    log2_min: float
    log2_step: float
    shape: tuple[int, ...]

    def decode_upper(self) -> np.ndarray:
        codes = np.asarray(self.codes, dtype=np.uint16).reshape(-1)
        result = np.zeros(codes.size, dtype=np.float64)
        infinite = codes == np.uint16(65535)
        finite = (codes > 0) & ~infinite
        if np.any(finite):
            indices = codes[finite].astype(np.float64) - 1.0
            exponent = self.log2_min + indices * self.log2_step
            exponent = np.nextafter(exponent, POSITIVE_INFINITY)
            with np.errstate(over="ignore", under="ignore"):
                decoded = np.exp2(exponent)
            decoded = np.nextafter(decoded, POSITIVE_INFINITY)
            result[finite] = decoded
        result[infinite] = np.inf
        return result.reshape(self.shape)


def encode_log_radius_upper(values: object) -> LogRadiusEncoding:
    """Encode nonnegative radii with a uint16 log grid and verify containment."""

    source = _nonnegative(values, name="values")
    shape = source.shape
    flat = source.reshape(-1)
    codes = np.zeros(flat.size, dtype=np.uint16)
    infinite = np.isposinf(flat)
    codes[infinite] = np.uint16(65535)
    finite_positive = np.isfinite(flat) & (flat > 0.0)
    if not np.any(finite_positive):
        return LogRadiusEncoding(codes, 0.0, 0.0, shape)

    logs = np.log2(flat[finite_positive])
    low = float(np.nextafter(np.min(logs), NEGATIVE_INFINITY))
    high = float(np.nextafter(np.max(logs), POSITIVE_INFINITY))
    if high == low:
        low = float(np.nextafter(high, POSITIVE_INFINITY))
        step = 0.0
        quantized = np.zeros(logs.shape, dtype=np.int64)
    else:
        step = float(
            np.nextafter((high - low) / 65533.0, POSITIVE_INFINITY)
        )
        ratios = (logs - low) / step
        quantized = np.ceil(ratios).astype(np.int64)
        quantized = np.clip(quantized, 0, 65533)
    codes[finite_positive] = (quantized + 1).astype(np.uint16)

    encoding = LogRadiusEncoding(codes, low, step, shape)
    decoded = encoding.decode_upper().reshape(-1)
    bad = finite_positive & (decoded < flat)
    # Normally zero or one correction is required.  Keep the loop explicit so
    # a platform libm discrepancy can only make the code looser, never unsafe.
    while np.any(bad):
        indices = np.flatnonzero(bad)
        finite_room = codes[indices] < np.uint16(65534)
        if np.any(finite_room):
            selected = indices[finite_room]
            codes[selected] = (codes[selected].astype(np.uint32) + 1).astype(
                np.uint16
            )
        if np.any(~finite_room):
            codes[indices[~finite_room]] = np.uint16(65535)
        encoding = LogRadiusEncoding(codes, low, step, shape)
        decoded = encoding.decode_upper().reshape(-1)
        bad = finite_positive & (decoded < flat)
    return encoding


@dataclass(frozen=True)
class SharedExponentRadiusEncoding:
    """Blockwise uint16 mantissas with one signed binary exponent per block."""

    mantissas: np.ndarray
    exponents: np.ndarray
    block_size: int
    shape: tuple[int, ...]

    INFINITE_EXPONENT = np.int16(32767)

    def decode_upper(self) -> np.ndarray:
        mantissas = np.asarray(self.mantissas, dtype=np.uint16).reshape(-1)
        exponents = np.asarray(self.exponents, dtype=np.int16).reshape(-1)
        expected = (mantissas.size + self.block_size - 1) // self.block_size
        if exponents.size != expected:
            raise ValueError("shared-exponent block count is inconsistent")
        result = np.zeros(mantissas.size, dtype=np.float64)
        for block_index, exponent_raw in enumerate(exponents):
            start = block_index * self.block_size
            stop = min(start + self.block_size, mantissas.size)
            block = mantissas[start:stop]
            positive = block > 0
            if exponent_raw == self.INFINITE_EXPONENT:
                result[start:stop] = np.where(positive, np.inf, 0.0)
                continue
            exponent = int(exponent_raw)
            with np.errstate(over="ignore", under="ignore"):
                decoded = np.ldexp(block.astype(np.float64), exponent)
            decoded = np.where(
                positive,
                np.nextafter(decoded, POSITIVE_INFINITY),
                0.0,
            )
            result[start:stop] = decoded
        return result.reshape(self.shape)


def encode_shared_exponent_upper(
    values: object, *, block_size: int = 64
) -> SharedExponentRadiusEncoding:
    """Encode upper radii as uint16 mantissas times a shared power of two."""

    source = _nonnegative(values, name="values")
    if isinstance(block_size, bool) or int(block_size) != block_size:
        raise ValueError("block_size must be an integer")
    width = int(block_size)
    if width <= 0:
        raise ValueError("block_size must be positive")
    flat = source.reshape(-1)
    block_count = (flat.size + width - 1) // width
    mantissas = np.zeros(flat.size, dtype=np.uint16)
    exponents = np.zeros(block_count, dtype=np.int16)

    for block_index in range(block_count):
        start = block_index * width
        stop = min(start + width, flat.size)
        values_block = flat[start:stop]
        if np.any(np.isposinf(values_block)):
            exponents[block_index] = SharedExponentRadiusEncoding.INFINITE_EXPONENT
            mantissas[start:stop] = np.where(
                values_block > 0.0, 1, 0
            ).astype(np.uint16)
            continue
        maximum = float(np.max(values_block, initial=0.0))
        if maximum == 0.0:
            exponents[block_index] = 0
            continue
        exponent = int(
            math.ceil(math.log2(maximum) - math.log2(65535.0))
        )
        exponent = max(-1074, min(1023, exponent))

        while True:
            unit = math.ldexp(1.0, exponent)
            if unit == 0.0:
                exponent = -1074
                unit = math.ldexp(1.0, exponent)
            with np.errstate(over="ignore", under="ignore"):
                quantized = np.ceil(values_block / unit).astype(np.float64)
            if np.max(quantized, initial=0.0) <= 65535.0:
                candidate = quantized.astype(np.uint16)
                decoded = np.ldexp(candidate.astype(np.float64), exponent)
                decoded = np.where(
                    candidate > 0,
                    np.nextafter(decoded, POSITIVE_INFINITY),
                    0.0,
                )
                bad = decoded < values_block
                if np.any(bad):
                    promoted = candidate.astype(np.uint32)
                    promoted[bad] += 1
                    if np.max(promoted, initial=0) > 65535:
                        exponent += 1
                        continue
                    candidate = promoted.astype(np.uint16)
                    decoded = np.ldexp(candidate.astype(np.float64), exponent)
                    decoded = np.where(
                        candidate > 0,
                        np.nextafter(decoded, POSITIVE_INFINITY),
                        0.0,
                    )
                    if np.any(decoded < values_block):
                        exponent += 1
                        continue
                mantissas[start:stop] = candidate
                exponents[block_index] = np.int16(exponent)
                break
            exponent += 1

    encoding = SharedExponentRadiusEncoding(
        mantissas=mantissas,
        exponents=exponents,
        block_size=width,
        shape=source.shape,
    )
    if np.any(encoding.decode_upper() < source):
        raise ArithmeticError("shared-exponent encoding failed containment")
    return encoding


__all__ = [
    "LogRadiusEncoding",
    "PairResidual",
    "SharedExponentRadiusEncoding",
    "block_slices",
    "blockwise_pair_l2_radius",
    "decode_upper_float",
    "direct_pair",
    "direct_pair_l2_norm_upper",
    "direct_pair_l2_radius",
    "distance_formula_pair_l2_upper",
    "dot_interval",
    "encode_log_radius_upper",
    "encode_shared_exponent_upper",
    "encode_upper_float",
    "l2_norm_upper",
    "next_down",
    "next_up",
    "nonnegative_add_upper",
    "nonnegative_divide_upper",
    "nonnegative_multiply_upper",
    "rowwise_l2_radius",
    "rowwise_l2_triangle_upper",
    "signed_add_lower",
    "signed_add_upper",
    "sqrt_upper",
    "sum_nonnegative_upper",
    "weighted_radius_sum",
    "width_one_absolute_product_radius",
]

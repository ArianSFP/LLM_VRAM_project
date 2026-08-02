"""Fail-closed interval bounds for SiLU and SwiGLU.

This module is intentionally independent of the model loader.  It contains the
small nonlinear arithmetic kernel needed by the final-MoE experiment and can
therefore be tested without opening a GGUF or a trace.

Arithmetic contract
-------------------

* Inputs are finite IEEE-754 binary64 values interpreted as exact reals.
* Basic binary64 operations are expanded with ``nextafter``.  Reductions also
  include the standard ``gamma_n`` roundoff bound.
* Transcendental endpoint values use :mod:`decimal` at 100 decimal digits.
  ``Decimal.exp`` is correctly rounded by Python's decimal implementation; an
  adjacent decimal is taken on each side before conversion back to binary64.
* A negative-width intersection raises :class:`SoundnessError`.  It is never
  clipped or silently repaired.

These routines certify the real-valued mathematical SiLU ``x*sigmoid(x)``.
They do not claim the pinned backend's operation-order/dynamic-quantisation
contract (Grade C).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from functools import lru_cache
from typing import Iterable

import numpy as np


FLOAT64_EPS = np.finfo(np.float64).eps
DECIMAL_PRECISION = 100

# The unique stationary point of SiLU is enclosed by these adjacent binary64
# values.  ``verify_silu_stationary_bracket`` verifies the signs independently
# with high-precision Decimal arithmetic.
SILU_STATIONARY_LO = np.float64(-1.2784645427610740)
SILU_STATIONARY_HI = np.float64(-1.2784645427610737)


class SoundnessError(RuntimeError):
    """Raised when a purported interval operation cannot fail closed."""


def _as_float64(value: object) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _require_finite(*values: np.ndarray, what: str = "interval input") -> None:
    if any(not np.all(np.isfinite(value)) for value in values):
        raise ValueError(f"{what} must be finite binary64")


def _down(value: object) -> np.ndarray:
    array = _as_float64(value)
    return np.nextafter(array, -np.inf)


def _up(value: object) -> np.ndarray:
    array = _as_float64(value)
    return np.nextafter(array, np.inf)


def _upper_nonnegative(value: object) -> np.ndarray:
    """Round a known-nonnegative result upward, retaining exact zero."""

    array = _as_float64(value)
    if np.any(array < 0.0) or np.any(np.isnan(array)):
        raise SoundnessError("nonnegative upper-bound calculation became negative")
    return np.where(array == 0.0, 0.0, np.nextafter(array, np.inf))


def _lower_float(decimal_value: Decimal) -> np.float64:
    """Return a binary64 value no larger than ``decimal_value``."""

    result = np.float64(decimal_value)
    if Decimal.from_float(float(result)) > decimal_value:
        result = np.nextafter(result, -np.inf)
    # One additional representable step makes the Decimal-to-binary boundary
    # explicit and covers platform conversion edge cases.
    return np.nextafter(result, -np.inf)


def _upper_float(decimal_value: Decimal) -> np.float64:
    """Return a binary64 value no smaller than ``decimal_value``."""

    result = np.float64(decimal_value)
    if Decimal.from_float(float(result)) < decimal_value:
        result = np.nextafter(result, np.inf)
    return np.nextafter(result, np.inf)


@dataclass(frozen=True)
class Interval:
    """Closed elementwise interval with binary64 endpoints."""

    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        lower, upper = np.broadcast_arrays(
            _as_float64(self.lower), _as_float64(self.upper)
        )
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
            raise ValueError("interval endpoints may not be NaN")
        if np.any(lower > upper):
            raise SoundnessError("negative-width interval")
        object.__setattr__(self, "lower", np.array(lower, copy=True))
        object.__setattr__(self, "upper", np.array(upper, copy=True))

    @classmethod
    def point(cls, value: object) -> "Interval":
        array = _as_float64(value)
        _require_finite(array, what="point interval")
        return cls(array, array)

    @classmethod
    def from_center_radius(cls, center: object, radius: object) -> "Interval":
        center_array, radius_array = np.broadcast_arrays(
            _as_float64(center), _as_float64(radius)
        )
        _require_finite(center_array, radius_array, what="centre/radius")
        if np.any(radius_array < 0.0):
            raise ValueError("interval radius must be nonnegative")
        lower = np.where(
            radius_array == 0.0,
            center_array,
            _down(center_array - radius_array),
        )
        upper = np.where(
            radius_array == 0.0,
            center_array,
            _up(center_array + radius_array),
        )
        return cls(lower, upper)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.lower.shape

    def contains(self, value: object) -> np.ndarray:
        array = _as_float64(value)
        return (array >= self.lower) & (array <= self.upper)

    def max_abs(self) -> np.ndarray:
        result = np.maximum(np.abs(self.lower), np.abs(self.upper))
        return _upper_nonnegative(result)

    def midpoint(self) -> np.ndarray:
        _require_finite(self.lower, self.upper, what="midpoint interval")
        return self.lower + np.float64(0.5) * (self.upper - self.lower)


@dataclass(frozen=True)
class SignedEnclosure:
    """An interval accompanied by a convenient signed centre/radius view."""

    center: np.ndarray
    radius: np.ndarray
    interval: Interval

    @classmethod
    def from_interval(cls, interval: Interval) -> "SignedEnclosure":
        center = interval.midpoint()
        radius = _upper_nonnegative(
            np.maximum(center - interval.lower, interval.upper - center)
        )
        # Re-expand the displayed centre/radius, so it is itself an enclosure
        # rather than merely a descriptive statistic of the source interval.
        centered = Interval.from_center_radius(center, radius)
        return cls(center=center, radius=radius, interval=centered)


@dataclass(frozen=True)
class AffineForm:
    """Vector affine form ``center + generators.T@eps + independent tail``.

    Every generator coefficient has an implicit noise symbol in ``[-1, 1]``.
    Gate and up forms passed to :func:`swiglu_affine_enclosure` share symbols
    by generator row, preserving their first-order correlation.
    """

    center: np.ndarray
    generators: np.ndarray
    tail_radius: np.ndarray

    def __post_init__(self) -> None:
        center = _as_float64(self.center)
        generators = _as_float64(self.generators)
        tail = _as_float64(self.tail_radius)
        if center.ndim != 1 or generators.ndim != 2 or tail.ndim != 1:
            raise ValueError("affine form requires 1D center/tail and 2D generators")
        if generators.shape[1] != center.size or tail.shape != center.shape:
            raise ValueError("affine form shapes do not align")
        _require_finite(center, generators, tail, what="affine form")
        if np.any(tail < 0.0):
            raise ValueError("affine tail must be nonnegative")
        object.__setattr__(self, "center", np.array(center, copy=True))
        object.__setattr__(self, "generators", np.array(generators, copy=True))
        object.__setattr__(self, "tail_radius", np.array(tail, copy=True))

    @property
    def generator_count(self) -> int:
        return self.generators.shape[0]

    def generator_radius(self) -> np.ndarray:
        if self.generator_count == 0:
            return np.zeros_like(self.center)
        absolute = Interval.point(np.abs(self.generators))
        return interval_sum(absolute, axis=0).upper

    def interval(self) -> Interval:
        radius = _upper_add(self.generator_radius(), self.tail_radius)
        return Interval.from_center_radius(self.center, radius)


@dataclass(frozen=True)
class AffineSwiGLUEnclosure:
    form: AffineForm
    box_reference: SwiGLUTaylorEnclosure
    nominal_rounding_radius: np.ndarray
    generator_rounding_radius: np.ndarray
    input_tail_linear_radius: np.ndarray
    nonlinear_radius: np.ndarray


def interval_add(left: Interval, right: Interval) -> Interval:
    lower_left, lower_right = np.broadcast_arrays(left.lower, right.lower)
    upper_left, upper_right = np.broadcast_arrays(left.upper, right.upper)
    return Interval(
        _down(lower_left + lower_right),
        _up(upper_left + upper_right),
    )


def interval_neg(value: Interval) -> Interval:
    return Interval(-value.upper, -value.lower)


def interval_sub(left: Interval, right: Interval) -> Interval:
    return interval_add(left, interval_neg(right))


def interval_mul(left: Interval, right: Interval) -> Interval:
    a_lo, b_lo = np.broadcast_arrays(left.lower, right.lower)
    a_hi, b_hi = np.broadcast_arrays(left.upper, right.upper)
    _require_finite(a_lo, a_hi, b_lo, b_hi, what="interval product")
    products = np.stack(
        (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi), axis=0
    )
    return Interval(
        np.min(_down(products), axis=0),
        np.max(_up(products), axis=0),
    )


def interval_scale(value: Interval, coefficient: object) -> Interval:
    return interval_mul(value, Interval.point(coefficient))


def _sum_roundoff_radius(values: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    if isinstance(axis, tuple):
        count = int(np.prod([values.shape[item] for item in axis]))
    else:
        count = values.shape[axis]
    if count <= 1:
        return np.zeros(np.sum(values, axis=axis).shape, dtype=np.float64)
    denominator = 1.0 - (count - 1) * FLOAT64_EPS
    if denominator <= 0.0:
        raise SoundnessError("reduction too long for gamma_n roundoff model")
    gamma = ((count - 1) * FLOAT64_EPS) / denominator
    magnitude = np.sum(np.abs(values), axis=axis, dtype=np.float64)
    return _upper_nonnegative(gamma * magnitude)


def interval_sum(value: Interval, axis: int | tuple[int, ...] = 0) -> Interval:
    _require_finite(value.lower, value.upper, what="interval reduction")
    lower_nominal = np.sum(value.lower, axis=axis, dtype=np.float64)
    upper_nominal = np.sum(value.upper, axis=axis, dtype=np.float64)
    lower_error = _sum_roundoff_radius(value.lower, axis)
    upper_error = _sum_roundoff_radius(value.upper, axis)
    return Interval(
        _down(lower_nominal - lower_error),
        _up(upper_nominal + upper_error),
    )


def interval_dot(left: Interval, right: Interval) -> Interval:
    if left.shape != right.shape:
        raise ValueError(f"dot shapes differ: {left.shape} versus {right.shape}")
    return interval_sum(interval_mul(left, right), axis=0)


def interval_intersection(*values: Interval) -> Interval:
    if not values:
        raise ValueError("at least one interval is required")
    lowers = np.broadcast_arrays(*(value.lower for value in values))
    uppers = np.broadcast_arrays(*(value.upper for value in values))
    lower = np.maximum.reduce(lowers)
    upper = np.minimum.reduce(uppers)
    if np.any(lower > upper):
        raise SoundnessError("sound interval intersection has negative width")
    return Interval(lower, upper)


def interval_hull(*values: Interval) -> Interval:
    """Smallest elementwise interval containing all supplied intervals."""

    if not values:
        raise ValueError("at least one interval is required")
    lowers = np.broadcast_arrays(*(value.lower for value in values))
    uppers = np.broadcast_arrays(*(value.upper for value in values))
    return Interval(np.minimum.reduce(lowers), np.maximum.reduce(uppers))


def _decimal_exp_enclosure(value: Decimal) -> tuple[Decimal, Decimal]:
    """Enclose exp(value) in adjacent precision-100 Decimals."""

    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        midpoint = value.exp()  # Decimal.exp is correctly rounded.
        return midpoint.next_minus(context), midpoint.next_plus(context)


def _decimal_add(left: Decimal, right: Decimal, rounding: str) -> Decimal:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        context.rounding = rounding
        return left + right


def _decimal_div(left: Decimal, right: Decimal, rounding: str) -> Decimal:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        context.rounding = rounding
        return left / right


def _decimal_mul(left: Decimal, right: Decimal, rounding: str) -> Decimal:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        context.rounding = rounding
        return left * right


@lru_cache(maxsize=16384)
def _sigmoid_scalar_enclosure(value: float) -> tuple[np.float64, np.float64]:
    if not np.isfinite(value):
        raise ValueError("sigmoid proof endpoint must be finite")
    x = Decimal.from_float(float(value))
    exp_lo, exp_hi = _decimal_exp_enclosure(-x)
    denominator_lo = _decimal_add(Decimal(1), exp_lo, ROUND_FLOOR)
    denominator_hi = _decimal_add(Decimal(1), exp_hi, ROUND_CEILING)
    sigmoid_lo = _decimal_div(Decimal(1), denominator_hi, ROUND_FLOOR)
    sigmoid_hi = _decimal_div(Decimal(1), denominator_lo, ROUND_CEILING)
    return _lower_float(sigmoid_lo), _upper_float(sigmoid_hi)


@lru_cache(maxsize=16384)
def _silu_scalar_enclosure(value: float) -> tuple[np.float64, np.float64]:
    if not np.isfinite(value):
        raise ValueError("SiLU proof endpoint must be finite")
    x = Decimal.from_float(float(value))
    sigmoid_lo_f, sigmoid_hi_f = _sigmoid_scalar_enclosure(float(value))
    sigmoid_lo = Decimal.from_float(float(sigmoid_lo_f))
    sigmoid_hi = Decimal.from_float(float(sigmoid_hi_f))
    if x >= 0:
        lower = _decimal_mul(x, sigmoid_lo, ROUND_FLOOR)
        upper = _decimal_mul(x, sigmoid_hi, ROUND_CEILING)
    else:
        lower = _decimal_mul(x, sigmoid_hi, ROUND_FLOOR)
        upper = _decimal_mul(x, sigmoid_lo, ROUND_CEILING)
    return _lower_float(lower), _upper_float(upper)


def verify_silu_stationary_bracket() -> bool:
    """Verify that the unique negative SiLU stationary point is bracketed."""

    def derivative_sign_term(value: np.float64) -> Decimal:
        x = Decimal.from_float(float(value))
        with localcontext() as context:
            context.prec = DECIMAL_PRECISION
            # sigmoid derivative has the sign of 1 + x*(1-sigmoid(x));
            # 1-sigmoid(x) = 1/(1+exp(x)).
            return Decimal(1) + x / (Decimal(1) + x.exp())

    return bool(
        derivative_sign_term(SILU_STATIONARY_LO) < 0
        and derivative_sign_term(SILU_STATIONARY_HI) > 0
    )


def _endpoint_function_bounds(
    values: np.ndarray,
    evaluator: object,
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.empty(values.shape, dtype=np.float64)
    upper = np.empty(values.shape, dtype=np.float64)
    for index in np.ndindex(values.shape):
        endpoint_lower, endpoint_upper = evaluator(float(values[index]))
        lower[index] = endpoint_lower
        upper[index] = endpoint_upper
    if values.shape == ():
        endpoint_lower, endpoint_upper = evaluator(float(values))
        lower = np.asarray(endpoint_lower, dtype=np.float64)
        upper = np.asarray(endpoint_upper, dtype=np.float64)
    return lower, upper


def sigmoid_interval(value: Interval) -> Interval:
    """Monotone interval extension of sigmoid."""

    _require_finite(value.lower, value.upper, what="sigmoid interval")
    lower, _ = _endpoint_function_bounds(value.lower, _sigmoid_scalar_enclosure)
    _, upper = _endpoint_function_bounds(value.upper, _sigmoid_scalar_enclosure)
    return Interval(lower, upper)


def silu_interval(
    value: Interval | object, upper_endpoint: object | None = None
) -> Interval | tuple[np.ndarray, np.ndarray]:
    """Tight endpoint/stationary-point enclosure of mathematical SiLU.

    SiLU has one stationary point, a minimum in its non-monotonic negative
    region.  Maxima on a closed interval are always attained at an endpoint.
    When the interval overlaps the certified stationary bracket, the lower
    endpoint additionally includes the global-minimum enclosure.  At the
    stationary point ``x*sigmoid(x) = x + 1``, which avoids another
    transcendental evaluation.

    Tuple-return facade: ``silu_interval(lower, upper)`` returns
    ``(lower_bound, upper_bound)``.  Internal callers pass one
    :class:`Interval` and receive an :class:`Interval`.
    """

    return_endpoints = upper_endpoint is not None
    if return_endpoints:
        value = Interval(value, upper_endpoint)
    elif not isinstance(value, Interval):
        raise TypeError("one-argument silu_interval requires an Interval")
    _require_finite(value.lower, value.upper, what="SiLU interval")
    lo_lower, lo_upper = _endpoint_function_bounds(
        value.lower, _silu_scalar_enclosure
    )
    hi_lower, hi_upper = _endpoint_function_bounds(
        value.upper, _silu_scalar_enclosure
    )
    lower = np.minimum(lo_lower, hi_lower)
    upper = np.maximum(lo_upper, hi_upper)

    overlaps_stationary = (value.lower <= SILU_STATIONARY_HI) & (
        value.upper >= SILU_STATIONARY_LO
    )
    stationary_min_lower = _down(SILU_STATIONARY_LO + np.float64(1.0))
    lower = np.where(
        overlaps_stationary,
        np.minimum(lower, stationary_min_lower),
        lower,
    )
    result = Interval(lower, upper)
    if return_endpoints:
        return result.lower, result.upper
    return result


def _prime_expression(segment: Interval) -> Interval:
    sigmoid = sigmoid_interval(segment)
    one_minus = interval_sub(Interval.point(1.0), sigmoid)
    bracket = interval_add(
        Interval.point(1.0), interval_mul(segment, one_minus)
    )
    return interval_mul(sigmoid, bracket)


def _second_expression(segment: Interval) -> Interval:
    sigmoid = sigmoid_interval(segment)
    one_minus = interval_sub(Interval.point(1.0), sigmoid)
    sigmoid_slope = interval_mul(sigmoid, one_minus)
    one_minus_twice = interval_sub(
        Interval.point(1.0), interval_scale(sigmoid, 2.0)
    )
    bracket = interval_add(
        Interval.point(2.0), interval_mul(segment, one_minus_twice)
    )
    return interval_mul(sigmoid_slope, bracket)


def _subdivided_derivative_interval(
    value: Interval,
    expression: object,
    subdivisions: int,
) -> Interval:
    if subdivisions < 1:
        raise ValueError("subdivisions must be positive")
    _require_finite(value.lower, value.upper, what="derivative interval")
    lower_out = np.empty(value.shape, dtype=np.float64)
    upper_out = np.empty(value.shape, dtype=np.float64)
    indices: Iterable[tuple[int, ...]] = np.ndindex(value.shape)
    if value.shape == ():
        indices = [()]
    for index in indices:
        lo = float(value.lower[index])
        hi = float(value.upper[index])
        if lo == hi:
            pieces = [(lo, hi)]
        else:
            edges = np.linspace(lo, hi, subdivisions + 1, dtype=np.float64)
            edges[0], edges[-1] = lo, hi
            pieces = list(zip(edges[:-1], edges[1:], strict=True))
        piece_lowers: list[float] = []
        piece_uppers: list[float] = []
        for piece_lo, piece_hi in pieces:
            result = expression(Interval(piece_lo, piece_hi))
            piece_lowers.append(float(result.lower))
            piece_uppers.append(float(result.upper))
        lower_out[index] = min(piece_lowers)
        upper_out[index] = max(piece_uppers)
    return Interval(lower_out, upper_out)


def silu_prime_interval(value: Interval, *, subdivisions: int = 32) -> Interval:
    """Sound interval for the first derivative of SiLU."""

    return _subdivided_derivative_interval(value, _prime_expression, subdivisions)


def silu_second_interval(value: Interval, *, subdivisions: int = 32) -> Interval:
    """Sound interval for the second derivative of SiLU."""

    return _subdivided_derivative_interval(value, _second_expression, subdivisions)


def product_interval(left: Interval, right: Interval) -> Interval:
    """Public name for the endpoint-complete interval product."""

    return interval_mul(left, right)


def swiglu_interval(
    gate_lower: object,
    gate_upper: object,
    up_lower: object,
    up_upper: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Tuple-return direct coordinate enclosure for ``SiLU(gate) * up``."""

    gate = Interval(gate_lower, gate_upper)
    up = Interval(up_lower, up_upper)
    silu = silu_interval(gate)
    if not isinstance(silu, Interval):  # pragma: no cover - typing guard
        raise AssertionError("internal SiLU interval call returned endpoints")
    result = interval_mul(silu, up)
    return result.lower, result.upper


def _upper_product(*values: object) -> np.ndarray:
    if not values:
        return np.asarray(1.0, dtype=np.float64)
    result = _as_float64(values[0])
    if np.any(result < 0.0):
        raise SoundnessError("upper product requires nonnegative factors")
    for value in values[1:]:
        factor = _as_float64(value)
        if np.any(factor < 0.0):
            raise SoundnessError("upper product requires nonnegative factors")
        result = _upper_nonnegative(result * factor)
    return result


def _upper_add(*values: object) -> np.ndarray:
    if not values:
        return np.asarray(0.0, dtype=np.float64)
    result = np.zeros_like(_as_float64(values[0]))
    for value in values:
        term = _as_float64(value)
        if np.any(term < 0.0):
            raise SoundnessError("upper sum requires nonnegative terms")
        result = _upper_nonnegative(result + term)
    return result


@dataclass(frozen=True)
class SwiGLUTaylorEnclosure:
    """Coordinatewise first-order SwiGLU enclosure and its error budget."""

    nominal: Interval
    gate_linear_coefficient: Interval
    up_linear_coefficient: Interval
    linear: Interval
    cross_radius: np.ndarray
    silu_curvature_radius: np.ndarray
    remainder_radius: np.ndarray
    taylor_interval: Interval
    direct_interval: Interval
    intersection: Interval
    signed: SignedEnclosure


def swiglu_first_order_enclosure(
    gate_center: object,
    up_center: object,
    gate_delta: Interval,
    up_delta: Interval,
    *,
    derivative_subdivisions: int = 32,
) -> SwiGLUTaylorEnclosure:
    """Enclose ``SiLU(g0+dg)*(u0+du)`` with a signed first-order centre.

    The exact decomposition is

    ``s0*u0 + u0*s1*dg + s0*du + s1*dg*du + r_s*(u0+du)``,

    where ``|r_s| <= 0.5*sup|SiLU''|*|dg|^2``.  The last two terms are retained
    as an explicit symmetric remainder.  The result is intersected with an
    independent endpoint-complete coordinate interval.
    """

    gate_center_array, up_center_array = np.broadcast_arrays(
        _as_float64(gate_center), _as_float64(up_center)
    )
    if gate_delta.shape != gate_center_array.shape:
        gate_delta = Interval(
            np.broadcast_to(gate_delta.lower, gate_center_array.shape),
            np.broadcast_to(gate_delta.upper, gate_center_array.shape),
        )
    if up_delta.shape != up_center_array.shape:
        up_delta = Interval(
            np.broadcast_to(up_delta.lower, up_center_array.shape),
            np.broadcast_to(up_delta.upper, up_center_array.shape),
        )
    _require_finite(
        gate_center_array,
        up_center_array,
        gate_delta.lower,
        gate_delta.upper,
        up_delta.lower,
        up_delta.upper,
        what="SwiGLU Taylor input",
    )

    gate_point = Interval.point(gate_center_array)
    up_point = Interval.point(up_center_array)
    gate_total = interval_add(gate_point, gate_delta)
    up_total = interval_add(up_point, up_delta)

    silu_nominal = silu_interval(gate_point)
    nominal = interval_mul(silu_nominal, up_point)
    silu_prime = silu_prime_interval(gate_point, subdivisions=1)
    gate_coefficient = interval_mul(up_point, silu_prime)
    up_coefficient = silu_nominal
    gate_linear = interval_mul(gate_coefficient, gate_delta)
    up_linear = interval_mul(up_coefficient, up_delta)
    linear = interval_add(gate_linear, up_linear)

    # Taylor's theorem needs the derivative supremum on every line segment
    # joining g0 to g0+dg, not merely on the set of possible endpoints.
    taylor_gate_domain = interval_hull(gate_point, gate_total)
    second = silu_second_interval(
        taylor_gate_domain, subdivisions=derivative_subdivisions
    )
    gate_abs = gate_delta.max_abs()
    up_abs = up_delta.max_abs()
    up_total_abs = up_total.max_abs()
    prime_abs = silu_prime.max_abs()
    second_abs = second.max_abs()

    cross_radius = _upper_product(prime_abs, gate_abs, up_abs)
    silu_remainder = _upper_product(0.5, second_abs, gate_abs, gate_abs)
    curvature_radius = _upper_product(silu_remainder, up_total_abs)
    remainder_radius = _upper_add(cross_radius, curvature_radius)

    taylor_interval = interval_add(
        interval_add(nominal, linear),
        Interval.from_center_radius(
            np.zeros_like(remainder_radius), remainder_radius
        ),
    )
    direct_interval = interval_mul(silu_interval(gate_total), up_total)
    intersection = interval_intersection(taylor_interval, direct_interval)
    signed = SignedEnclosure.from_interval(intersection)
    return SwiGLUTaylorEnclosure(
        nominal=nominal,
        gate_linear_coefficient=gate_coefficient,
        up_linear_coefficient=up_coefficient,
        linear=linear,
        cross_radius=cross_radius,
        silu_curvature_radius=curvature_radius,
        remainder_radius=remainder_radius,
        taylor_interval=taylor_interval,
        direct_interval=direct_interval,
        intersection=intersection,
        signed=signed,
    )


def swiglu_affine_enclosure(
    gate: AffineForm,
    up: AffineForm,
    *,
    derivative_subdivisions: int = 32,
) -> AffineSwiGLUEnclosure:
    """Propagate shared affine generators through coordinatewise SwiGLU.

    First-order gate/up generators retain their signs and shared noise-symbol
    identity.  Generator-coefficient rounding, independent input tails, the
    gate/up cross product, and SiLU curvature are all moved into an explicit
    nonnegative tail.
    """

    if gate.center.shape != up.center.shape:
        raise ValueError("gate/up affine widths differ")
    if gate.generator_count != up.generator_count:
        raise ValueError("gate/up affine forms must share generator rows")

    gate_delta_radius = _upper_add(gate.generator_radius(), gate.tail_radius)
    up_delta_radius = _upper_add(up.generator_radius(), up.tail_radius)
    box = swiglu_first_order_enclosure(
        gate.center,
        up.center,
        Interval.from_center_radius(np.zeros_like(gate.center), gate_delta_radius),
        Interval.from_center_radius(np.zeros_like(up.center), up_delta_radius),
        derivative_subdivisions=derivative_subdivisions,
    )

    nominal_signed = SignedEnclosure.from_interval(box.nominal)
    output_generators = np.empty_like(gate.generators)
    generator_errors: list[np.ndarray] = []
    for generator_index in range(gate.generator_count):
        gate_term = interval_mul(
            box.gate_linear_coefficient,
            Interval.point(gate.generators[generator_index]),
        )
        up_term = interval_mul(
            box.up_linear_coefficient,
            Interval.point(up.generators[generator_index]),
        )
        contribution = SignedEnclosure.from_interval(
            interval_add(gate_term, up_term)
        )
        output_generators[generator_index] = contribution.center
        generator_errors.append(contribution.radius)

    if generator_errors:
        generator_rounding = interval_sum(
            Interval.point(np.stack(generator_errors, axis=0)), axis=0
        ).upper
    else:
        generator_rounding = np.zeros_like(gate.center)

    gate_tail_linear = _upper_product(
        box.gate_linear_coefficient.max_abs(), gate.tail_radius
    )
    up_tail_linear = _upper_product(
        box.up_linear_coefficient.max_abs(), up.tail_radius
    )
    input_tail_linear = _upper_add(gate_tail_linear, up_tail_linear)
    nonlinear = box.remainder_radius
    output_tail = _upper_add(
        nominal_signed.radius,
        generator_rounding,
        input_tail_linear,
        nonlinear,
    )
    form = AffineForm(
        center=nominal_signed.center,
        generators=output_generators,
        tail_radius=output_tail,
    )
    return AffineSwiGLUEnclosure(
        form=form,
        box_reference=box,
        nominal_rounding_radius=nominal_signed.radius,
        generator_rounding_radius=generator_rounding,
        input_tail_linear_radius=input_tail_linear,
        nonlinear_radius=nonlinear,
    )


def first_order_swiglu_interval(
    gate_center: object,
    up_center: object,
    gate_lower: object,
    gate_upper: object,
    up_lower: object,
    up_upper: object,
    *,
    derivative_subdivisions: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Tuple-return facade for the signed first-order SwiGLU enclosure."""

    gate_center_array, up_center_array = np.broadcast_arrays(
        _as_float64(gate_center), _as_float64(up_center)
    )
    gate_delta = interval_sub(
        Interval(gate_lower, gate_upper), Interval.point(gate_center_array)
    )
    up_delta = interval_sub(
        Interval(up_lower, up_upper), Interval.point(up_center_array)
    )
    result = swiglu_first_order_enclosure(
        gate_center_array,
        up_center_array,
        gate_delta,
        up_delta,
        derivative_subdivisions=derivative_subdivisions,
    ).intersection
    return result.lower, result.upper


def directional_interval(direction: object, values: Interval) -> Interval:
    direction_array = _as_float64(direction)
    if direction_array.shape != values.shape:
        raise ValueError(
            f"direction shape {direction_array.shape} != value shape {values.shape}"
        )
    return interval_dot(Interval.point(direction_array), values)


def directional_swiglu_enclosure(
    direction: object,
    gate_center: object,
    up_center: object,
    gate_delta: Interval,
    up_delta: Interval,
    *,
    derivative_subdivisions: int = 32,
) -> tuple[SwiGLUTaylorEnclosure, SignedEnclosure]:
    coordinate = swiglu_first_order_enclosure(
        gate_center,
        up_center,
        gate_delta,
        up_delta,
        derivative_subdivisions=derivative_subdivisions,
    )
    scalar = directional_interval(direction, coordinate.intersection)
    return coordinate, SignedEnclosure.from_interval(scalar)


def _matrix_direction_point_interval(
    direction: np.ndarray, matrix: np.ndarray
) -> Interval:
    """Enclose ``matrix.T @ direction`` including product/sum rounding."""

    if matrix.ndim != 2 or direction.ndim != 1 or matrix.shape[0] != direction.size:
        raise ValueError("matrix.T @ direction shape mismatch")
    products = interval_mul(
        Interval.point(matrix), Interval.point(direction[:, None])
    )
    return interval_sum(products, axis=0)


def contract_weight_error(
    direction: object, weight_error: Interval
) -> Interval:
    """Enclose ``delta_W.T @ direction`` for an elementwise matrix interval."""

    direction_array = _as_float64(direction)
    if (
        weight_error.lower.ndim != 2
        or direction_array.ndim != 1
        or weight_error.lower.shape[0] != direction_array.size
    ):
        raise ValueError("weight-error contraction shape mismatch")
    products = interval_mul(
        weight_error, Interval.point(direction_array[:, None])
    )
    return interval_sum(products, axis=0)


@dataclass(frozen=True)
class DownDirectionalEnclosure:
    """Directional down projection with explicit weight/input interaction."""

    nominal: Interval
    input_linear: Interval
    weight_linear: Interval
    weight_input_interaction: Interval
    expanded_interval: Interval
    contracted_interval: Interval
    intersection: Interval
    signed: SignedEnclosure


def joint_down_directional_enclosure(
    direction: object,
    weight_center: object,
    weight_error: Interval,
    input_center: object,
    input_error: Interval,
) -> DownDirectionalEnclosure:
    """Enclose ``q.T @ (W0+dW) @ (x0+dx)`` without dropping ``dW*dx``.

    ``weight_error`` is an elementwise interval for ``dW`` and ``input_error``
    is an interval for ``dx``.  The returned components expose exactly where
    the joint uncertain-weight/uncertain-input cost enters.
    """

    direction_array = _as_float64(direction)
    weight_center_array = _as_float64(weight_center)
    input_center_array = _as_float64(input_center)
    _require_finite(
        direction_array,
        weight_center_array,
        weight_error.lower,
        weight_error.upper,
        input_center_array,
        input_error.lower,
        input_error.upper,
        what="joint down enclosure input",
    )
    if weight_center_array.shape != weight_error.shape:
        raise ValueError("weight center/error shapes differ")
    if weight_center_array.ndim != 2:
        raise ValueError("down weight must be a matrix")
    if weight_center_array.shape != (
        direction_array.size,
        input_center_array.size,
    ):
        raise ValueError("down direction/weight/input shapes do not align")
    if input_error.shape != input_center_array.shape:
        raise ValueError("input center/error shapes differ")

    nominal_row = _matrix_direction_point_interval(
        direction_array, weight_center_array
    )
    error_row = contract_weight_error(direction_array, weight_error)
    x0 = Interval.point(input_center_array)

    nominal = interval_dot(nominal_row, x0)
    input_linear = interval_dot(nominal_row, input_error)
    weight_linear = interval_dot(error_row, x0)
    interaction = interval_dot(error_row, input_error)
    expanded = interval_add(
        interval_add(nominal, input_linear),
        interval_add(weight_linear, interaction),
    )

    total_row = interval_add(nominal_row, error_row)
    total_input = interval_add(x0, input_error)
    contracted = interval_dot(total_row, total_input)
    intersection = interval_intersection(expanded, contracted)
    return DownDirectionalEnclosure(
        nominal=nominal,
        input_linear=input_linear,
        weight_linear=weight_linear,
        weight_input_interaction=interaction,
        expanded_interval=expanded,
        contracted_interval=contracted,
        intersection=intersection,
        signed=SignedEnclosure.from_interval(intersection),
    )


__all__ = [
    "AffineForm",
    "AffineSwiGLUEnclosure",
    "DECIMAL_PRECISION",
    "DownDirectionalEnclosure",
    "Interval",
    "SILU_STATIONARY_HI",
    "SILU_STATIONARY_LO",
    "SignedEnclosure",
    "SoundnessError",
    "SwiGLUTaylorEnclosure",
    "contract_weight_error",
    "directional_interval",
    "directional_swiglu_enclosure",
    "first_order_swiglu_interval",
    "interval_add",
    "interval_dot",
    "interval_hull",
    "interval_intersection",
    "interval_mul",
    "interval_neg",
    "interval_scale",
    "interval_sub",
    "interval_sum",
    "joint_down_directional_enclosure",
    "product_interval",
    "sigmoid_interval",
    "silu_interval",
    "silu_prime_interval",
    "silu_second_interval",
    "swiglu_first_order_enclosure",
    "swiglu_affine_enclosure",
    "swiglu_interval",
    "verify_silu_stationary_bracket",
]

"""Certified SiLU derivatives and the exact mixed SwiGLU Taylor remainder.

For ``f(g, u) = SiLU(g) * u`` the Hessian is

``[[u SiLU''(g), SiLU'(g)], [SiLU'(g), 0]]``.

Consequently the multivariate Taylor factor ``1/2`` applies twice to the two
mixed Hessian entries: the exact mixed coefficient is one, not one half.  The
coordinate remainder used here is therefore

``0.5 sup|u SiLU''(g)| r_g^2 + sup|SiLU'(g)| r_g r_u``.

All endpoint arithmetic follows the outward binary64 contract in
``interval_arithmetic``.  Transcendental endpoint values are evaluated with
100-digit :mod:`decimal` arithmetic and then expanded to adjacent binary64
values.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from functools import lru_cache
from typing import Callable

import numpy as np

from .interval_arithmetic import (
    Interval,
    SoundnessError,
    as_float64,
    interval_add,
    interval_mul,
    interval_scale,
    interval_sub,
    require_finite,
    round_down,
    upper_add,
    upper_product,
)


DECIMAL_PRECISION = 100
MIXED_TAYLOR_COEFFICIENT = np.float64(1.0)
CURVATURE_TAYLOR_COEFFICIENT = np.float64(0.5)
SILU_STATIONARY_LO = np.float64(-1.2784645427610740)
SILU_STATIONARY_HI = np.float64(-1.2784645427610737)


def sigmoid_value(value: object) -> np.ndarray:
    x = as_float64(value)
    require_finite(x, what="sigmoid input")
    result = np.empty_like(x)
    nonnegative = x >= 0.0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-x[nonnegative]))
    exponent = np.exp(x[~nonnegative])
    result[~nonnegative] = exponent / (1.0 + exponent)
    return result


def silu_value(value: object) -> np.ndarray:
    x = as_float64(value)
    return x * sigmoid_value(x)


def silu_prime_value(value: object) -> np.ndarray:
    x = as_float64(value)
    s = sigmoid_value(x)
    return s * (1.0 + x * (1.0 - s))


def silu_second_value(value: object) -> np.ndarray:
    x = as_float64(value)
    s = sigmoid_value(x)
    return s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))


def _lower_float(value: Decimal) -> np.float64:
    result = np.float64(value)
    if Decimal.from_float(float(result)) > value:
        result = np.nextafter(result, -np.inf)
    return np.nextafter(result, -np.inf)


def _upper_float(value: Decimal) -> np.float64:
    result = np.float64(value)
    if Decimal.from_float(float(result)) < value:
        result = np.nextafter(result, np.inf)
    return np.nextafter(result, np.inf)


def _decimal_exp_enclosure(value: Decimal) -> tuple[Decimal, Decimal]:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        midpoint = value.exp()
        return midpoint.next_minus(context), midpoint.next_plus(context)


def _decimal_binary(
    operation: Callable[[Decimal, Decimal], Decimal],
    left: Decimal,
    right: Decimal,
    rounding: str,
) -> Decimal:
    with localcontext() as context:
        context.prec = DECIMAL_PRECISION
        context.rounding = rounding
        return operation(left, right)


@lru_cache(maxsize=16384)
def _sigmoid_scalar_enclosure(value: float) -> tuple[np.float64, np.float64]:
    if not np.isfinite(value):
        raise ValueError("sigmoid endpoint must be finite")
    x = Decimal.from_float(float(value))
    exp_lo, exp_hi = _decimal_exp_enclosure(-x)
    denominator_lo = _decimal_binary(lambda a, b: a + b, Decimal(1), exp_lo, ROUND_FLOOR)
    denominator_hi = _decimal_binary(lambda a, b: a + b, Decimal(1), exp_hi, ROUND_CEILING)
    sigmoid_lo = _decimal_binary(lambda a, b: a / b, Decimal(1), denominator_hi, ROUND_FLOOR)
    sigmoid_hi = _decimal_binary(lambda a, b: a / b, Decimal(1), denominator_lo, ROUND_CEILING)
    return _lower_float(sigmoid_lo), _upper_float(sigmoid_hi)


@lru_cache(maxsize=16384)
def _silu_scalar_enclosure(value: float) -> tuple[np.float64, np.float64]:
    if not np.isfinite(value):
        raise ValueError("SiLU endpoint must be finite")
    x = Decimal.from_float(float(value))
    sigmoid_lo_f, sigmoid_hi_f = _sigmoid_scalar_enclosure(float(value))
    sigmoid_lo = Decimal.from_float(float(sigmoid_lo_f))
    sigmoid_hi = Decimal.from_float(float(sigmoid_hi_f))
    if x >= 0:
        lower = _decimal_binary(lambda a, b: a * b, x, sigmoid_lo, ROUND_FLOOR)
        upper = _decimal_binary(lambda a, b: a * b, x, sigmoid_hi, ROUND_CEILING)
    else:
        lower = _decimal_binary(lambda a, b: a * b, x, sigmoid_hi, ROUND_FLOOR)
        upper = _decimal_binary(lambda a, b: a * b, x, sigmoid_lo, ROUND_CEILING)
    return _lower_float(lower), _upper_float(upper)


def _endpoint_bounds(
    values: np.ndarray, evaluator: Callable[[float], tuple[np.float64, np.float64]]
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.empty(values.shape, dtype=np.float64)
    upper = np.empty(values.shape, dtype=np.float64)
    for index in np.ndindex(values.shape):
        lower[index], upper[index] = evaluator(float(values[index]))
    return lower, upper


def sigmoid_interval(value: Interval) -> Interval:
    require_finite(value.lower, value.upper, what="sigmoid interval")
    lower, _ = _endpoint_bounds(value.lower, _sigmoid_scalar_enclosure)
    _, upper = _endpoint_bounds(value.upper, _sigmoid_scalar_enclosure)
    return Interval(lower, upper)


def verify_silu_stationary_bracket() -> bool:
    def sign_term(value: np.float64) -> Decimal:
        x = Decimal.from_float(float(value))
        with localcontext() as context:
            context.prec = DECIMAL_PRECISION
            return Decimal(1) + x / (Decimal(1) + x.exp())

    return bool(
        sign_term(SILU_STATIONARY_LO) < 0
        and sign_term(SILU_STATIONARY_HI) > 0
    )


def silu_interval(value: Interval) -> Interval:
    """Endpoint/stationary enclosure, including SiLU's negative minimum."""

    require_finite(value.lower, value.upper, what="SiLU interval")
    low_lower, low_upper = _endpoint_bounds(value.lower, _silu_scalar_enclosure)
    high_lower, high_upper = _endpoint_bounds(value.upper, _silu_scalar_enclosure)
    lower = np.minimum(low_lower, high_lower)
    upper = np.maximum(low_upper, high_upper)
    overlaps = (value.lower <= SILU_STATIONARY_HI) & (
        value.upper >= SILU_STATIONARY_LO
    )
    stationary_lower = round_down(SILU_STATIONARY_LO + np.float64(1.0))
    lower = np.where(overlaps, np.minimum(lower, stationary_lower), lower)
    return Interval(lower, upper)


def _prime_expression(domain: Interval) -> Interval:
    sigmoid = sigmoid_interval(domain)
    one_minus = interval_sub(Interval.point(1.0), sigmoid)
    bracket = interval_add(
        Interval.point(1.0), interval_mul(domain, one_minus)
    )
    return interval_mul(sigmoid, bracket)


def _second_expression(domain: Interval) -> Interval:
    sigmoid = sigmoid_interval(domain)
    one_minus = interval_sub(Interval.point(1.0), sigmoid)
    slope = interval_mul(sigmoid, one_minus)
    one_minus_twice = interval_sub(
        Interval.point(1.0), interval_scale(sigmoid, 2.0)
    )
    bracket = interval_add(
        Interval.point(2.0), interval_mul(domain, one_minus_twice)
    )
    return interval_mul(slope, bracket)


def _subdivided_interval(
    domain: Interval,
    expression: Callable[[Interval], Interval],
    subdivisions: int,
) -> Interval:
    if subdivisions < 1:
        raise ValueError("derivative subdivisions must be positive")
    require_finite(domain.lower, domain.upper, what="derivative domain")
    lower = np.empty(domain.shape, dtype=np.float64)
    upper = np.empty(domain.shape, dtype=np.float64)
    for index in np.ndindex(domain.shape):
        lo = float(domain.lower[index])
        hi = float(domain.upper[index])
        edges = np.asarray([lo, hi]) if lo == hi else np.linspace(lo, hi, subdivisions + 1)
        piece_lowers: list[float] = []
        piece_uppers: list[float] = []
        if lo == hi:
            pieces = [(lo, hi)]
        else:
            edges[0], edges[-1] = lo, hi
            pieces = zip(edges[:-1], edges[1:], strict=True)
        for piece_lo, piece_hi in pieces:
            enclosed = expression(Interval(piece_lo, piece_hi))
            piece_lowers.append(float(enclosed.lower))
            piece_uppers.append(float(enclosed.upper))
        lower[index] = min(piece_lowers)
        upper[index] = max(piece_uppers)
    return Interval(lower, upper)


def silu_prime_interval(domain: Interval, *, subdivisions: int = 32) -> Interval:
    return _subdivided_interval(domain, _prime_expression, subdivisions)


def silu_second_interval(domain: Interval, *, subdivisions: int = 32) -> Interval:
    return _subdivided_interval(domain, _second_expression, subdivisions)


@dataclass(frozen=True)
class SwiGLURemainder:
    gate_domain: Interval
    up_domain: Interval
    silu_prime: Interval
    silu_second: Interval
    mixed_coefficient: float
    curvature_coefficient: float
    mixed_radius: np.ndarray
    curvature_radius: np.ndarray
    total_radius: np.ndarray


def swiglu_remainder_bound(
    gate_center: object,
    up_center: object,
    gate_radius: object,
    up_radius: object,
    *,
    derivative_subdivisions: int = 32,
) -> SwiGLURemainder:
    """Bound the unresolved nonlinear part around a signed center."""

    gc, uc, rg, ru = np.broadcast_arrays(
        as_float64(gate_center),
        as_float64(up_center),
        as_float64(gate_radius),
        as_float64(up_radius),
    )
    require_finite(gc, uc, rg, ru, what="SwiGLU remainder input")
    if np.any(rg < 0.0) or np.any(ru < 0.0):
        raise ValueError("SwiGLU uncertainty radii must be nonnegative")
    gate_domain = Interval.from_center_radius(gc, rg)
    up_domain = Interval.from_center_radius(uc, ru)
    first = silu_prime_interval(gate_domain, subdivisions=derivative_subdivisions)
    second = silu_second_interval(gate_domain, subdivisions=derivative_subdivisions)
    mixed = upper_product(
        MIXED_TAYLOR_COEFFICIENT, first.max_abs(), rg, ru
    )
    curvature = upper_product(
        CURVATURE_TAYLOR_COEFFICIENT,
        second.max_abs(),
        up_domain.max_abs(),
        rg,
        rg,
    )
    total = upper_add(mixed, curvature)
    if np.any(total < mixed) or np.any(total < curvature):
        raise SoundnessError("SwiGLU remainder total underflowed a component")
    return SwiGLURemainder(
        gate_domain=gate_domain,
        up_domain=up_domain,
        silu_prime=first,
        silu_second=second,
        mixed_coefficient=float(MIXED_TAYLOR_COEFFICIENT),
        curvature_coefficient=float(CURVATURE_TAYLOR_COEFFICIENT),
        mixed_radius=mixed,
        curvature_radius=curvature,
        total_radius=total,
    )


__all__ = [
    "CURVATURE_TAYLOR_COEFFICIENT",
    "MIXED_TAYLOR_COEFFICIENT",
    "SILU_STATIONARY_HI",
    "SILU_STATIONARY_LO",
    "SwiGLURemainder",
    "sigmoid_interval",
    "sigmoid_value",
    "silu_interval",
    "silu_prime_interval",
    "silu_prime_value",
    "silu_second_interval",
    "silu_second_value",
    "silu_value",
    "swiglu_remainder_bound",
    "verify_silu_stationary_bracket",
]

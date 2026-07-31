"""Exact-dyadic and endpoint-complete signed dual-row fallbacks.

This module is intentionally slow and proof oriented.  Stored binary64 source
values are treated as exact dyadic rationals, coefficient construction uses
Python integers as a superaccumulator, and dot products are reduced exactly
before verified adjacent binary64 endpoints are selected.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from typing import Iterable

import numpy as np

from dual_reference import (
    Dyadic,
    IntervalVector,
    exact_dyadic_direct_coefficient,
)


def _as_fraction(value: Fraction | int | float | np.floating) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError("exact fallback requires finite inputs")
    return Fraction.from_float(converted)


def _canonical_dyadic(numerator: int, exponent: int) -> Dyadic:
    value = int(numerator)
    power = int(exponent)
    if value == 0:
        return Dyadic(0, 0)
    while value % 2 == 0:
        value //= 2
        power += 1
    return Dyadic(value, power)


def dyadic_from_fraction(value: Fraction) -> Dyadic:
    """Convert a rational with power-of-two denominator to canonical dyadic."""

    exact = Fraction(value)
    denominator = exact.denominator
    if denominator & (denominator - 1):
        raise ValueError("value is not dyadic")
    exponent = -(denominator.bit_length() - 1)
    return _canonical_dyadic(exact.numerator, exponent)


def dyadic_from_binary64(value: float | np.floating) -> Dyadic:
    return dyadic_from_fraction(_as_fraction(value))


def _add_dyadic_terms(terms: Iterable[tuple[int, int]]) -> Dyadic:
    numerator = 0
    exponent = 0
    for term_numerator, term_exponent in terms:
        term_numerator = int(term_numerator)
        term_exponent = int(term_exponent)
        if term_numerator == 0:
            continue
        if numerator == 0:
            numerator = term_numerator
            exponent = term_exponent
        elif term_exponent < exponent:
            numerator = (
                numerator << (exponent - term_exponent)
            ) + term_numerator
            exponent = term_exponent
        else:
            numerator += term_numerator << (term_exponent - exponent)
    return _canonical_dyadic(numerator, exponent)


@dataclass(frozen=True)
class Binary64Endpoints:
    """Adjacent or equal binary64 endpoints containing an exact rational."""

    lower: float
    upper: float
    method: str = "exact_fraction_verified_adjacent_binary64"

    def __post_init__(self) -> None:
        lower = float(self.lower)
        upper = float(self.upper)
        if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
            raise ValueError("binary64 endpoints must be finite and ordered")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def exact(self) -> bool:
        return self.lower == self.upper

    def contains_fraction(self, value: Fraction) -> bool:
        exact = Fraction(value)
        return (
            Fraction.from_float(self.lower)
            <= exact
            <= Fraction.from_float(self.upper)
        )


def fraction_to_binary64_endpoints(value: Fraction) -> Binary64Endpoints:
    """Find and verify enclosing binary64 neighbours using exact comparisons."""

    exact = Fraction(value)
    try:
        candidate = float(exact)
    except OverflowError as error:
        raise OverflowError("exact value exceeds finite binary64 fallback") from error
    if not math.isfinite(candidate):
        raise OverflowError("exact value exceeds finite binary64 fallback")
    candidate_exact = Fraction.from_float(candidate)
    if candidate_exact == exact:
        return Binary64Endpoints(candidate, candidate)

    if candidate_exact < exact:
        lower = candidate
        upper = float(np.nextafter(candidate, np.inf))
        for _ in range(4):
            if not math.isfinite(upper):
                raise OverflowError("upper fallback endpoint is not finite")
            if Fraction.from_float(upper) >= exact:
                result = Binary64Endpoints(lower, upper)
                if not result.contains_fraction(exact):
                    raise AssertionError("verified upper endpoint lost exact value")
                return result
            lower = upper
            upper = float(np.nextafter(upper, np.inf))
    else:
        upper = candidate
        lower = float(np.nextafter(candidate, -np.inf))
        for _ in range(4):
            if not math.isfinite(lower):
                raise OverflowError("lower fallback endpoint is not finite")
            if Fraction.from_float(lower) <= exact:
                result = Binary64Endpoints(lower, upper)
                if not result.contains_fraction(exact):
                    raise AssertionError("verified lower endpoint lost exact value")
                return result
            upper = lower
            lower = float(np.nextafter(lower, -np.inf))
    raise ArithmeticError("binary64 conversion was not within four adjacent values")


@dataclass(frozen=True)
class ExactDyadicRow:
    """One signed dual row stored as canonical exact dyadic coefficients."""

    numerators: tuple[int, ...]
    exponents: tuple[int, ...]
    construction_method: str
    representation: str = "canonical_exact_dyadic_row_v1"

    def __post_init__(self) -> None:
        numerators = tuple(int(value) for value in self.numerators)
        exponents = tuple(int(value) for value in self.exponents)
        if not numerators or len(numerators) != len(exponents):
            raise ValueError("dyadic numerator/exponent counts differ or are empty")
        canonical = tuple(
            _canonical_dyadic(numerator, exponent)
            for numerator, exponent in zip(numerators, exponents, strict=True)
        )
        if any(
            item.numerator != numerator or item.exponent != exponent
            for item, numerator, exponent in zip(
                canonical, numerators, exponents, strict=True
            )
        ):
            raise ValueError("dyadic row coefficients must be canonical")
        if not str(self.construction_method):
            raise ValueError("construction_method must be explicit")
        object.__setattr__(self, "numerators", numerators)
        object.__setattr__(self, "exponents", exponents)
        object.__setattr__(
            self, "construction_method", str(self.construction_method)
        )

    @classmethod
    def from_binary64(
        cls,
        values: np.ndarray,
        *,
        construction_method: str = "exact_stored_binary64_values",
    ) -> "ExactDyadicRow":
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1 or not np.all(np.isfinite(array)) or array.size == 0:
            raise ValueError("values must be one finite nonempty vector")
        coefficients = tuple(dyadic_from_binary64(value) for value in array)
        return cls(
            tuple(value.numerator for value in coefficients),
            tuple(value.exponent for value in coefficients),
            construction_method,
        )

    @property
    def dimension(self) -> int:
        return len(self.numerators)

    def coefficient(self, index: int) -> Dyadic:
        return Dyadic(self.numerators[index], self.exponents[index])

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.representation.encode("utf-8") + b"\0")
        digest.update(self.construction_method.encode("utf-8") + b"\0")
        for numerator, exponent in zip(
            self.numerators, self.exponents, strict=True
        ):
            digest.update(f"{numerator}:{exponent}\0".encode("ascii"))
        return digest.hexdigest()

    def to_endpoint_row(self) -> "EndpointDualRow":
        lower: list[float] = []
        upper: list[float] = []
        for index in range(self.dimension):
            endpoints = fraction_to_binary64_endpoints(
                self.coefficient(index).as_fraction()
            )
            lower.append(endpoints.lower)
            upper.append(endpoints.upper)
        return EndpointDualRow(
            np.asarray(lower, dtype=np.float64),
            np.asarray(upper, dtype=np.float64),
            source_sha256=self.sha256,
            construction_method="exact_dyadic_to_binary64_endpoints",
        )


def build_exact_direct_pair_row(
    residual: np.ndarray,
    candidate_folded_row: np.ndarray,
    competitor_folded_row: np.ndarray,
) -> ExactDyadicRow:
    """Construct ``R.T @ (g_d - g_j)`` by integer superaccumulation."""

    matrix = np.asarray(residual, dtype=np.float64)
    candidate = np.asarray(candidate_folded_row, dtype=np.float64)
    competitor = np.asarray(competitor_folded_row, dtype=np.float64)
    if (
        matrix.ndim != 2
        or candidate.shape != (matrix.shape[0],)
        or competitor.shape != candidate.shape
        or matrix.shape[1] <= 0
        or not np.all(np.isfinite(matrix))
        or not np.all(np.isfinite(candidate))
        or not np.all(np.isfinite(competitor))
    ):
        raise ValueError("exact direct-pair inputs have invalid geometry")
    coefficients = tuple(
        _canonical_dyadic(
            item.numerator,
            item.exponent,
        )
        for item in (
            exact_dyadic_direct_coefficient(
                matrix[:, coordinate], candidate, competitor
            )
            for coordinate in range(matrix.shape[1])
        )
    )
    return ExactDyadicRow(
        tuple(item.numerator for item in coefficients),
        tuple(item.exponent for item in coefficients),
        "python_integer_superaccumulator_direct_pair",
    )


@dataclass(frozen=True)
class EndpointDualRow:
    """Componentwise binary64 endpoints known to contain a signed dual row."""

    lower: np.ndarray
    upper: np.ndarray
    source_sha256: str
    construction_method: str
    representation: str = "binary64_endpoint_dual_row_v1"

    def __post_init__(self) -> None:
        lower = np.asarray(self.lower, dtype=np.float64)
        upper = np.asarray(self.upper, dtype=np.float64)
        if (
            lower.ndim != 1
            or lower.size == 0
            or upper.shape != lower.shape
            or not np.all(np.isfinite(lower))
            or not np.all(np.isfinite(upper))
            or np.any(lower > upper)
        ):
            raise ValueError("endpoint row must have finite ordered vectors")
        if len(str(self.source_sha256)) != 64:
            raise ValueError("source_sha256 must be a SHA-256 digest")
        if not str(self.construction_method):
            raise ValueError("construction_method must be explicit")
        lower_copy = np.array(lower, copy=True, order="C")
        upper_copy = np.array(upper, copy=True, order="C")
        lower_copy.flags.writeable = False
        upper_copy.flags.writeable = False
        object.__setattr__(self, "lower", lower_copy)
        object.__setattr__(self, "upper", upper_copy)
        object.__setattr__(self, "source_sha256", str(self.source_sha256))
        object.__setattr__(
            self, "construction_method", str(self.construction_method)
        )

    @classmethod
    def from_interval(
        cls,
        value: IntervalVector,
        *,
        source_sha256: str,
    ) -> "EndpointDualRow":
        lower = np.asarray(value.lower, dtype=np.float64)
        upper = np.asarray(value.upper, dtype=np.float64)
        return cls(
            lower,
            upper,
            source_sha256=source_sha256,
            construction_method=f"interval_endpoints:{value.method}",
        )

    @property
    def dimension(self) -> int:
        return int(self.lower.size)

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.representation.encode("utf-8") + b"\0")
        digest.update(self.source_sha256.encode("ascii") + b"\0")
        digest.update(self.construction_method.encode("utf-8") + b"\0")
        digest.update(
            memoryview(np.ascontiguousarray(self.lower.astype("<f8", copy=False))).cast(
                "B"
            )
        )
        digest.update(
            memoryview(np.ascontiguousarray(self.upper.astype("<f8", copy=False))).cast(
                "B"
            )
        )
        return digest.hexdigest()


@dataclass(frozen=True)
class ExactDotResult:
    """Exact dyadic dot plus its verified binary64 endpoints."""

    exact: Dyadic
    endpoints: Binary64Endpoints
    terms: int
    accumulator_type: str = "python_integer_superaccumulator"

    def __post_init__(self) -> None:
        if int(self.terms) <= 0:
            raise ValueError("exact dot must contain at least one term")
        if not self.endpoints.contains_fraction(self.exact.as_fraction()):
            raise ValueError("dot endpoints do not contain exact dyadic result")
        object.__setattr__(self, "terms", int(self.terms))


def exact_dyadic_dot(
    row: ExactDyadicRow,
    activation: np.ndarray,
) -> ExactDotResult:
    """Accumulate a signed dual-row dot exactly against binary64 activation."""

    vector = np.asarray(activation, dtype=np.float64)
    if (
        vector.shape != (row.dimension,)
        or not np.all(np.isfinite(vector))
    ):
        raise ValueError("activation and exact row dimensions differ")
    terms: list[tuple[int, int]] = []
    for index, activation_value in enumerate(vector):
        x = dyadic_from_binary64(activation_value)
        terms.append(
            (
                row.numerators[index] * x.numerator,
                row.exponents[index] + x.exponent,
            )
        )
    exact = _add_dyadic_terms(terms)
    endpoints = fraction_to_binary64_endpoints(exact.as_fraction())
    return ExactDotResult(exact, endpoints, row.dimension)


@dataclass(frozen=True)
class DirectedDotResult:
    """Directed binary64 enclosure for every row inside endpoint metadata."""

    lower: float
    upper: float
    terms: int
    accumulator_type: str = "exact_fraction_then_directed_binary64"

    def __post_init__(self) -> None:
        lower = float(self.lower)
        upper = float(self.upper)
        if (
            not math.isfinite(lower)
            or not math.isfinite(upper)
            or lower > upper
            or int(self.terms) <= 0
        ):
            raise ValueError("directed dot result is invalid")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "terms", int(self.terms))

    def contains_fraction(self, value: Fraction) -> bool:
        exact = Fraction(value)
        return (
            Fraction.from_float(self.lower)
            <= exact
            <= Fraction.from_float(self.upper)
        )


def directed_endpoint_dot(
    row: EndpointDualRow,
    activation: np.ndarray,
) -> DirectedDotResult:
    """Enclose the dot for every coefficient vector inside ``row``."""

    vector = np.asarray(activation, dtype=np.float64)
    if (
        vector.shape != (row.dimension,)
        or not np.all(np.isfinite(vector))
    ):
        raise ValueError("activation and endpoint row dimensions differ")
    lower = Fraction(0)
    upper = Fraction(0)
    for coefficient_lower, coefficient_upper, activation_value in zip(
        row.lower, row.upper, vector, strict=True
    ):
        x = Fraction.from_float(float(activation_value))
        low = Fraction.from_float(float(coefficient_lower))
        high = Fraction.from_float(float(coefficient_upper))
        if x >= 0:
            lower += low * x
            upper += high * x
        else:
            lower += high * x
            upper += low * x
    lower_endpoint = fraction_to_binary64_endpoints(lower).lower
    upper_endpoint = fraction_to_binary64_endpoints(upper).upper
    return DirectedDotResult(lower_endpoint, upper_endpoint, row.dimension)


__all__ = [
    "Binary64Endpoints",
    "DirectedDotResult",
    "EndpointDualRow",
    "ExactDotResult",
    "ExactDyadicRow",
    "build_exact_direct_pair_row",
    "directed_endpoint_dot",
    "dyadic_from_binary64",
    "dyadic_from_fraction",
    "exact_dyadic_dot",
    "fraction_to_binary64_endpoints",
]

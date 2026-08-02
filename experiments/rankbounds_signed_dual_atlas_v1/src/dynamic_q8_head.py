"""Synthetic, exact-arithmetic foundations for dynamic-Q8 head analysis.

This module does **not** model or certify the pinned llama.cpp operation order.
It defines an explicit scalar reference contract useful for studying common
positive-scale invariance, binary16 scale thresholds, finite code ambiguity,
saturation, maximum ties, and the lowest-token-ID argmax rule.  Backend-specific
F32/SIMD/FTZ behavior must be enclosed separately before any Grade-C claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Mapping, Sequence

import numpy as np


FP16_MAX_FINITE_BITS = 0x7BFF
FP16_POSITIVE_INFINITY_BITS = 0x7C00
FP16_OVERFLOW_THRESHOLD = Fraction(65520, 1)


def _fraction(value: Fraction | int | float | np.floating) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError("exact arithmetic input must be finite")
    return Fraction.from_float(converted)


@dataclass(frozen=True)
class RationalInterval:
    """Closed exact-rational interval."""

    lower: Fraction
    upper: Fraction

    def __post_init__(self) -> None:
        lower = _fraction(self.lower)
        upper = _fraction(self.upper)
        if lower > upper:
            raise ValueError("rational interval endpoints are reversed")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @classmethod
    def exact(
        cls, value: Fraction | int | float | np.floating
    ) -> "RationalInterval":
        exact = _fraction(value)
        return cls(exact, exact)

    @property
    def singleton(self) -> bool:
        return self.lower == self.upper

    def contains(self, value: Fraction | int | float | np.floating) -> bool:
        exact = _fraction(value)
        return self.lower <= exact <= self.upper

    def absolute_bounds(self) -> "RationalInterval":
        upper = max(abs(self.lower), abs(self.upper))
        if self.lower <= 0 <= self.upper:
            lower = Fraction(0)
        else:
            lower = min(abs(self.lower), abs(self.upper))
        return RationalInterval(lower, upper)


def fp16_bits_to_fraction(bits: int) -> Fraction:
    """Decode one finite IEEE-754 binary16 bit pattern exactly."""

    value = int(bits)
    if not 0 <= value <= 0xFFFF:
        raise ValueError("binary16 bits are outside uint16")
    sign = -1 if value & 0x8000 else 1
    exponent_field = (value >> 10) & 0x1F
    fraction_field = value & 0x03FF
    if exponent_field == 0x1F:
        raise ValueError("infinity and NaN have no finite Fraction value")
    if exponent_field == 0:
        result = Fraction(fraction_field, 1 << 24)
    else:
        significand = 1024 + fraction_field
        exponent = exponent_field - 25
        if exponent >= 0:
            result = Fraction(significand << exponent, 1)
        else:
            result = Fraction(significand, 1 << (-exponent))
    return sign * result


def fp16_bits_to_float(bits: int) -> float:
    value = np.asarray([int(bits)], dtype=np.uint16).view(np.float16)[0]
    return float(value)


def round_fraction_to_fp16_bits(
    value: Fraction | int | float | np.floating,
) -> int:
    """Round a nonnegative exact value to binary16, ties to even."""

    exact = _fraction(value)
    if exact < 0:
        raise ValueError("dynamic-Q8 scale must be nonnegative")
    if exact == 0:
        return 0
    # The exact midpoint between 65504 and the hypothetical next magnitude
    # 65536 rounds to the even infinity encoding.
    if exact >= FP16_OVERFLOW_THRESHOLD:
        return FP16_POSITIVE_INFINITY_BITS

    low = 0
    high = FP16_MAX_FINITE_BITS
    floor_bits = 0
    while low <= high:
        middle = (low + high) // 2
        middle_value = fp16_bits_to_fraction(middle)
        if middle_value <= exact:
            floor_bits = middle
            low = middle + 1
        else:
            high = middle - 1
    floor_value = fp16_bits_to_fraction(floor_bits)
    if floor_value == exact or floor_bits == FP16_MAX_FINITE_BITS:
        return floor_bits
    ceiling_bits = floor_bits + 1
    ceiling_value = fp16_bits_to_fraction(ceiling_bits)
    lower_distance = exact - floor_value
    upper_distance = ceiling_value - exact
    if lower_distance < upper_distance:
        return floor_bits
    if upper_distance < lower_distance:
        return ceiling_bits
    # Consecutive encodings alternate the least-significant significand bit.
    return floor_bits if floor_bits % 2 == 0 else ceiling_bits


@dataclass(frozen=True)
class FP16ScaleSet:
    """All binary16 scale results for a closed exact amax interval."""

    amax: RationalInterval
    divisor: int
    bits: tuple[int, ...]

    def __post_init__(self) -> None:
        divisor = int(self.divisor)
        bits = tuple(int(value) for value in self.bits)
        if divisor <= 0 or not bits:
            raise ValueError("scale divisor and outcome set must be nonempty")
        if (
            any(not 0 <= value <= FP16_POSITIVE_INFINITY_BITS for value in bits)
            or tuple(range(bits[0], bits[-1] + 1)) != bits
        ):
            raise ValueError("binary16 scale outcomes must be contiguous")
        object.__setattr__(self, "divisor", divisor)
        object.__setattr__(self, "bits", bits)

    @property
    def ambiguous(self) -> bool:
        return len(self.bits) > 1

    @property
    def contains_zero(self) -> bool:
        return 0 in self.bits

    @property
    def contains_infinity(self) -> bool:
        return FP16_POSITIVE_INFINITY_BITS in self.bits

    @property
    def finite_values(self) -> tuple[Fraction, ...]:
        return tuple(
            fp16_bits_to_fraction(value)
            for value in self.bits
            if value != FP16_POSITIVE_INFINITY_BITS
        )


def possible_fp16_scale_values(
    amax_lower: Fraction | int | float | np.floating,
    amax_upper: Fraction | int | float | np.floating,
    *,
    divisor: int = 127,
) -> FP16ScaleSet:
    """Enumerate every round-to-nearest-even scale for an amax interval."""

    amax = RationalInterval(_fraction(amax_lower), _fraction(amax_upper))
    if amax.lower < 0:
        raise ValueError("amax interval must be nonnegative")
    scale_divisor = int(divisor)
    if scale_divisor <= 0:
        raise ValueError("scale divisor must be positive")
    first = round_fraction_to_fp16_bits(amax.lower / scale_divisor)
    last = round_fraction_to_fp16_bits(amax.upper / scale_divisor)
    return FP16ScaleSet(
        amax,
        scale_divisor,
        tuple(range(first, last + 1)),
    )


@dataclass(frozen=True)
class ScaleInvarianceAudit:
    """Exact proof record for cancellation of one common positive scale."""

    denominator: Fraction
    original_amax: Fraction
    scaled_amax: Fraction
    original_ratios: tuple[Fraction, ...]
    scaled_ratios: tuple[Fraction, ...]
    original_amax_indices: tuple[int, ...]
    scaled_amax_indices: tuple[int, ...]
    invariant: bool

    def __post_init__(self) -> None:
        if self.denominator <= 0:
            raise ValueError("common denominator must be positive")
        if bool(self.invariant) != (
            self.original_ratios == self.scaled_ratios
            and self.original_amax_indices == self.scaled_amax_indices
        ):
            raise ValueError("invariance flag disagrees with exact record")


def common_positive_scale_invariance(
    values: Sequence[Fraction | int | float | np.floating],
    denominator: Fraction | int | float | np.floating,
) -> ScaleInvarianceAudit:
    """Verify ``(t/s)/amax(t/s) == t/amax(t)`` with exact rationals."""

    original = tuple(_fraction(value) for value in values)
    if not original:
        raise ValueError("scale-invariance audit requires a nonempty block")
    scale = _fraction(denominator)
    if scale <= 0:
        raise ValueError("common denominator must be strictly positive")
    scaled = tuple(value / scale for value in original)
    original_amax = max(abs(value) for value in original)
    scaled_amax = max(abs(value) for value in scaled)
    if original_amax == 0:
        original_ratios = tuple(Fraction(0) for _ in original)
        scaled_ratios = tuple(Fraction(0) for _ in scaled)
    else:
        original_ratios = tuple(value / original_amax for value in original)
        scaled_ratios = tuple(value / scaled_amax for value in scaled)
    original_indices = tuple(
        index
        for index, value in enumerate(original)
        if abs(value) == original_amax
    )
    scaled_indices = tuple(
        index
        for index, value in enumerate(scaled)
        if abs(value) == scaled_amax
    )
    invariant = (
        original_ratios == scaled_ratios
        and original_indices == scaled_indices
    )
    return ScaleInvarianceAudit(
        scale,
        original_amax,
        scaled_amax,
        original_ratios,
        scaled_ratios,
        original_indices,
        scaled_indices,
        invariant,
    )


def round_fraction_to_integer(value: Fraction, *, mode: str) -> int:
    """Exact scalar integer rounding for the declared synthetic contract."""

    exact = Fraction(value)
    if mode == "half_away_from_zero":
        if exact < 0:
            return -round_fraction_to_integer(-exact, mode=mode)
        quotient, remainder = divmod(exact.numerator, exact.denominator)
        return quotient + int(2 * remainder >= exact.denominator)
    if mode != "nearest_even":
        raise ValueError("unsupported integer rounding mode")
    floor = exact.numerator // exact.denominator
    remainder = exact.numerator - floor * exact.denominator
    doubled = 2 * remainder
    if doubled < exact.denominator:
        return floor
    if doubled > exact.denominator:
        return floor + 1
    return floor if floor % 2 == 0 else floor + 1


@dataclass(frozen=True)
class SyntheticQ8Contract:
    """Declared scalar study contract; explicitly not the pinned backend."""

    divisor: int = 127
    code_min: int = -127
    code_max: int = 127
    integer_rounding: str = "nearest_even"
    zero_scale_policy: str = "zero_code"
    scale_storage: str = "binary16_nearest_even"
    evidence_scope: str = "synthetic_non_backend_contract"

    def __post_init__(self) -> None:
        if int(self.divisor) <= 0:
            raise ValueError("divisor must be positive")
        if int(self.code_min) >= 0 or int(self.code_max) <= 0:
            raise ValueError("signed code range must straddle zero")
        if self.integer_rounding not in {
            "nearest_even",
            "half_away_from_zero",
        }:
            raise ValueError("unsupported integer rounding contract")
        if self.zero_scale_policy != "zero_code":
            raise ValueError("only fail-closed zero-code study policy is implemented")
        object.__setattr__(self, "divisor", int(self.divisor))
        object.__setattr__(self, "code_min", int(self.code_min))
        object.__setattr__(self, "code_max", int(self.code_max))


@dataclass(frozen=True)
class QuantizedInteger:
    code: int
    rounded_before_clamp: int
    saturated: bool
    degenerate_scale: bool

    def __post_init__(self) -> None:
        if bool(self.saturated) != (
            int(self.code) != int(self.rounded_before_clamp)
        ):
            raise ValueError("saturation flag disagrees with code")


def quantize_fraction_with_scale(
    value: Fraction | int | float | np.floating,
    scale_bits: int,
    *,
    contract: SyntheticQ8Contract = SyntheticQ8Contract(),
) -> QuantizedInteger:
    """Quantize one exact value using one declared stored binary16 scale."""

    exact = _fraction(value)
    bits = int(scale_bits)
    if bits == 0 or bits == FP16_POSITIVE_INFINITY_BITS:
        return QuantizedInteger(0, 0, False, True)
    scale = fp16_bits_to_fraction(bits)
    if scale <= 0:
        raise ValueError("dynamic-Q8 scale must be positive")
    rounded = round_fraction_to_integer(
        exact / scale, mode=contract.integer_rounding
    )
    code = min(contract.code_max, max(contract.code_min, rounded))
    return QuantizedInteger(code, rounded, code != rounded, False)


@dataclass(frozen=True)
class CodeSetResult:
    """Finite union of all codes under value and stored-scale uncertainty."""

    codes: tuple[int, ...]
    scale_bits: tuple[int, ...]
    saturated_possible: bool
    degenerate_scale_possible: bool

    def __post_init__(self) -> None:
        codes = tuple(int(value) for value in self.codes)
        bits = tuple(int(value) for value in self.scale_bits)
        if not codes or tuple(sorted(set(codes))) != codes or not bits:
            raise ValueError("code and scale outcome sets must be nonempty")
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "scale_bits", bits)

    @property
    def stable(self) -> bool:
        return len(self.codes) == 1


def possible_quantized_codes(
    value: RationalInterval,
    scales: FP16ScaleSet,
    *,
    contract: SyntheticQ8Contract = SyntheticQ8Contract(),
) -> CodeSetResult:
    """Conservatively enumerate a finite code set for one coordinate."""

    codes: set[int] = set()
    saturated = False
    degenerate = False
    for bits in scales.bits:
        if bits in {0, FP16_POSITIVE_INFINITY_BITS}:
            codes.add(0)
            degenerate = True
            continue
        scale = fp16_bits_to_fraction(bits)
        rounded_lower = round_fraction_to_integer(
            value.lower / scale, mode=contract.integer_rounding
        )
        rounded_upper = round_fraction_to_integer(
            value.upper / scale, mode=contract.integer_rounding
        )
        if rounded_lower > rounded_upper:
            raise AssertionError("integer rounding lost monotonicity")
        saturated = saturated or (
            rounded_lower < contract.code_min
            or rounded_upper > contract.code_max
        )
        clamped_lower = min(
            contract.code_max, max(contract.code_min, rounded_lower)
        )
        clamped_upper = min(
            contract.code_max, max(contract.code_min, rounded_upper)
        )
        codes.update(range(clamped_lower, clamped_upper + 1))
    return CodeSetResult(
        tuple(sorted(codes)),
        scales.bits,
        saturated,
        degenerate,
    )


def amax_interval(
    coordinates: Sequence[RationalInterval],
) -> RationalInterval:
    if not coordinates:
        raise ValueError("amax requires a nonempty block")
    absolute = tuple(value.absolute_bounds() for value in coordinates)
    return RationalInterval(
        max(value.lower for value in absolute),
        max(value.upper for value in absolute),
    )


def possible_amax_indices(
    coordinates: Sequence[RationalInterval],
) -> tuple[int, ...]:
    """Return a conservative set of coordinates that may attain amax."""

    if not coordinates:
        raise ValueError("amax selection requires a nonempty block")
    absolute = tuple(value.absolute_bounds() for value in coordinates)
    unavoidable_floor = max(value.lower for value in absolute)
    return tuple(
        index
        for index, value in enumerate(absolute)
        if value.upper >= unavoidable_floor
    )


def select_exact_amax_index(
    values: Sequence[Fraction | int | float | np.floating],
) -> int:
    """Synthetic lowest-coordinate-index maximum-absolute-value tie rule."""

    exact = tuple(_fraction(value) for value in values)
    if not exact:
        raise ValueError("amax selection requires a nonempty block")
    maximum = max(abs(value) for value in exact)
    return next(
        index for index, value in enumerate(exact) if abs(value) == maximum
    )


@dataclass(frozen=True)
class DynamicQ8BlockAnalysis:
    """Conservative synthetic result for one interval-valued Q8 block."""

    amax: RationalInterval
    possible_amax_indices: tuple[int, ...]
    scales: FP16ScaleSet
    coordinate_codes: tuple[CodeSetResult, ...]
    evidence_scope: str = "synthetic_non_backend_contract"

    @property
    def stable_coordinate_count(self) -> int:
        return sum(result.stable for result in self.coordinate_codes)

    @property
    def ambiguous_coordinate_count(self) -> int:
        return len(self.coordinate_codes) - self.stable_coordinate_count


def analyze_dynamic_q8_block(
    coordinates: Sequence[RationalInterval],
    *,
    contract: SyntheticQ8Contract = SyntheticQ8Contract(),
) -> DynamicQ8BlockAnalysis:
    """Analyze a block while conservatively ignoring value/amax correlation."""

    values = tuple(coordinates)
    if not values:
        raise ValueError("dynamic-Q8 analysis requires a nonempty block")
    maximum = amax_interval(values)
    scales = possible_fp16_scale_values(
        maximum.lower,
        maximum.upper,
        divisor=contract.divisor,
    )
    codes = tuple(
        possible_quantized_codes(value, scales, contract=contract)
        for value in values
    )
    return DynamicQ8BlockAnalysis(
        maximum,
        possible_amax_indices(values),
        scales,
        codes,
    )


def lowest_token_id_argmax(
    scores: Mapping[int, Fraction | int | float | np.floating],
) -> int:
    """Exact argmax with the smallest token ID winning an exact tie."""

    if not scores:
        raise ValueError("argmax requires at least one token")
    exact = {int(token): _fraction(score) for token, score in scores.items()}
    maximum = max(exact.values())
    return min(token for token, score in exact.items() if score == maximum)


def certify_lowest_token_id_winner(
    candidate: int,
    score_intervals: Mapping[int, RationalInterval],
) -> bool:
    """Certify one winner under the lowest-token-ID tie rule.

    Lower-ID competitors require a strict separation.  Higher-ID competitors
    may meet the candidate at equality because the candidate wins that tie.
    """

    candidate_id = int(candidate)
    if candidate_id not in score_intervals or not score_intervals:
        raise ValueError("candidate interval is missing")
    candidate_lower = score_intervals[candidate_id].lower
    for token, interval in score_intervals.items():
        token_id = int(token)
        if token_id == candidate_id:
            continue
        if token_id < candidate_id:
            if candidate_lower <= interval.upper:
                return False
        elif candidate_lower < interval.upper:
            return False
    return True


__all__ = [
    "CodeSetResult",
    "DynamicQ8BlockAnalysis",
    "FP16ScaleSet",
    "FP16_MAX_FINITE_BITS",
    "FP16_OVERFLOW_THRESHOLD",
    "FP16_POSITIVE_INFINITY_BITS",
    "QuantizedInteger",
    "RationalInterval",
    "ScaleInvarianceAudit",
    "SyntheticQ8Contract",
    "amax_interval",
    "analyze_dynamic_q8_block",
    "certify_lowest_token_id_winner",
    "common_positive_scale_invariance",
    "fp16_bits_to_float",
    "fp16_bits_to_fraction",
    "lowest_token_id_argmax",
    "possible_amax_indices",
    "possible_fp16_scale_values",
    "possible_quantized_codes",
    "quantize_fraction_with_scale",
    "round_fraction_to_fp16_bits",
    "round_fraction_to_integer",
    "select_exact_amax_index",
]

"""Fail-closed compact encodings for nonnegative norm upper bounds.

Every encoder verifies ``decode(code) >= source`` elementwise.  Values are
never clipped downward: an unrepresentable finite radius decodes to ``+inf``.
The encoded objects are immutable by convention; callers writing persistent
shards must additionally checksum the payload and metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Final

import numpy as np

try:  # Support package and script-style imports.
    from .direct_pair_norms import BoundArithmeticError, cast_nonnegative_upper
except ImportError:  # pragma: no cover
    from direct_pair_norms import BoundArithmeticError, cast_nonnegative_upper


LOG_FRACTION_BITS: Final[int] = 5
LOG_STEPS_PER_OCTAVE: Final[int] = 1 << LOG_FRACTION_BITS
LOG_MIN_EXPONENT: Final[int] = -1022
LOG_MAX_EXPONENT: Final[int] = 1023
LOG_FINITE_CODE_MAX: Final[int] = (
    (LOG_MAX_EXPONENT - LOG_MIN_EXPONENT + 1) * LOG_STEPS_PER_OCTAVE
)
LOG_INFINITY_CODE: Final[int] = np.iinfo(np.uint16).max


def _radii(value: object, *, allow_infinity: bool = False) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if np.any(np.isnan(result)) or np.any(result < 0.0):
        raise BoundArithmeticError("norm radii must be nonnegative and non-NaN")
    if not allow_infinity and np.any(~np.isfinite(result)):
        raise BoundArithmeticError("this compact format requires finite radii")
    return result


def _verify_decode(reference: np.ndarray, decoded: np.ndarray) -> None:
    if reference.shape != decoded.shape:
        raise AssertionError("compact decode shape changed")
    if np.any(np.isnan(decoded)) or np.any(decoded < reference):
        raise AssertionError("compact decoder is not an elementwise upper bound")


def encode_float32_upper(value: object) -> np.ndarray:
    """Round radii upward to IEEE binary32."""

    reference = _radii(value, allow_infinity=True)
    codes = np.asarray(cast_nonnegative_upper(reference, np.float32), dtype=np.float32)
    _verify_decode(reference, codes.astype(np.float64))
    return codes


def decode_float32_upper(codes: object) -> np.ndarray:
    encoded = np.asarray(codes, dtype=np.float32)
    if np.any(np.isnan(encoded)) or np.any(encoded < 0.0):
        raise BoundArithmeticError("invalid binary32 norm payload")
    return encoded.astype(np.float64)


def encode_float16_upper(value: object) -> np.ndarray:
    """Round radii upward to binary16, using ``+inf`` on overflow."""

    reference = _radii(value, allow_infinity=True)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        codes = reference.astype(np.float16)
    decoded = codes.astype(np.float64)
    needs_increment = np.isfinite(reference) & (decoded < reference)
    if np.any(needs_increment):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            incremented = np.nextafter(codes, np.float16(np.inf))
        codes = np.where(needs_increment, incremented, codes).astype(np.float16)
    decoded = codes.astype(np.float64)
    _verify_decode(reference, decoded)
    return codes


def decode_float16_upper(codes: object) -> np.ndarray:
    encoded = np.asarray(codes, dtype=np.float16)
    if np.any(np.isnan(encoded)) or np.any(encoded < 0.0):
        raise BoundArithmeticError("invalid binary16 norm payload")
    return encoded.astype(np.float64)


def _decode_log_code(code: int) -> float:
    if code == 0:
        return 0.0
    if code == LOG_INFINITY_CODE:
        return math.inf
    if code < 0 or code > LOG_FINITE_CODE_MAX:
        raise BoundArithmeticError(f"reserved logarithmic radius code {code}")
    index = code - 1
    exponent = LOG_MIN_EXPONENT + index // LOG_STEPS_PER_OCTAVE
    fraction = index % LOG_STEPS_PER_OCTAVE
    # This exponent/mantissa grid is exactly representable in binary64 and is
    # therefore portable across libm implementations.  It approximates a
    # 1/32-octave logarithmic grid without relying on transcendental decoding.
    mantissa = 1.0 + fraction / LOG_STEPS_PER_OCTAVE
    return math.ldexp(mantissa, exponent)


@dataclass(frozen=True)
class LogU16Encoding:
    codes: np.ndarray
    original_shape: tuple[int, ...]
    fraction_bits: int = LOG_FRACTION_BITS
    min_exponent: int = LOG_MIN_EXPONENT
    max_exponent: int = LOG_MAX_EXPONENT


def encode_log_u16_upper(value: object) -> LogU16Encoding:
    """Encode on an exact exponent/5-bit-mantissa uint16 radius grid."""

    reference = _radii(value, allow_infinity=True)
    flat = reference.reshape(-1)
    codes = np.zeros(flat.size, dtype=np.uint16)
    finite_max = _decode_log_code(LOG_FINITE_CODE_MAX)
    for index, radius in enumerate(flat):
        raw = float(radius)
        if raw == 0.0:
            code = 0
        elif math.isinf(raw) or raw > finite_max:
            code = LOG_INFINITY_CODE
        else:
            low = 1
            high = LOG_FINITE_CODE_MAX
            while low < high:
                middle = (low + high) // 2
                if _decode_log_code(middle) >= raw:
                    high = middle
                else:
                    low = middle + 1
            code = low
        codes[index] = np.uint16(code)
    encoded = LogU16Encoding(codes.reshape(reference.shape), reference.shape)
    _verify_decode(reference, decode_log_u16_upper(encoded))
    return encoded


def decode_log_u16_upper(encoding: LogU16Encoding) -> np.ndarray:
    if not isinstance(encoding, LogU16Encoding):
        raise TypeError("expected LogU16Encoding")
    codes = np.asarray(encoding.codes, dtype=np.uint16)
    if codes.shape != encoding.original_shape:
        raise BoundArithmeticError("log-radius payload shape differs from metadata")
    flat = np.empty(codes.size, dtype=np.float64)
    for index, code in enumerate(codes.reshape(-1)):
        flat[index] = _decode_log_code(int(code))
    return flat.reshape(encoding.original_shape)


def _fraction(value: float) -> Fraction:
    numerator, denominator = float(value).as_integer_ratio()
    return Fraction(numerator, denominator)


def _ceil_fraction(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)


def _power_of_two(exponent: int) -> float:
    if exponent < -1074:
        return float(np.nextafter(np.float64(0.0), np.inf))
    if exponent > 1023:
        return math.inf
    return math.ldexp(1.0, exponent)


@dataclass(frozen=True)
class SharedExponentU16Encoding:
    """Uint16 mantissas with one signed binary exponent per flat group."""

    codes: np.ndarray
    exponents: np.ndarray
    overflow_groups: np.ndarray
    group_size: int
    original_shape: tuple[int, ...]


def _encode_shared_group(
    values: np.ndarray,
) -> tuple[np.ndarray, int, bool]:
    if values.ndim != 1 or values.size == 0:
        raise ValueError("shared-exponent group must be nonempty")
    maximum = float(np.max(values))
    if maximum == 0.0:
        return np.zeros(values.size, dtype=np.uint16), 0, False

    # A 16-bit mantissa times 2**exponent.  Start near the smallest exponent
    # that can cover the group, then prove/adjust using exact dyadic ratios.
    exponent = max(-1074, math.frexp(maximum)[1] - 16)
    while True:
        scale = _power_of_two(exponent)
        if not math.isfinite(scale):
            return np.full(values.size, np.uint16(65535)), 1023, True
        maximum_code = _ceil_fraction(_fraction(maximum) / _fraction(scale))
        if maximum_code <= 65535:
            break
        exponent += 1
        if exponent > 1023:
            return np.full(values.size, np.uint16(65535)), 1023, True
    while exponent > -1074:
        smaller = _power_of_two(exponent - 1)
        smaller_code = _ceil_fraction(_fraction(maximum) / _fraction(smaller))
        if smaller_code > 65535:
            break
        exponent -= 1
        scale = smaller

    codes = np.empty(values.size, dtype=np.uint16)
    for index, value in enumerate(values):
        if value == 0.0:
            code = 0
        else:
            code = _ceil_fraction(_fraction(float(value)) / _fraction(scale))
        if code > 65535:
            raise AssertionError("shared exponent failed to cover its group")
        codes[index] = np.uint16(code)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        decoded = np.ldexp(codes.astype(np.float64), exponent)
    overflow = bool(np.any(np.isposinf(decoded)))
    _verify_decode(values, decoded)
    return codes, exponent, overflow


def encode_shared_exponent_u16_upper(
    value: object, *, group_size: int = 128
) -> SharedExponentU16Encoding:
    """Encode flat consecutive groups with uint16 mantissas and 2**e scale."""

    reference = _radii(value)
    if isinstance(group_size, bool) or int(group_size) != group_size or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    size = int(group_size)
    flat = reference.reshape(-1)
    codes = np.zeros(flat.size, dtype=np.uint16)
    group_count = (flat.size + size - 1) // size
    exponents = np.zeros(group_count, dtype=np.int16)
    overflow = np.zeros(group_count, dtype=np.bool_)
    for group in range(group_count):
        start = group * size
        stop = min(start + size, flat.size)
        group_codes, exponent, group_overflow = _encode_shared_group(
            flat[start:stop]
        )
        codes[start:stop] = group_codes
        exponents[group] = np.int16(exponent)
        overflow[group] = group_overflow
    encoding = SharedExponentU16Encoding(
        codes=codes.reshape(reference.shape),
        exponents=exponents,
        overflow_groups=overflow,
        group_size=size,
        original_shape=reference.shape,
    )
    _verify_decode(reference, decode_shared_exponent_u16_upper(encoding))
    return encoding


def decode_shared_exponent_u16_upper(
    encoding: SharedExponentU16Encoding,
) -> np.ndarray:
    if not isinstance(encoding, SharedExponentU16Encoding):
        raise TypeError("expected SharedExponentU16Encoding")
    codes = np.asarray(encoding.codes, dtype=np.uint16)
    if codes.shape != encoding.original_shape or encoding.group_size <= 0:
        raise BoundArithmeticError("shared-exponent payload shape differs")
    flat_codes = codes.reshape(-1)
    group_count = (flat_codes.size + encoding.group_size - 1) // encoding.group_size
    if (
        encoding.exponents.shape != (group_count,)
        or encoding.overflow_groups.shape != (group_count,)
    ):
        raise BoundArithmeticError("shared-exponent group metadata differs")
    decoded = np.empty(flat_codes.size, dtype=np.float64)
    for group in range(group_count):
        start = group * encoding.group_size
        stop = min(start + encoding.group_size, flat_codes.size)
        if bool(encoding.overflow_groups[group]):
            decoded[start:stop] = np.where(
                flat_codes[start:stop] == 0, 0.0, math.inf
            )
            continue
        exponent = int(encoding.exponents[group])
        if exponent < -1074 or exponent > 1023:
            raise BoundArithmeticError("shared exponent is outside binary64 range")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            decoded[start:stop] = np.ldexp(
                flat_codes[start:stop].astype(np.float64), exponent
            )
    return decoded.reshape(encoding.original_shape)


def compact_decode_contains(reference: object, decoded: object) -> bool:
    """Return whether a decoded payload is an elementwise upper enclosure."""

    source = _radii(reference, allow_infinity=True)
    upper = np.asarray(decoded, dtype=np.float64)
    return bool(
        source.shape == upper.shape
        and not np.any(np.isnan(upper))
        and np.all(upper >= source)
    )


# Descriptive aliases matching the database-format terminology.
encode_uint16_log_radius_upper = encode_log_u16_upper
decode_uint16_log_radius_upper = decode_log_u16_upper
encode_uint16_shared_exponent_upper = encode_shared_exponent_u16_upper
decode_uint16_shared_exponent_upper = decode_shared_exponent_u16_upper


__all__ = [
    "LOG_FINITE_CODE_MAX",
    "LOG_FRACTION_BITS",
    "LOG_INFINITY_CODE",
    "LogU16Encoding",
    "SharedExponentU16Encoding",
    "compact_decode_contains",
    "decode_float16_upper",
    "decode_float32_upper",
    "decode_log_u16_upper",
    "decode_shared_exponent_u16_upper",
    "decode_uint16_log_radius_upper",
    "decode_uint16_shared_exponent_upper",
    "encode_float16_upper",
    "encode_float32_upper",
    "encode_log_u16_upper",
    "encode_shared_exponent_u16_upper",
    "encode_uint16_log_radius_upper",
    "encode_uint16_shared_exponent_upper",
]

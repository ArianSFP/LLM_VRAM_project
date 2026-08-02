"""Exact IEEE-754 binary32 rounding-cell sealing for inclusive intervals.

The test is stronger than comparing rounded endpoints: midpoint ownership,
ties-to-even, signed zero, subnormals, overflow, and optional result FTZ are
represented explicitly.  DAZ changes arithmetic operands rather than the
final real-to-stored conversion, so this module fails closed when DAZ is
requested without an operation-specific arithmetic model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np


class RoundingContractError(ValueError):
    """Raised for an unsupported or internally inconsistent store contract."""


@dataclass(frozen=True)
class Float32StoreContract:
    dtype: str = "float32"
    rounding_mode: str = "nearest_ties_to_even"
    ftz: bool = False
    daz: bool = False
    exact_real_zero_stores_positive: bool = True

    def validate(self) -> None:
        if self.dtype != "float32":
            raise RoundingContractError("this exact core currently supports float32 only")
        if self.rounding_mode != "nearest_ties_to_even":
            raise RoundingContractError("only IEEE nearest-ties-to-even is supported")
        if self.daz:
            raise RoundingContractError(
                "DAZ is operation-specific and cannot be applied to a final store cell"
            )
        if not self.exact_real_zero_stores_positive:
            raise RoundingContractError("an explicit alternate exact-zero rule is unsupported")


DEFAULT_FLOAT32_CONTRACT = Float32StoreContract()


def _contract(value: Float32StoreContract | None) -> Float32StoreContract:
    result = DEFAULT_FLOAT32_CONTRACT if value is None else value
    result.validate()
    return result


def float32_bits(value: np.float32 | float) -> int:
    scalar = np.asarray(value, dtype=np.float32)
    return int(scalar.view(np.uint32).item())


def same_float32_bits(left: object, right: object) -> np.ndarray:
    a, b = np.broadcast_arrays(
        np.asarray(left, dtype=np.float32), np.asarray(right, dtype=np.float32)
    )
    return a.view(np.uint32) == b.view(np.uint32)


def _raw_even(value: np.float32) -> bool:
    return (float32_bits(value) & 1) == 0


def _overflow_boundary(sign: int) -> float:
    maximum = float(np.finfo(np.float32).max)
    previous = float(
        np.nextafter(np.float32(maximum), np.float32(0.0), dtype=np.float32)
    )
    boundary = maximum + 0.5 * (maximum - previous)
    return boundary if sign > 0 else -boundary


def _smallest_subnormal() -> float:
    return float(np.nextafter(np.float32(0.0), np.float32(np.inf), dtype=np.float32))


def _ftz_zero_boundary() -> float:
    largest_subnormal = float(
        np.nextafter(np.float32(np.finfo(np.float32).tiny), np.float32(0.0), dtype=np.float32)
    )
    smallest_normal = float(np.finfo(np.float32).tiny)
    return largest_subnormal + 0.5 * (smallest_normal - largest_subnormal)


@dataclass(frozen=True)
class RoundingCell:
    stored_value: np.float32
    stored_bits: int
    lower: float
    upper: float
    lower_closed: bool
    upper_closed: bool
    ftz: bool

    def contains_interval(self, lower: float, upper: float) -> bool:
        """Whether the complete inclusive interval lies inside this cell."""

        lo, hi = float(lower), float(upper)
        if math.isnan(lo) or math.isnan(hi) or lo > hi:
            return False
        lower_ok = lo > self.lower or (lo == self.lower and self.lower_closed)
        upper_ok = hi < self.upper or (hi == self.upper and self.upper_closed)
        return bool(lower_ok and upper_ok)


def round_float32(
    value: float, backend_contract: Float32StoreContract | None = None
) -> np.float32:
    contract = _contract(backend_contract)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rounded = np.float32(value)
    if contract.ftz and np.isfinite(rounded) and rounded != 0.0:
        if abs(float(rounded)) < float(np.finfo(np.float32).tiny):
            rounded = np.copysign(np.float32(0.0), rounded)
    return rounded


def rounding_cell(
    stored_value: np.float32 | float,
    backend_contract: Float32StoreContract | None = None,
) -> RoundingCell:
    """Return the exact real cell producing one stored binary32 bit pattern."""

    contract = _contract(backend_contract)
    value = np.asarray(stored_value, dtype=np.float32)[()]
    bits = float32_bits(value)
    numeric = float(value)
    if np.isnan(value):
        raise RoundingContractError("NaN has no unique real rounding cell")

    if np.isposinf(value):
        return RoundingCell(value, bits, _overflow_boundary(1), math.inf, True, True, contract.ftz)
    if np.isneginf(value):
        return RoundingCell(value, bits, -math.inf, _overflow_boundary(-1), True, True, contract.ftz)

    if numeric == 0.0:
        negative = bool(np.signbit(value))
        if contract.ftz:
            boundary = _ftz_zero_boundary()
            if negative:
                return RoundingCell(value, bits, -boundary, -0.0, False, False, True)
            return RoundingCell(value, bits, 0.0, boundary, True, False, True)
        half_subnormal = 0.5 * _smallest_subnormal()
        if negative:
            return RoundingCell(value, bits, -half_subnormal, -0.0, True, False, False)
        return RoundingCell(value, bits, 0.0, half_subnormal, True, True, False)

    if contract.ftz and abs(numeric) < float(np.finfo(np.float32).tiny):
        raise RoundingContractError("subnormal stored words are unreachable when result FTZ is active")

    previous = np.nextafter(value, np.float32(-np.inf), dtype=np.float32)
    following = np.nextafter(value, np.float32(np.inf), dtype=np.float32)
    lower = (
        _overflow_boundary(-1)
        if np.isneginf(previous)
        else float(previous) + 0.5 * (numeric - float(previous))
    )
    upper = (
        _overflow_boundary(1)
        if np.isposinf(following)
        else numeric + 0.5 * (float(following) - numeric)
    )
    even = _raw_even(value)
    return RoundingCell(value, bits, lower, upper, even, even, contract.ftz)


def unique_rounding_cell(
    lower: float,
    upper: float,
    dtype: object = np.float32,
    backend_contract: Float32StoreContract | None = None,
) -> np.float32 | None:
    """Return the sole stored word for an inclusive interval, else ``None``."""

    if np.dtype(dtype) != np.dtype(np.float32):
        raise RoundingContractError("unique_rounding_cell currently supports float32 only")
    contract = _contract(backend_contract)
    lo, hi = float(lower), float(upper)
    if math.isnan(lo) or math.isnan(hi) or lo > hi:
        return None
    # Infinite endpoints are legitimate for the two infinity cells.  Select
    # that candidate explicitly, then let exact cell containment decide.  An
    # interval spanning both infinities can never be unique.
    if lo == -math.inf:
        if hi == math.inf:
            return None
        candidate = np.float32(-math.inf)
    elif hi == math.inf:
        candidate = np.float32(math.inf)
    else:
        # This form avoids overflowing ``hi - lo`` for wide finite intervals.
        midpoint = 0.5 * lo + 0.5 * hi
        candidate = round_float32(midpoint, contract)
    cell = rounding_cell(candidate, contract)
    return candidate if cell.contains_interval(lo, hi) else None


@dataclass(frozen=True)
class IntervalSealResult:
    sealed: np.ndarray
    predicted_words: np.ndarray
    predicted_bits: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    clearance: np.ndarray
    sealing_slack: np.ndarray


def seal_intervals(
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    centre: np.ndarray | None = None,
    radius: np.ndarray | None = None,
    backend_contract: Float32StoreContract | None = None,
) -> IntervalSealResult:
    """Vectorized fail-closed unique-cell audit for inclusive endpoints."""

    contract = _contract(backend_contract)
    lo, hi = np.broadcast_arrays(
        np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    )
    if centre is None:
        c = lo + 0.5 * (hi - lo)
    else:
        c = np.broadcast_to(np.asarray(centre, dtype=np.float64), lo.shape)
    if radius is None:
        r = np.maximum(c - lo, hi - c)
    else:
        r = np.broadcast_to(np.asarray(radius, dtype=np.float64), lo.shape)
    sealed = np.zeros(lo.shape, dtype=bool)
    words = np.zeros(lo.shape, dtype=np.float32)
    bits = np.zeros(lo.shape, dtype=np.uint32)
    clearance = np.full(lo.shape, -np.inf, dtype=np.float64)
    slack = np.full(lo.shape, -np.inf, dtype=np.float64)
    for index in np.ndindex(lo.shape):
        candidate = unique_rounding_cell(float(lo[index]), float(hi[index]), np.float32, contract)
        centre_value = float(c[index])
        if not math.isfinite(centre_value):
            continue
        centre_word = round_float32(centre_value, contract)
        words[index] = candidate if candidate is not None else centre_word
        bits[index] = float32_bits(words[index])
        try:
            cell = rounding_cell(centre_word, contract)
        except RoundingContractError:
            continue
        distance = min(centre_value - cell.lower, cell.upper - centre_value)
        clearance[index] = distance
        slack[index] = distance - float(r[index])
        sealed[index] = candidate is not None
    return IntervalSealResult(sealed, words, bits, lo, hi, clearance, slack)


def seal_centres(
    centre: np.ndarray,
    radius: np.ndarray,
    backend_contract: Float32StoreContract | None = None,
) -> IntervalSealResult:
    """Build outward endpoints, then apply the exact rounding-cell test."""

    c, r = np.broadcast_arrays(
        np.asarray(centre, dtype=np.float64), np.asarray(radius, dtype=np.float64)
    )
    if np.any(~np.isfinite(c)) or np.any(np.isnan(r)) or np.any(r < 0.0):
        raise RoundingContractError("centre/radius must be finite and radius nonnegative")
    lower = c - r
    upper = c + r
    nonzero = r != 0.0
    lower = np.where(nonzero, np.nextafter(lower, -np.inf), lower)
    upper = np.where(nonzero, np.nextafter(upper, np.inf), upper)
    return seal_intervals(
        lower, upper, centre=c, radius=r, backend_contract=backend_contract
    )


__all__ = [
    "DEFAULT_FLOAT32_CONTRACT",
    "Float32StoreContract",
    "IntervalSealResult",
    "RoundingCell",
    "RoundingContractError",
    "float32_bits",
    "round_float32",
    "rounding_cell",
    "same_float32_bits",
    "seal_centres",
    "seal_intervals",
    "unique_rounding_cell",
]

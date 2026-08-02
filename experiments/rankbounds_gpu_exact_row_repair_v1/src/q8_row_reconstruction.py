"""Exact Q8_0 code reconstruction and continuous row reference operations.

This module works from the original signed int8 codes and binary16 scale
*bits*.  The nested representation reveals the unsigned byte prefix in two
bit bands while interpreting each prefix as a biased centre in the signed
int8 code domain::

    P2/R0 -> P4/D4 -> P6/D6 -> P8/Q8.

The P2, P4, and P6 centres are half-integers.  Their unresolved tails are
respectively bounded by 31.5, 7.5, and 1.5 code units.  P8 reconstructs the
source code exactly.  This avoids treating a low-bit band as an independently
signed integer, which would be wrong across negative-code quadrants/carries.

The row-dot helpers are deterministic *continuous mathematical references*.
They are offline Grade-B/B1 operations and do not claim to reproduce a pinned
GPU/backend accumulation order (Grade C).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Iterable

import numpy as np


Q8_BLOCK_WIDTH: Final[int] = 32
PRECISION_ORDER: Final[tuple[str, ...]] = ("P2", "P4", "P6", "P8")
STAGE_TO_PRECISION: Final[dict[str, str]] = {
    "R0": "P2",
    "D4": "P4",
    "D6": "P6",
    "Q8": "P8",
}
PRECISION_BITS: Final[dict[str, int]] = {
    "P2": 2,
    "P4": 4,
    "P6": 6,
    "P8": 8,
}


class Q8ReconstructionError(ValueError):
    """Raised when source codes, bands, scales, or shapes are invalid."""


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value)
    result.setflags(write=False)
    return result


def as_q8_codes(codes: np.ndarray | Iterable[int]) -> np.ndarray:
    """Return a private int8 copy after range/type validation."""

    source = np.asarray(codes)
    if source.dtype.kind not in "iu":
        raise Q8ReconstructionError("Q8_0 codes must have an integer dtype")
    if np.any(source < -128) or np.any(source > 127):
        raise Q8ReconstructionError("Q8_0 codes must lie in [-128, 127]")
    return np.asarray(source, dtype=np.int8).copy()


def normalise_precision(precision_or_stage: str) -> str:
    """Resolve either P2/P4/P6/P8 or R0/D4/D6/Q8."""

    value = STAGE_TO_PRECISION.get(precision_or_stage, precision_or_stage)
    if value not in PRECISION_BITS:
        choices = ", ".join((*PRECISION_ORDER, *STAGE_TO_PRECISION))
        raise Q8ReconstructionError(
            f"unknown nested precision {precision_or_stage!r}; choose {choices}"
        )
    return value


@dataclass(frozen=True)
class CodeBands:
    """Unpacked two-bit streams derived losslessly from source int8 bytes."""

    high2: np.ndarray
    d4_band54: np.ndarray
    d6_band32: np.ndarray
    q8_band10: np.ndarray


@dataclass(frozen=True)
class NestedCodeStage:
    """One biased signed-code centre and its exact unresolved cell."""

    precision: str
    total_bits: int
    source_codes: np.ndarray
    known_unsigned_prefix: np.ndarray
    centre_units: np.ndarray
    lower_units: np.ndarray
    upper_units: np.ndarray
    tail_units: np.ndarray
    remaining_radius_units: float

    @property
    def exact(self) -> bool:
        return self.precision == "P8"

    def contains_source(self) -> bool:
        source = self.source_codes.astype(np.float64)
        return bool(np.all(self.lower_units <= source) and np.all(source <= self.upper_units))


def split_code_bands(codes: np.ndarray | Iterable[int]) -> CodeBands:
    """Split signed int8 codes through their lossless unsigned-byte view."""

    q = as_q8_codes(codes)
    raw = q.view(np.uint8)
    return CodeBands(
        high2=_readonly((raw >> np.uint8(6)).astype(np.uint8)),
        d4_band54=_readonly(((raw >> np.uint8(4)) & np.uint8(3)).astype(np.uint8)),
        d6_band32=_readonly(((raw >> np.uint8(2)) & np.uint8(3)).astype(np.uint8)),
        q8_band10=_readonly((raw & np.uint8(3)).astype(np.uint8)),
    )


def _validate_band(name: str, value: np.ndarray | Iterable[int]) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iu" or np.any(array < 0) or np.any(array > 3):
        raise Q8ReconstructionError(f"{name} must contain two-bit symbols in [0, 3]")
    return np.asarray(array, dtype=np.uint8)


def reconstruct_q8_codes(
    high2: np.ndarray | Iterable[int],
    d4_band54: np.ndarray | Iterable[int],
    d6_band32: np.ndarray | Iterable[int],
    q8_band10: np.ndarray | Iterable[int],
) -> np.ndarray:
    """Reconstruct authoritative signed Q8 codes from all four streams."""

    h = _validate_band("high2", high2)
    b54 = _validate_band("d4_band54", d4_band54)
    b32 = _validate_band("d6_band32", d6_band32)
    b10 = _validate_band("q8_band10", q8_band10)
    try:
        h, b54, b32, b10 = np.broadcast_arrays(h, b54, b32, b10)
    except ValueError as exc:
        raise Q8ReconstructionError("Q8 band shapes are not broadcast-compatible") from exc
    raw = (
        (h.astype(np.uint16) << np.uint16(6))
        | (b54.astype(np.uint16) << np.uint16(4))
        | (b32.astype(np.uint16) << np.uint16(2))
        | b10.astype(np.uint16)
    ).astype(np.uint8)
    return raw.view(np.int8)


def nested_code_stage(
    codes: np.ndarray | Iterable[int], precision_or_stage: str
) -> NestedCodeStage:
    """Return the nested biased centre and exact source-code enclosure."""

    precision = normalise_precision(precision_or_stage)
    bits = PRECISION_BITS[precision]
    q = as_q8_codes(codes)
    raw = q.view(np.uint8)
    remaining_bits = 8 - bits
    prefix = (raw >> np.uint8(remaining_bits)).astype(np.uint8)
    cell_width = 1 << remaining_bits
    unsigned_start = prefix.astype(np.int16) * cell_width
    signed_start = np.where(unsigned_start >= 128, unsigned_start - 256, unsigned_start)
    radius = (cell_width - 1) / 2.0
    centre = signed_start.astype(np.float64) + radius
    source = q.astype(np.float64)
    lower = centre - radius
    upper = centre + radius
    stage = NestedCodeStage(
        precision=precision,
        total_bits=bits,
        source_codes=_readonly(q),
        known_unsigned_prefix=_readonly(prefix),
        centre_units=_readonly(centre),
        lower_units=_readonly(lower),
        upper_units=_readonly(upper),
        tail_units=_readonly(source - centre),
        remaining_radius_units=radius,
    )
    if not stage.contains_source():  # pragma: no cover - construction invariant
        raise AssertionError("nested code cell lost its source code")
    return stage


def audit_nested_codebook() -> dict[str, object]:
    """Exhaustively audit all 256 signed codes and every nested stage."""

    codes = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
    stages = [nested_code_stage(codes, precision) for precision in PRECISION_ORDER]
    for parent, child in zip(stages, stages[1:]):
        if not (
            np.all(parent.lower_units <= child.lower_units)
            and np.all(child.upper_units <= parent.upper_units)
        ):
            raise AssertionError(f"non-nested code cells: {parent.precision}->{child.precision}")
    bands = split_code_bands(codes)
    rebuilt = reconstruct_q8_codes(
        bands.high2, bands.d4_band54, bands.d6_band32, bands.q8_band10
    )
    if not np.array_equal(rebuilt, codes):
        raise AssertionError("four two-bit streams did not reconstruct Q8 codes")
    if not np.array_equal(stages[-1].centre_units, codes.astype(np.float64)):
        raise AssertionError("P8 centre is not the authoritative Q8 code")
    return {
        "complete_int8_codebook": True,
        "monotone_nested_cells": True,
        "exact_q8_reconstruction": True,
        "negative_code_semantics": "unsigned-prefix-then-signed-quadrant",
        "evidence_grade": "controlled_mathematical_audit",
    }


def binary16_scales_from_bits(scale_bits: np.ndarray | Iterable[int]) -> np.ndarray:
    """Interpret little-endian uint16 payloads as binary16, widened to float64."""

    bits = np.asarray(scale_bits)
    if bits.dtype.kind not in "iu" or np.any(bits < 0) or np.any(bits > 0xFFFF):
        raise Q8ReconstructionError("scale bits must be unsigned 16-bit payloads")
    packed = np.asarray(bits, dtype="<u2")
    scales = packed.view("<f2").astype(np.float64)
    if np.any(~np.isfinite(scales)):
        raise Q8ReconstructionError("non-finite Q8_0 binary16 scale")
    return scales


def validate_q8_block_shapes(codes: np.ndarray, scale_bits: np.ndarray) -> None:
    if codes.ndim < 2 or codes.shape[-1] != Q8_BLOCK_WIDTH:
        raise Q8ReconstructionError("Q8 codes must end in [blocks, 32]")
    if tuple(scale_bits.shape) != tuple(codes.shape[:-1]):
        raise Q8ReconstructionError(
            f"scale shape {scale_bits.shape} must equal code block shape {codes.shape[:-1]}"
        )


def dequantize_q8(
    codes: np.ndarray | Iterable[int], scale_bits: np.ndarray | Iterable[int]
) -> np.ndarray:
    """Dequantize exact source Q8 codes using their original scale bits."""

    q = as_q8_codes(codes)
    bits = np.asarray(scale_bits)
    validate_q8_block_shapes(q, bits)
    scales = binary16_scales_from_bits(bits)
    return q.astype(np.float64) * scales[..., np.newaxis]


def dequantize_nested_centre(
    codes: np.ndarray | Iterable[int],
    scale_bits: np.ndarray | Iterable[int],
    precision_or_stage: str,
) -> np.ndarray:
    """Dequantize a P2/P4/P6/P8 code-cell centre with scale reuse."""

    q = as_q8_codes(codes)
    bits = np.asarray(scale_bits)
    validate_q8_block_shapes(q, bits)
    scales = binary16_scales_from_bits(bits)
    stage = nested_code_stage(q, precision_or_stage)
    return stage.centre_units * scales[..., np.newaxis]


def continuous_row_dot(weights: np.ndarray, activation: np.ndarray) -> float:
    """Offline Grade-B continuous row dot using ``math.fsum``.

    This function intentionally consumes a reconstructed complete row.  It is
    not part of the proposed deployment call graph and is not a backend kernel
    equivalence claim.
    """

    row = np.asarray(weights, dtype=np.float64).reshape(-1)
    x = np.asarray(activation, dtype=np.float64).reshape(-1)
    if row.shape != x.shape or np.any(~np.isfinite(row)) or np.any(~np.isfinite(x)):
        raise Q8ReconstructionError("row and activation must be equal finite vectors")
    return float(math.fsum(float(a) * float(b) for a, b in zip(row, x)))


def q8_row_dot_continuous(
    row_codes: np.ndarray | Iterable[int],
    row_scale_bits: np.ndarray | Iterable[int],
    activation: np.ndarray | Iterable[float],
) -> float:
    """Reconstruct a complete Q8 row, then evaluate the continuous dot."""

    weights = dequantize_q8(row_codes, row_scale_bits)
    return continuous_row_dot(weights, np.asarray(activation, dtype=np.float64))


__all__ = [
    "CodeBands",
    "NestedCodeStage",
    "PRECISION_BITS",
    "PRECISION_ORDER",
    "Q8ReconstructionError",
    "Q8_BLOCK_WIDTH",
    "STAGE_TO_PRECISION",
    "as_q8_codes",
    "audit_nested_codebook",
    "binary16_scales_from_bits",
    "continuous_row_dot",
    "dequantize_nested_centre",
    "dequantize_q8",
    "nested_code_stage",
    "normalise_precision",
    "q8_row_dot_continuous",
    "reconstruct_q8_codes",
    "split_code_bands",
    "validate_q8_block_shapes",
]

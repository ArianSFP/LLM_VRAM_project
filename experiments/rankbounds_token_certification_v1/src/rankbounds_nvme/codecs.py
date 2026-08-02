"""Exact source-code splits for a two-bit resident Q8_0 base.

The codecs operate in Q8 code units first.  A stored binary16 block scale is
applied only after the exact code-unit identity has been established.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class EncodedByteCounts:
    """Logical packed byte counts, not in-memory NumPy storage sizes."""

    base_payload: int
    resident_scale: int
    residual_payload: int

    @property
    def base_total(self) -> int:
        return self.base_payload + self.resident_scale

    @property
    def residual_total(self) -> int:
        return self.residual_payload

    @property
    def total(self) -> int:
        return self.base_total + self.residual_total


@dataclass(frozen=True)
class CodeSplit:
    prefix: np.ndarray
    residual_symbol: np.ndarray
    base_units: np.ndarray
    residual_units: np.ndarray

    def reconstructed_units(self) -> np.ndarray:
        return self.base_units + self.residual_units


@dataclass(frozen=True)
class ScaledSplit:
    code_split: CodeSplit
    source: np.ndarray
    base: np.ndarray
    residual: np.ndarray

    def reconstructed(self) -> np.ndarray:
        return self.base + self.residual


class Q8FP2Codec(Protocol):
    name: str
    description: str

    def split_codes(self, codes: np.ndarray) -> CodeSplit: ...

    def encoded_bytes(self, weights: int, blocks: int) -> EncodedByteCounts: ...


def _as_i8(codes: np.ndarray) -> np.ndarray:
    arr = np.asarray(codes)
    if arr.dtype != np.int8:
        if np.any(arr < -128) or np.any(arr > 127):
            raise ValueError("Q8 codes must be in [-128, 127]")
        arr = arr.astype(np.int8)
    return arr


def _prefix_and_low6(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = _as_i8(codes)
    raw = q.view(np.uint8)
    return (raw >> np.uint8(6)).astype(np.uint8), (
        raw & np.uint8(0x3F)
    ).astype(np.uint8)


def _truncated_base(prefix: np.ndarray) -> np.ndarray:
    unsigned = prefix.astype(np.int16) * 64
    signed = np.where(unsigned >= 128, unsigned - 256, unsigned)
    return signed.astype(np.float64)


class High2TruncCodec:
    name = "high2_trunc"
    description = "Two signed high bits; exact unsigned low-six-bit residual."

    def split_codes(self, codes: np.ndarray) -> CodeSplit:
        q = _as_i8(codes)
        prefix, low = _prefix_and_low6(q)
        base = _truncated_base(prefix)
        residual = low.astype(np.float64)
        split = CodeSplit(prefix, low, base, residual)
        _assert_exact_code_reconstruction(q, split)
        return split

    def encoded_bytes(self, weights: int, blocks: int) -> EncodedByteCounts:
        return _packed_counts(weights, blocks)


class High2CenteredCodec:
    name = "high2_centered"
    description = (
        "Two high bits plus the exact half-integer midpoint of each 64-code "
        "prefix cell; low six bits encode the centred residual."
    )

    def split_codes(self, codes: np.ndarray) -> CodeSplit:
        q = _as_i8(codes)
        prefix, low = _prefix_and_low6(q)
        base = _truncated_base(prefix) + 31.5
        residual = low.astype(np.float64) - 31.5
        split = CodeSplit(prefix, low, base, residual)
        _assert_exact_code_reconstruction(q, split)
        return split

    def encoded_bytes(self, weights: int, blocks: int) -> EncodedByteCounts:
        return _packed_counts(weights, blocks)


class FourLevelExactResidualCodec:
    name = "four_level_exact_residual"
    description = (
        "Four integer-centred base levels with an exact signed six-bit "
        "residual represented by the original low-six-bit symbol."
    )

    def split_codes(self, codes: np.ndarray) -> CodeSplit:
        q = _as_i8(codes)
        prefix, low = _prefix_and_low6(q)
        base = _truncated_base(prefix) + 32.0
        residual = low.astype(np.float64) - 32.0
        split = CodeSplit(prefix, low, base, residual)
        _assert_exact_code_reconstruction(q, split)
        return split

    def encoded_bytes(self, weights: int, blocks: int) -> EncodedByteCounts:
        return _packed_counts(weights, blocks)


def _packed_counts(weights: int, blocks: int) -> EncodedByteCounts:
    if weights < 0 or blocks < 0:
        raise ValueError("weights and blocks must be nonnegative")
    return EncodedByteCounts(
        base_payload=(weights * 2 + 7) // 8,
        resident_scale=blocks * 2,
        residual_payload=(weights * 6 + 7) // 8,
    )


def _assert_exact_code_reconstruction(codes: np.ndarray, split: CodeSplit) -> None:
    reconstructed = split.reconstructed_units()
    expected = codes.astype(np.float64)
    if not np.array_equal(reconstructed, expected):
        mismatches = int(np.count_nonzero(reconstructed != expected))
        raise AssertionError(f"codec failed exact reconstruction for {mismatches} codes")


def apply_scales(
    split: CodeSplit, scales: np.ndarray, codes: np.ndarray
) -> ScaledSplit:
    """Apply one scale per final code block dimension.

    ``codes`` and the code split normally have shape ``(..., 32)`` while
    ``scales`` has shape ``(...)``.  The function also accepts an already
    broadcastable scale array.
    """

    q = _as_i8(codes)
    scale = np.asarray(scales, dtype=np.float64)
    if scale.ndim == q.ndim - 1:
        scale = scale[..., np.newaxis]
    try:
        source = scale * q.astype(np.float64)
        base = scale * split.base_units
        residual = scale * split.residual_units
    except ValueError as exc:
        raise ValueError(
            f"scales shape {np.shape(scales)} does not broadcast to codes "
            f"shape {q.shape}"
        ) from exc
    result = ScaledSplit(split, source, base, residual)
    if not np.array_equal(result.reconstructed(), source):
        mismatches = int(np.count_nonzero(result.reconstructed() != source))
        raise AssertionError(
            f"dequantized base/residual mismatch for {mismatches} values"
        )
    return result


CODECS: dict[str, Q8FP2Codec] = {
    codec.name: codec
    for codec in (
        High2TruncCodec(),
        High2CenteredCodec(),
        FourLevelExactResidualCodec(),
    )
}


def get_codec(name: str) -> Q8FP2Codec:
    try:
        return CODECS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(CODECS))
        raise ValueError(f"unknown codec {name!r}; choose one of: {choices}") from exc


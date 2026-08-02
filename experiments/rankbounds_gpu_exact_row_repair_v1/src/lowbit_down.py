"""Nested low-bit DOWN decomposition for controlled mathematical references.

``W8 = Wp + Rp`` is formed directly from source Q8 codes and the original
binary16 scale bits.  No requantization or fitted approximation is involved.
The dense row operations below are explicitly offline Grade-B/B1 references;
the intended GPU runtime must replace them with GPU kernels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .q8_row_reconstruction import (
    Q8ReconstructionError,
    dequantize_nested_centre,
    dequantize_q8,
    normalise_precision,
)


@dataclass(frozen=True)
class LowBitDecomposition:
    """Exact source-code decomposition at one cumulative precision."""

    precision: str
    authoritative_q8: np.ndarray
    resident_centre: np.ndarray
    residual_tail: np.ndarray
    exact_source_decomposition: bool
    evidence_grade: str = "continuous_mathematical_row_oracle"


def decompose_q8_weights(
    codes: np.ndarray,
    scale_bits: np.ndarray,
    precision_or_stage: str = "P2",
) -> LowBitDecomposition:
    """Build ``W8 = Wp + Rp`` exactly in binary float64."""

    precision = normalise_precision(precision_or_stage)
    authoritative = dequantize_q8(codes, scale_bits)
    centre = dequantize_nested_centre(codes, scale_bits, precision)
    residual = authoritative - centre
    exact = bool(np.array_equal(centre + residual, authoritative))
    if not exact:  # All values are small dyadic products; failure is structural.
        raise AssertionError("W8 = Wp + Rp failed exact float64 reconstruction")
    for value in (authoritative, centre, residual):
        value.setflags(write=False)
    return LowBitDecomposition(
        precision=precision,
        authoritative_q8=authoritative,
        resident_centre=centre,
        residual_tail=residual,
        exact_source_decomposition=exact,
    )


def continuous_dense_row_dots(weights: np.ndarray, activation: np.ndarray) -> np.ndarray:
    """Offline continuous row dots without implying a deployment CPU path."""

    matrix = np.asarray(weights, dtype=np.float64)
    if matrix.ndim < 2:
        raise Q8ReconstructionError("weights must contain at least one row axis")
    x = np.asarray(activation, dtype=np.float64).reshape(-1)
    if x.size == matrix.shape[-1]:
        width = matrix.shape[-1]
        rows = matrix.reshape(-1, width)
        leading = matrix.shape[:-1]
    elif matrix.shape[-1] == 32 and x.size == int(np.prod(matrix.shape[-2:])):
        width = int(np.prod(matrix.shape[-2:]))
        rows = matrix.reshape(-1, width)
        leading = matrix.shape[:-2]
    else:
        raise Q8ReconstructionError("activation width does not identify a row layout")
    if x.size != width or np.any(~np.isfinite(rows)) or np.any(~np.isfinite(x)):
        raise Q8ReconstructionError("activation width/finite contract failed")
    values = np.asarray(
        [math.fsum(float(w) * float(v) for w, v in zip(row, x)) for row in rows],
        dtype=np.float64,
    )
    return values.reshape(leading)


def lowbit_down_continuous_reference(
    codes: np.ndarray,
    scale_bits: np.ndarray,
    activation: np.ndarray,
    precision_or_stage: str = "P2",
) -> np.ndarray:
    """Evaluate the nested centre as an offline continuous reference."""

    decomposition = decompose_q8_weights(codes, scale_bits, precision_or_stage)
    return continuous_dense_row_dots(decomposition.resident_centre, activation)


__all__ = [
    "LowBitDecomposition",
    "continuous_dense_row_dots",
    "decompose_q8_weights",
    "lowbit_down_continuous_reference",
]

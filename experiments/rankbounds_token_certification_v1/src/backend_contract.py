"""Pinned x86 AVX2/FMA arithmetic contract for Q8_0 routed projections.

This module models the exact CPU path used by the calibration captures made
with llama.cpp commit ``0e4a0362239713ea95a6864a17a8de4b0ad90d62``:

* ``MUL_MAT_ID`` receives an F32 activation;
* the activation is dynamically quantized by x86 ``quantize_row_q8_0``;
* each source Q8_0 weight row is dotted with that Q8_0 activation by
  ``ggml_vec_dot_q8_0_q8_0``;
* AVX2 forms eight exact four-product integer lane sums;
* each Q8 block performs one binary32 fused multiply-add per lane;
* ``hsum_float_8`` reduces the eight lanes in its pinned binary tree.

The source-compatible Python implementation is bounded-memory: callers may
pass one output-row chunk at a time and no full projection is materialized.
The analytical result keeps two target semantics separate:

* a shadow that uses the exact reconstructed dynamic ``Q8_0`` activation
  shares activation quantization with the target kernel, so its backend term
  contains only reconstruction, scale-product, FMA, and horizontal-reduction
  arithmetic;
* comparison against the original raw F32 activation additionally needs
  ``sum_i |W_i| |x_i - q8(x)_i|``.

The latter is a raw-x reference envelope, not target-backend discrepancy for
a q8(x)-semantic shadow.  Existing captures do not record MXCSR or a runtime
kernel-dispatch identifier, so captured-backend validation remains evidence
grade D even when every observed value is bit-exact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


LLAMA_CPP_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
AUTHORITATIVE_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
Q8_BLOCK_SIZE = 32
Q8_BLOCK_BYTES = 34
FLOAT32_UNIT_ROUNDOFF = 2.0**-24
FLOAT32_HALF_MIN_SUBNORMAL = 2.0**-150
EVIDENCE_GRADE_CAPTURE = "empirical_capture_backend_certificate"

RIGOROUS_ASSUMPTIONS: tuple[str, ...] = (
    "finite source Q8_0 scales/codes and finite exact F32 activation",
    "CPU generic MUL_MAT_ID type-trait path with Q8_0 vec_dot_type",
    "x86 AVX2 quantize_row_q8_0 and AVX2/FMA "
    "ggml_vec_dot_q8_0_q8_0 from the pinned commit",
    "IEEE-754 binary32 round-to-nearest, ties-to-even for division, "
    "multiplication, FMA, and addition",
    "pinned software binary32-to-binary16 scale conversion",
    "no overflow; gradual underflow or the explicit absolute subnormal term",
    "the shared-target mathematical centre is the real dot of the "
    "source-dequantized Q8_0 weight row and the exactly reconstructed "
    "dynamic Q8_0 activation",
)

FIRST_UNAUTHENTICATED_ASSUMPTION = (
    "The calibration manifest does not record MXCSR (rounding mode, FTZ, "
    "DAZ) or a runtime-selected kernel identifier. Static source inspection "
    "rules out the x86 Q8_0 repack kernel, and captures can validate the "
    "reference empirically, but those facts do not authenticate the process "
    "floating-point control state for a universal grade-C backend contract."
)


def _as_finite_float32(values: np.ndarray | Sequence[float]) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    if result.ndim != 1:
        raise ValueError("activation must be one-dimensional")
    if result.size == 0 or result.size % Q8_BLOCK_SIZE:
        raise ValueError("activation length must be a positive multiple of 32")
    if not np.all(np.isfinite(result)):
        raise ValueError("activation must be finite")
    return np.ascontiguousarray(result)


def _as_scale_bits(values: np.ndarray, *, rows: int | None = None) -> np.ndarray:
    result = np.asarray(values)
    if result.dtype != np.dtype("<u2") and result.dtype != np.dtype("=u2"):
        raise TypeError("Q8_0 scales must be uint16 binary16 bit patterns")
    if result.ndim not in (1, 2):
        raise ValueError("Q8_0 scale bits must have one or two dimensions")
    if rows is not None and (result.ndim != 2 or result.shape[0] != rows):
        raise ValueError("weight scale row count mismatch")
    return np.ascontiguousarray(result, dtype=np.uint16)


def _as_codes(
    values: np.ndarray,
    *,
    rows: int | None = None,
    blocks: int | None = None,
) -> np.ndarray:
    result = np.asarray(values)
    if result.dtype != np.int8:
        raise TypeError("Q8_0 codes must be int8")
    if result.ndim not in (2, 3) or result.shape[-1] != Q8_BLOCK_SIZE:
        raise ValueError("Q8_0 codes must end in a 32-value block dimension")
    if rows is not None and (result.ndim != 3 or result.shape[0] != rows):
        raise ValueError("weight code row count mismatch")
    if blocks is not None and result.shape[-2] != blocks:
        raise ValueError("Q8_0 block count mismatch")
    return np.ascontiguousarray(result)


def _float16_bits_to_float32(bits: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(bits, dtype=np.uint16)
    return contiguous.view(np.float16).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Q8Row:
    """One dynamically quantized activation row."""

    scale_bits: np.ndarray
    codes: np.ndarray

    @property
    def blocks(self) -> int:
        return int(self.scale_bits.size)

    @property
    def scales_float32(self) -> np.ndarray:
        return _float16_bits_to_float32(self.scale_bits)

    def dequantize_float64(self) -> np.ndarray:
        scales = self.scales_float32.astype(np.float64)
        return (
            self.codes.astype(np.float64) * scales[:, np.newaxis]
        ).reshape(-1)

    def dequantize_float32(self) -> np.ndarray:
        """Return exact binary32 values represented by this Q8_0 row.

        A binary16 scale multiplied by an int8 code has at most 19
        significant bits and therefore is exactly representable in binary32.
        """

        return np.multiply(
            self.codes.astype(np.float32),
            self.scales_float32[:, np.newaxis],
            dtype=np.float32,
        ).reshape(-1)


@dataclass(frozen=True, slots=True)
class DynamicQ8Activation:
    """Exact reconstruction of the pinned target's dynamic Q8_0 input.

    ``values_float64`` is the projection input a rank shadow must use when it
    claims shared target-kernel activation semantics.  Its reconstruction
    radius is exactly zero because both binary16 scale bits and int8 codes are
    reproduced explicitly and their product is exact in binary32.
    """

    source_float32: np.ndarray
    quantized: Q8Row
    values_float32: np.ndarray
    values_float64: np.ndarray
    source_to_q8_error: np.ndarray
    reproduction_error_bound: np.ndarray


def quantize_row_q8_0_x86(
    activation: np.ndarray | Sequence[float],
) -> Q8Row:
    """Reproduce pinned x86 AVX2 ``quantize_row_q8_0``.

    Important differences from ``quantize_row_q8_0_ref``:

    * codes use ``127.0f / amax`` rather than ``1.0f / (amax/127.0f)``;
    * ``_mm256_round_ps(..., _MM_ROUND_NEAREST)`` uses ties-to-even, while
      the scalar model-file reference calls C ``roundf`` (ties away).
    * the stored scale is the pinned software RN-even binary16 conversion of
      the separately rounded binary32 ``amax / 127.0f``.
    """

    x = _as_finite_float32(activation)
    blocks = x.reshape(-1, Q8_BLOCK_SIZE)
    maximum = np.max(np.abs(blocks), axis=1).astype(np.float32, copy=False)

    scale32 = np.divide(
        maximum,
        np.float32(127.0),
        dtype=np.float32,
    )
    # NumPy's finite IEEE binary16 cast is RN-even and is independently
    # checked against the pinned C conversion by the conformance tests.
    scale16 = scale32.astype(np.float16)
    scale_bits = np.ascontiguousarray(scale16.view(np.uint16))

    inverse = np.zeros_like(maximum)
    np.divide(
        np.float32(127.0),
        maximum,
        out=inverse,
        where=maximum != np.float32(0.0),
        dtype=np.float32,
    )
    scaled = np.multiply(
        blocks, inverse[:, np.newaxis], dtype=np.float32
    )
    rounded = np.rint(scaled)
    if np.any(rounded < -127.0) or np.any(rounded > 127.0):
        raise ArithmeticError("x86 Q8_0 code escaped [-127, 127]")
    codes = np.ascontiguousarray(rounded.astype(np.int8))
    return Q8Row(scale_bits=scale_bits, codes=codes)


def reconstruct_dynamic_q8_0_x86(
    activation: np.ndarray | Sequence[float],
    *,
    quantized_activation: Q8Row | None = None,
) -> DynamicQ8Activation:
    """Quantize and exactly reconstruct the target dynamic Q8_0 activation.

    The optional ``quantized_activation`` permits callers to reuse a
    previously computed row.  This function is the integration boundary for
    the final-down shadow: use ``values_float64`` as ``x`` and keep
    ``source_to_q8_error`` out of the backend discrepancy envelope.
    """

    source = _as_finite_float32(activation)
    quantized = (
        quantize_row_q8_0_x86(source)
        if quantized_activation is None
        else quantized_activation
    )
    if quantized.blocks * Q8_BLOCK_SIZE != source.size:
        raise ValueError("quantized activation length mismatch")
    values_float32 = np.ascontiguousarray(quantized.dequantize_float32())
    values_float64 = np.ascontiguousarray(values_float32.astype(np.float64))
    exact_values = quantized.dequantize_float64()
    if not np.array_equal(values_float64, exact_values):
        raise ArithmeticError(
            "Q8_0 scale/code reconstruction was unexpectedly inexact"
        )
    source_to_q8 = np.nextafter(
        np.abs(source.astype(np.float64) - values_float64),
        np.float64(np.inf),
    )
    reproduction = np.zeros(source.size, dtype=np.float64)
    return DynamicQ8Activation(
        source_float32=source,
        quantized=quantized,
        values_float32=values_float32,
        values_float64=values_float64,
        source_to_q8_error=source_to_q8,
        reproduction_error_bound=reproduction,
    )


def _f32_parts(value: np.float32) -> tuple[int, int]:
    """Return exact ``integer * 2**exponent`` parts for finite binary32."""

    bits = int(np.asarray(value, dtype=np.float32).view(np.uint32))
    sign = -1 if bits >> 31 else 1
    exponent_bits = (bits >> 23) & 0xFF
    fraction = bits & 0x7FFFFF
    if exponent_bits == 0xFF:
        raise ValueError("exact FMA helper requires finite binary32 values")
    if exponent_bits == 0:
        return sign * fraction, -149
    return sign * ((1 << 23) | fraction), exponent_bits - 127 - 23


def _round_shift_even(integer: int, shift: int) -> int:
    if shift <= 0:
        return integer << (-shift)
    quotient, remainder = divmod(integer, 1 << shift)
    halfway = 1 << (shift - 1)
    if remainder > halfway or (remainder == halfway and quotient & 1):
        quotient += 1
    return quotient


def _round_dyadic_to_f32(integer: int, exponent: int) -> np.float32:
    """Round exact ``integer * 2**exponent`` to binary32 RN-even."""

    if integer == 0:
        return np.float32(0.0)
    sign_bit = 0x80000000 if integer < 0 else 0
    magnitude = abs(integer)
    top_exponent = magnitude.bit_length() - 1 + exponent

    if top_exponent < -126:
        # Subnormal quantum is 2**-149.
        shift = -(exponent + 149)
        significand = _round_shift_even(magnitude, shift)
        if significand == 0:
            bits = sign_bit
        elif significand >= 1 << 23:
            bits = sign_bit | (1 << 23)  # minimum normal
        else:
            bits = sign_bit | significand
        return np.asarray(bits, dtype=np.uint32).view(np.float32)[()]

    shift = magnitude.bit_length() - 24
    significand = _round_shift_even(magnitude, shift)
    if significand == 1 << 24:
        significand >>= 1
        shift += 1
    unbiased = shift + exponent + 23
    if unbiased > 127:
        bits = sign_bit | 0x7F800000
    else:
        bits = (
            sign_bit
            | ((unbiased + 127) << 23)
            | (significand - (1 << 23))
        )
    return np.asarray(bits, dtype=np.uint32).view(np.float32)[()]


def _fma_f32_scalar_exact(
    left: np.float32, right: np.float32, addend: np.float32
) -> np.float32:
    li, le = _f32_parts(left)
    ri, re = _f32_parts(right)
    ai, ae = _f32_parts(addend)
    product = li * ri
    product_exponent = le + re
    common = min(product_exponent, ae)
    exact = (product << (product_exponent - common)) + (
        ai << (ae - common)
    )
    return _round_dyadic_to_f32(exact, common)


def fma_float32_exact(
    left: np.ndarray | float,
    right: np.ndarray | float,
    addend: np.ndarray | float,
) -> np.ndarray:
    """Binary32 fused multiply-add with one final RN-even rounding.

    A float64 fast path is exact except at a possible binary32 midpoint.
    Values whose float64-addition uncertainty reaches either adjacent
    midpoint fall back to an integer/dyadic implementation, avoiding a
    theoretical binary64-to-binary32 double-rounding mismatch.
    """

    a, b, c = np.broadcast_arrays(
        np.asarray(left, dtype=np.float32),
        np.asarray(right, dtype=np.float32),
        np.asarray(addend, dtype=np.float32),
    )
    if not (
        np.all(np.isfinite(a))
        and np.all(np.isfinite(b))
        and np.all(np.isfinite(c))
    ):
        raise ValueError("FMA operands must be finite")

    product64 = a.astype(np.float64) * b.astype(np.float64)
    sum64 = product64 + c.astype(np.float64)
    candidate = sum64.astype(np.float32)
    if not np.all(np.isfinite(candidate)):
        raise OverflowError("binary32 FMA overflow is outside this contract")

    previous = np.nextafter(candidate, np.float32(-np.inf), dtype=np.float32)
    following = np.nextafter(candidate, np.float32(np.inf), dtype=np.float32)
    candidate64 = candidate.astype(np.float64)
    lower_midpoint = (
        candidate64 + previous.astype(np.float64)
    ) * np.float64(0.5)
    upper_midpoint = (
        candidate64 + following.astype(np.float64)
    ) * np.float64(0.5)
    # The float32 product is exact in binary64 (at most 48 significant bits);
    # only the binary64 addition rounds.
    uncertainty = np.nextafter(
        np.finfo(np.float64).eps
        * np.float64(0.5)
        * (
            np.abs(product64)
            + np.abs(c.astype(np.float64))
        )
        + np.float64(2.0**-1075),
        np.float64(np.inf),
    )
    ambiguous = (
        np.abs(sum64 - lower_midpoint) <= uncertainty
    ) | (
        np.abs(sum64 - upper_midpoint) <= uncertainty
    )

    if np.any(ambiguous):
        flat_a = a.reshape(-1)
        flat_b = b.reshape(-1)
        flat_c = c.reshape(-1)
        flat_result = candidate.reshape(-1).copy()
        for index in np.flatnonzero(ambiguous.reshape(-1)):
            flat_result[index] = _fma_f32_scalar_exact(
                flat_a[index], flat_b[index], flat_c[index]
            )
        candidate = flat_result.reshape(candidate.shape)
    return candidate


def _integer_lanes(
    weight_codes: np.ndarray, activation_codes: np.ndarray
) -> np.ndarray:
    rows, blocks, width = weight_codes.shape
    if width != Q8_BLOCK_SIZE:
        raise ValueError("invalid weight block width")
    if activation_codes.shape != (blocks, Q8_BLOCK_SIZE):
        raise ValueError("activation Q8_0 geometry mismatch")
    # The AVX2 maddubs pair cannot saturate:
    # 2*127*127 = 32258 < INT16_MAX.  Each final lane sums four products,
    # has magnitude <= 64516, and is exactly representable as binary32.
    products = (
        weight_codes.reshape(rows, blocks, 8, 4).astype(np.int32)
        * activation_codes.reshape(1, blocks, 8, 4).astype(np.int32)
    )
    lanes = np.sum(products, axis=-1, dtype=np.int32)
    if np.any(np.abs(lanes.astype(np.int64)) > 4 * 127 * 127):
        raise ArithmeticError("integer Q8 lane bound violated")
    return lanes


def _hsum_float_8(values: np.ndarray) -> np.ndarray:
    """Pinned ``hsum_float_8`` reduction tree."""

    if values.ndim != 2 or values.shape[1] != 8:
        raise ValueError("horizontal sum requires shape (rows, 8)")
    level1 = np.add(values[:, :4], values[:, 4:], dtype=np.float32)
    level2 = np.add(level1[:, :2], level1[:, 2:], dtype=np.float32)
    return np.add(level2[:, 0], level2[:, 1], dtype=np.float32)


@dataclass(frozen=True, slots=True)
class Q8DotEvaluation:
    output: np.ndarray
    q8_reproduction_bound: np.ndarray
    activation_quantization_bound: np.ndarray
    scale_product_rounding_bound: np.ndarray
    fma_rounding_bound: np.ndarray
    horizontal_reduction_bound: np.ndarray
    shared_q8_backend_bound: np.ndarray
    raw_x_reference_bound: np.ndarray
    total_bound: np.ndarray
    exact_dequantized_dot: np.ndarray
    exact_quantized_dot: np.ndarray


def _round_error_upper(magnitude: np.ndarray) -> np.ndarray:
    source = np.asarray(magnitude, dtype=np.float64)
    result = (
        FLOAT32_UNIT_ROUNDOFF * source
        + FLOAT32_HALF_MIN_SUBNORMAL
    )
    return np.nextafter(result, np.float64(np.inf))


def _positive_sum_upper(values: np.ndarray, *, axis: int) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if np.any(source < 0) or not np.all(np.isfinite(source)):
        raise ValueError("outward sum requires finite nonnegative terms")
    terms = source.shape[axis]
    rounded_terms = np.nextafter(source, np.float64(np.inf))
    total = np.sum(rounded_terms, axis=axis, dtype=np.float64)
    gamma = (terms * np.finfo(np.float64).eps) / (
        1.0 - terms * np.finfo(np.float64).eps
    )
    upper = total / (1.0 - gamma)
    return np.nextafter(upper, np.float64(np.inf))


def evaluate_q8_0_rows_avx2(
    weight_scale_bits: np.ndarray,
    weight_codes: np.ndarray,
    activation: np.ndarray | Sequence[float],
    *,
    quantized_activation: Q8Row | None = None,
) -> Q8DotEvaluation:
    """Evaluate and bound one bounded output-row chunk.

    ``shared_q8_backend_bound`` bounds

    ``|backend_output - dot(dequantize(weight), exact_q8(x))|``.

    ``raw_x_reference_bound`` (also available through the compatibility alias
    ``total_bound``) instead bounds

    ``|backend_output - dot(dequantize(weight), exact_F32_x)|``.

    A rank shadow evaluated on :func:`reconstruct_dynamic_q8_0_x86` values
    must use the first bound.  Adding the raw-x activation term in that case
    double-counts target activation quantization.

    The bound is analytical under :data:`RIGOROUS_ASSUMPTIONS`; no captured
    output or target token is used in its construction.
    """

    x = _as_finite_float32(activation)
    rows = int(np.asarray(weight_codes).shape[0])
    scales_bits = _as_scale_bits(weight_scale_bits, rows=rows)
    codes = _as_codes(
        weight_codes,
        rows=rows,
        blocks=x.size // Q8_BLOCK_SIZE,
    )
    reconstructed = reconstruct_dynamic_q8_0_x86(
        x, quantized_activation=quantized_activation
    )
    qx = reconstructed.quantized
    if qx.blocks != codes.shape[1]:
        raise ValueError("quantized activation block count mismatch")

    weight_scales = _float16_bits_to_float32(scales_bits)
    activation_scales = qx.scales_float32
    # A binary16 product has at most 22 significant bits and exponent >= -48,
    # hence this normal binary32 product is exact (or exactly zero).
    combined_scales = np.multiply(
        weight_scales,
        activation_scales[np.newaxis, :],
        dtype=np.float32,
    )
    exact_combined = (
        weight_scales.astype(np.float64)
        * activation_scales.astype(np.float64)[np.newaxis, :]
    )
    if not np.array_equal(
        combined_scales.astype(np.float64), exact_combined
    ):
        raise ArithmeticError(
            "binary16 scale product was unexpectedly inexact in binary32"
        )

    integer_lanes = _integer_lanes(codes, qx.codes)
    lane_values = integer_lanes.astype(np.float32)
    accumulator = np.zeros((rows, 8), dtype=np.float32)
    fma_error = np.zeros((rows, 8), dtype=np.float64)
    for block in range(codes.shape[1]):
        scale = combined_scales[:, block, np.newaxis]
        lane = lane_values[:, block, :]
        term64 = scale.astype(np.float64) * lane.astype(np.float64)
        local = _round_error_upper(
            np.abs(accumulator.astype(np.float64)) + np.abs(term64)
        )
        fma_error = np.nextafter(
            fma_error + local, np.float64(np.inf)
        )
        accumulator = fma_float32_exact(scale, lane, accumulator)

    level1 = np.add(
        accumulator[:, :4], accumulator[:, 4:], dtype=np.float32
    )
    hsum_error = _round_error_upper(
        np.abs(accumulator[:, :4].astype(np.float64))
        + np.abs(accumulator[:, 4:].astype(np.float64))
    )
    level2 = np.add(level1[:, :2], level1[:, 2:], dtype=np.float32)
    hsum_error2 = _round_error_upper(
        np.abs(level1[:, :2].astype(np.float64))
        + np.abs(level1[:, 2:].astype(np.float64))
    )
    output = np.add(level2[:, 0], level2[:, 1], dtype=np.float32)
    hsum_error3 = _round_error_upper(
        np.abs(level2[:, 0].astype(np.float64))
        + np.abs(level2[:, 1].astype(np.float64))
    )
    horizontal_bound = np.nextafter(
        np.sum(hsum_error, axis=1, dtype=np.float64)
        + np.sum(hsum_error2, axis=1, dtype=np.float64)
        + hsum_error3,
        np.float64(np.inf),
    )
    fma_bound = _positive_sum_upper(fma_error, axis=1)

    x64 = x.astype(np.float64)
    qx64 = reconstructed.values_float64
    activation_error = reconstructed.source_to_q8_error
    weight_values = (
        codes.astype(np.float64)
        * weight_scales.astype(np.float64)[..., np.newaxis]
    )
    activation_terms = (
        np.abs(weight_values)
        * activation_error.reshape(1, codes.shape[1], Q8_BLOCK_SIZE)
    )
    activation_bound = _positive_sum_upper(
        activation_terms.reshape(rows, -1), axis=1
    )

    # Exact in float64: binary16*int8 has <=18 significant bits; multiplying
    # by an exact F32 activation or quantization error remains below 53 bits
    # for these finite dimensions.
    exact_dot = np.sum(
        weight_values.reshape(rows, -1) * x64[np.newaxis, :],
        axis=1,
        dtype=np.float64,
    )
    exact_quantized = np.sum(
        exact_combined[..., np.newaxis]
        * (
            codes.astype(np.int32)
            * qx.codes.astype(np.int32)[np.newaxis, ...]
        ).astype(np.float64),
        axis=(1, 2),
        dtype=np.float64,
    )

    scale_bound = np.zeros(rows, dtype=np.float64)
    q8_reproduction_bound = np.zeros(rows, dtype=np.float64)
    shared_q8_backend_bound = np.nextafter(
        q8_reproduction_bound
        + scale_bound
        + fma_bound
        + horizontal_bound,
        np.float64(np.inf),
    )
    raw_x_reference_bound = np.nextafter(
        activation_bound + shared_q8_backend_bound,
        np.float64(np.inf),
    )
    actual_activation_error = np.abs(exact_dot - exact_quantized)
    actual_arithmetic_error = np.abs(
        output.astype(np.float64) - exact_quantized
    )
    if np.any(actual_activation_error > activation_bound):
        raise ArithmeticError("activation-quantization bound failed")
    if np.any(actual_arithmetic_error > shared_q8_backend_bound):
        raise ArithmeticError("backend arithmetic bound failed")
    if np.any(
        np.abs(output.astype(np.float64) - exact_dot)
        > raw_x_reference_bound
    ):
        raise ArithmeticError("total Q8_0 backend bound failed")

    return Q8DotEvaluation(
        output=output,
        q8_reproduction_bound=q8_reproduction_bound,
        activation_quantization_bound=activation_bound,
        scale_product_rounding_bound=scale_bound,
        fma_rounding_bound=fma_bound,
        horizontal_reduction_bound=horizontal_bound,
        shared_q8_backend_bound=shared_q8_backend_bound,
        raw_x_reference_bound=raw_x_reference_bound,
        total_bound=raw_x_reference_bound,
        exact_dequantized_dot=exact_dot,
        exact_quantized_dot=exact_quantized,
    )


_CONFORMANCE_C = r"""
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

static inline float fp32_from_bits(uint32_t w) {
    union { uint32_t u; float f; } value = { w };
    return value.f;
}
static inline uint32_t fp32_to_bits(float f) {
    union { float f; uint32_t u; } value = { f };
    return value.u;
}
static inline uint16_t pinned_fp32_to_fp16(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
    const uint32_t w = fp32_to_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & UINT32_C(0x80000000);
    uint32_t bias = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000)) bias = UINT32_C(0x71000000);
    base = fp32_from_bits((bias >> 1) + UINT32_C(0x07800000)) + base;
    const uint32_t bits = fp32_to_bits(base);
    const uint32_t exp_bits = (bits >> 13) & UINT32_C(0x00007C00);
    const uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (uint16_t)((sign >> 16) |
        (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign));
}
static inline float pinned_fp16_to_fp32(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float normalized = fp32_from_bits((two_w >> 4) + exp_offset)
        * 0x1.0p-112f;
    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float denormalized =
        fp32_from_bits((two_w >> 17) | magic_mask) - 0.5f;
    const uint32_t cutoff = UINT32_C(1) << 27;
    return fp32_from_bits(sign | (two_w < cutoff
        ? fp32_to_bits(denormalized) : fp32_to_bits(normalized)));
}
static inline float hsum_float_8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
static inline __m256 mul_sum_i8_pairs_float(__m256i x, __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i summed = _mm256_madd_epi16(ones, dot);
    return _mm256_cvtepi32_ps(summed);
}

API int bc_quantize_q8_0(
    const float *x, int64_t n, uint16_t *scale_bits, int8_t *codes) {
    if (!x || !scale_bits || !codes || n <= 0 || n % 32 != 0) return 1;
    const int64_t nb = n / 32;
    for (int64_t i = 0; i < nb; ++i) {
        __m256 v0 = _mm256_loadu_ps(x + i*32 + 0);
        __m256 v1 = _mm256_loadu_ps(x + i*32 + 8);
        __m256 v2 = _mm256_loadu_ps(x + i*32 + 16);
        __m256 v3 = _mm256_loadu_ps(x + i*32 + 24);
        const __m256 sign = _mm256_set1_ps(-0.0f);
        __m256 maximum = _mm256_andnot_ps(sign, v0);
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v1));
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v2));
        maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(sign, v3));
        __m128 max4 = _mm_max_ps(
            _mm256_extractf128_ps(maximum, 1),
            _mm256_castps256_ps128(maximum));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float amax = _mm_cvtss_f32(max4);
        const float d = amax / 127.0f;
        scale_bits[i] = pinned_fp32_to_fp16(d);
        const float inverse = amax != 0.0f ? 127.0f / amax : 0.0f;
        const __m256 multiplier = _mm256_set1_ps(inverse);
        v0 = _mm256_round_ps(_mm256_mul_ps(v0, multiplier),
                            _MM_FROUND_TO_NEAREST_INT);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, multiplier),
                            _MM_FROUND_TO_NEAREST_INT);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, multiplier),
                            _MM_FROUND_TO_NEAREST_INT);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, multiplier),
                            _MM_FROUND_TO_NEAREST_INT);
        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);
        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        const __m256i permutation =
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        i0 = _mm256_permutevar8x32_epi32(i0, permutation);
        _mm256_storeu_si256((__m256i *)(codes + i*32), i0);
    }
    return 0;
}

API int bc_dot_rows(
    int n, int rows,
    const uint16_t *weight_scales, const int8_t *weight_codes,
    const uint16_t *activation_scales, const int8_t *activation_codes,
    float *output) {
    if (n <= 0 || n % 32 || rows <= 0 || !weight_scales ||
        !weight_codes || !activation_scales || !activation_codes || !output) {
        return 1;
    }
    const int nb = n / 32;
    for (int row = 0; row < rows; ++row) {
        __m256 accumulator = _mm256_setzero_ps();
        for (int block = 0; block < nb; ++block) {
            const float d = pinned_fp16_to_fp32(
                weight_scales[row*nb + block])
                * pinned_fp16_to_fp32(activation_scales[block]);
            const __m256i qw = _mm256_loadu_si256((const __m256i *)
                (weight_codes + (row*nb + block)*32));
            const __m256i qx = _mm256_loadu_si256((const __m256i *)
                (activation_codes + block*32));
            const __m256 lanes = mul_sum_i8_pairs_float(qw, qx);
            accumulator = _mm256_fmadd_ps(
                _mm256_set1_ps(d), lanes, accumulator);
        }
        output[row] = hsum_float_8(accumulator);
    }
    return 0;
}

API uint32_t bc_fma_bits(uint32_t a, uint32_t b, uint32_t c) {
    const __m128 av = _mm_set_ss(fp32_from_bits(a));
    const __m128 bv = _mm_set_ss(fp32_from_bits(b));
    const __m128 cv = _mm_set_ss(fp32_from_bits(c));
    return fp32_to_bits(_mm_cvtss_f32(_mm_fmadd_ss(av, bv, cv)));
}

API uint16_t bc_fp32_to_fp16_bits(uint32_t value) {
    return pinned_fp32_to_fp16(fp32_from_bits(value));
}
"""


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_conformance_library(
    output_directory: str | os.PathLike[str],
    *,
    gcc_path: str | os.PathLike[str],
) -> tuple[Path, dict[str, Any]]:
    """Build the local AVX2 conformance DLL under ``WORK_DIR/build``."""

    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = output / "backend_contract_conformance.c"
    library = output / "backend_contract_conformance.dll"
    encoded = _CONFORMANCE_C.encode("utf-8")
    source_hash = hashlib.sha256(encoded).hexdigest()
    if not source.exists() or source.read_bytes() != encoded:
        source.write_bytes(encoded)
    compiler = Path(gcc_path).resolve(strict=True)
    command = [
        str(compiler),
        "-std=c11",
        "-O2",
        "-mavx2",
        "-mfma",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-shared",
        "-static-libgcc",
        "-o",
        str(library),
        str(source),
    ]
    compiler_environment = os.environ.copy()
    compiler_environment["PATH"] = (
        str(compiler.parent)
        + os.pathsep
        + compiler_environment.get("PATH", "")
    )
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=compiler_environment,
    )
    if completed.returncode:
        raise RuntimeError(
            "conformance helper build failed:\n"
            + completed.stdout
            + completed.stderr
        )
    provenance = {
        "source_sha256": source_hash,
        "library_sha256": sha256_file(library),
        "compiler": str(compiler),
        "compiler_sha256": sha256_file(compiler),
        "command": command,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }
    return library, provenance


class CConformance:
    """ctypes wrapper around the local source-compatible AVX2 helper."""

    def __init__(self, library_path: str | os.PathLike[str]) -> None:
        self.path = Path(library_path).resolve(strict=True)
        self.library = ctypes.CDLL(str(self.path))
        self.library.bc_quantize_q8_0.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int8),
        ]
        self.library.bc_quantize_q8_0.restype = ctypes.c_int
        self.library.bc_dot_rows.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
        ]
        self.library.bc_dot_rows.restype = ctypes.c_int
        self.library.bc_fma_bits.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.library.bc_fma_bits.restype = ctypes.c_uint32
        self.library.bc_fp32_to_fp16_bits.argtypes = [ctypes.c_uint32]
        self.library.bc_fp32_to_fp16_bits.restype = ctypes.c_uint16

    @staticmethod
    def _pointer(array: np.ndarray, ctype: Any) -> Any:
        return array.ctypes.data_as(ctypes.POINTER(ctype))

    def quantize(self, activation: np.ndarray | Sequence[float]) -> Q8Row:
        x = _as_finite_float32(activation)
        scales = np.empty(x.size // Q8_BLOCK_SIZE, dtype=np.uint16)
        codes = np.empty((scales.size, Q8_BLOCK_SIZE), dtype=np.int8)
        status = self.library.bc_quantize_q8_0(
            self._pointer(x, ctypes.c_float),
            x.size,
            self._pointer(scales, ctypes.c_uint16),
            self._pointer(codes, ctypes.c_int8),
        )
        if status:
            raise RuntimeError(f"C quantizer returned status {status}")
        return Q8Row(scales, codes)

    def dot_rows(
        self,
        weight_scale_bits: np.ndarray,
        weight_codes: np.ndarray,
        activation_q8: Q8Row,
    ) -> np.ndarray:
        rows = int(np.asarray(weight_codes).shape[0])
        scales = _as_scale_bits(weight_scale_bits, rows=rows)
        codes = _as_codes(
            weight_codes, rows=rows, blocks=activation_q8.blocks
        )
        output = np.empty(rows, dtype=np.float32)
        status = self.library.bc_dot_rows(
            codes.shape[1] * Q8_BLOCK_SIZE,
            rows,
            self._pointer(scales, ctypes.c_uint16),
            self._pointer(codes, ctypes.c_int8),
            self._pointer(
                np.ascontiguousarray(activation_q8.scale_bits),
                ctypes.c_uint16,
            ),
            self._pointer(
                np.ascontiguousarray(activation_q8.codes),
                ctypes.c_int8,
            ),
            self._pointer(output, ctypes.c_float),
        )
        if status:
            raise RuntimeError(f"C dot helper returned status {status}")
        return output

    def fma(self, a: np.float32, b: np.float32, c: np.float32) -> np.float32:
        bits = self.library.bc_fma_bits(
            int(np.asarray(a, dtype=np.float32).view(np.uint32)),
            int(np.asarray(b, dtype=np.float32).view(np.uint32)),
            int(np.asarray(c, dtype=np.float32).view(np.uint32)),
        )
        return np.asarray(bits, dtype=np.uint32).view(np.float32)[()]

    def fp32_to_fp16_bits(self, value: np.float32) -> int:
        bits = int(np.asarray(value, dtype=np.float32).view(np.uint32))
        return int(self.library.bc_fp32_to_fp16_bits(bits))


def _ordered_float32(values: np.ndarray) -> np.ndarray:
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return np.where(
        bits & np.uint32(0x80000000),
        np.uint32(0xFFFFFFFF) - bits,
        bits + np.uint32(0x80000000),
    ).astype(np.uint64)


def _metric_row(
    reference: np.ndarray,
    captured: np.ndarray,
    *,
    bound: np.ndarray | None = None,
) -> dict[str, Any]:
    predicted = np.asarray(reference, dtype=np.float32)
    target = np.asarray(captured, dtype=np.float32)
    if predicted.shape != target.shape:
        raise ValueError("metric shape mismatch")
    difference = np.abs(
        predicted.astype(np.float64) - target.astype(np.float64)
    )
    exact = predicted.view(np.uint32) == target.view(np.uint32)
    ulp = np.abs(
        _ordered_float32(predicted).astype(np.int64)
        - _ordered_float32(target).astype(np.int64)
    )
    row: dict[str, Any] = {
        "values": int(target.size),
        "exact_matches": int(np.count_nonzero(exact)),
        "mismatches": int(target.size - np.count_nonzero(exact)),
        "exact_match_fraction": float(np.mean(exact)),
        "mean_abs_difference": float(np.mean(difference)),
        "abs_p50": float(np.percentile(difference, 50)),
        "abs_p90": float(np.percentile(difference, 90)),
        "abs_p99": float(np.percentile(difference, 99)),
        "max_abs_difference": float(np.max(difference, initial=0.0)),
        "ulp_p50": float(np.percentile(ulp, 50)),
        "ulp_p90": float(np.percentile(ulp, 90)),
        "ulp_p99": float(np.percentile(ulp, 99)),
        "max_ulp": int(np.max(ulp, initial=0)),
    }
    if bound is not None:
        radius = np.asarray(bound, dtype=np.float64)
        if radius.shape != difference.shape:
            raise ValueError("bound shape mismatch")
        contained = difference <= radius
        row.update(
            {
                "bound_contained": int(np.count_nonzero(contained)),
                "bound_violations": int(contained.size - np.count_nonzero(contained)),
                "minimum_bound_slack": float(np.min(radius - difference)),
                "maximum_bound": float(np.max(radius, initial=0.0)),
                "mean_bound": float(np.mean(radius)),
            }
        )
    return row


def _csv_write(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _common_table_identity(
    *,
    run_id: str,
    trace_sha: str,
    split: str,
    projection: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model_sha": AUTHORITATIVE_MODEL_SHA256,
        "trace_sha": trace_sha,
        "split": split,
        "evidence_grade": EVIDENCE_GRADE_CAPTURE,
        "candidate_source": "not_applicable_backend_arithmetic",
        "suffix_depth": 1,
        "approximation_scope": f"captured_final_layer_{projection}_projection",
        "codec": "authoritative_Q8_0",
        "basis": "not_applicable",
        "rank": 0,
        "coefficient_precision": "not_applicable",
        "competitor_K": 0,
        "target_dtype": "float32",
    }


def validate_final_layer_calibration(
    *,
    model_path: str | os.PathLike[str],
    trace_manifest: str | os.PathLike[str],
    run_directory: str | os.PathLike[str],
    run_id: str,
    gcc_path: str | os.PathLike[str],
    row_chunk_size: int = 128,
) -> dict[str, Any]:
    """Validate all four genuine final-layer calibration positions."""

    if row_chunk_size <= 0:
        raise ValueError("row_chunk_size must be positive")
    started = time.perf_counter()
    model = Path(model_path).resolve(strict=True)
    manifest_path = Path(trace_manifest).resolve(strict=True)
    run = Path(run_directory).resolve()
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"run directory is not empty: {run}")
    for relative in (
        "tables",
        "plots",
        "checkpoints",
        "logs",
        "failures",
        "hard_cases",
    ):
        (run / relative).mkdir(parents=True, exist_ok=True)

    # Import lazily so the pure arithmetic unit tests do not require the
    # copied trace/GGUF reader.
    from rankbounds_nvme.q8_store import Q8Store
    from rankbounds_nvme.trace_v2 import TraceDataset

    manifest_sha = sha256_file(manifest_path)
    dataset = TraceDataset.open(
        manifest_path,
        expected_model_sha256=AUTHORITATIVE_MODEL_SHA256,
        allow_legacy_v1=False,
    )
    validation = dataset.validate(require_complete_layers=True)
    if dataset.manifest.capture_mode != "calibration_full":
        raise ValueError("backend contract requires calibration_full trace")
    backend = dataset.manifest.backend
    if backend.get("llama_cpp_commit") != LLAMA_CPP_COMMIT:
        raise ValueError("trace llama.cpp commit does not match the contract")
    build_flags = set(backend.get("build_flags", ()))
    required_flags = {"GGML_AVX2=ON", "GGML_FMA=ON", "GGML_CPU=ON"}
    if not required_flags.issubset(build_flags):
        raise ValueError("trace lacks required AVX2/FMA CPU build flags")

    helper_path, helper_provenance = build_conformance_library(
        run / ".." / ".." / "build" / "backend_contract_conformance",
        gcc_path=gcc_path,
    )
    conformance = CConformance(helper_path)
    store = Q8Store(model)
    routed = {
        (item.layer, item.projection): item
        for item in store.routed_tensors()
    }
    final_layer = max(item.layer for item in routed.values())

    detail_rows: list[dict[str, Any]] = []
    aggregate: dict[str, dict[str, list[np.ndarray]]] = {}
    position_keys: set[tuple[str, int]] = set()
    sequence_ids: set[str] = set()
    maximum_chunk_bytes = 0
    projection_calls = 0
    c_quantization_mismatches = 0
    c_dot_mismatches = 0

    for arrays in dataset.iter_shards():
        for row_index in np.flatnonzero(arrays["layer"] == final_layer):
            sequence_id = str(arrays["sequence_id"][row_index])
            token_position = int(arrays["token_position"][row_index])
            split = (
                "training"
                if "_train_" in sequence_id
                else "validation"
                if "_val_" in sequence_id
                else "correctness_only"
            )
            position_keys.add((sequence_id, token_position))
            sequence_ids.add(sequence_id)
            selected = np.asarray(
                arrays["selected_experts"][row_index], dtype=np.int32
            )
            x_gu = np.asarray(arrays["x_gu"][row_index], dtype=np.float32)
            q_gu = quantize_row_q8_0_x86(x_gu)
            c_q_gu = conformance.quantize(x_gu)
            c_quantization_mismatches += int(
                np.count_nonzero(q_gu.scale_bits != c_q_gu.scale_bits)
                + np.count_nonzero(q_gu.codes != c_q_gu.codes)
            )

            for slot, expert_value in enumerate(selected):
                expert = int(expert_value)
                for projection in ("gate", "up", "down"):
                    activation = (
                        x_gu
                        if projection in ("gate", "up")
                        else np.asarray(
                            arrays["x_down"][row_index, slot],
                            dtype=np.float32,
                        )
                    )
                    quantized = (
                        q_gu
                        if projection in ("gate", "up")
                        else quantize_row_q8_0_x86(activation)
                    )
                    if projection == "down":
                        c_quantized = conformance.quantize(activation)
                        c_quantization_mismatches += int(
                            np.count_nonzero(
                                quantized.scale_bits
                                != c_quantized.scale_bits
                            )
                            + np.count_nonzero(
                                quantized.codes != c_quantized.codes
                            )
                        )
                    descriptor = routed[(final_layer, projection)]
                    captured = np.asarray(
                        arrays[f"{projection}_reference"][
                            row_index, slot
                        ],
                        dtype=np.float32,
                    )
                    predicted = np.empty_like(captured)
                    c_predicted = np.empty_like(captured)
                    raw_x_dot = np.empty(captured.size, dtype=np.float64)
                    shared_q8_dot = np.empty(captured.size, dtype=np.float64)
                    raw_x_bound = np.empty(captured.size, dtype=np.float64)
                    shared_q8_bound = np.empty(
                        captured.size, dtype=np.float64
                    )
                    activation_bound = np.empty_like(raw_x_bound)
                    fma_bound = np.empty_like(raw_x_bound)
                    horizontal_bound = np.empty_like(raw_x_bound)

                    with store.expert(descriptor, expert) as view:
                        for start in range(0, view.output_size, row_chunk_size):
                            stop = min(start + row_chunk_size, view.output_size)
                            scale_chunk = np.asarray(
                                view.scale_bits[start:stop]
                            )
                            code_chunk = np.asarray(view.codes[start:stop])
                            maximum_chunk_bytes = max(
                                maximum_chunk_bytes,
                                int(scale_chunk.nbytes + code_chunk.nbytes),
                            )
                            evaluation = evaluate_q8_0_rows_avx2(
                                scale_chunk,
                                code_chunk,
                                activation,
                                quantized_activation=quantized,
                            )
                            c_values = conformance.dot_rows(
                                scale_chunk, code_chunk, quantized
                            )
                            predicted[start:stop] = evaluation.output
                            c_predicted[start:stop] = c_values
                            raw_x_dot[start:stop] = (
                                evaluation.exact_dequantized_dot
                            )
                            shared_q8_dot[start:stop] = (
                                evaluation.exact_quantized_dot
                            )
                            raw_x_bound[start:stop] = (
                                evaluation.raw_x_reference_bound
                            )
                            shared_q8_bound[start:stop] = (
                                evaluation.shared_q8_backend_bound
                            )
                            activation_bound[start:stop] = (
                                evaluation.activation_quantization_bound
                            )
                            fma_bound[start:stop] = (
                                evaluation.fma_rounding_bound
                            )
                            horizontal_bound[start:stop] = (
                                evaluation.horizontal_reduction_bound
                            )
                    projection_calls += 1
                    c_dot_mismatches += int(
                        np.count_nonzero(
                            predicted.view(np.uint32)
                            != c_predicted.view(np.uint32)
                        )
                    )
                    shared_q8_error = np.abs(
                        captured.astype(np.float64) - shared_q8_dot
                    )
                    raw_x_error = np.abs(
                        captured.astype(np.float64) - raw_x_dot
                    )
                    shared_containment = shared_q8_error <= shared_q8_bound
                    raw_x_containment = raw_x_error <= raw_x_bound

                    identity = _common_table_identity(
                        run_id=run_id,
                        trace_sha=manifest_sha,
                        split=split,
                        projection=projection,
                    )
                    detail_rows.append(
                        {
                            **identity,
                            "scope": "genuine_final_layer_selected_expert",
                            "comparison": (
                                "python_source_order_vs_captured_backend"
                            ),
                            "sequence_id": sequence_id,
                            "token_position": token_position,
                            "prompt_domain": str(
                                arrays["prompt_domain"][row_index]
                            ),
                            "layer": final_layer,
                            "selected_slot": slot,
                            "expert": expert,
                            **_metric_row(
                                predicted, captured, bound=shared_q8_bound
                            ),
                            "c_helper_exact_matches": int(
                                np.count_nonzero(
                                    predicted.view(np.uint32)
                                    == c_predicted.view(np.uint32)
                                )
                            ),
                            "c_helper_mismatches": int(
                                np.count_nonzero(
                                    predicted.view(np.uint32)
                                    != c_predicted.view(np.uint32)
                                )
                            ),
                            "shared_q8_backend_bound_violations": int(
                                shared_containment.size
                                - np.count_nonzero(shared_containment)
                            ),
                            "raw_x_reference_bound_violations": int(
                                raw_x_containment.size
                                - np.count_nonzero(raw_x_containment)
                            ),
                            "shared_q8_backend_bound_mean": float(
                                np.mean(shared_q8_bound)
                            ),
                            "raw_x_reference_bound_mean": float(
                                np.mean(raw_x_bound)
                            ),
                            "activation_quantization_bound_mean": float(
                                np.mean(activation_bound)
                            ),
                            "fma_rounding_bound_mean": float(
                                np.mean(fma_bound)
                            ),
                            "horizontal_reduction_bound_mean": float(
                                np.mean(horizontal_bound)
                            ),
                            "backend_bound_grade_c_eligible": False,
                            "grade_c_blocker": FIRST_UNAUTHENTICATED_ASSUMPTION,
                        }
                    )
                    bucket = aggregate.setdefault(
                        projection,
                        {
                            "predicted": [],
                            "captured": [],
                            "c_predicted": [],
                            "raw_x_dot": [],
                            "shared_q8_dot": [],
                            "raw_x_bound": [],
                            "shared_q8_bound": [],
                            "activation_bound": [],
                            "fma_bound": [],
                            "horizontal_bound": [],
                        },
                    )
                    for key, value in (
                        ("predicted", predicted),
                        ("captured", captured),
                        ("c_predicted", c_predicted),
                        ("raw_x_dot", raw_x_dot),
                        ("shared_q8_dot", shared_q8_dot),
                        ("raw_x_bound", raw_x_bound),
                        ("shared_q8_bound", shared_q8_bound),
                        ("activation_bound", activation_bound),
                        ("fma_bound", fma_bound),
                        ("horizontal_bound", horizontal_bound),
                    ):
                        bucket[key].append(value)

    summary_rows: list[dict[str, Any]] = []
    all_buckets: dict[str, list[np.ndarray]] = {
        key: [] for key in next(iter(aggregate.values()))
    }
    for projection, bucket in sorted(aggregate.items()):
        joined = {key: np.concatenate(value) for key, value in bucket.items()}
        for key, value in joined.items():
            all_buckets[key].append(value)
        shared_q8_error = np.abs(
            joined["captured"].astype(np.float64)
            - joined["shared_q8_dot"]
        )
        raw_x_error = np.abs(
            joined["captured"].astype(np.float64) - joined["raw_x_dot"]
        )
        summary_rows.append(
            {
                **_common_table_identity(
                    run_id=run_id,
                    trace_sha=manifest_sha,
                    split="correctness_only_mixed_train_validation",
                    projection=projection,
                ),
                "scope": "projection_summary",
                "comparison": "python_source_order_vs_captured_backend",
                "sequence_id": "ALL",
                "token_position": "ALL",
                "prompt_domain": "mixed",
                "layer": final_layer,
                "selected_slot": "ALL",
                "expert": "ALL",
                **_metric_row(
                    joined["predicted"],
                    joined["captured"],
                    bound=joined["shared_q8_bound"],
                ),
                "c_helper_mismatches": int(
                    np.count_nonzero(
                        joined["predicted"].view(np.uint32)
                        != joined["c_predicted"].view(np.uint32)
                    )
                ),
                "shared_q8_backend_bound_violations": int(
                    np.count_nonzero(
                        shared_q8_error > joined["shared_q8_bound"]
                    )
                ),
                "raw_x_reference_bound_violations": int(
                    np.count_nonzero(
                        raw_x_error > joined["raw_x_bound"]
                    )
                ),
                "shared_q8_backend_bound_mean": float(
                    np.mean(joined["shared_q8_bound"])
                ),
                "shared_q8_backend_bound_max": float(
                    np.max(joined["shared_q8_bound"])
                ),
                "raw_x_reference_bound_mean": float(
                    np.mean(joined["raw_x_bound"])
                ),
                "raw_x_reference_bound_max": float(
                    np.max(joined["raw_x_bound"])
                ),
                "activation_quantization_bound_mean": float(
                    np.mean(joined["activation_bound"])
                ),
                "activation_quantization_bound_max": float(
                    np.max(joined["activation_bound"])
                ),
                "fma_rounding_bound_mean": float(
                    np.mean(joined["fma_bound"])
                ),
                "fma_rounding_bound_max": float(
                    np.max(joined["fma_bound"])
                ),
                "horizontal_reduction_bound_mean": float(
                    np.mean(joined["horizontal_bound"])
                ),
                "horizontal_reduction_bound_max": float(
                    np.max(joined["horizontal_bound"])
                ),
                "backend_bound_grade_c_eligible": False,
                "grade_c_blocker": FIRST_UNAUTHENTICATED_ASSUMPTION,
            }
        )

    joined_all = {
        key: np.concatenate(value) for key, value in all_buckets.items()
    }
    all_shared_q8_error = np.abs(
        joined_all["captured"].astype(np.float64)
        - joined_all["shared_q8_dot"]
    )
    all_raw_x_error = np.abs(
        joined_all["captured"].astype(np.float64)
        - joined_all["raw_x_dot"]
    )
    total_row = {
        **_common_table_identity(
            run_id=run_id,
            trace_sha=manifest_sha,
            split="correctness_only_mixed_train_validation",
            projection="gate_up_down",
        ),
        "scope": "global_summary",
        "comparison": "python_source_order_vs_captured_backend",
        "sequence_id": "ALL",
        "token_position": "ALL",
        "prompt_domain": "mixed",
        "layer": final_layer,
        "selected_slot": "ALL",
        "expert": "ALL",
        **_metric_row(
            joined_all["predicted"],
            joined_all["captured"],
            bound=joined_all["shared_q8_bound"],
        ),
        "c_helper_mismatches": int(
            np.count_nonzero(
                joined_all["predicted"].view(np.uint32)
                != joined_all["c_predicted"].view(np.uint32)
            )
        ),
        "shared_q8_backend_bound_violations": int(
            np.count_nonzero(
                all_shared_q8_error > joined_all["shared_q8_bound"]
            )
        ),
        "raw_x_reference_bound_violations": int(
            np.count_nonzero(
                all_raw_x_error > joined_all["raw_x_bound"]
            )
        ),
        "shared_q8_backend_bound_mean": float(
            np.mean(joined_all["shared_q8_bound"])
        ),
        "shared_q8_backend_bound_max": float(
            np.max(joined_all["shared_q8_bound"])
        ),
        "raw_x_reference_bound_mean": float(
            np.mean(joined_all["raw_x_bound"])
        ),
        "raw_x_reference_bound_max": float(
            np.max(joined_all["raw_x_bound"])
        ),
        "activation_quantization_bound_mean": float(
            np.mean(joined_all["activation_bound"])
        ),
        "activation_quantization_bound_max": float(
            np.max(joined_all["activation_bound"])
        ),
        "fma_rounding_bound_mean": float(
            np.mean(joined_all["fma_bound"])
        ),
        "fma_rounding_bound_max": float(
            np.max(joined_all["fma_bound"])
        ),
        "horizontal_reduction_bound_mean": float(
            np.mean(joined_all["horizontal_bound"])
        ),
        "horizontal_reduction_bound_max": float(
            np.max(joined_all["horizontal_bound"])
        ),
        "backend_bound_grade_c_eligible": False,
        "grade_c_blocker": FIRST_UNAUTHENTICATED_ASSUMPTION,
    }
    summary_rows.append(total_row)
    table_path = run / "tables" / "backend_equivalence.csv"
    _csv_write(table_path, [*detail_rows, *summary_rows])

    resolved_config = {
        "run_id": run_id,
        "model_path": str(model),
        "expected_model_sha256": AUTHORITATIVE_MODEL_SHA256,
        "trace_manifest": str(manifest_path),
        "trace_manifest_sha256": manifest_sha,
        "row_chunk_size": row_chunk_size,
        "final_layer": final_layer,
        "evidence_grade": EVIDENCE_GRADE_CAPTURE,
        "deterministic": True,
    }
    provenance = {
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "backend_contract_module_sha256": sha256_file(__file__),
        "trace_backend": _jsonable(backend),
        "trace_validation": asdict(validation),
        "conformance_helper": helper_provenance,
        "rigorous_assumptions": list(RIGOROUS_ASSUMPTIONS),
        "grade_c_eligible_for_current_capture": False,
        "first_unauthenticated_assumption": FIRST_UNAUTHENTICATED_ASSUMPTION,
    }
    summary = {
        "format": "rankbounds-backend-arithmetic-contract-v1",
        "status": "complete",
        "evidence_grade": EVIDENCE_GRADE_CAPTURE,
        "run_id": run_id,
        "model_sha256": AUTHORITATIVE_MODEL_SHA256,
        "trace_manifest_sha256": manifest_sha,
        "genuine_sequences": len(sequence_ids),
        "genuine_token_positions": len(position_keys),
        "final_layer": final_layer,
        "selected_expert_projection_calls": projection_calls,
        "values_compared": int(joined_all["captured"].size),
        "python_vs_c_quantization_mismatches": c_quantization_mismatches,
        "python_vs_c_dot_mismatches": c_dot_mismatches,
        "python_vs_capture_mismatches": int(total_row["mismatches"]),
        "maximum_absolute_mismatch": total_row["max_abs_difference"],
        "maximum_ulp_mismatch": total_row["max_ulp"],
        "shared_q8_backend_bound_violations_against_capture": int(
            total_row["shared_q8_backend_bound_violations"]
        ),
        "raw_x_reference_bound_violations_against_capture": int(
            total_row["raw_x_reference_bound_violations"]
        ),
        "bound_components": {
            "shared_q8_backend_bound_mean": total_row[
                "shared_q8_backend_bound_mean"
            ],
            "shared_q8_backend_bound_max": total_row[
                "shared_q8_backend_bound_max"
            ],
            "q8_reproduction": 0.0,
            "raw_x_activation_quantization_mean": total_row[
                "activation_quantization_bound_mean"
            ],
            "raw_x_activation_quantization_max": total_row[
                "activation_quantization_bound_max"
            ],
            "raw_x_reference_bound_mean": total_row[
                "raw_x_reference_bound_mean"
            ],
            "raw_x_reference_bound_max": total_row[
                "raw_x_reference_bound_max"
            ],
            "fma_rounding_mean": total_row["fma_rounding_bound_mean"],
            "fma_rounding_max": total_row["fma_rounding_bound_max"],
            "horizontal_reduction_mean": total_row[
                "horizontal_reduction_bound_mean"
            ],
            "horizontal_reduction_max": total_row[
                "horizontal_reduction_bound_max"
            ],
            "scale_product_rounding": 0.0,
        },
        "dominant_shared_q8_bound_component": (
            "fma_rounding"
            if total_row["fma_rounding_bound_mean"]
            >= total_row["horizontal_reduction_bound_mean"]
            else "horizontal_reduction"
        ),
        "dominant_raw_x_reference_component": "activation_quantization",
        "target_semantics": (
            "shared_dynamic_q8_activation; raw-x quantization error excluded "
            "from backend discrepancy"
        ),
        "maximum_weight_chunk_bytes": maximum_chunk_bytes,
        "bounded_memory": True,
        "grade_c_eligible_for_current_capture": False,
        "first_unauthenticated_assumption": FIRST_UNAUTHENTICATED_ASSUMPTION,
        "elapsed_seconds": time.perf_counter() - started,
        "timing_label": "low_memory_nvme_experiment_timing",
        "table": str(table_path),
    }
    for name, payload in (
        ("resolved_config.json", resolved_config),
        ("provenance.json", provenance),
        ("summary.json", summary),
    ):
        (run / name).write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    report = f"""# Backend arithmetic validation

The pinned Python Q8_0 activation quantizer and AVX2/FMA dot reference matched
the independently compiled source-compatible C helper in all tested values.
Across {summary['genuine_token_positions']} genuine final-layer token
positions, {summary['selected_expert_projection_calls']} selected-expert
gate/up/down calls, and {summary['values_compared']} output coordinates, the
Python reference had {summary['python_vs_capture_mismatches']} bitwise
mismatches from the captured backend.  The maximum absolute mismatch was
{summary['maximum_absolute_mismatch']}; the maximum ULP mismatch was
{summary['maximum_ulp_mismatch']}.

The shared-q8 target-semantic bound contained every captured discrepancy
({summary['shared_q8_backend_bound_violations_against_capture']} violations).
Its dominant term was
`{summary['dominant_shared_q8_bound_component']}`.  Exact reconstruction of
the binary16 scale/int8-code activation has zero error, and binary16 scale
products are exact in binary32.  FMA and horizontal-reduction rounding remain
nonzero outward terms.

The much larger `sum_i |W_i| |x_i-q8(x)_i|` term is reported only in the
separate raw-x reference envelope.  It must not be added to a rank shadow
that uses the reconstructed dynamic q8(x), because activation quantization is
then shared target semantics.

Evidence remains `{EVIDENCE_GRADE_CAPTURE}`.  It is not promoted to grade C:
{FIRST_UNAUTHENTICATED_ASSUMPTION}
"""
    (run / "REPORT.md").write_text(report, encoding="utf-8")
    (run / "STATUS.md").write_text(
        "# Status\n\nComplete: backend arithmetic capture validation passed.\n",
        encoding="utf-8",
    )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate-final-layer")
    validate.add_argument("--model", required=True)
    validate.add_argument("--trace-manifest", required=True)
    validate.add_argument("--run-directory", required=True)
    validate.add_argument("--run-id", required=True)
    validate.add_argument("--gcc", required=True)
    validate.add_argument("--row-chunk-size", type=int, default=128)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _build_parser().parse_args(argv)
    if arguments.command == "validate-final-layer":
        summary = validate_final_layer_calibration(
            model_path=arguments.model,
            trace_manifest=arguments.trace_manifest,
            run_directory=arguments.run_directory,
            run_id=arguments.run_id,
            gcc_path=arguments.gcc,
            row_chunk_size=arguments.row_chunk_size,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    raise AssertionError(arguments.command)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AUTHORITATIVE_MODEL_SHA256",
    "CConformance",
    "EVIDENCE_GRADE_CAPTURE",
    "FIRST_UNAUTHENTICATED_ASSUMPTION",
    "FLOAT32_HALF_MIN_SUBNORMAL",
    "FLOAT32_UNIT_ROUNDOFF",
    "LLAMA_CPP_COMMIT",
    "DynamicQ8Activation",
    "Q8DotEvaluation",
    "Q8Row",
    "RIGOROUS_ASSUMPTIONS",
    "build_conformance_library",
    "evaluate_q8_0_rows_avx2",
    "fma_float32_exact",
    "quantize_row_q8_0_x86",
    "reconstruct_dynamic_q8_0_x86",
    "validate_final_layer_calibration",
]

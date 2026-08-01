"""Fail-closed compact encodings for nonnegative norm upper bounds.

The source norm is treated as an already outward-rounded binary64 reference.
Every encoder constructs a payload, decodes that payload through the deployed
decoder, and rejects it unless the decoded value is elementwise greater than
or equal to the reference.  Thus soundness does not depend on a statistical
quantization-error claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Final

import numpy as np


LOG_FRACTION_BITS: Final[int] = 5
LOG_STEPS: Final[int] = 1 << LOG_FRACTION_BITS
LOG_MIN_EXPONENT: Final[int] = -1022
LOG_MAX_EXPONENT: Final[int] = 1023
LOG_FINITE_CODE_MAX: Final[int] = (
    (LOG_MAX_EXPONENT - LOG_MIN_EXPONENT + 1) * LOG_STEPS
)
LOG_INFINITY_CODE: Final[int] = int(np.iinfo(np.uint16).max)


class CompactNormError(ValueError):
    """Raised when a compact norm record is malformed or underestimates."""


def _reference(value: Any, *, finite: bool = False) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if np.any(np.isnan(result)) or np.any(result < 0.0):
        raise CompactNormError("norm references must be nonnegative and non-NaN")
    if finite and np.any(~np.isfinite(result)):
        raise CompactNormError("encoding requires finite references")
    return result


def verify_upper_decode(reference: Any, decoded: Any) -> None:
    """Prove the deployed decode is an elementwise upper enclosure."""

    source = _reference(reference)
    upper = np.asarray(decoded, dtype=np.float64)
    if source.shape != upper.shape:
        raise CompactNormError("decoded shape differs from reference")
    bad = np.isnan(upper) | (upper < source)
    if np.any(bad):
        first = tuple(int(i) for i in np.argwhere(bad)[0])
        raise CompactNormError(
            f"decoded norm underestimates reference at {first}: "
            f"{upper[first]!r} < {source[first]!r}"
        )


def _float_upper(reference: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        encoded = reference.astype(dtype)
    decoded = encoded.astype(np.float64)
    needs_increment = np.isfinite(reference) & (decoded < reference)
    if np.any(needs_increment):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            incremented = np.nextafter(encoded, np.asarray(np.inf, dtype=dtype))
        encoded = np.where(needs_increment, incremented, encoded).astype(dtype)
    verify_upper_decode(reference, encoded.astype(np.float64))
    return encoded


def encode_float32_upper(value: Any) -> np.ndarray:
    return _float_upper(_reference(value), np.dtype(np.float32))


def decode_float32_upper(payload: Any) -> np.ndarray:
    encoded = np.asarray(payload, dtype=np.float32)
    if np.any(np.isnan(encoded)) or np.any(encoded < 0):
        raise CompactNormError("invalid FLOAT32_UPWARD payload")
    return encoded.astype(np.float64)


def encode_float16_upper(value: Any) -> np.ndarray:
    """Encode to the least binary16 value no smaller than the reference.

    Finite overflow decodes as ``+inf``.  Positive values below the minimum
    binary16 subnormal decode as that subnormal, never as zero.
    """

    return _float_upper(_reference(value), np.dtype(np.float16))


def decode_float16_upper(payload: Any) -> np.ndarray:
    encoded = np.asarray(payload, dtype=np.float16)
    if np.any(np.isnan(encoded)) or np.any(encoded < 0):
        raise CompactNormError("invalid FLOAT16_UPWARD payload")
    return encoded.astype(np.float64)


@dataclass(frozen=True)
class LogU16Encoding:
    codes: np.ndarray
    original_shape: tuple[int, ...]


def _decode_log_codes(codes: np.ndarray) -> np.ndarray:
    raw = np.asarray(codes, dtype=np.uint16)
    flat = raw.reshape(-1)
    result = np.empty(flat.size, dtype=np.float64)
    zero = flat == 0
    infinity = flat == LOG_INFINITY_CODE
    finite = ~(zero | infinity)
    if np.any(flat[finite] > LOG_FINITE_CODE_MAX):
        raise CompactNormError("reserved UINT16_LOG_UPPER code")
    result[zero] = 0.0
    result[infinity] = math.inf
    if np.any(finite):
        index = flat[finite].astype(np.int64) - 1
        exponent = LOG_MIN_EXPONENT + index // LOG_STEPS
        fraction = index % LOG_STEPS
        mantissa = 1.0 + fraction.astype(np.float64) / LOG_STEPS
        with np.errstate(over="ignore", under="ignore"):
            result[finite] = np.ldexp(mantissa, exponent)
    return result.reshape(raw.shape)


def encode_log_u16_upper(value: Any) -> LogU16Encoding:
    """Encode on an exact binary exponent plus 5-bit mantissa upper grid."""

    reference = _reference(value)
    flat = reference.reshape(-1)
    codes = np.zeros(flat.size, dtype=np.uint16)
    positive_finite = (flat > 0.0) & np.isfinite(flat)
    codes[np.isposinf(flat)] = np.uint16(LOG_INFINITY_CODE)
    if np.any(positive_finite):
        values = flat[positive_finite]
        _, frexp_exponent = np.frexp(values)
        exponent = np.maximum(frexp_exponent.astype(np.int64) - 1, LOG_MIN_EXPONENT)
        exponent = np.minimum(exponent, LOG_MAX_EXPONENT)
        with np.errstate(over="ignore", under="ignore"):
            normalized = np.ldexp(values, -exponent)
        fraction = np.ceil((normalized - 1.0) * LOG_STEPS).astype(np.int64)
        fraction = np.maximum(fraction, 0)
        carry = fraction >= LOG_STEPS
        exponent = exponent + carry.astype(np.int64)
        fraction = np.where(carry, 0, fraction)
        encoded = 1 + (exponent - LOG_MIN_EXPONENT) * LOG_STEPS + fraction
        encoded = np.where(
            (exponent > LOG_MAX_EXPONENT) | (encoded > LOG_FINITE_CODE_MAX),
            LOG_INFINITY_CODE,
            encoded,
        ).astype(np.uint16)
        codes[positive_finite] = encoded

    # Floating-point normalization can land one grid point low at a boundary.
    # Increment the integer code until the deployed decoder proves enclosure.
    decoded = _decode_log_codes(codes)
    low = np.isfinite(flat) & (decoded < flat)
    while np.any(low):
        current = codes[low].astype(np.uint32)
        current = np.where(current >= LOG_FINITE_CODE_MAX, LOG_INFINITY_CODE, current + 1)
        codes[low] = current.astype(np.uint16)
        decoded = _decode_log_codes(codes)
        low = np.isfinite(flat) & (decoded < flat)
    encoding = LogU16Encoding(codes.reshape(reference.shape), reference.shape)
    verify_upper_decode(reference, decode_log_u16_upper(encoding))
    return encoding


def decode_log_u16_upper(encoding: LogU16Encoding) -> np.ndarray:
    if not isinstance(encoding, LogU16Encoding):
        raise TypeError("expected LogU16Encoding")
    codes = np.asarray(encoding.codes, dtype=np.uint16)
    if codes.shape != encoding.original_shape:
        raise CompactNormError("log payload shape differs from metadata")
    return _decode_log_codes(codes)


@dataclass(frozen=True)
class SharedExponentU16Encoding:
    codes: np.ndarray
    exponents: np.ndarray
    overflow_groups: np.ndarray
    group_size: int
    original_shape: tuple[int, ...]


def _groups(size: int, group_size: int) -> range:
    return range((size + group_size - 1) // group_size)


def encode_shared_exponent_u16_upper(
    value: Any, *, group_size: int = 128
) -> SharedExponentU16Encoding:
    """Encode groups as ``uint16_mantissa * 2**signed_exponent``."""

    reference = _reference(value)
    if isinstance(group_size, bool) or int(group_size) != group_size or group_size <= 0:
        raise CompactNormError("group_size must be a positive integer")
    group_size = int(group_size)
    flat = reference.reshape(-1)
    codes = np.zeros(flat.size, dtype=np.uint16)
    count = (flat.size + group_size - 1) // group_size
    exponents = np.zeros(count, dtype=np.int16)
    overflow = np.zeros(count, dtype=np.bool_)
    for group in _groups(flat.size, group_size):
        start = group * group_size
        stop = min(flat.size, start + group_size)
        values = flat[start:stop]
        maximum = float(np.max(values)) if values.size else 0.0
        if maximum == 0.0:
            continue
        if math.isinf(maximum):
            overflow[group] = True
            codes[start:stop] = np.where(values == 0.0, 0, 65535).astype(np.uint16)
            continue
        exponent = max(-1074, math.frexp(maximum)[1] - 16)
        while True:
            scale = math.ldexp(1.0, exponent)
            with np.errstate(over="ignore", invalid="ignore"):
                proposed = np.ceil(values / scale)
            if np.all(proposed <= 65535):
                break
            exponent += 1
            if exponent > 1023:
                overflow[group] = True
                proposed = np.where(values == 0.0, 0, 65535)
                break
        if overflow[group]:
            codes[start:stop] = proposed.astype(np.uint16)
            exponents[group] = np.int16(1023)
            continue
        group_codes = proposed.astype(np.uint64)
        with np.errstate(over="ignore", under="ignore"):
            decoded = np.ldexp(group_codes.astype(np.float64), exponent)
        low = decoded < values
        while np.any(low):
            if np.any(group_codes[low] == 65535):
                exponent += 1
                scale = math.ldexp(1.0, exponent)
                group_codes = np.ceil(values / scale).astype(np.uint64)
            else:
                group_codes[low] += 1
            with np.errstate(over="ignore", under="ignore"):
                decoded = np.ldexp(group_codes.astype(np.float64), exponent)
            low = decoded < values
        codes[start:stop] = group_codes.astype(np.uint16)
        exponents[group] = np.int16(exponent)
    encoded = SharedExponentU16Encoding(
        codes.reshape(reference.shape), exponents, overflow, group_size, reference.shape
    )
    verify_upper_decode(reference, decode_shared_exponent_u16_upper(encoded))
    return encoded


def decode_shared_exponent_u16_upper(
    encoding: SharedExponentU16Encoding,
) -> np.ndarray:
    if not isinstance(encoding, SharedExponentU16Encoding):
        raise TypeError("expected SharedExponentU16Encoding")
    codes = np.asarray(encoding.codes, dtype=np.uint16)
    if codes.shape != encoding.original_shape or encoding.group_size <= 0:
        raise CompactNormError("shared-exponent payload shape differs")
    flat = codes.reshape(-1)
    count = (flat.size + encoding.group_size - 1) // encoding.group_size
    if encoding.exponents.shape != (count,) or encoding.overflow_groups.shape != (count,):
        raise CompactNormError("shared-exponent metadata shape differs")
    decoded = np.empty(flat.size, dtype=np.float64)
    for group in _groups(flat.size, encoding.group_size):
        start = group * encoding.group_size
        stop = min(flat.size, start + encoding.group_size)
        if bool(encoding.overflow_groups[group]):
            decoded[start:stop] = np.where(flat[start:stop] == 0, 0.0, math.inf)
        else:
            exponent = int(encoding.exponents[group])
            if exponent < -1074 or exponent > 1023:
                raise CompactNormError("shared exponent outside binary64 range")
            with np.errstate(over="ignore", under="ignore"):
                decoded[start:stop] = np.ldexp(
                    flat[start:stop].astype(np.float64), exponent
                )
    return decoded.reshape(encoding.original_shape)


@dataclass(frozen=True)
class BlockScaleU16Encoding:
    """Uint16 values with one upward binary32 scale per consecutive group."""

    codes: np.ndarray
    scales: np.ndarray
    overflow_groups: np.ndarray
    group_size: int
    original_shape: tuple[int, ...]


def encode_block_scale_u16_upper(
    value: Any, *, group_size: int = 128
) -> BlockScaleU16Encoding:
    reference = _reference(value)
    if isinstance(group_size, bool) or int(group_size) != group_size or group_size <= 0:
        raise CompactNormError("group_size must be a positive integer")
    group_size = int(group_size)
    flat = reference.reshape(-1)
    codes = np.zeros(flat.size, dtype=np.uint16)
    count = (flat.size + group_size - 1) // group_size
    scales = np.zeros(count, dtype=np.float32)
    overflow = np.zeros(count, dtype=np.bool_)
    for group in _groups(flat.size, group_size):
        start = group * group_size
        stop = min(flat.size, start + group_size)
        values = flat[start:stop]
        maximum = float(np.max(values)) if values.size else 0.0
        if maximum == 0.0:
            continue
        if math.isinf(maximum):
            overflow[group] = True
            scales[group] = np.float32(np.inf)
            codes[start:stop] = np.where(values == 0.0, 0, 65535).astype(np.uint16)
            continue
        desired = np.asarray([maximum / 65535.0], dtype=np.float64)
        scale = encode_float32_upper(desired)[0]
        if not np.isfinite(scale):
            overflow[group] = True
            scales[group] = np.float32(np.inf)
            codes[start:stop] = np.where(values == 0.0, 0, 65535).astype(np.uint16)
            continue
        if scale == 0.0:
            scale = np.nextafter(np.float32(0.0), np.float32(np.inf))
        group_codes = np.ceil(values / float(scale)).astype(np.uint64)
        if np.any(group_codes > 65535):
            scale = np.nextafter(scale, np.float32(np.inf))
            group_codes = np.ceil(values / float(scale)).astype(np.uint64)
        decoded = group_codes.astype(np.float64) * float(scale)
        low = decoded < values
        while np.any(low):
            if np.any(group_codes[low] == 65535):
                scale = np.nextafter(scale, np.float32(np.inf))
                if not np.isfinite(scale):
                    overflow[group] = True
                    break
                group_codes = np.ceil(values / float(scale)).astype(np.uint64)
            else:
                group_codes[low] += 1
            decoded = group_codes.astype(np.float64) * float(scale)
            low = decoded < values
        if overflow[group]:
            scales[group] = np.float32(np.inf)
            codes[start:stop] = np.where(values == 0.0, 0, 65535).astype(np.uint16)
        else:
            scales[group] = scale
            codes[start:stop] = group_codes.astype(np.uint16)
    encoded = BlockScaleU16Encoding(
        codes.reshape(reference.shape), scales, overflow, group_size, reference.shape
    )
    verify_upper_decode(reference, decode_block_scale_u16_upper(encoded))
    return encoded


def decode_block_scale_u16_upper(encoding: BlockScaleU16Encoding) -> np.ndarray:
    if not isinstance(encoding, BlockScaleU16Encoding):
        raise TypeError("expected BlockScaleU16Encoding")
    codes = np.asarray(encoding.codes, dtype=np.uint16)
    if codes.shape != encoding.original_shape or encoding.group_size <= 0:
        raise CompactNormError("block-scale payload shape differs")
    flat = codes.reshape(-1)
    count = (flat.size + encoding.group_size - 1) // encoding.group_size
    if encoding.scales.shape != (count,) or encoding.overflow_groups.shape != (count,):
        raise CompactNormError("block-scale metadata shape differs")
    if np.any(np.isnan(encoding.scales)) or np.any(encoding.scales < 0):
        raise CompactNormError("invalid block scale")
    result = np.empty(flat.size, dtype=np.float64)
    for group in _groups(flat.size, encoding.group_size):
        start = group * encoding.group_size
        stop = min(flat.size, start + encoding.group_size)
        if bool(encoding.overflow_groups[group]):
            result[start:stop] = np.where(flat[start:stop] == 0, 0.0, math.inf)
        else:
            result[start:stop] = (
                flat[start:stop].astype(np.float64) * float(encoding.scales[group])
            )
    return result.reshape(encoding.original_shape)


def encoded_payload_bytes(encoding: Any) -> int:
    """Logical bytes including scales/exponents and bit-packed overflow flags."""

    if isinstance(encoding, np.ndarray):
        return int(encoding.nbytes)
    if isinstance(encoding, LogU16Encoding):
        return int(encoding.codes.nbytes)
    if isinstance(encoding, SharedExponentU16Encoding):
        flags = (encoding.overflow_groups.size + 7) // 8
        return int(encoding.codes.nbytes + encoding.exponents.nbytes + flags)
    if isinstance(encoding, BlockScaleU16Encoding):
        flags = (encoding.overflow_groups.size + 7) // 8
        return int(encoding.codes.nbytes + encoding.scales.nbytes + flags)
    raise TypeError("unsupported compact norm encoding")


def encoding_checksum(encoding: Any) -> str:
    digest = hashlib.sha256()
    if isinstance(encoding, np.ndarray):
        digest.update(np.ascontiguousarray(encoding).tobytes())
    elif isinstance(encoding, LogU16Encoding):
        digest.update(np.ascontiguousarray(encoding.codes).tobytes())
    elif isinstance(encoding, SharedExponentU16Encoding):
        digest.update(np.ascontiguousarray(encoding.codes).tobytes())
        digest.update(np.ascontiguousarray(encoding.exponents).tobytes())
        digest.update(np.packbits(encoding.overflow_groups).tobytes())
    elif isinstance(encoding, BlockScaleU16Encoding):
        digest.update(np.ascontiguousarray(encoding.codes).tobytes())
        digest.update(np.ascontiguousarray(encoding.scales).tobytes())
        digest.update(np.packbits(encoding.overflow_groups).tobytes())
    else:
        raise TypeError("unsupported compact norm encoding")
    return digest.hexdigest()


__all__ = [
    "BlockScaleU16Encoding",
    "CompactNormError",
    "LogU16Encoding",
    "SharedExponentU16Encoding",
    "decode_block_scale_u16_upper",
    "decode_float16_upper",
    "decode_float32_upper",
    "decode_log_u16_upper",
    "decode_shared_exponent_u16_upper",
    "encode_block_scale_u16_upper",
    "encode_float16_upper",
    "encode_float32_upper",
    "encode_log_u16_upper",
    "encode_shared_exponent_u16_upper",
    "encoded_payload_bytes",
    "encoding_checksum",
    "verify_upper_decode",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise CompactNormError(f"refusing to write empty table {path.name}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_genuine_encoding_pilot(work_dir: Path, source_dir: Path) -> dict[str, Any]:
    """Audit every Pilot-A width-512 source norm through each compact codec.

    The source files are authenticated FLOAT32_UPWARD bounds.  Enclosing those
    files therefore also encloses the underlying exact norms.  No route centre,
    target, exact hidden correction, or test payload is read.
    """

    started = time.perf_counter()
    database = source_dir / "databases" / "pilot_a"
    files = sorted(database.glob("candidate_*_expert_*_block_512.f32"))
    if len(files) != 8:
        raise CompactNormError(f"expected eight Pilot-A width-512 streams, found {len(files)}")
    run_dir = work_dir / "runs" / "norm_encoding_pilot"
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    codecs = {
        "FLOAT32_UPWARD": (
            encode_float32_upper,
            decode_float32_upper,
        ),
        "FLOAT16_UPWARD": (
            encode_float16_upper,
            decode_float16_upper,
        ),
        "UINT16_LOG_UPPER": (
            encode_log_u16_upper,
            decode_log_u16_upper,
        ),
        "SHARED_EXPONENT_UINT16_G128": (
            lambda value: encode_shared_exponent_u16_upper(value, group_size=128),
            decode_shared_exponent_u16_upper,
        ),
        "BLOCK_SCALE_UINT16_G128": (
            lambda value: encode_block_scale_u16_upper(value, group_size=128),
            decode_block_scale_u16_upper,
        ),
    }
    audit_rows: list[dict[str, Any]] = []
    ratios: dict[str, list[np.ndarray]] = {key: [] for key in codecs}
    aggregate_bytes = {key: 0 for key in codecs}
    aggregate_failures = {key: 0 for key in codecs}
    overflow_counts = {key: 0 for key in codecs}
    reference_values = 0
    candidate_id: int | None = None
    for source_path in files:
        pieces = source_path.stem.split("_")
        candidate = int(pieces[1])
        expert = int(pieces[3])
        candidate_id = candidate if candidate_id is None else candidate_id
        if candidate != candidate_id:
            raise CompactNormError("Pilot-A files contain more than one candidate")
        reference_f32 = np.memmap(source_path, dtype=np.float32, mode="r")
        if reference_f32.shape != (248_320,):
            raise CompactNormError(f"unexpected norm stream geometry {source_path}")
        reference = np.asarray(reference_f32, dtype=np.float64)
        reference_values += reference.size
        source_sha = _sha256(source_path)
        for encoding_id, (encoder, decoder) in codecs.items():
            encoded = encoder(reference)
            decoded = decoder(encoded)
            failures = int(np.count_nonzero(decoded < reference))
            if failures:
                raise CompactNormError(f"{encoding_id} underestimated {failures} source norms")
            positive = reference > 0.0
            ratio = np.divide(
                decoded[positive],
                reference[positive],
                out=np.ones(np.count_nonzero(positive), dtype=np.float64),
            )
            ratios[encoding_id].append(ratio)
            payload = encoded_payload_bytes(encoded)
            aggregate_bytes[encoding_id] += payload
            aggregate_failures[encoding_id] += failures
            overflow_counts[encoding_id] += int(
                np.count_nonzero(np.isposinf(decoded) & np.isfinite(reference))
            )
            audit_rows.append(
                {
                    "run_id": "genuine_norm_encoding_pilot",
                    "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                    "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                    "split": "validation",
                    "sequence": "instruction_val_01",
                    "token_position": 0,
                    "candidate": candidate,
                    "expert": expert,
                    "starting_width": 512,
                    "current_width": 512,
                    "action_path": "encode_authenticated_width512_norm_stream",
                    "norm_encoding": encoding_id,
                    "page_layout": "expert_major_stream",
                    "D_stage": "D0",
                    "upper_factor_rank": "not_applicable",
                    "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
                    "complete_vocabulary_status": "all_248320_rows_including_candidate_zero",
                    "containment_status": "contained" if failures == 0 else "failed",
                    "test_opened_status": False,
                    "values": int(reference.size),
                    "source_sha256": source_sha,
                    "encoded_checksum": encoding_checksum(encoded),
                    "decode_underestimates": failures,
                    "finite_to_infinity": int(
                        np.count_nonzero(np.isposinf(decoded) & np.isfinite(reference))
                    ),
                    "payload_bytes": payload,
                    "inflation_p50": float(np.quantile(ratio, 0.50)) if ratio.size else 1.0,
                    "inflation_p95": float(np.quantile(ratio, 0.95)) if ratio.size else 1.0,
                    "inflation_p99": float(np.quantile(ratio, 0.99)) if ratio.size else 1.0,
                    "inflation_max": float(np.max(ratio)) if ratio.size else 1.0,
                }
            )
    result_rows: list[dict[str, Any]] = []
    source_float32_bytes = reference_values * 4
    for encoding_id in codecs:
        all_ratios = np.concatenate(ratios[encoding_id])
        encoded_bytes = aggregate_bytes[encoding_id]
        result_rows.append(
            {
                "run_id": "genuine_norm_encoding_pilot",
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "split": "validation",
                "sequence": "instruction_val_01",
                "token_position": 0,
                "candidate": candidate_id,
                "expert": "all_8_selected",
                "starting_width": 512,
                "current_width": 512,
                "action_path": "compact_norm_encoding_only",
                "norm_encoding": encoding_id,
                "page_layout": "expert_major_stream",
                "D_stage": "D0",
                "upper_factor_rank": "not_applicable",
                "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
                "complete_vocabulary_status": "all_248320_rows_x_8_experts",
                "containment_status": "contained",
                "test_opened_status": False,
                "values_audited": reference_values,
                "decode_underestimates": aggregate_failures[encoding_id],
                "finite_to_infinity": overflow_counts[encoding_id],
                "logical_payload_bytes": encoded_bytes,
                "source_float32_bytes": source_float32_bytes,
                "bytes_saved": source_float32_bytes - encoded_bytes,
                "payload_ratio_to_float32": encoded_bytes / source_float32_bytes,
                "inflation_p50": float(np.quantile(all_ratios, 0.50)),
                "inflation_p95": float(np.quantile(all_ratios, 0.95)),
                "inflation_p99": float(np.quantile(all_ratios, 0.99)),
                "inflation_max": float(np.max(all_ratios)),
                "coarse_survivor_increase": "not_evaluated_deployable_base_margin_not_persisted",
                "survivor_soundness": "decoded_radius_is_no_smaller_so_survivors_can_only_form_a_superset",
            }
        )

    # Reconstruct the *deployable* base-margin interval from G, h0, x_e, and
    # selected weights.  We deliberately do not use the persisted audit-only
    # route_centres/route_errors arrays.  The source loader keeps deployment
    # values in a separate dataclass; its attached audit object is never read.
    repo = work_dir.parents[1]
    source_src = str(source_dir / "src")
    if source_src not in sys.path:
        sys.path.insert(0, source_src)
    from blockwise_bounds import activation_block_l2_norms_upper
    from candidate_major_builder import nonnegative_product_upper, up
    from genuine_inputs import load_genuine_inputs
    from interval_dual_cache import open_folded_g
    from vocabulary_scan import base_margin_interval, scan_chunk

    g_path = (
        repo
        / "experiments"
        / "rankbounds_folded_mips_certificate_v1"
        / "databases"
        / "genuine_factor_validation"
        / "G_folded.f64"
    )
    g, g_auth = open_folded_g(g_path, verify_hash=False)
    if g_auth.sha256 != "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e":
        raise CompactNormError("folded G authentication differs")
    genuine = load_genuine_inputs(
        g=g,
        model_path=repo / "Qwen3.6-35B-A3B-Q8_0.gguf",
        trace_source=repo / "experiments" / "rankbounds_token_certification_v1",
        dual_source=repo / "experiments" / "rankbounds_signed_dual_atlas_v1",
        selection=(("instruction_val_01", 0),),
    )
    if len(genuine.deployment) != 1 or genuine.test_positions_opened != 0:
        raise CompactNormError("deployment-only Pilot-A selection differs")
    deployment_tokens = tuple(genuine.deployment)
    del genuine
    token = deployment_tokens[0]
    if token.candidate != candidate_id:
        raise CompactNormError("runtime candidate differs from norm database")
    for row in audit_rows + result_rows:
        row["model_sha"] = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
        row["trace_sha"] = token.trace_sha
    # Never bind genuine.audit to a local proof variable.
    base_centre, base_radius = base_margin_interval(
        token.base_scores, token.base_error, token.candidate
    )
    source_by_expert = {
        int(path.stem.split("_")[3]): path
        for path in files
    }
    ids = np.arange(248_320, dtype=np.int64)
    survivor_sets: dict[str, set[int]] = {}
    for encoding_id, (encoder, decoder) in codecs.items():
        route_radius = np.zeros(248_320, dtype=np.float64)
        for slot, expert_raw in enumerate(token.selected_experts):
            expert = int(expert_raw)
            reference = np.asarray(
                np.memmap(source_by_expert[expert], dtype=np.float32, mode="r"),
                dtype=np.float64,
            )
            decoded = decoder(encoder(reference))
            x_norm = activation_block_l2_norms_upper(
                token.activations[slot], 512, dtype=np.float64
            )[0]
            coefficient = nonnegative_product_upper(
                abs(float(token.routing_weights[slot])), float(x_norm)
            )
            contribution = nonnegative_product_upper(coefficient, decoded)
            route_radius = up(route_radius + contribution)
        scanned = scan_chunk(
            candidate=token.candidate,
            ids=ids,
            centre_margin=base_centre,
            base_radius=base_radius,
            correction_radius=route_radius,
        )
        survivor_sets[encoding_id] = set(int(value) for value in scanned.survivor_ids)
    reference_survivors = survivor_sets["FLOAT32_UPWARD"]
    if len(reference_survivors) != 72:
        raise CompactNormError(
            f"authenticated Pilot-A FLOAT32 survivor reproduction differs: {len(reference_survivors)}"
        )
    for row in result_rows:
        encoding_id = str(row["norm_encoding"])
        observed = survivor_sets[encoding_id]
        missed = reference_survivors - observed
        if missed:
            raise CompactNormError(f"{encoding_id} omitted {len(missed)} reference survivors")
        row["reference_float32_survivors"] = len(reference_survivors)
        row["decoded_survivors"] = len(observed)
        row["coarse_survivor_increase"] = len(observed) - len(reference_survivors)
        row["missed_reference_survivors"] = 0
        row["survivor_soundness"] = "conservative_superset_verified_from_deployable_base_margin"
    _write_csv(run_dir / "tables" / "norm_encoding_audit.csv", audit_rows)
    _write_csv(run_dir / "tables" / "norm_encoding_results.csv", result_rows)
    summary = {
        "schema": "rankbounds-adaptive-genuine-norm-encoding-pilot-v1",
        "status": "complete",
        "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
        "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
        "candidate": candidate_id,
        "model_sha": "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
        "trace_sha": token.trace_sha,
        "experts": 8,
        "vocabulary_rows": 248_320,
        "reference_values": reference_values,
        "reference_contract": "authenticated_source_FLOAT32_UPWARD",
        "decode_underestimates": aggregate_failures,
        "results": result_rows,
        "survivor_counts": {key: len(value) for key, value in survivor_sets.items()},
        "survivor_inflation_status": "measured_from_reconstructed_deployable_base_margin",
        "test_opened": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "resolved_config.json").write_text(
        json.dumps(
            {
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "encodings": list(codecs),
                "group_size": 128,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "provenance.json").write_text(
        json.dumps(
            {
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "source_files": [str(path) for path in files],
                "test_opened": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    status = "Complete: every decoded value enclosed its authenticated FLOAT32_UPWARD source norm."
    (run_dir / "STATUS.md").write_text(status + "\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(
        "# Genuine compact-norm pilot\n\n"
        + status
        + " Survivor inflation was measured from a freshly reconstructed deployable base-margin interval; no audit-only route centre/error was read.\n",
        encoding="utf-8",
    )
    (run_dir / "checkpoints" / "complete.json").write_text(
        json.dumps({"status": "complete", "test_opened": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _main() -> int:
    parser = argparse.ArgumentParser(description="Audit compact upward norm encodings")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = run_genuine_encoding_pilot(args.work_dir.resolve(), args.source_dir.resolve())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

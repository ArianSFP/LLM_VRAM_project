"""Sound chunked candidate-major direct-pair construction.

The deployment-facing routines in this module accept only static folded/model
data and a runtime candidate ID.  They deliberately have no argument capable
of receiving a completed hidden correction or target label.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Iterable, Mapping

import numpy as np


D = 2_048
W = 512
V = 248_320
MIN_SUBNORMAL = np.nextafter(np.float64(0.0), np.float64(np.inf))
FORBIDDEN_DEPLOYMENT_KEYS = frozenset(
    {
        "full_hidden",
        "direct_full_hidden",
        "correction_hidden",
        "exact_correction_hidden",
        "exact_final_residual_correction",
        "target",
        "target_token",
        "target_logits",
        "validation_label",
        "test_label",
    }
)


def reject_forbidden_deployment_inputs(values: Mapping[str, object]) -> None:
    forbidden = sorted(FORBIDDEN_DEPLOYMENT_KEYS.intersection(values))
    if forbidden:
        raise ValueError(f"forbidden deployment inputs: {', '.join(forbidden)}")


def up(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def down(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def gamma(operations: int) -> float:
    if operations < 0:
        raise ValueError("operation count must be nonnegative")
    unit = np.finfo(np.float64).eps / 2.0
    product = operations * unit
    if product >= 1.0:
        return math.inf
    return product / (1.0 - product)


def nonnegative_product_upper(left: object, right: object) -> np.ndarray:
    a, b = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    )
    if np.any(a < 0.0) or np.any(b < 0.0) or np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise ValueError("nonnegative finite inputs required")
    nominal = np.asarray(a * b, dtype=np.float64)
    result = np.nextafter(nominal, np.inf)
    return np.where((a == 0.0) | (b == 0.0), 0.0, result)


def nonnegative_sum_upper(values: object, *, axis: int | None = None) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    if np.any(source < 0.0) or np.any(~np.isfinite(source)):
        raise ValueError("nonnegative finite inputs required")
    count = source.size if axis is None else source.shape[axis]
    nominal = np.sum(source, axis=axis, dtype=np.float64)
    correction = gamma(max(count - 1, 0))
    if correction >= 1.0:
        return np.full_like(np.asarray(nominal), np.inf, dtype=np.float64)
    result = np.asarray(nominal / (1.0 - correction), dtype=np.float64)
    result = np.nextafter(result + count * MIN_SUBNORMAL, np.inf)
    if count == 0:
        result = np.zeros_like(result)
    return result


def nonnegative_matmul_upper(left: object, right: object) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("nonnegative matrix geometry mismatch")
    if np.any(a < 0.0) or np.any(b < 0.0) or np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise ValueError("nonnegative finite inputs required")
    nominal = np.asarray(a @ b, dtype=np.float64)
    correction = gamma(2 * a.shape[1] + 1)
    if correction >= 1.0:
        return np.full_like(nominal, np.inf)
    result = np.asarray(nominal / (1.0 - correction), dtype=np.float64)
    return np.nextafter(result + (2 * a.shape[1] + 1) * MIN_SUBNORMAL, np.inf)


def signed_matmul_interval(left: object, right: object) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("signed matrix geometry mismatch")
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise ValueError("finite inputs required")
    centre = np.asarray(a @ b, dtype=np.float64)
    magnitude = nonnegative_matmul_upper(np.abs(a), np.abs(b))
    rounding = nonnegative_product_upper(gamma(2 * a.shape[1] + 1), magnitude)
    radius = np.nextafter(
        rounding + (2 * a.shape[1] + 1) * MIN_SUBNORMAL,
        np.inf,
    )
    return centre, radius


def signed_matvec_interval(matrix: object, vector: object) -> tuple[np.ndarray, np.ndarray]:
    centre, radius = signed_matmul_interval(
        np.asarray(matrix, dtype=np.float64),
        np.asarray(vector, dtype=np.float64)[:, None],
    )
    return centre[:, 0], radius[:, 0]


def subtract_intervals(
    left_centre: object,
    left_radius: object,
    right_centre: object,
    right_radius: object,
) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(left_centre, dtype=np.float64)
    right = np.asarray(right_centre, dtype=np.float64)
    lr = np.asarray(left_radius, dtype=np.float64)
    rr = np.asarray(right_radius, dtype=np.float64)
    if left.shape != right.shape or lr.shape != left.shape or rr.shape != left.shape:
        raise ValueError("interval shapes differ")
    centre = np.asarray(left - right, dtype=np.float64)
    subtraction = np.nextafter(
        np.finfo(np.float64).eps * (np.abs(left) + np.abs(right)) + MIN_SUBNORMAL,
        np.inf,
    )
    radius = np.nextafter(lr + rr, np.inf)
    return centre, np.nextafter(radius + subtraction, np.inf)


def interval_absolute_upper(centre: object, radius: object) -> np.ndarray:
    c = np.asarray(centre, dtype=np.float64)
    r = np.asarray(radius, dtype=np.float64)
    if c.shape != r.shape or np.any(r < 0.0):
        raise ValueError("invalid interval")
    return np.nextafter(np.abs(c) + r, np.inf)


def l2_upper_nonnegative(values: object, *, axis: int | None = None) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    squares = nonnegative_product_upper(source, source)
    summed = nonnegative_sum_upper(squares, axis=axis)
    result = np.nextafter(np.sqrt(summed), np.inf)
    return np.where(summed == 0.0, 0.0, result)


@dataclass(frozen=True)
class CandidateSeed:
    candidate: int
    expert: int
    centre: np.ndarray
    radius: np.ndarray
    checksum: str


@dataclass(frozen=True)
class DirectPairChunk:
    candidate: int
    expert: int
    start: int
    stop: int
    centre: np.ndarray
    radius: np.ndarray
    absolute_upper: np.ndarray
    arithmetic_method: str
    centre_checksum: str
    radius_checksum: str
    record_checksum: str


@dataclass(frozen=True)
class ExpertTChunk:
    expert: int
    start: int
    stop: int
    centre: np.ndarray
    radius: np.ndarray
    centre_checksum: str
    radius_checksum: str


def _array_sha(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def candidate_seed(g_candidate: object, residual: object, *, candidate: int, expert: int) -> CandidateSeed:
    row = np.asarray(g_candidate, dtype=np.float64)
    matrix = np.asarray(residual, dtype=np.float64)
    if row.shape != (D,) or matrix.shape != (D, W):
        raise ValueError("candidate seed geometry mismatch")
    centre, radius = signed_matvec_interval(matrix.T, row)
    checksum = hashlib.sha256(
        json.dumps(
            {"candidate": int(candidate), "expert": int(expert)},
            sort_keys=True,
        ).encode("utf-8")
        + memoryview(np.ascontiguousarray(centre)).cast("B")
        + memoryview(np.ascontiguousarray(radius)).cast("B")
    ).hexdigest()
    return CandidateSeed(int(candidate), int(expert), centre, radius, checksum)


def build_direct_pair_chunk(
    g_chunk: object,
    residual: object,
    seed: CandidateSeed,
    *,
    start: int,
) -> DirectPairChunk:
    rows = np.asarray(g_chunk, dtype=np.float64)
    matrix = np.asarray(residual, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != D or matrix.shape != (D, W):
        raise ValueError("candidate-major chunk geometry mismatch")
    t = build_expert_t_chunk(rows, matrix, expert=seed.expert, start=start)
    return direct_pair_from_t_chunk(t, seed)


def build_expert_t_chunk(
    g_chunk: object,
    residual: object,
    *,
    expert: int,
    start: int,
) -> ExpertTChunk:
    rows = np.asarray(g_chunk, dtype=np.float64)
    matrix = np.asarray(residual, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != D or matrix.shape != (D, W):
        raise ValueError("expert T chunk geometry mismatch")
    t_centre, t_radius = signed_matmul_interval(rows, matrix)
    return ExpertTChunk(
        expert=int(expert),
        start=int(start),
        stop=int(start + rows.shape[0]),
        centre=t_centre,
        radius=t_radius,
        centre_checksum=_array_sha(t_centre),
        radius_checksum=_array_sha(t_radius),
    )


def direct_pair_from_t_chunk(t: ExpertTChunk, seed: CandidateSeed) -> DirectPairChunk:
    if t.expert != seed.expert:
        raise ValueError("expert T chunk and candidate seed differ")
    t_centre = np.asarray(t.centre, dtype=np.float64)
    t_radius = np.asarray(t.radius, dtype=np.float64)
    candidate_centre = np.broadcast_to(seed.centre, t_centre.shape)
    candidate_radius = np.broadcast_to(seed.radius, t_radius.shape)
    centre, radius = subtract_intervals(
        candidate_centre,
        candidate_radius,
        t_centre,
        t_radius,
    )
    magnitude = interval_absolute_upper(centre, radius)
    centre_sha = _array_sha(centre)
    radius_sha = _array_sha(radius)
    header = {
        "schema": "candidate-major-direct-pair-chunk-v1",
        "candidate": seed.candidate,
        "expert": seed.expert,
        "start": t.start,
        "stop": t.stop,
        "arithmetic": "binary64_centre_plus_gamma_outward_radius_v1",
        "centre_sha256": centre_sha,
        "radius_sha256": radius_sha,
    }
    record_sha = hashlib.sha256(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return DirectPairChunk(
        candidate=seed.candidate,
        expert=seed.expert,
        start=t.start,
        stop=t.stop,
        centre=centre,
        radius=radius,
        absolute_upper=magnitude,
        arithmetic_method=header["arithmetic"],
        centre_checksum=centre_sha,
        radius_checksum=radius_sha,
        record_checksum=record_sha,
    )


def block_norms_upper(absolute_upper: object, widths: Iterable[int]) -> dict[int, np.ndarray]:
    values = np.asarray(absolute_upper, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != W or np.any(values < 0.0):
        raise ValueError("absolute direct-pair rows must have shape [N,512]")
    requested = tuple(int(width) for width in widths)
    for width in requested:
        if width <= 0 or W % width:
            raise ValueError(f"invalid block width {width}")

    # Squaring is the dominant elementwise operation when all nested block
    # widths are evaluated.  Compute the same outward square enclosure once,
    # then apply the original per-width outward summation.  This is bitwise
    # equivalent to calling l2_upper_nonnegative for each width separately,
    # while avoiding nine redundant [N,512] squaring passes.
    squares = (
        nonnegative_product_upper(values, values)
        if any(width != 1 for width in requested)
        else None
    )
    result: dict[int, np.ndarray] = {}
    for width in requested:
        if width == 1:
            result[width] = np.nextafter(values, np.inf)
        else:
            assert squares is not None
            blocks = squares.reshape(values.shape[0], W // width, width)
            summed = nonnegative_sum_upper(blocks, axis=2)
            norms = np.nextafter(np.sqrt(summed), np.inf)
            result[width] = np.where(summed == 0.0, 0.0, norms)
    return result


def interval_dot_rows(
    centre: object,
    radius: object,
    vector: object,
) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(centre, dtype=np.float64)
    r = np.asarray(radius, dtype=np.float64)
    x = np.asarray(vector, dtype=np.float64)
    if c.ndim != 2 or c.shape != r.shape or c.shape[1] != x.size or np.any(r < 0.0):
        raise ValueError("row interval dot geometry mismatch")
    nominal = np.asarray(c @ x, dtype=np.float64)
    magnitude = nonnegative_matmul_upper(np.abs(c), np.abs(x)[:, None])[:, 0]
    rounding = nonnegative_product_upper(gamma(2 * x.size + 1), magnitude)
    propagation = nonnegative_matmul_upper(r, np.abs(x)[:, None])[:, 0]
    total = np.nextafter(rounding + propagation, np.inf)
    return nominal, np.nextafter(total + (2 * x.size + 1) * MIN_SUBNORMAL, np.inf)


def encoded_chunk_checksum(
    *,
    candidate: int,
    expert: int,
    start: int,
    width: int,
    encoded: np.ndarray,
) -> str:
    header = json.dumps(
        {
            "candidate": int(candidate),
            "expert": int(expert),
            "start": int(start),
            "stop": int(start + encoded.shape[0]),
            "width": int(width),
            "dtype": str(encoded.dtype),
            "shape": list(encoded.shape),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(header + memoryview(np.ascontiguousarray(encoded)).cast("B")).hexdigest()

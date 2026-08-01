"""Fail-closed complete-vocabulary scanning primitives."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import numpy as np

from candidate_major_builder import MIN_SUBNORMAL, down, up


@dataclass(frozen=True)
class ScanChunk:
    start: int
    stop: int
    survivor_ids: np.ndarray
    minimum_lower: float
    checksum: str


def base_margin_interval(
    base_scores: np.ndarray,
    base_error: np.ndarray,
    candidate: int,
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(base_scores, dtype=np.float64)
    error = np.asarray(base_error, dtype=np.float64)
    if scores.ndim != 1 or error.shape != scores.shape or np.any(error < 0.0):
        raise ValueError("base score interval is invalid")
    candidate_score = float(scores[candidate])
    centre = np.asarray(candidate_score - scores, dtype=np.float64)
    subtraction = up(
        np.finfo(np.float64).eps * (abs(candidate_score) + np.abs(scores))
        + MIN_SUBNORMAL
    )
    radius = up(error[candidate] + error)
    return centre, up(radius + subtraction)


def scan_chunk(
    *,
    candidate: int,
    ids: np.ndarray,
    centre_margin: np.ndarray,
    base_radius: np.ndarray,
    correction_radius: np.ndarray,
) -> ScanChunk:
    token_ids = np.asarray(ids, dtype=np.int64)
    centre = np.asarray(centre_margin, dtype=np.float64)
    base = np.asarray(base_radius, dtype=np.float64)
    correction = np.asarray(correction_radius, dtype=np.float64)
    if not (token_ids.shape == centre.shape == base.shape == correction.shape):
        raise ValueError("scan chunk arrays differ")
    total_radius = up(base + correction)
    lower = down(centre - total_radius)
    # Equality is unresolved. Candidate removal occurs only after the strict
    # lower bounds have been computed, preserving the lowest-ID tie rule.
    mask = (token_ids != int(candidate)) & (lower <= 0.0)
    survivors = np.ascontiguousarray(token_ids[mask])
    digest = hashlib.sha256()
    digest.update(memoryview(np.ascontiguousarray(token_ids)).cast("B"))
    digest.update(memoryview(np.ascontiguousarray(lower)).cast("B"))
    digest.update(memoryview(survivors).cast("B"))
    return ScanChunk(
        start=int(token_ids[0]) if token_ids.size else 0,
        stop=int(token_ids[-1] + 1) if token_ids.size else 0,
        survivor_ids=survivors,
        minimum_lower=float(np.min(lower[token_ids != candidate], initial=np.inf)),
        checksum=digest.hexdigest(),
    )


def validate_complete_coverage(chunks: Iterable[tuple[int, int]], vocabulary_rows: int = 248_320) -> None:
    expected = 0
    for start, stop in chunks:
        if int(start) != expected or int(stop) <= int(start):
            raise ValueError(f"vocabulary coverage gap/overlap at {expected}: {(start, stop)}")
        expected = int(stop)
    if expected != vocabulary_rows:
        raise ValueError(f"vocabulary coverage ended at {expected}, expected {vocabulary_rows}")


def lowest_id_argmax(scores: np.ndarray) -> int:
    values = np.asarray(scores, dtype=np.float64)
    maximum = np.max(values)
    return int(np.flatnonzero(values == maximum)[0])


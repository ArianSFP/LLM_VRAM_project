"""Complete-vocabulary strict-margin survivor scans."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class SurvivorScan:
    candidate: int
    vocabulary_rows: int
    survivors: np.ndarray
    survivor_sha256: str
    chunks: int
    complete_vocabulary: bool


def complete_survivor_scan(
    candidate: int,
    centre_margin: np.ndarray,
    radius: np.ndarray,
    *,
    chunk_rows: int = 8192,
) -> SurvivorScan:
    centres = np.asarray(centre_margin, dtype=np.float64)
    radii = np.asarray(radius, dtype=np.float64)
    if centres.ndim != 1 or centres.shape != radii.shape or not centres.size:
        raise ValueError("margin centre and radius must be equal-length vectors")
    if candidate < 0 or candidate >= centres.size or chunk_rows <= 0:
        raise ValueError("candidate or chunk size is invalid")
    if np.any(radii < 0.0) or np.any(np.isnan(radii)):
        raise ValueError("radii must be nonnegative and not NaN")
    # Inspect all IDs, including the candidate.  Exclusion occurs only after
    # the complete strict-lower computation, preserving the audit semantics.
    survivor_parts: list[np.ndarray] = []
    chunks = 0
    visited = 0
    for start in range(0, centres.size, chunk_rows):
        stop = min(start + chunk_rows, centres.size)
        ids = np.arange(start, stop, dtype=np.int64)
        lower = np.nextafter(centres[start:stop] - radii[start:stop], -np.inf)
        survivors = ids[lower <= 0.0]
        survivors = survivors[survivors != candidate]
        survivor_parts.append(survivors)
        visited += ids.size
        chunks += 1
    if visited != centres.size:
        raise AssertionError("complete vocabulary was not covered")
    result = np.concatenate(survivor_parts) if survivor_parts else np.empty(0, dtype=np.int64)
    if result.size and (np.any(result[1:] <= result[:-1]) or np.any(result == candidate)):
        raise AssertionError("survivor IDs are not strict ascending noncandidate IDs")
    digest = hashlib.sha256(result.astype("<i8", copy=False).tobytes()).hexdigest()
    return SurvivorScan(candidate, centres.size, result, digest, chunks, True)


def assert_conservative(reference: Iterable[int], proposed: Iterable[int]) -> None:
    reference_set = set(int(value) for value in reference)
    proposed_set = set(int(value) for value in proposed)
    missed = sorted(reference_set - proposed_set)
    if missed:
        raise AssertionError(f"proposed scan missed {len(missed)} survivors; first={missed[0]}")


def strict_candidate_from_score_intervals(
    lower: np.ndarray, upper: np.ndarray, candidate: int
) -> bool:
    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    if low.ndim != 1 or low.shape != high.shape or np.any(low > high):
        raise ValueError("invalid score intervals")
    if candidate < 0 or candidate >= low.size:
        raise ValueError("candidate out of range")
    competitors = np.arange(low.size) != candidate
    # Strict positivity is required.  Singleton equality remains ambiguous,
    # even when the candidate has the lower ID.
    return bool(low[candidate] > np.max(high[competitors]))


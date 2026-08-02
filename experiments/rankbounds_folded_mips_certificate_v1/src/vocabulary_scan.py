"""Complete, fail-closed scans over a finite vocabulary.

The scan in this module is intentionally simple.  It is the reference against
which every indexed search is compared.  A row is eliminated only when the
outward lower endpoint of the candidate-versus-row margin is strictly
positive.  Equality, including an exact score tie, survives.

``pair_radii[j]`` is a radius for the *margin* between the candidate and row
``j``.  It can therefore contain direct pair residual bounds that are not
separable into candidate and competitor score radii.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable

import numpy as np


TIE_RULE = (
    "candidate construction uses maximum score then lowest token ID; "
    "certification requires a strict positive lower margin, so equality survives"
)


def _finite_vector(
    value: np.ndarray | Iterable[float], *, name: str
) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"{name} must be one nonempty vector")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains NaN or infinity")
    return result


def _token_ids(
    value: np.ndarray | Iterable[int] | None, rows: int
) -> np.ndarray:
    result = (
        np.arange(rows, dtype=np.int64)
        if value is None
        else np.asarray(value, dtype=np.int64)
    )
    if result.shape != (rows,):
        raise ValueError("token_ids must contain one ID per vocabulary row")
    if rows > 1 and np.any(result[1:] <= result[:-1]):
        raise ValueError("token_ids must be unique and strictly ascending")
    return result


def _down_margin(
    candidate_center: float, competitor_centers: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    """Outward lower endpoint of ``candidate - competitor - radius``."""

    difference = np.nextafter(
        np.asarray(
            np.float64(candidate_center) - competitor_centers,
            dtype=np.float64,
        ),
        np.float64(-np.inf),
    )
    return np.nextafter(
        np.asarray(difference - radii, dtype=np.float64),
        np.float64(-np.inf),
    )


def _up_margin(
    candidate_center: float, competitor_centers: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    difference = np.nextafter(
        np.asarray(
            np.float64(candidate_center) - competitor_centers,
            dtype=np.float64,
        ),
        np.float64(np.inf),
    )
    return np.nextafter(
        np.asarray(difference + radii, dtype=np.float64),
        np.float64(np.inf),
    )


def lowest_id_argmax(
    scores: np.ndarray | Iterable[float],
    token_ids: np.ndarray | Iterable[int] | None = None,
) -> int:
    """Return the token ID of the maximum, breaking exact ties by lowest ID."""

    values = _finite_vector(scores, name="scores")
    ids = _token_ids(token_ids, values.size)
    maximum = np.max(values)
    tied = ids[values == maximum]
    if tied.size == 0:  # Defensive; finite ``values`` always has a maximum.
        raise AssertionError("finite score vector has no maximum")
    return int(tied[0])


@dataclass(frozen=True)
class ScanChunkChecksum:
    start_row: int
    stop_row: int
    first_token_id: int
    last_token_id: int
    rows_covered: int
    survivors: int
    sha256: str


@dataclass(frozen=True)
class VocabularyScanResult:
    candidate_id: int
    certified: bool
    complete_vocabulary_covered: bool
    rows_covered: int
    competitor_rows_covered: int
    surviving_competitors: tuple[int, ...]
    minimum_lower_margin: float
    largest_competitor_upper_margin: float
    worst_competitor: int | None
    chunks: int
    chunk_checksums: tuple[ScanChunkChecksum, ...]
    tie_rule: str = TIE_RULE
    search_method: str = "complete_sequential_scan"

    @property
    def survivor_count(self) -> int:
        return len(self.surviving_competitors)


def _chunk_digest(
    ids: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    survivors: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    for value, dtype in (
        (ids, "<i8"),
        (centers, "<f8"),
        (radii, "<f8"),
        (lower, "<f8"),
        (upper, "<f8"),
        (survivors, "u1"),
    ):
        array = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def complete_vocabulary_scan(
    score_centers: np.ndarray | Iterable[float],
    pair_radii: np.ndarray | Iterable[float],
    *,
    candidate_id: int,
    token_ids: np.ndarray | Iterable[int] | None = None,
    candidate_center: float | None = None,
    chunk_rows: int = 4096,
) -> VocabularyScanResult:
    """Evaluate every vocabulary row and emit every unresolved competitor.

    ``candidate_center`` defaults to the candidate's row in ``score_centers``.
    Supplying it separately is useful when the candidate lower-score centre is
    assembled through a tighter arithmetic path than competitor centres.
    """

    centers = _finite_vector(score_centers, name="score_centers")
    radii = _finite_vector(pair_radii, name="pair_radii")
    if radii.shape != centers.shape or np.any(radii < 0.0):
        raise ValueError("pair_radii must be finite, nonnegative, and row-aligned")
    ids = _token_ids(token_ids, centers.size)
    candidate_matches = np.flatnonzero(ids == int(candidate_id))
    if candidate_matches.size != 1:
        raise ValueError("candidate_id must identify exactly one vocabulary row")
    candidate_row = int(candidate_matches[0])
    candidate_value = (
        float(centers[candidate_row])
        if candidate_center is None
        else float(candidate_center)
    )
    if not np.isfinite(candidate_value):
        raise ValueError("candidate_center must be finite")
    if int(chunk_rows) <= 0:
        raise ValueError("chunk_rows must be positive")

    survivors: list[int] = []
    checksums: list[ScanChunkChecksum] = []
    minimum_lower = np.inf
    largest_upper_relative = -np.inf
    worst_id: int | None = None

    for start in range(0, centers.size, int(chunk_rows)):
        stop = min(start + int(chunk_rows), centers.size)
        chunk_ids = ids[start:stop]
        chunk_centers = centers[start:stop]
        chunk_radii = radii[start:stop]
        lower = _down_margin(candidate_value, chunk_centers, chunk_radii)
        upper = _up_margin(candidate_value, chunk_centers, chunk_radii)
        competitor_mask = chunk_ids != int(candidate_id)
        unresolved = competitor_mask & (lower <= 0.0)
        survivors.extend(map(int, chunk_ids[unresolved]))

        if np.any(competitor_mask):
            local_ids = chunk_ids[competitor_mask]
            local_lower = lower[competitor_mask]
            local_relative_upper = -local_lower
            local_worst = int(np.argmin(local_lower))
            if (
                float(local_lower[local_worst]) < minimum_lower
                or (
                    float(local_lower[local_worst]) == minimum_lower
                    and (
                        worst_id is None
                        or int(local_ids[local_worst]) < worst_id
                    )
                )
            ):
                minimum_lower = float(local_lower[local_worst])
                worst_id = int(local_ids[local_worst])
            largest_upper_relative = max(
                largest_upper_relative, float(np.max(local_relative_upper))
            )

        digest = _chunk_digest(
            chunk_ids,
            chunk_centers,
            chunk_radii,
            lower,
            upper,
            unresolved.astype(np.uint8),
        )
        checksums.append(
            ScanChunkChecksum(
                start_row=start,
                stop_row=stop,
                first_token_id=int(chunk_ids[0]),
                last_token_id=int(chunk_ids[-1]),
                rows_covered=stop - start,
                survivors=int(np.count_nonzero(unresolved)),
                sha256=digest,
            )
        )

    expected_competitors = centers.size - 1
    rows_covered = sum(item.rows_covered for item in checksums)
    if rows_covered != centers.size:
        raise AssertionError("complete scan failed to cover every vocabulary row")
    if len(set(survivors)) != len(survivors):
        raise AssertionError("complete scan emitted a duplicate competitor")
    survivor_tuple = tuple(sorted(survivors))
    return VocabularyScanResult(
        candidate_id=int(candidate_id),
        certified=not survivor_tuple,
        complete_vocabulary_covered=True,
        rows_covered=rows_covered,
        competitor_rows_covered=expected_competitors,
        surviving_competitors=survivor_tuple,
        minimum_lower_margin=float(minimum_lower),
        largest_competitor_upper_margin=float(largest_upper_relative),
        worst_competitor=worst_id,
        chunks=len(checksums),
        chunk_checksums=tuple(checksums),
    )


__all__ = [
    "ScanChunkChecksum",
    "TIE_RULE",
    "VocabularyScanResult",
    "complete_vocabulary_scan",
    "lowest_id_argmax",
]

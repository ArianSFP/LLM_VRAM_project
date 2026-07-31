"""Authoritative bounded-memory complete-vocabulary survivor scan.

Every token ID from zero through ``V-1`` is processed exactly once.  A
competitor is eliminated only when the outward lower candidate-versus-row
margin is strictly positive.  Equality survives; candidate construction uses
the lowest token ID among exact score ties.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Mapping

import numpy as np

from expert_side_factor import guard_deployment_inputs


TIE_RULE = (
    "candidate selection uses maximum score then lowest token ID; "
    "proof elimination requires a strictly positive lower margin"
)

# The authoritative model contract is deliberately hard-coded at the
# certificate boundary.  A caller cannot turn a top-K or toy scan into a
# Grade-B2 result merely by relabelling its local row count as ``V``.
AUTHORITATIVE_VOCABULARY_ROWS = 248_320


def _finite_vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be one nonempty finite vector")
    return np.ascontiguousarray(result)


def _radius_vector(value: object, *, rows: int) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (rows,) or np.any(np.isnan(result)) or np.any(result < 0.0):
        raise ValueError("pair_radii must be a row-aligned nonnegative vector")
    return np.ascontiguousarray(result)


def _complete_token_ids(value: object | None, rows: int) -> np.ndarray:
    expected = np.arange(rows, dtype=np.int64)
    if value is None:
        return expected
    result = np.asarray(value, dtype=np.int64)
    if result.shape != (rows,) or not np.array_equal(result, expected):
        raise ValueError("token_ids must be exactly [0, 1, ..., V-1]")
    return result


def lowest_id_argmax(scores: object, token_ids: object | None = None) -> int:
    values = _finite_vector(scores, name="scores")
    ids = _complete_token_ids(token_ids, values.size)
    maximum = np.max(values)
    return int(ids[np.flatnonzero(values == maximum)[0]])


def strict_candidate_from_exact_scores(scores: object, candidate_id: int) -> bool:
    """Whether ``candidate_id`` is the greedy token under lowest-ID ties."""

    return lowest_id_argmax(scores) == int(candidate_id)


def _lower_margin(
    candidate_center: float, competitor_centers: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    difference = np.nextafter(
        np.float64(candidate_center) - competitor_centers, np.float64(-np.inf)
    )
    return np.nextafter(difference - radii, np.float64(-np.inf))


def _upper_margin(
    candidate_center: float, competitor_centers: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    difference = np.nextafter(
        np.float64(candidate_center) - competitor_centers, np.float64(np.inf)
    )
    return np.nextafter(difference + radii, np.float64(np.inf))


@dataclass(frozen=True)
class ScanChunkChecksum:
    start_row: int
    stop_row: int
    rows_covered: int
    first_token_id: int
    last_token_id: int
    survivor_count: int
    sha256: str


@dataclass(frozen=True)
class ScoreCentreEnclosure:
    """Authenticated nominal scores plus outward construction/runtime error."""

    values: np.ndarray
    arithmetic_radius: np.ndarray
    model_sha256: str
    construction_sha256: str

    def __post_init__(self) -> None:
        values = _finite_vector(self.values, name="score centre values")
        radius = _radius_vector(self.arithmetic_radius, rows=values.size)
        if len(str(self.model_sha256)) != 64 or len(str(self.construction_sha256)) != 64:
            raise ValueError("score-centre authentication hashes are invalid")
        expected = _score_centre_digest(values, radius, str(self.model_sha256))
        if str(self.construction_sha256) != expected:
            raise ValueError("score-centre enclosure seal mismatch")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "arithmetic_radius", radius)


def _score_centre_digest(
    values: np.ndarray, radius: np.ndarray, model_sha256: str
) -> str:
    digest = hashlib.sha256()
    digest.update(b"score-centre-enclosure-v1\0")
    digest.update(str(model_sha256).encode("ascii"))
    for array in (values, radius):
        source = np.ascontiguousarray(array, dtype="<f8")
        digest.update(np.asarray(source.shape, dtype="<i8").tobytes())
        digest.update(source.tobytes())
    return digest.hexdigest()


def seal_score_centres(
    values: object, arithmetic_radius: object, *, model_sha256: str
) -> ScoreCentreEnclosure:
    centre = _finite_vector(values, name="score centre values")
    radius = _radius_vector(arithmetic_radius, rows=centre.size)
    return ScoreCentreEnclosure(
        centre,
        radius,
        str(model_sha256),
        _score_centre_digest(centre, radius, str(model_sha256)),
    )


@dataclass(frozen=True)
class VocabularyScanResult:
    candidate_id: int
    certified: bool
    complete_vocabulary_covered: bool
    rows_covered: int
    competitor_rows_covered: int
    surviving_competitors: tuple[int, ...]
    minimum_lower_margin: float
    largest_competitor_upper_score_margin: float
    worst_competitor: int | None
    chunks: int
    chunk_checksums: tuple[ScanChunkChecksum, ...]
    tie_rule: str = TIE_RULE
    search_method: str = "complete_bounded_sequential_scan"

    @property
    def survivor_count(self) -> int:
        return len(self.surviving_competitors)

    @property
    def largest_competitor_upper_margin(self) -> float:
        """Compatibility spelling for the competitor score advantage field."""

        return self.largest_competitor_upper_score_margin


def _digest_chunk(
    ids: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    survivor_mask: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    for value, dtype in (
        (ids, "<i8"),
        (centers, "<f8"),
        (radii, "<f8"),
        (lower, "<f8"),
        (upper, "<f8"),
        (survivor_mask, "u1"),
    ):
        array = np.ascontiguousarray(np.asarray(value, dtype=dtype))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(b"\0")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def complete_vocabulary_scan(
    score_centers: object,
    pair_radii: object,
    *,
    candidate_id: int,
    token_ids: object | None = None,
    chunk_rows: int = 4096,
    deployment_inputs: Mapping[str, object] | None = None,
    allow_controlled_partial: bool = False,
) -> VocabularyScanResult:
    """Scan every row and emit all competitors whose lower margin is not > 0."""

    guard_deployment_inputs(deployment_inputs)
    enclosure = score_centers if isinstance(score_centers, ScoreCentreEnclosure) else None
    centers = _finite_vector(
        enclosure.values if enclosure is not None else score_centers,
        name="score_centers",
    )
    centre_arithmetic = (
        enclosure.arithmetic_radius
        if enclosure is not None
        else np.zeros(centers.size, dtype=np.float64)
    )
    radii = _radius_vector(pair_radii, rows=centers.size)
    ids = _complete_token_ids(token_ids, centers.size)
    production_complete = centers.size == AUTHORITATIVE_VOCABULARY_ROWS
    if not production_complete and not allow_controlled_partial:
        raise ValueError(
            "Grade-B2 scan requires exactly 248320 canonical vocabulary rows"
        )
    if production_complete and enclosure is None:
        raise ValueError(
            "Grade-B2 scan requires authenticated interval-complete score centres"
        )
    if not 0 <= int(candidate_id) < centers.size:
        raise IndexError("candidate_id is outside the vocabulary")
    if isinstance(chunk_rows, bool) or int(chunk_rows) != chunk_rows or int(chunk_rows) <= 0:
        raise ValueError("chunk_rows must be a positive integer")
    # The candidate centre is always the authenticated candidate row from the
    # scanned vector.  Accepting an independent override would let a caller
    # manufacture an arbitrarily large candidate score.
    candidate_value = float(centers[int(candidate_id)])

    survivors: list[int] = []
    checksums: list[ScanChunkChecksum] = []
    minimum_lower = np.inf
    largest_competitor_upper = -np.inf
    worst: int | None = None

    for start in range(0, centers.size, int(chunk_rows)):
        stop = min(start + int(chunk_rows), centers.size)
        chunk_ids = ids[start:stop]
        chunk_centers = centers[start:stop]
        chunk_radii = np.nextafter(
            np.nextafter(
                radii[start:stop] + centre_arithmetic[start:stop], np.inf
            )
            + centre_arithmetic[int(candidate_id)],
            np.inf,
        )
        lower = _lower_margin(candidate_value, chunk_centers, chunk_radii)
        upper = _upper_margin(candidate_value, chunk_centers, chunk_radii)

        # Compute all row margins first.  Exclude the candidate only from the
        # competitor decision, preserving its zero self-margin in the digest.
        competitor_mask = chunk_ids != int(candidate_id)
        survivor_mask = competitor_mask & (lower <= 0.0)
        survivors.extend(int(token) for token in chunk_ids[survivor_mask])

        if np.any(competitor_mask):
            local_ids = chunk_ids[competitor_mask]
            local_lower = lower[competitor_mask]
            local_upper = upper[competitor_mask]
            local_worst_index = int(np.argmin(local_lower))
            local_worst_lower = float(local_lower[local_worst_index])
            local_worst_id = int(local_ids[local_worst_index])
            if (
                local_worst_lower < minimum_lower
                or (
                    local_worst_lower == minimum_lower
                    and (worst is None or local_worst_id < worst)
                )
            ):
                minimum_lower = local_worst_lower
                worst = local_worst_id
            largest_competitor_upper = max(
                largest_competitor_upper, float(np.max(local_upper))
            )

        checksums.append(
            ScanChunkChecksum(
                start_row=start,
                stop_row=stop,
                rows_covered=stop - start,
                first_token_id=int(chunk_ids[0]),
                last_token_id=int(chunk_ids[-1]),
                survivor_count=int(np.count_nonzero(survivor_mask)),
                sha256=_digest_chunk(
                    chunk_ids,
                    chunk_centers,
                    chunk_radii,
                    lower,
                    upper,
                    survivor_mask.astype(np.uint8),
                ),
            )
        )

    rows_covered = sum(chunk.rows_covered for chunk in checksums)
    if rows_covered != centers.size:
        raise AssertionError("scan did not cover the complete vocabulary")
    if len(survivors) != len(set(survivors)):
        raise AssertionError("scan emitted a duplicate vocabulary competitor")
    if tuple(chunk.start_row for chunk in checksums) != tuple(
        range(0, centers.size, int(chunk_rows))
    ):
        raise AssertionError("scan chunk coverage is discontinuous")
    survivor_ids = tuple(sorted(survivors))
    return VocabularyScanResult(
        candidate_id=int(candidate_id),
        # Controlled partial scans exercise algorithms only.  They can never
        # issue a token certificate or claim complete-vocabulary coverage.
        certified=production_complete and not survivor_ids,
        complete_vocabulary_covered=production_complete,
        rows_covered=rows_covered,
        competitor_rows_covered=centers.size - 1,
        surviving_competitors=survivor_ids,
        minimum_lower_margin=float(minimum_lower),
        largest_competitor_upper_score_margin=float(largest_competitor_upper),
        worst_competitor=worst,
        chunks=len(checksums),
        chunk_checksums=tuple(checksums),
    )


__all__ = [
    "AUTHORITATIVE_VOCABULARY_ROWS",
    "ScanChunkChecksum",
    "ScoreCentreEnclosure",
    "TIE_RULE",
    "VocabularyScanResult",
    "complete_vocabulary_scan",
    "lowest_id_argmax",
    "strict_candidate_from_exact_scores",
    "seal_score_centres",
]

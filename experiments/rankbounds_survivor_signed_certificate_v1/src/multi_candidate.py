"""Fail-closed top-C candidate certification with strict greedy semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


AUTHORITATIVE_VOCABULARY_ROWS = 248_320


def _score_vector(value: object, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or np.any(np.isnan(array)):
        raise ValueError(f"{name} must be a one-dimensional non-NaN array")
    return np.ascontiguousarray(array)


def lowest_id_argmax(scores: object) -> int:
    """Return the exact greedy token with the lowest-ID tie convention."""

    values = _score_vector(scores, name="scores")
    if values.size == 0:
        raise ValueError("scores cannot be empty")
    maximum = np.max(values)
    return int(np.flatnonzero(values == maximum)[0])


def shadow_top_candidates(shadow_scores: object, count: int) -> tuple[int, ...]:
    """Stable top-C proposal using score descending, token ID ascending."""

    scores = _score_vector(shadow_scores, name="shadow_scores")
    resolved = int(count)
    if not (1 <= resolved <= scores.size):
        raise ValueError("candidate count is outside the vocabulary")
    token_ids = np.arange(scores.size, dtype=np.int64)
    order = np.lexsort((token_ids, -scores))
    return tuple(map(int, order[:resolved]))


@dataclass(frozen=True)
class MultiCandidateResult:
    candidate_ids: tuple[int, ...]
    certified_token: int | None
    candidate_thresholds: Mapping[int, float]
    strict_lower_margins: Mapping[int, float]

    @property
    def certified(self) -> bool:
        return self.certified_token is not None


def certify_score_intervals(
    lower_score: object,
    upper_score: object,
    candidate_ids: Sequence[int],
) -> MultiCandidateResult:
    """Certify a proposed token only when its lower score is strictly greatest."""

    lower = _score_vector(lower_score, name="lower_score")
    upper = _score_vector(upper_score, name="upper_score")
    if lower.shape != upper.shape or np.any(lower > upper):
        raise ValueError("score intervals are invalid")
    if lower.size != AUTHORITATIVE_VOCABULARY_ROWS:
        raise ValueError(
            "multi-candidate certificate requires all 248320 vocabulary rows"
        )
    candidates = tuple(map(int, candidate_ids))
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("candidate IDs must be nonempty and unique")
    if any(candidate < 0 or candidate >= lower.size for candidate in candidates):
        raise ValueError("candidate ID is outside the vocabulary")
    thresholds: dict[int, float] = {}
    margins: dict[int, float] = {}
    certified: list[int] = []
    for candidate in candidates:
        competitor_upper = np.delete(upper, candidate)
        threshold = float(np.max(competitor_upper, initial=-np.inf))
        margin = float(lower[candidate] - threshold)
        thresholds[candidate] = threshold
        margins[candidate] = margin
        if lower[candidate] > threshold:
            certified.append(candidate)
    if len(certified) > 1:
        raise ArithmeticError("multiple tokens received contradictory strict certificates")
    return MultiCandidateResult(
        candidates,
        certified[0] if certified else None,
        thresholds,
        margins,
    )


def certify_margin_families(
    candidate_margin_lowers: Mapping[int, tuple[Sequence[int], object]],
) -> MultiCandidateResult:
    """Certify from candidate-specific complete-vocabulary lower margins."""

    if not candidate_margin_lowers:
        raise ValueError("at least one candidate margin family is required")
    candidates = tuple(map(int, candidate_margin_lowers.keys()))
    thresholds: dict[int, float] = {}
    margins: dict[int, float] = {}
    certified: list[int] = []
    for candidate, (raw_ids, raw_lower) in candidate_margin_lowers.items():
        if not 0 <= int(candidate) < AUTHORITATIVE_VOCABULARY_ROWS:
            raise ValueError("candidate is outside the authoritative vocabulary")
        ids = tuple(map(int, raw_ids))
        lower = _score_vector(raw_lower, name=f"candidate {candidate} lower margins")
        expected_ids = tuple(range(int(candidate))) + tuple(
            range(int(candidate) + 1, AUTHORITATIVE_VOCABULARY_ROWS)
        )
        if lower.size != len(ids) or ids != expected_ids:
            raise ValueError("candidate margin IDs are invalid")
        minimum = float(np.min(lower))
        thresholds[int(candidate)] = 0.0
        margins[int(candidate)] = minimum
        if minimum > 0.0:
            certified.append(int(candidate))
    if len(certified) > 1:
        raise ArithmeticError("multiple candidate margin families claim strict victory")
    return MultiCandidateResult(
        candidates,
        certified[0] if certified else None,
        thresholds,
        margins,
    )


def candidate_set_target_containment(
    candidate_ids: Sequence[int],
    target_token: int,
) -> bool:
    """Post-hoc statistic only; target_token never affects candidate selection."""

    return int(target_token) in set(map(int, candidate_ids))


__all__ = [
    "AUTHORITATIVE_VOCABULARY_ROWS",
    "MultiCandidateResult",
    "candidate_set_target_containment",
    "certify_margin_families",
    "certify_score_intervals",
    "lowest_id_argmax",
    "shadow_top_candidates",
]

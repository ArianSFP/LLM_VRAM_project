"""Strict, fail-closed candidate-set certification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from progressive_direct_d import ensure_deployable_inputs


def _scores(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a nonempty finite score vector")
    return np.ascontiguousarray(result)


def lowest_id_argmax(scores: object) -> int:
    values = _scores(scores, name="scores")
    maximum = np.max(values)
    return int(np.flatnonzero(values == maximum)[0])


def shadow_top_candidates(scores: object, count: int) -> tuple[int, ...]:
    values = _scores(scores, name="shadow_scores")
    requested = int(count)
    if requested < 1 or requested > values.size:
        raise ValueError("candidate count is outside the vocabulary")
    ids = np.arange(values.size, dtype=np.int64)
    order = np.lexsort((ids, -values))
    return tuple(map(int, order[:requested]))


@dataclass(frozen=True)
class MultiCandidateResult:
    candidate_ids: tuple[int, ...]
    certified_token: int | None
    strict_lower_margins: Mapping[int, float]

    @property
    def certified(self) -> bool:
        return self.certified_token is not None


def certify_score_intervals(
    lower_scores: object,
    upper_scores: object,
    candidate_ids: Sequence[int],
    *,
    expected_vocabulary_size: int | None = None,
    deployment_inputs: Mapping[str, Any] | None = None,
) -> MultiCandidateResult:
    """Certify only a strictly greatest lower score over the full vocabulary."""

    ensure_deployable_inputs(deployment_inputs)
    lower = _scores(lower_scores, name="lower_scores")
    upper = _scores(upper_scores, name="upper_scores")
    if lower.shape != upper.shape or np.any(lower > upper):
        raise ValueError("score intervals are invalid")
    if expected_vocabulary_size is not None and lower.size != int(expected_vocabulary_size):
        raise ValueError("score interval does not cover the declared vocabulary")
    candidates = tuple(map(int, candidate_ids))
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("candidate IDs must be nonempty and unique")
    if any(candidate < 0 or candidate >= lower.size for candidate in candidates):
        raise ValueError("candidate ID is outside the vocabulary")
    margins: dict[int, float] = {}
    certified: list[int] = []
    all_ids = np.arange(lower.size)
    for candidate in candidates:
        threshold = float(np.max(upper[all_ids != candidate], initial=-np.inf))
        margin = float(lower[candidate] - threshold)
        margins[candidate] = margin
        if lower[candidate] > threshold:  # equality is deliberately ambiguous
            certified.append(candidate)
    if len(certified) > 1:
        raise ArithmeticError("contradictory strict candidate certificates")
    return MultiCandidateResult(candidates, certified[0] if certified else None, margins)


__all__ = [
    "MultiCandidateResult",
    "certify_score_intervals",
    "lowest_id_argmax",
    "shadow_top_candidates",
]

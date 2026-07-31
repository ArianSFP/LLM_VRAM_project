"""Heuristic low-rank upper-hull proposals.

This module deliberately does not claim to construct an exact convex hull.
Coordinate extrema are useful proposal rows, but omitted rows may still win in
another direction.  A hull result can report a certificate only by attaching a
complete exact vocabulary scan that issued that certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from vocabulary_scan import VocabularyScanResult


@dataclass(frozen=True)
class UpperHullProposal:
    features: np.ndarray
    token_ids: np.ndarray
    proposal_rows: tuple[int, ...]
    method: str = "coordinate_extrema_and_max_norm_heuristic"
    exact_hull: bool = False
    certificate_capable: bool = False


@dataclass(frozen=True)
class UpperHullQueryResult:
    proposed_token_ids: tuple[int, ...]
    proposed_winner: int | None
    certified: bool
    certificate_source: str | None
    exact_scan_attached: bool
    reason: str


def build_upper_hull_proposal(
    features: np.ndarray,
    *,
    token_ids: np.ndarray | Iterable[int] | None = None,
    maximum_rows: int | None = None,
) -> UpperHullProposal:
    matrix = np.asarray(features, dtype=np.float64)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] == 0
        or not np.all(np.isfinite(matrix))
    ):
        raise ValueError("features must be a nonempty finite matrix")
    ids = (
        np.arange(matrix.shape[0], dtype=np.int64)
        if token_ids is None
        else np.asarray(token_ids, dtype=np.int64)
    )
    if ids.shape != (matrix.shape[0],) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("token IDs must be strictly ascending")
    selected: set[int] = set()
    for coordinate in range(matrix.shape[1]):
        column = matrix[:, coordinate]
        minimum = np.min(column)
        maximum = np.max(column)
        selected.add(int(np.flatnonzero(column == minimum)[0]))
        selected.add(int(np.flatnonzero(column == maximum)[0]))
    norms = np.linalg.norm(matrix, axis=1)
    selected.add(int(np.flatnonzero(norms == np.max(norms))[0]))
    ordered = sorted(selected, key=lambda row: int(ids[row]))
    if maximum_rows is not None:
        limit = int(maximum_rows)
        if limit <= 0:
            raise ValueError("maximum_rows must be positive")
        ordered = ordered[:limit]
    frozen = np.array(matrix, copy=True, order="C")
    frozen_ids = np.array(ids, copy=True, order="C")
    frozen.flags.writeable = False
    frozen_ids.flags.writeable = False
    return UpperHullProposal(
        frozen,
        frozen_ids,
        tuple(ordered),
    )


def query_upper_hull_proposal(
    proposal: UpperHullProposal,
    query: np.ndarray,
    *,
    limit: int = 8,
    exact_scan: VocabularyScanResult | None = None,
) -> UpperHullQueryResult:
    value = np.asarray(query, dtype=np.float64)
    if (
        value.shape != (proposal.features.shape[1],)
        or not np.all(np.isfinite(value))
    ):
        raise ValueError("query has invalid geometry")
    count = int(limit)
    if count <= 0:
        raise ValueError("limit must be positive")
    rows = np.asarray(proposal.proposal_rows, dtype=np.int64)
    if rows.size:
        scores = proposal.features[rows] @ value
        ids = proposal.token_ids[rows]
        order = np.lexsort((ids, -scores))
        proposed = tuple(map(int, ids[order[:count]]))
    else:
        proposed = ()
    winner = proposed[0] if proposed else None
    if exact_scan is None:
        return UpperHullQueryResult(
            proposed,
            winner,
            False,
            None,
            False,
            "heuristic_proposal_requires_complete_exact_scan",
        )
    if not exact_scan.complete_vocabulary_covered:
        raise ValueError("attached scan does not cover the complete vocabulary")
    return UpperHullQueryResult(
        proposed,
        winner,
        bool(exact_scan.certified),
        "complete_sequential_scan",
        True,
        (
            "certificate_inherited_from_complete_scan"
            if exact_scan.certified
            else "complete_scan_found_survivors"
        ),
    )


__all__ = [
    "UpperHullProposal",
    "UpperHullQueryResult",
    "build_upper_hull_proposal",
    "query_upper_hull_proposal",
]

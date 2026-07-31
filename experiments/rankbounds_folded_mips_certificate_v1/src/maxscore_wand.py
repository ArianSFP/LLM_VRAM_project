"""Safe dense MaxScore, WAND, and Block-Max WAND references.

Vocabulary factor columns are dense rather than sparse posting lists.  The
plain WAND reference therefore degenerates to dense row scoring.  MaxScore can
still abandon a row after a partial sum, and Block-Max WAND can prune complete
contiguous row blocks from outward per-term extrema.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from threshold_search import AdditiveScoreModel, _up_product


def _up_add(left: float, right: float) -> float:
    return float(
        np.nextafter(
            np.float64(left) + np.float64(right), np.float64(np.inf)
        )
    )


def _up_sum(values: np.ndarray) -> float:
    total = 0.0
    for value in np.asarray(values, dtype=np.float64):
        total = _up_add(total, float(value))
    return total


@dataclass(frozen=True)
class ExactSearchResult:
    method: str
    candidate_id: int
    candidate_lower: float
    certified: bool
    complete_vocabulary_covered: bool
    conservative: bool
    surviving_competitors: tuple[int, ...]
    rows_scored: int
    rows_pruned: int
    blocks_visited: int
    blocks_pruned: int
    term_evaluations: int
    block_size: int


@dataclass(frozen=True)
class BlockMaxIndex:
    block_size: int
    starts: np.ndarray
    stops: np.ndarray
    term_minima: np.ndarray
    term_maxima: np.ndarray
    token_ids: np.ndarray

    def __post_init__(self) -> None:
        starts = np.array(self.starts, dtype=np.int64, copy=True)
        stops = np.array(self.stops, dtype=np.int64, copy=True)
        minima = np.array(self.term_minima, dtype=np.float64, copy=True)
        maxima = np.array(self.term_maxima, dtype=np.float64, copy=True)
        ids = np.array(self.token_ids, dtype=np.int64, copy=True)
        if (
            starts.ndim != 1
            or stops.shape != starts.shape
            or minima.ndim != 2
            or maxima.shape != minima.shape
            or minima.shape[0] != starts.size
            or np.any(starts < 0)
            or np.any(stops <= starts)
            or np.any(minima > maxima)
            or not np.all(np.isfinite(minima))
            or not np.all(np.isfinite(maxima))
        ):
            raise ValueError("invalid block-max index")
        if starts.size == 0 or starts[0] != 0 or stops[-1] != ids.size:
            raise ValueError("blocks do not cover the complete vocabulary")
        if starts.size > 1 and np.any(starts[1:] != stops[:-1]):
            raise ValueError("blocks are not contiguous")
        for array in (starts, stops, minima, maxima, ids):
            array.flags.writeable = False
        object.__setattr__(self, "starts", starts)
        object.__setattr__(self, "stops", stops)
        object.__setattr__(self, "term_minima", minima)
        object.__setattr__(self, "term_maxima", maxima)
        object.__setattr__(self, "token_ids", ids)

    @property
    def blocks(self) -> int:
        return int(self.starts.size)


def build_block_max_index(
    model: AdditiveScoreModel, *, block_size: int = 256
) -> BlockMaxIndex:
    width = int(block_size)
    if width <= 0:
        raise ValueError("block_size must be positive")
    starts = np.arange(0, model.rows, width, dtype=np.int64)
    stops = np.minimum(starts + width, model.rows)
    minima = np.empty((starts.size, model.terms), dtype=np.float64)
    maxima = np.empty_like(minima)
    for block, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        chunk = model.values[int(start) : int(stop)]
        minima[block] = np.nextafter(np.min(chunk, axis=0), -np.inf)
        maxima[block] = np.nextafter(np.max(chunk, axis=0), np.inf)
    return BlockMaxIndex(
        width,
        starts,
        stops,
        minima,
        maxima,
        np.array(model.token_ids, copy=True),
    )


def _candidate_check(
    model: AdditiveScoreModel, candidate_id: int, candidate_lower: float
) -> float:
    if np.count_nonzero(model.token_ids == int(candidate_id)) != 1:
        raise ValueError("candidate_id must identify exactly one row")
    threshold = float(candidate_lower)
    if not np.isfinite(threshold):
        raise ValueError("candidate_lower must be finite")
    return threshold


def maxscore_search(
    model: AdditiveScoreModel,
    *,
    candidate_id: int,
    candidate_lower: float,
) -> ExactSearchResult:
    """Dense MaxScore with safe global upper bounds for unevaluated terms."""

    threshold = _candidate_check(model, candidate_id, candidate_lower)
    contribution_maxima = np.empty(model.terms, dtype=np.float64)
    for term in range(model.terms):
        contribution = np.fromiter(
            (
                _up_product(value, model.coefficients[term])
                for value in model.values[:, term]
            ),
            dtype=np.float64,
            count=model.rows,
        )
        contribution_maxima[term] = np.max(contribution)
    order = np.lexsort(
        (
            np.arange(model.terms),
            -contribution_maxima,
        )
    )
    ordered_maxima = contribution_maxima[order]
    remaining = np.zeros(model.terms + 1, dtype=np.float64)
    for index in range(model.terms - 1, -1, -1):
        remaining[index] = _up_add(
            float(ordered_maxima[index]), float(remaining[index + 1])
        )

    survivors: list[int] = []
    rows_scored = 0
    rows_pruned = 0
    evaluations = 0
    for row, token_id_raw in enumerate(model.token_ids):
        token_id = int(token_id_raw)
        partial = 0.0
        pruned = False
        for ordinal, term_raw in enumerate(order):
            term = int(term_raw)
            contribution = _up_product(
                model.values[row, term], model.coefficients[term]
            )
            partial = _up_add(partial, contribution)
            evaluations += 1
            possible = _up_add(partial, float(remaining[ordinal + 1]))
            if possible < threshold:
                pruned = True
                rows_pruned += 1
                break
        if pruned:
            continue
        rows_scored += 1
        if token_id != int(candidate_id) and partial >= threshold:
            survivors.append(token_id)
    survivor_tuple = tuple(sorted(survivors))
    return ExactSearchResult(
        method="maxscore",
        candidate_id=int(candidate_id),
        candidate_lower=threshold,
        certified=not survivor_tuple,
        complete_vocabulary_covered=True,
        conservative=True,
        surviving_competitors=survivor_tuple,
        rows_scored=rows_scored,
        rows_pruned=rows_pruned,
        blocks_visited=1,
        blocks_pruned=0,
        term_evaluations=evaluations,
        block_size=model.rows,
    )


def wand_search(
    model: AdditiveScoreModel,
    *,
    candidate_id: int,
    candidate_lower: float,
) -> ExactSearchResult:
    """Exact dense-WAND reference.

    With a value for every token in every term there is no postings gap across
    which a WAND pivot can advance.  Scoring all rows is the safe degeneration.
    """

    threshold = _candidate_check(model, candidate_id, candidate_lower)
    survivors: list[int] = []
    for row, token_id_raw in enumerate(model.token_ids):
        token_id = int(token_id_raw)
        upper = model.score_row_upper(row)
        if token_id != int(candidate_id) and upper >= threshold:
            survivors.append(token_id)
    survivor_tuple = tuple(sorted(survivors))
    return ExactSearchResult(
        method="wand_dense_exact",
        candidate_id=int(candidate_id),
        candidate_lower=threshold,
        certified=not survivor_tuple,
        complete_vocabulary_covered=True,
        conservative=True,
        surviving_competitors=survivor_tuple,
        rows_scored=model.rows,
        rows_pruned=0,
        blocks_visited=1,
        blocks_pruned=0,
        term_evaluations=model.rows * model.terms,
        block_size=model.rows,
    )


def _block_upper(
    model: AdditiveScoreModel, index: BlockMaxIndex, block: int
) -> float:
    selected = np.where(
        model.coefficients >= 0.0,
        index.term_maxima[block],
        index.term_minima[block],
    )
    contributions = np.fromiter(
        (
            _up_product(value, coefficient)
            for value, coefficient in zip(
                selected, model.coefficients, strict=True
            )
        ),
        dtype=np.float64,
        count=model.terms,
    )
    # Each selected extremum was already directed away from the block.
    return _up_sum(contributions)


def block_max_wand_search(
    model: AdditiveScoreModel,
    index: BlockMaxIndex,
    *,
    candidate_id: int,
    candidate_lower: float,
) -> ExactSearchResult:
    """Prune blocks only when their outward additive upper bound is strict."""

    threshold = _candidate_check(model, candidate_id, candidate_lower)
    if (
        not np.array_equal(index.token_ids, model.token_ids)
        or index.term_minima.shape[1] != model.terms
    ):
        raise ValueError("block-max index/model identity differs")
    survivors: list[int] = []
    visited = 0
    pruned = 0
    rows_scored = 0
    rows_pruned = 0
    evaluations = 0
    for block in range(index.blocks):
        start = int(index.starts[block])
        stop = int(index.stops[block])
        upper = _block_upper(model, index, block)
        if upper < threshold:
            pruned += 1
            rows_pruned += stop - start
            continue
        visited += 1
        for row in range(start, stop):
            score_upper = model.score_row_upper(row)
            evaluations += model.terms
            rows_scored += 1
            token_id = int(model.token_ids[row])
            if token_id != int(candidate_id) and score_upper >= threshold:
                survivors.append(token_id)
    survivor_tuple = tuple(sorted(survivors))
    return ExactSearchResult(
        method="block_max_wand",
        candidate_id=int(candidate_id),
        candidate_lower=threshold,
        certified=not survivor_tuple,
        complete_vocabulary_covered=True,
        conservative=True,
        surviving_competitors=survivor_tuple,
        rows_scored=rows_scored,
        rows_pruned=rows_pruned,
        blocks_visited=visited,
        blocks_pruned=pruned,
        term_evaluations=evaluations,
        block_size=index.block_size,
    )


__all__ = [
    "BlockMaxIndex",
    "ExactSearchResult",
    "block_max_wand_search",
    "build_block_max_index",
    "maxscore_search",
    "wand_search",
]

"""Exact Threshold Algorithm for dense additive vocabulary scores.

Every score is represented as

    score(j) = sum_t coefficient[t] * value[j, t].

Each term has a complete sorted list.  Negative coefficients use ascending raw
values, which is descending order of their signed contribution.  The frontier
sum is therefore a valid upper bound for every row unseen in *all* lists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


def _up_product(left: float, right: float) -> float:
    """One multiplication rounded toward positive infinity."""

    left_value = np.float64(left)
    right_value = np.float64(right)
    if left_value == 0.0 or right_value == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        product = np.float64(left_value * right_value)
    if np.isnan(product):
        return float(np.inf)
    return float(np.nextafter(product, np.float64(np.inf)))


def _up_sum(values: np.ndarray) -> float:
    total = np.float64(0.0)
    for value in np.asarray(values, dtype=np.float64):
        if np.isnan(value):
            return float(np.inf)
        total = np.nextafter(
            np.float64(total + value), np.float64(np.inf)
        )
    return float(total)


@dataclass(frozen=True)
class AdditiveScoreModel:
    values: np.ndarray
    coefficients: np.ndarray
    token_ids: np.ndarray
    term_names: tuple[str, ...]

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        coefficients = np.asarray(self.coefficients, dtype=np.float64)
        ids = np.asarray(self.token_ids, dtype=np.int64)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("values must be a nonempty [rows,terms] matrix")
        if coefficients.shape != (values.shape[1],):
            raise ValueError("one coefficient is required per term")
        if ids.shape != (values.shape[0],):
            raise ValueError("one token ID is required per row")
        if np.any(ids[1:] <= ids[:-1]):
            raise ValueError("token IDs must be strictly ascending")
        if not np.all(np.isfinite(values)) or not np.all(
            np.isfinite(coefficients)
        ):
            raise ValueError("score model contains NaN or infinity")
        names = tuple(map(str, self.term_names))
        if len(names) != values.shape[1] or any(not name for name in names):
            raise ValueError("one nonempty name is required per term")
        values_copy = np.array(values, copy=True, order="C")
        coefficients_copy = np.array(coefficients, copy=True, order="C")
        ids_copy = np.array(ids, copy=True, order="C")
        values_copy.flags.writeable = False
        coefficients_copy.flags.writeable = False
        ids_copy.flags.writeable = False
        object.__setattr__(self, "values", values_copy)
        object.__setattr__(self, "coefficients", coefficients_copy)
        object.__setattr__(self, "token_ids", ids_copy)
        object.__setattr__(self, "term_names", names)

    @classmethod
    def create(
        cls,
        values: np.ndarray,
        coefficients: np.ndarray | Iterable[float],
        *,
        token_ids: np.ndarray | Iterable[int] | None = None,
        term_names: Iterable[str] | None = None,
    ) -> "AdditiveScoreModel":
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("values must be two-dimensional")
        ids = (
            np.arange(matrix.shape[0], dtype=np.int64)
            if token_ids is None
            else np.asarray(token_ids, dtype=np.int64)
        )
        names = (
            tuple(f"term_{index}" for index in range(matrix.shape[1]))
            if term_names is None
            else tuple(term_names)
        )
        return cls(matrix, np.asarray(coefficients), ids, names)

    @property
    def rows(self) -> int:
        return int(self.values.shape[0])

    @property
    def terms(self) -> int:
        return int(self.values.shape[1])

    def row_scores(self) -> np.ndarray:
        # These are nominal exact-binary-input centres used for controlled
        # equality tests.  Pruning thresholds use separately outward sums.
        return np.asarray(self.values @ self.coefficients, dtype=np.float64)

    def score_row_upper(self, row: int) -> float:
        contributions = np.fromiter(
            (
                _up_product(value, coefficient)
                for value, coefficient in zip(
                    self.values[int(row)],
                    self.coefficients,
                    strict=True,
                )
            ),
            dtype=np.float64,
            count=self.terms,
        )
        return _up_sum(contributions)

    def sorted_orders(self) -> tuple[np.ndarray, ...]:
        result: list[np.ndarray] = []
        ids = self.token_ids
        for term, coefficient in enumerate(self.coefficients):
            column = self.values[:, term]
            if coefficient < 0.0:
                order = np.lexsort((ids, column))
            else:
                order = np.lexsort((ids, -column))
            result.append(np.asarray(order, dtype=np.int64))
        return tuple(result)


@dataclass(frozen=True)
class ThresholdSearchResult:
    candidate_id: int
    candidate_lower: float
    certified: bool
    complete_vocabulary_covered: bool
    exact_survivors: bool
    surviving_competitors: tuple[int, ...]
    depths: int
    sorted_entries_read: int
    random_accesses: int
    unique_rows_touched: int
    termination_threshold: float
    negative_term_count: int
    reversed_term_names: tuple[str, ...]
    search_method: str = "threshold_algorithm"


def threshold_search(
    model: AdditiveScoreModel,
    *,
    candidate_id: int,
    candidate_lower: float,
) -> ThresholdSearchResult:
    """Return the exact survivor set, stopping early only for a certificate."""

    threshold = float(candidate_lower)
    if not np.isfinite(threshold):
        raise ValueError("candidate_lower must be finite")
    candidate_rows = np.flatnonzero(model.token_ids == int(candidate_id))
    if candidate_rows.size != 1:
        raise ValueError("candidate_id must identify exactly one row")
    orders = model.sorted_orders()
    seen = np.zeros(model.rows, dtype=bool)
    survivors: set[int] = set()
    random_accesses = 0
    final_frontier = np.inf
    depths = 0

    for depth in range(model.rows):
        frontier_terms = np.empty(model.terms, dtype=np.float64)
        newly_seen: list[int] = []
        for term, order in enumerate(orders):
            row = int(order[depth])
            frontier_terms[term] = _up_product(
                model.values[row, term], model.coefficients[term]
            )
            if not seen[row]:
                seen[row] = True
                newly_seen.append(row)
        for row in newly_seen:
            random_accesses += 1
            token_id = int(model.token_ids[row])
            if token_id == int(candidate_id):
                continue
            upper = model.score_row_upper(row)
            if upper >= threshold:
                survivors.add(token_id)
        final_frontier = _up_sum(frontier_terms)
        depths = depth + 1
        # If a survivor has already been found, unseen rows must still be
        # resolved to emit the exact set.  With no survivor, this is the strict
        # TA certificate termination condition.
        if not survivors and final_frontier < threshold:
            break
        if np.all(seen):
            break

    exact = bool(np.all(seen) or (not survivors and final_frontier < threshold))
    if not exact:
        raise AssertionError("threshold search stopped without complete proof")
    negative_names = tuple(
        model.term_names[index]
        for index in np.flatnonzero(model.coefficients < 0.0)
    )
    survivor_tuple = tuple(sorted(survivors))
    return ThresholdSearchResult(
        candidate_id=int(candidate_id),
        candidate_lower=threshold,
        certified=not survivor_tuple,
        complete_vocabulary_covered=True,
        exact_survivors=True,
        surviving_competitors=survivor_tuple,
        depths=depths,
        sorted_entries_read=depths * model.terms,
        random_accesses=random_accesses,
        unique_rows_touched=int(np.count_nonzero(seen)),
        termination_threshold=float(final_frontier),
        negative_term_count=len(negative_names),
        reversed_term_names=negative_names,
    )


__all__ = [
    "AdditiveScoreModel",
    "ThresholdSearchResult",
    "threshold_search",
]

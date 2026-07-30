"""Projection occurrence audits and sequence-bootstrap metric aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Mapping, Sequence

import numpy as np

from .bounds import (
    AggregateBoundResult,
    RankBoundResult,
    evaluate_rank_bound,
    exact_residual_row_fallback,
    routed_aggregate_bound,
)
from .rounding import same_target_bits, target_dtype


@dataclass(frozen=True)
class ProjectionOccurrence:
    sequence_id: Hashable
    layer: int
    expert: int | None
    projection_metric: str
    result: RankBoundResult
    reference_float64: np.ndarray
    reference_rounded: np.ndarray
    interval_failures: int
    sealed_failures: int
    fallback_failures: int

    @property
    def rows(self) -> int:
        return int(self.reference_float64.size)

    @property
    def unresolved_rows(self) -> int:
        return int(np.count_nonzero(self.result.unresolved))

    @property
    def complete_seal(self) -> bool:
        return self.unresolved_rows == 0


def evaluate_projection_occurrence(
    *,
    sequence_id: Hashable,
    layer: int,
    expert: int | None,
    projection_metric: str,
    w0: np.ndarray,
    residual: np.ndarray,
    activation: np.ndarray,
    basis: np.ndarray,
    coefficient_precision: int,
    reference_float64: np.ndarray | None = None,
    target: str | np.dtype = np.float32,
    backend_arithmetic_envelope: np.ndarray | float = 0.0,
) -> ProjectionOccurrence:
    """Evaluate and immediately audit one gate/up/down occurrence."""

    result = evaluate_rank_bound(
        w0,
        residual,
        activation,
        basis,
        coefficient_precision,
        target=target,
        backend_arithmetic_envelope=backend_arithmetic_envelope,
    )
    reference = (
        np.asarray(reference_float64, dtype=np.float64)
        if reference_float64 is not None
        else np.asarray(result.y0 + np.asarray(residual) @ activation, dtype=np.float64)
    )
    if reference.shape != result.centre.shape:
        raise ValueError("reference output shape does not match projection rows")
    if not np.all(np.isfinite(reference)):
        raise ValueError("projection reference values must be finite")
    interval_violation = (reference < result.seal.lower) | (
        reference > result.seal.upper
    )
    rounded = np.asarray(reference, dtype=target_dtype(target))
    sealed = result.seal.sealed
    sealed_failures = int(
        np.count_nonzero(
            ~same_target_bits(
                result.seal.rounded[sealed], rounded[sealed], target
            )
        )
    )
    repaired = exact_residual_row_fallback(
        w0, residual, activation, result, target=target
    )
    fallback_failures = int(
        np.count_nonzero(~same_target_bits(repaired, rounded, target))
    )
    return ProjectionOccurrence(
        sequence_id=sequence_id,
        layer=int(layer),
        expert=None if expert is None else int(expert),
        projection_metric=projection_metric,
        result=result,
        reference_float64=reference,
        reference_rounded=rounded,
        interval_failures=int(np.count_nonzero(interval_violation)),
        sealed_failures=sealed_failures,
        fallback_failures=fallback_failures,
    )


@dataclass(frozen=True)
class AggregateOccurrence:
    sequence_id: Hashable
    layer: int
    result: AggregateBoundResult
    reference_float64: np.ndarray
    reference_rounded: np.ndarray
    interval_failures: int
    sealed_failures: int

    @property
    def rows(self) -> int:
        return int(self.reference_float64.size)

    @property
    def unresolved_rows(self) -> int:
        return int(np.count_nonzero(~self.result.seal.sealed))


def evaluate_aggregate_occurrence(
    *,
    sequence_id: Hashable,
    layer: int,
    expert_occurrences: Sequence[ProjectionOccurrence],
    routing_weights: np.ndarray,
    reference_float64: np.ndarray,
    target: str | np.dtype = np.float32,
    arithmetic_envelope: np.ndarray | float = 0.0,
) -> AggregateOccurrence:
    if not expert_occurrences:
        raise ValueError("aggregate requires at least one expert occurrence")
    centres = np.stack([item.result.centre for item in expert_occurrences])
    radii = np.stack([item.result.radius for item in expert_occurrences])
    result = routed_aggregate_bound(
        centres,
        radii,
        routing_weights,
        target=target,
        arithmetic_envelope=arithmetic_envelope,
    )
    reference = np.asarray(reference_float64, dtype=np.float64)
    if reference.shape != result.centre.shape:
        raise ValueError("aggregate reference shape mismatch")
    if not np.all(np.isfinite(reference)):
        raise ValueError("aggregate reference values must be finite")
    rounded = np.asarray(reference, dtype=target_dtype(target))
    interval_failures = int(
        np.count_nonzero(
            (reference < result.seal.lower) | (reference > result.seal.upper)
        )
    )
    sealed = result.seal.sealed
    sealed_failures = int(
        np.count_nonzero(
            ~same_target_bits(
                result.seal.rounded[sealed], rounded[sealed], target
            )
        )
    )
    return AggregateOccurrence(
        sequence_id=sequence_id,
        layer=int(layer),
        result=result,
        reference_float64=reference,
        reference_rounded=rounded,
        interval_failures=interval_failures,
        sealed_failures=sealed_failures,
    )


def _cluster_counts(
    occurrences: Sequence[ProjectionOccurrence],
) -> tuple[list[Hashable], np.ndarray, np.ndarray]:
    ordered: list[Hashable] = []
    lookup: dict[Hashable, int] = {}
    totals: list[int] = []
    unresolved: list[int] = []
    for occurrence in occurrences:
        sequence = occurrence.sequence_id
        if sequence not in lookup:
            lookup[sequence] = len(ordered)
            ordered.append(sequence)
            totals.append(0)
            unresolved.append(0)
        index = lookup[sequence]
        totals[index] += occurrence.rows
        unresolved[index] += occurrence.unresolved_rows
    return ordered, np.asarray(totals), np.asarray(unresolved)


def bootstrap_unresolved_fraction(
    occurrences: Sequence[ProjectionOccurrence],
    *,
    seed: int,
    replicates: int = 1000,
) -> tuple[float, float]:
    """Sequence-cluster bootstrap confidence interval."""

    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    sequences, totals, unresolved = _cluster_counts(occurrences)
    if not sequences or int(totals.sum()) == 0:
        raise ValueError("cannot bootstrap an empty occurrence set")
    if len(sequences) == 1:
        value = float(unresolved.sum() / totals.sum())
        return value, value
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        sample = rng.integers(0, len(sequences), size=len(sequences))
        denominator = int(totals[sample].sum())
        values[replicate] = unresolved[sample].sum() / denominator
    low, high = np.quantile(values, (0.025, 0.975))
    return float(low), float(high)


def unresolved_t06_row(
    occurrences: Sequence[ProjectionOccurrence],
    *,
    split: str,
    method: str,
    selector: str,
    codec: str,
    projection_metric: str,
    cumulative_rank: int,
    coefficient_precision: int,
    seed: int,
    bootstrap_replicates: int = 1000,
) -> dict[str, object]:
    if not occurrences:
        raise ValueError("T06 aggregation requires occurrences")
    if any(item.projection_metric != projection_metric for item in occurrences):
        raise ValueError("occurrence projection metric mismatch")
    rows_total = sum(item.rows for item in occurrences)
    unresolved = np.asarray(
        [item.unresolved_rows for item in occurrences], dtype=np.int64
    )
    rows_unresolved = int(unresolved.sum())
    ci_low, ci_high = bootstrap_unresolved_fraction(
        occurrences, seed=seed, replicates=bootstrap_replicates
    )
    return {
        "split": split,
        "method": method,
        "selector": selector,
        "codec": codec,
        "projection_metric": projection_metric,
        "cumulative_rank": int(cumulative_rank),
        "coefficient_precision": int(coefficient_precision),
        "rows_total": rows_total,
        "rows_sealed": rows_total - rows_unresolved,
        "unresolved_fraction": rows_unresolved / rows_total,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "complete_vector_seal_fraction": float(
            np.mean(unresolved == 0)
        ),
        "unresolved_rows_per_occurrence_p50": float(
            np.percentile(unresolved, 50)
        ),
        "unresolved_rows_per_occurrence_p90": float(
            np.percentile(unresolved, 90)
        ),
        "unresolved_rows_per_occurrence_p99": float(
            np.percentile(unresolved, 99)
        ),
    }


def expert_balanced_unresolved_fraction(
    occurrences: Sequence[ProjectionOccurrence],
) -> float:
    groups: dict[tuple[int, int], list[ProjectionOccurrence]] = {}
    for item in occurrences:
        if item.expert is None:
            raise ValueError("expert-balanced metric requires expert IDs")
        groups.setdefault((item.layer, item.expert), []).append(item)
    if not groups:
        raise ValueError("expert-balanced metric requires occurrences")
    rates = [
        sum(item.unresolved_rows for item in group)
        / sum(item.rows for item in group)
        for group in groups.values()
    ]
    return float(np.mean(rates))


def first_seal_stage_rows(
    stage_masks: Mapping[str, np.ndarray],
    *,
    projection_metric: str,
    codec: str,
    method: str,
    selector: str,
    stage_order: Sequence[str],
) -> list[dict[str, object]]:
    """Assign each flattened coordinate to its first sealing stage."""

    if not stage_order:
        raise ValueError("stage order cannot be empty")
    missing = [stage for stage in stage_order if stage not in stage_masks]
    if missing:
        raise ValueError(f"missing stage masks: {missing}")
    shapes = {np.asarray(stage_masks[stage], dtype=bool).shape for stage in stage_order}
    if len(shapes) != 1:
        raise ValueError("all stage masks must have the same shape")
    total = int(np.prod(next(iter(shapes))))
    remaining = np.ones(total, dtype=bool)
    rows: list[dict[str, object]] = []
    cumulative = 0
    for stage in stage_order:
        mask = np.asarray(stage_masks[stage], dtype=bool).reshape(-1)
        first = remaining & mask
        count = int(np.count_nonzero(first))
        cumulative += count
        rows.append(
            {
                "projection_metric": projection_metric,
                "codec": codec,
                "method": method,
                "selector": selector,
                "first_seal_stage": stage,
                "rows": count,
                "fraction_of_rows": count / total if total else 0.0,
                "cumulative_fraction": cumulative / total if total else 0.0,
            }
        )
        remaining &= ~mask
    fallback = int(np.count_nonzero(remaining))
    rows.append(
        {
            "projection_metric": projection_metric,
            "codec": codec,
            "method": method,
            "selector": selector,
            "first_seal_stage": "exact_residual_row",
            "rows": fallback,
            "fraction_of_rows": fallback / total if total else 0.0,
            "cumulative_fraction": 1.0 if total else 0.0,
        }
    )
    return rows

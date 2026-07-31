"""Positive diagonal Mahalanobis residual bounds."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np

from residual_pairs import (
    direct_pair,
    nonnegative_divide_upper,
    nonnegative_multiply_upper,
    sqrt_upper,
    sum_nonnegative_upper,
)


def _finite_vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector")
    return np.ascontiguousarray(result)


def validate_positive_diagonal(
    diagonal: object, *, expected_size: int | None = None
) -> np.ndarray:
    result = np.asarray(diagonal, dtype=np.float64)
    if result.ndim != 1:
        raise ValueError("metric diagonal must be one-dimensional")
    if expected_size is not None and result.size != expected_size:
        raise ValueError("metric diagonal has the wrong size")
    if not np.all(np.isfinite(result)) or np.any(result <= 0.0):
        raise ValueError("metric diagonal must be finite and strictly positive")
    return np.ascontiguousarray(result)


@dataclass(frozen=True)
class DiagonalMetric:
    metric_id: str
    diagonal: np.ndarray
    log_diagonal: np.ndarray

    def validate(self, *, expected_size: int | None = None) -> None:
        validate_positive_diagonal(
            self.diagonal, expected_size=expected_size
        )
        logs = _finite_vector(self.log_diagonal, name="log_diagonal")
        if logs.shape != self.diagonal.shape:
            raise ValueError("metric log/diagonal shapes differ")


def metric_from_log(
    log_diagonal: object,
    *,
    metric_id: str = "metric",
    enforce_zero_sum_gauge: bool = True,
) -> DiagonalMetric:
    """Decode ``M=diag(exp(s))`` and optionally impose ``sum(s)=0``."""

    logs = _finite_vector(log_diagonal, name="log_diagonal").copy()
    if logs.size == 0:
        raise ValueError("metric must have at least one coordinate")
    if enforce_zero_sum_gauge:
        logs -= float(np.mean(logs, dtype=np.float64))
        # Make the stored gauge deterministic and as close to exact as the
        # binary64 representation permits.
        logs[-1] = -float(np.sum(logs[:-1], dtype=np.float64))
    with np.errstate(over="ignore", under="ignore"):
        diagonal = np.exp(logs)
    validate_positive_diagonal(diagonal, expected_size=logs.size)
    return DiagonalMetric(
        metric_id=str(metric_id),
        diagonal=np.ascontiguousarray(diagonal, dtype=np.float64),
        log_diagonal=np.ascontiguousarray(logs, dtype=np.float64),
    )


def weighted_l2_norm_upper(
    vector: object, positive_diagonal: object
) -> float:
    """Upper bound for ``sqrt(sum_i diagonal_i * vector_i**2)``."""

    source = _finite_vector(vector, name="vector")
    diagonal = validate_positive_diagonal(
        positive_diagonal, expected_size=source.size
    )
    absolute = np.abs(source)
    if source.size == 0 or np.all(absolute == 0.0):
        return 0.0
    vector_scale = float(np.max(absolute))
    diagonal_scale = float(np.max(diagonal))
    normalized_vector = np.asarray(
        nonnegative_divide_upper(absolute, vector_scale), dtype=np.float64
    )
    normalized_diagonal = np.asarray(
        nonnegative_divide_upper(diagonal, diagonal_scale), dtype=np.float64
    )
    squares = np.asarray(
        nonnegative_multiply_upper(
            normalized_vector, normalized_vector
        ),
        dtype=np.float64,
    )
    terms = np.asarray(
        nonnegative_multiply_upper(squares, normalized_diagonal),
        dtype=np.float64,
    )
    summed = float(sum_nonnegative_upper(terms))
    root = float(sqrt_upper(summed))
    diagonal_root = float(sqrt_upper(diagonal_scale))
    prefactor = float(
        nonnegative_multiply_upper(vector_scale, diagonal_root)
    )
    return float(nonnegative_multiply_upper(prefactor, root))


@dataclass(frozen=True)
class MetricBound:
    bound: float
    residual_norm: float
    activation_norm: float
    metric_id: str


def mahalanobis_bound(
    residual: object,
    activation: object,
    metric: DiagonalMetric | object,
    *,
    metric_id: str | None = None,
) -> MetricBound:
    """Apply diagonal Cauchy:

    ``|v.T x| <= sqrt(v.T M v) sqrt(x.T M^-1 x)``.
    """

    v = _finite_vector(residual, name="residual")
    x = _finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("residual and activation dimensions differ")
    if isinstance(metric, DiagonalMetric):
        metric.validate(expected_size=v.size)
        diagonal = metric.diagonal
        identifier = metric.metric_id
    else:
        diagonal = validate_positive_diagonal(metric, expected_size=v.size)
        identifier = "metric" if metric_id is None else str(metric_id)
    residual_norm = weighted_l2_norm_upper(v, diagonal)
    inverse = np.asarray(
        nonnegative_divide_upper(1.0, diagonal), dtype=np.float64
    )
    activation_norm = weighted_l2_norm_upper(x, inverse)
    bound = float(
        nonnegative_multiply_upper(residual_norm, activation_norm)
    )
    return MetricBound(
        bound=bound,
        residual_norm=residual_norm,
        activation_norm=activation_norm,
        metric_id=identifier,
    )


def pair_mahalanobis_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    metric: DiagonalMetric | object,
    *,
    metric_id: str | None = None,
) -> MetricBound:
    pair = direct_pair(row_candidate, row_competitor)
    # The weighted norm is monotone in component magnitude, so the outward
    # pair magnitudes can safely stand in for the exact signed difference.
    return mahalanobis_bound(
        pair.absolute_upper,
        activation,
        metric,
        metric_id=metric_id,
    )


@dataclass(frozen=True)
class MetricLibrarySelection:
    bound: float
    metric_id: str
    selected_index: int
    per_metric: tuple[MetricBound, ...]


def metric_library_bound(
    residual: object,
    activation: object,
    metrics: Sequence[DiagonalMetric] | object,
) -> MetricLibrarySelection:
    """Take the minimum of independently valid diagonal-metric bounds."""

    v = _finite_vector(residual, name="residual")
    x = _finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("residual and activation dimensions differ")
    if isinstance(metrics, np.ndarray):
        array = np.asarray(metrics, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != v.size:
            raise ValueError("metric dictionary must have shape [K, width]")
        dictionary = tuple(
            DiagonalMetric(
                metric_id=f"metric_{index}",
                diagonal=validate_positive_diagonal(
                    row, expected_size=v.size
                ),
                log_diagonal=np.log(row),
            )
            for index, row in enumerate(array)
        )
    else:
        dictionary = tuple(metrics)  # type: ignore[arg-type]
    if not dictionary:
        raise ValueError("metric dictionary is empty")
    results = tuple(
        mahalanobis_bound(v, x, metric) for metric in dictionary
    )
    selected = min(range(len(results)), key=lambda index: results[index].bound)
    winner = results[selected]
    return MetricLibrarySelection(
        bound=winner.bound,
        metric_id=winner.metric_id,
        selected_index=selected,
        per_metric=results,
    )


def pair_metric_library_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    metrics: Sequence[DiagonalMetric] | object,
) -> MetricLibrarySelection:
    pair = direct_pair(row_candidate, row_competitor)
    return metric_library_bound(pair.absolute_upper, activation, metrics)


__all__ = [
    "DiagonalMetric",
    "MetricBound",
    "MetricLibrarySelection",
    "mahalanobis_bound",
    "metric_from_log",
    "metric_library_bound",
    "pair_mahalanobis_bound",
    "pair_metric_library_bound",
    "validate_positive_diagonal",
    "weighted_l2_norm_upper",
]

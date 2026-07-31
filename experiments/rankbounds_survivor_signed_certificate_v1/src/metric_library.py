"""Positive diagonal Young-envelope residual bounds.

For every strictly positive diagonal ``alpha`` and every coordinate,

``abs(v_i x_i) <= 0.5 * (alpha_i v_i**2 + x_i**2 / alpha_i)``.

Consequently every metric in a dictionary is independently sound.  Selecting
the minimum using runtime ``x`` can affect tightness, never containment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from expert_side_factor import guard_deployment_inputs
from residual_bounds import (
    add_nonnegative_upper,
    direct_pair,
    divide_nonnegative_upper,
    finite_matrix,
    finite_vector,
    multiply_nonnegative_upper,
    nonnegative,
    sum_nonnegative_upper,
)


def validate_positive_metric(alpha: object, *, expected_width: int | None = None) -> np.ndarray:
    result = np.asarray(alpha, dtype=np.float64)
    if result.ndim != 1:
        raise ValueError("metric alpha must be a vector")
    if expected_width is not None and result.size != expected_width:
        raise ValueError("metric alpha has the wrong width")
    if result.size == 0 or not np.all(np.isfinite(result)) or np.any(result <= 0.0):
        raise ValueError("metric alpha must be finite and strictly positive")
    return np.ascontiguousarray(result)


@dataclass(frozen=True)
class YoungMetric:
    metric_id: str
    alpha: np.ndarray
    log_alpha: np.ndarray

    def validate(self, *, expected_width: int | None = None) -> None:
        decoded = validate_positive_metric(self.alpha, expected_width=expected_width)
        logs = finite_vector(self.log_alpha, name="log_alpha")
        if decoded.shape != logs.shape:
            raise ValueError("metric alpha/log_alpha shapes differ")


def metric_from_log(
    log_alpha: object,
    *,
    metric_id: str = "metric",
    zero_sum_gauge: bool = True,
) -> YoungMetric:
    logs = finite_vector(log_alpha, name="log_alpha").copy()
    if logs.size == 0:
        raise ValueError("metric must be nonempty")
    if zero_sum_gauge:
        logs -= float(np.mean(logs, dtype=np.float64))
        logs[-1] = -float(np.sum(logs[:-1], dtype=np.float64))
    with np.errstate(over="ignore", under="ignore"):
        alpha = np.exp(logs)
    validate_positive_metric(alpha, expected_width=logs.size)
    return YoungMetric(
        metric_id=str(metric_id),
        alpha=np.ascontiguousarray(alpha),
        log_alpha=np.ascontiguousarray(logs),
    )


def static_young_term_upper(residual: object, alpha: object) -> float:
    """Return upper ``sum_i alpha_i residual_i**2`` proof metadata."""

    v = finite_vector(residual, name="residual")
    diagonal = validate_positive_metric(alpha, expected_width=v.size)
    squares = np.asarray(
        multiply_nonnegative_upper(np.abs(v), np.abs(v)), dtype=np.float64
    )
    terms = np.asarray(
        multiply_nonnegative_upper(diagonal, squares), dtype=np.float64
    )
    return float(sum_nonnegative_upper(terms))


def runtime_young_term_upper(activation: object, alpha: object) -> float:
    """Return upper ``sum_i activation_i**2 / alpha_i``."""

    x = finite_vector(activation, name="activation")
    diagonal = validate_positive_metric(alpha, expected_width=x.size)
    squares = np.asarray(
        multiply_nonnegative_upper(np.abs(x), np.abs(x)), dtype=np.float64
    )
    terms = np.asarray(divide_nonnegative_upper(squares, diagonal), dtype=np.float64)
    return float(sum_nonnegative_upper(terms))


@dataclass(frozen=True)
class YoungBound:
    bound: float
    metric_id: str
    static_term: float
    runtime_term: float


def young_envelope_bound(
    residual: object,
    activation: object,
    metric: YoungMetric | object,
    *,
    metric_id: str | None = None,
    deployment_inputs: Mapping[str, object] | None = None,
) -> YoungBound:
    guard_deployment_inputs(deployment_inputs)
    v = finite_vector(residual, name="residual")
    x = finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("residual and activation dimensions differ")
    if isinstance(metric, YoungMetric):
        metric.validate(expected_width=v.size)
        alpha = metric.alpha
        identifier = metric.metric_id
    else:
        alpha = validate_positive_metric(metric, expected_width=v.size)
        identifier = str(metric_id or "metric")
    static = static_young_term_upper(v, alpha)
    runtime = runtime_young_term_upper(x, alpha)
    total = float(add_nonnegative_upper(static, runtime))
    bound = float(multiply_nonnegative_upper(0.5, total))
    return YoungBound(bound, identifier, static, runtime)


def pair_young_envelope_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    metric: YoungMetric | object,
    *,
    metric_id: str | None = None,
    deployment_inputs: Mapping[str, object] | None = None,
) -> YoungBound:
    pair = direct_pair(row_candidate, row_competitor)
    return young_envelope_bound(
        pair.absolute_upper,
        activation,
        metric,
        metric_id=metric_id,
        deployment_inputs=deployment_inputs,
    )


@dataclass(frozen=True)
class MetricLibrarySelection:
    bound: float
    metric_id: str
    selected_index: int
    per_metric: tuple[YoungBound, ...]


def _coerce_metrics(
    metrics: Sequence[YoungMetric] | object, width: int
) -> tuple[YoungMetric, ...]:
    if isinstance(metrics, np.ndarray):
        array = np.asarray(metrics, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != width:
            raise ValueError("metric dictionary must have shape [K, width]")
        return tuple(
            YoungMetric(
                metric_id=f"metric_{index}",
                alpha=validate_positive_metric(row, expected_width=width),
                log_alpha=np.log(row),
            )
            for index, row in enumerate(array)
        )
    dictionary = tuple(metrics)  # type: ignore[arg-type]
    if not dictionary:
        raise ValueError("metric dictionary is empty")
    for metric in dictionary:
        if not isinstance(metric, YoungMetric):
            raise TypeError("metric dictionary entries must be YoungMetric objects")
        metric.validate(expected_width=width)
    return dictionary


def metric_library_bound(
    residual: object,
    activation: object,
    metrics: Sequence[YoungMetric] | object,
    *,
    deployment_inputs: Mapping[str, object] | None = None,
) -> MetricLibrarySelection:
    guard_deployment_inputs(deployment_inputs)
    v = finite_vector(residual, name="residual")
    x = finite_vector(activation, name="activation")
    if v.shape != x.shape:
        raise ValueError("residual and activation dimensions differ")
    dictionary = _coerce_metrics(metrics, v.size)
    results = tuple(
        young_envelope_bound(v, x, metric) for metric in dictionary
    )
    selected = min(range(len(results)), key=lambda index: (results[index].bound, index))
    winner = results[selected]
    return MetricLibrarySelection(
        winner.bound, winner.metric_id, selected, results
    )


def pair_metric_library_bound(
    row_candidate: object,
    row_competitor: object,
    activation: object,
    metrics: Sequence[YoungMetric] | object,
    *,
    deployment_inputs: Mapping[str, object] | None = None,
) -> MetricLibrarySelection:
    pair = direct_pair(row_candidate, row_competitor)
    return metric_library_bound(
        pair.absolute_upper,
        activation,
        metrics,
        deployment_inputs=deployment_inputs,
    )


def expert_metric_library_bound(
    residuals: Sequence[object],
    routing_weights: object,
    activations: object,
    candidate: int,
    competitor: int,
    metrics: Sequence[YoungMetric] | object,
    *,
    deployment_inputs: Mapping[str, object] | None = None,
) -> float:
    """Select a sound metric independently for each selected expert."""

    guard_deployment_inputs(deployment_inputs)
    weights = finite_vector(routing_weights, name="routing_weights")
    x = finite_matrix(activations, name="activations")
    if not residuals or len(residuals) != weights.size or x.shape[0] != weights.size:
        raise ValueError("expert counts differ")
    total = 0.0
    shape: tuple[int, int] | None = None
    for expert, value in enumerate(residuals):
        matrix = finite_matrix(value, name=f"residuals[{expert}]")
        if shape is None:
            shape = matrix.shape
        elif matrix.shape != shape:
            raise ValueError("residual shapes differ")
        if not 0 <= candidate < matrix.shape[0] or not 0 <= competitor < matrix.shape[0]:
            raise IndexError("candidate or competitor outside vocabulary")
        pair = direct_pair(matrix[candidate], matrix[competitor])
        local = metric_library_bound(pair.absolute_upper, x[expert], metrics).bound
        term = multiply_nonnegative_upper(abs(weights[expert]), local)
        total = float(add_nonnegative_upper(total, term))
    return total


def fit_profile_metric(
    residual_samples: object,
    activation_samples: object,
    *,
    metric_id: str = "profile",
    epsilon: float = 1e-30,
) -> YoungMetric:
    """Deterministic training-only profile initializer.

    Minimizing the mean separable Young objective gives
    ``alpha_i=sqrt(E[x_i^2]/E[v_i^2])``.  The returned metric is gauge-normalized;
    this is a construction heuristic and is never itself a soundness claim.
    """

    residual = finite_matrix(residual_samples, name="residual_samples")
    activation = finite_matrix(activation_samples, name="activation_samples")
    if residual.shape != activation.shape:
        raise ValueError("training sample matrices must have the same shape")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    residual_energy = np.mean(residual * residual, axis=0)
    activation_energy = np.mean(activation * activation, axis=0)
    raw = np.sqrt(
        np.maximum(activation_energy, epsilon) / np.maximum(residual_energy, epsilon)
    )
    return metric_from_log(np.log(raw), metric_id=metric_id, zero_sum_gauge=True)


__all__ = [
    "MetricLibrarySelection",
    "YoungBound",
    "YoungMetric",
    "expert_metric_library_bound",
    "fit_profile_metric",
    "metric_from_log",
    "metric_library_bound",
    "pair_metric_library_bound",
    "pair_young_envelope_bound",
    "runtime_young_term_upper",
    "static_young_term_upper",
    "validate_positive_metric",
    "young_envelope_bound",
]

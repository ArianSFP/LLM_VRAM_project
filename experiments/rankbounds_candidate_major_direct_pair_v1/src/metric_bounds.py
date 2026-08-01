"""Controlled diagonal-Mahalanobis bounds for candidate-major diagnostics.

Every decoded diagonal is strictly positive.  Training affects tightness only;
soundness follows independently from weighted Cauchy--Schwarz.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


class MetricBoundError(ValueError):
    """Invalid metric geometry or non-finite input."""


def _matrix(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] == 0 or result.shape[1] == 0:
        raise MetricBoundError(f"{name} must be a nonempty matrix")
    if np.any(~np.isfinite(result)):
        raise MetricBoundError(f"{name} must be finite")
    return result


def _vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0 or np.any(~np.isfinite(result)):
        raise MetricBoundError(f"{name} must be a nonempty finite vector")
    return result


def _up(value: float) -> float:
    return math.nextafter(float(value), math.inf)


def _nonnegative_sum_up(values: Iterable[float]) -> float:
    materialized = [float(value) for value in values]
    if any(value < 0.0 or not math.isfinite(value) for value in materialized):
        raise MetricBoundError("outward sum requires finite nonnegative terms")
    return _up(math.fsum(materialized)) if materialized else 0.0


def _nonnegative_product_up(left: float, right: float) -> float:
    if left < 0.0 or right < 0.0 or not math.isfinite(left) or not math.isfinite(right):
        raise MetricBoundError("outward product requires finite nonnegative inputs")
    if left == 0.0 or right == 0.0:
        return 0.0
    return _up(left * right)


@dataclass(frozen=True)
class DiagonalMetric:
    metric_id: str
    log_diagonal: np.ndarray
    diagonal: np.ndarray
    inverse_diagonal: np.ndarray

    @property
    def dimension(self) -> int:
        return int(self.diagonal.size)

    @property
    def gauge_sum(self) -> float:
        return float(np.sum(self.log_diagonal, dtype=np.float64))


def decode_metric(log_diagonal: object, *, metric_id: str = "metric_0") -> DiagonalMetric:
    raw = _vector(log_diagonal, name="log_diagonal")
    gauge = np.asarray(raw - np.mean(raw, dtype=np.float64), dtype=np.float64)
    if np.any(np.abs(gauge) > 40.0):
        raise MetricBoundError("log diagonal exceeds controlled decoding range")
    diagonal = np.exp(gauge, dtype=np.float64)
    # The stored binary64 diagonal defines M.  Its reciprocal is decoded
    # independently and rounded upward; using a separately rounded exp(-s)
    # could make M_i * M^-1_i slightly smaller than one and break Cauchy.
    inverse = np.nextafter(np.reciprocal(diagonal, dtype=np.float64), np.inf)
    if (
        np.any(~np.isfinite(diagonal))
        or np.any(~np.isfinite(inverse))
        or np.any(diagonal <= 0.0)
        or np.any(inverse <= 0.0)
        or np.any(diagonal * inverse < 1.0)
    ):
        raise MetricBoundError("decoded metric is not strictly positive")
    # Freeze arrays so a trained dictionary cannot change after authentication.
    for value in (gauge, diagonal, inverse):
        value.setflags(write=False)
    return DiagonalMetric(str(metric_id), gauge, diagonal, inverse)


def mahalanobis_bound(residual: object, activation: object, metric: DiagonalMetric) -> float:
    v = _vector(residual, name="residual")
    x = _vector(activation, name="activation")
    if v.shape != x.shape or v.size != metric.dimension:
        raise MetricBoundError("metric-bound geometry mismatch")
    a2 = _nonnegative_sum_up(
        _nonnegative_product_up(float(weight), float(coefficient) ** 2)
        for weight, coefficient in zip(metric.diagonal, v, strict=True)
    )
    b2 = _nonnegative_sum_up(
        _nonnegative_product_up(float(weight), float(coefficient) ** 2)
        for weight, coefficient in zip(metric.inverse_diagonal, x, strict=True)
    )
    return _nonnegative_product_up(_up(math.sqrt(a2)), _up(math.sqrt(b2)))


def l2_bound(residual: object, activation: object) -> float:
    v = _vector(residual, name="residual")
    x = _vector(activation, name="activation")
    if v.shape != x.shape:
        raise MetricBoundError("L2 geometry mismatch")
    return mahalanobis_bound(v, x, decode_metric(np.zeros(v.size), metric_id="identity"))


def width_one_bound(residual: object, activation: object) -> float:
    v = _vector(residual, name="residual")
    x = _vector(activation, name="activation")
    if v.shape != x.shape:
        raise MetricBoundError("width-one geometry mismatch")
    return _nonnegative_sum_up(
        _nonnegative_product_up(abs(float(left)), abs(float(right)))
        for left, right in zip(v, x, strict=True)
    )


def exact_dot_absolute(residual: object, activation: object) -> float:
    v = _vector(residual, name="residual")
    x = _vector(activation, name="activation")
    if v.shape != x.shape:
        raise MetricBoundError("dot geometry mismatch")
    return abs(math.fsum(float(left) * float(right) for left, right in zip(v, x, strict=True)))


def library_bound(
    residual: object,
    activation: object,
    metrics: Sequence[DiagonalMetric],
) -> tuple[float, str]:
    if not metrics:
        raise MetricBoundError("metric library is empty")
    values = [(mahalanobis_bound(residual, activation, metric), metric.metric_id) for metric in metrics]
    return min(values, key=lambda item: (item[0], item[1]))


def train_metric(
    residuals: object,
    activations: object,
    *,
    metric_id: str,
    iterations: int = 240,
    learning_rate: float = 0.18,
) -> DiagonalMetric:
    """Deterministically optimize tightness; the result never carries soundness.

    The objective is mean log weighted-Cauchy radius.  The zero-sum gauge is
    restored after every step and log weights are clipped to a finite interval.
    """

    v = _matrix(residuals, name="residuals")
    x = _matrix(activations, name="activations")
    if v.shape != x.shape:
        raise MetricBoundError("training matrices differ")
    if iterations <= 0 or learning_rate <= 0.0 or not math.isfinite(learning_rate):
        raise MetricBoundError("invalid optimizer controls")
    v2 = np.square(v, dtype=np.float64)
    x2 = np.square(x, dtype=np.float64)
    s = np.zeros(v.shape[1], dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    for step in range(iterations):
        positive = np.exp(s, dtype=np.float64)
        inverse = np.exp(-s, dtype=np.float64)
        a2 = np.maximum(v2 @ positive, tiny)
        b2 = np.maximum(x2 @ inverse, tiny)
        first = (v2 * positive[None, :]) / a2[:, None]
        second = (x2 * inverse[None, :]) / b2[:, None]
        gradient = 0.5 * np.mean(first - second, axis=0, dtype=np.float64)
        gradient -= np.mean(gradient, dtype=np.float64)
        rate = learning_rate / math.sqrt(1.0 + step / 40.0)
        s = np.clip(s - rate * gradient, -12.0, 12.0)
        s -= np.mean(s, dtype=np.float64)
    return decode_metric(s, metric_id=metric_id)


def train_metric_dictionary(
    residuals: object,
    activations: object,
    *,
    count: int,
    iterations: int = 240,
) -> tuple[DiagonalMetric, ...]:
    v = _matrix(residuals, name="residuals")
    x = _matrix(activations, name="activations")
    if v.shape != x.shape:
        raise MetricBoundError("dictionary training matrices differ")
    if count <= 0 or count > v.shape[0]:
        raise MetricBoundError("invalid metric dictionary size")
    # Deterministic activation-profile buckets.  Selection of the minimum
    # remains sound even if these buckets generalize poorly.
    order = np.argsort(np.linalg.norm(x, axis=1), kind="stable")
    buckets = np.array_split(order, count)
    return tuple(
        train_metric(
            v[indices],
            x[indices],
            metric_id=f"metric_{count}_{bucket_index}",
            iterations=iterations,
        )
        for bucket_index, indices in enumerate(buckets)
    )

"""Controlled adjoint-landmark selection and containment kernels.

Landmarks retain a signed contribution from an observed adjoint and bound only
``delta_q``.  Selection on synthetic arrays validates mechanics only; genuine
evidence requires authenticated downstream adjoints and split discipline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .adjoint_bases import (
    CONTROLLED_EVIDENCE,
    residual_induced_radius,
    residual_scalar_interval,
)
from .interval_arithmetic import interval_add, require_finite, symmetric_interval


MAX_CONTROLLED_SELECTION_SAMPLES = 4096


@dataclass(frozen=True)
class LandmarkSet:
    family: str
    indices: tuple[int, ...]
    landmarks: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


@dataclass(frozen=True)
class LandmarkDecomposition:
    landmark_index: int
    landmark: np.ndarray
    residual: np.ndarray
    distance: float
    metric: str
    evidence: str = CONTROLLED_EVIDENCE


@dataclass(frozen=True)
class LandmarkContainment:
    signed_center: float
    radius: float
    lower: float
    upper: float
    exact_scalar: float
    contained: bool
    evidence: str = CONTROLLED_EVIDENCE


def _samples(value: object, *, name: str = "adjoint samples") -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) <= 0:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if matrix.shape[0] > MAX_CONTROLLED_SELECTION_SAMPLES:
        raise ValueError(
            f"controlled landmark selection is capped at {MAX_CONTROLLED_SELECTION_SAMPLES} samples"
        )
    require_finite(matrix, what=name)
    return matrix


def _operators(
    values: Iterable[object] | None, *, adjoint_dimension: int
) -> tuple[np.ndarray, ...] | None:
    if values is None:
        return None
    result = tuple(np.asarray(value, dtype=np.float64) for value in values)
    if not result:
        raise ValueError("residual-induced distance requires at least one operator")
    for operator in result:
        if operator.ndim != 2 or operator.shape[0] != adjoint_dimension:
            raise ValueError(
                "each residual operator must have shape [adjoint_dimension, input_width]"
            )
        require_finite(operator, what="residual operator")
    return result


def _count(count: int, sample_count: int) -> int:
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise TypeError("landmark count must be an integer")
    result = int(count)
    if result <= 0 or result > sample_count:
        raise ValueError("landmark count must be in [1, sample_count]")
    return result


def residual_induced_distances(
    samples: object,
    landmark: object,
    residual_operators: Iterable[object],
) -> np.ndarray:
    matrix = _samples(samples)
    center = np.asarray(landmark, dtype=np.float64)
    if center.ndim != 1 or center.size != matrix.shape[1]:
        raise ValueError("landmark dimension differs from adjoint dimension")
    require_finite(center, what="landmark")
    operators = _operators(residual_operators, adjoint_dimension=matrix.shape[1])
    assert operators is not None
    delta = matrix - center
    # A max across authenticated residual operators is a certificate-oriented
    # metric: no expert/operator is hidden by averaging.
    distances = np.zeros(matrix.shape[0], dtype=np.float64)
    for operator in operators:
        distances = np.maximum(distances, np.linalg.norm(delta @ operator, axis=1))
    require_finite(distances, what="residual-induced landmark distances")
    return distances


def _distances(
    samples: np.ndarray,
    landmark: np.ndarray,
    operators: tuple[np.ndarray, ...] | None,
) -> np.ndarray:
    if operators is None:
        result = np.linalg.norm(samples - landmark, axis=1)
    else:
        delta = samples - landmark
        result = np.zeros(samples.shape[0], dtype=np.float64)
        for operator in operators:
            result = np.maximum(result, np.linalg.norm(delta @ operator, axis=1))
    require_finite(result, what="landmark distances")
    return result


def medoid_landmarks(
    samples: object,
    count: int,
    *,
    residual_operators: Iterable[object] | None = None,
) -> LandmarkSet:
    """Deterministic greedy BUILD medoids under Euclidean or induced distance."""

    matrix = _samples(samples)
    checked_count = _count(count, matrix.shape[0])
    operators = _operators(residual_operators, adjoint_dimension=matrix.shape[1])
    selected: list[int] = []
    nearest = np.full(matrix.shape[0], np.inf, dtype=np.float64)
    while len(selected) < checked_count:
        best_index = -1
        best_cost = np.inf
        best_nearest: np.ndarray | None = None
        for index in range(matrix.shape[0]):
            if index in selected:
                continue
            candidate_nearest = np.minimum(
                nearest, _distances(matrix, matrix[index], operators)
            )
            cost = float(np.sum(candidate_nearest, dtype=np.float64))
            if cost < best_cost:
                best_index, best_cost, best_nearest = index, cost, candidate_nearest
        if best_index < 0 or best_nearest is None:
            raise RuntimeError("medoid selection failed")
        selected.append(best_index)
        nearest = best_nearest
    family = "residual_induced_medoid" if operators is not None else "medoid"
    return LandmarkSet(family, tuple(selected), matrix[selected].copy())


def kcentre_landmarks(
    samples: object,
    count: int,
    *,
    residual_operators: Iterable[object] | None = None,
) -> LandmarkSet:
    """Deterministic farthest-first k-centre landmarks.

    The first landmark is the lowest-index sample having maximum norm in the
    selected metric.  Subsequent ties likewise resolve to the lowest index.
    """

    matrix = _samples(samples)
    checked_count = _count(count, matrix.shape[0])
    operators = _operators(residual_operators, adjoint_dimension=matrix.shape[1])
    zero = np.zeros(matrix.shape[1], dtype=np.float64)
    first = int(np.argmax(_distances(matrix, zero, operators)))
    selected = [first]
    nearest = _distances(matrix, matrix[first], operators)
    while len(selected) < checked_count:
        masked = nearest.copy()
        masked[selected] = -np.inf
        index = int(np.argmax(masked))
        if not np.isfinite(masked[index]):
            raise ValueError("cannot select distinct k-centre landmarks")
        selected.append(index)
        nearest = np.minimum(nearest, _distances(matrix, matrix[index], operators))
    family = "residual_induced_kcentre" if operators is not None else "kcentre"
    return LandmarkSet(family, tuple(selected), matrix[selected].copy())


def residual_induced_landmarks(
    samples: object, count: int, residual_operators: Iterable[object]
) -> LandmarkSet:
    return kcentre_landmarks(
        samples, count, residual_operators=residual_operators
    )


def assign_landmark(
    q: object,
    landmarks: object,
    *,
    residual_operators: Iterable[object] | None = None,
) -> LandmarkDecomposition:
    centers = _samples(landmarks, name="landmarks")
    vector = np.asarray(q, dtype=np.float64)
    if vector.ndim != 1 or vector.size != centers.shape[1]:
        raise ValueError("adjoint must match landmark dimension")
    require_finite(vector, what="adjoint")
    operators = _operators(residual_operators, adjoint_dimension=vector.size)
    distances = _distances(centers, vector, operators)
    index = int(np.argmin(distances))
    landmark = centers[index].copy()
    return LandmarkDecomposition(
        landmark_index=index,
        landmark=landmark,
        residual=vector - landmark,
        distance=float(distances[index]),
        metric="residual_induced" if operators is not None else "euclidean",
    )


def audit_landmark_containment(
    q: object,
    decomposition: LandmarkDecomposition,
    residual_operator: object,
    activation: object,
) -> LandmarkContainment:
    vector = np.asarray(q, dtype=np.float64)
    operator = np.asarray(residual_operator, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if vector.ndim != 1 or x.ndim != 1 or operator.shape != (vector.size, x.size):
        raise ValueError("landmark containment dimensions are inconsistent")
    if decomposition.landmark.shape != vector.shape or decomposition.residual.shape != vector.shape:
        raise ValueError("landmark decomposition dimension differs from adjoint")
    require_finite(
        vector, operator, x, decomposition.landmark, decomposition.residual,
        what="landmark containment input",
    )
    if not np.array_equal(
        vector, decomposition.landmark + decomposition.residual
    ) and not np.allclose(
        vector, decomposition.landmark + decomposition.residual, rtol=1e-14, atol=1e-14
    ):
        raise ValueError("landmark decomposition does not reconstruct the adjoint")
    center_interval = residual_scalar_interval(decomposition.landmark, operator, x)
    center, _ = center_interval.center_radius()
    exact = float(vector @ (operator @ x))
    exact_interval = residual_scalar_interval(vector, operator, x)
    residual_radius = residual_induced_radius(decomposition.residual, operator, x)
    enclosure = interval_add(center_interval, symmetric_interval(residual_radius))
    _, radius = enclosure.center_radius()
    center_value = float(center)
    radius_value = float(radius)
    lower = float(enclosure.lower)
    upper = float(enclosure.upper)
    return LandmarkContainment(
        signed_center=center_value,
        radius=radius_value,
        lower=lower,
        upper=upper,
        exact_scalar=exact,
        contained=(
            lower <= float(exact_interval.lower)
            and float(exact_interval.upper) <= upper
        ),
    )


__all__ = [
    "LandmarkContainment",
    "LandmarkDecomposition",
    "LandmarkSet",
    "MAX_CONTROLLED_SELECTION_SAMPLES",
    "assign_landmark",
    "audit_landmark_containment",
    "kcentre_landmarks",
    "medoid_landmarks",
    "residual_induced_distances",
    "residual_induced_landmarks",
]

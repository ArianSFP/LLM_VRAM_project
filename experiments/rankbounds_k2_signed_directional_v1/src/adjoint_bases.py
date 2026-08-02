"""Controlled dynamic-adjoint basis kernels.

The functions in this module are numerical building blocks.  Passing their
tests is evidence about the implementation only; it is not evidence that a
basis learned from genuine model adjoints is useful.  Scientific use requires
authenticated adjoint traces and a separately recorded train/validation split.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .interval_arithmetic import (
    Interval,
    interval_dot,
    l2_norm_upper,
    require_finite,
    upper_product,
)


SUPPORTED_RANKS = (8, 16, 32, 64)
CONTROLLED_EVIDENCE = "controlled_synthetic_implementation_test_only"


@dataclass(frozen=True)
class BasisFit:
    family: str
    rank: int
    basis: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE


@dataclass(frozen=True)
class AdjointDecomposition:
    coefficients: np.ndarray
    reconstruction: np.ndarray
    residual: np.ndarray
    residual_l2_upper: float
    evidence: str = CONTROLLED_EVIDENCE


@dataclass(frozen=True)
class ResidualContainment:
    exact_residual_scalar: float
    exact_interval_lower: float
    exact_interval_upper: float
    radius: float
    contained: bool
    induced_residual_l2_upper: float
    activation_l2_upper: float
    evidence: str = CONTROLLED_EVIDENCE


def validate_supported_rank(rank: int) -> int:
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
        raise TypeError("rank must be an integer")
    value = int(rank)
    if value not in SUPPORTED_RANKS:
        raise ValueError(f"rank must be one of {SUPPORTED_RANKS}, got {value}")
    return value


def _matrix(value: object, *, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) <= 0:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    require_finite(matrix, what=name)
    return matrix


def _vector(value: object, *, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    require_finite(vector, what=name)
    return vector


def _canonicalize_columns(basis: np.ndarray) -> np.ndarray:
    result = np.asarray(basis, dtype=np.float64).copy()
    for column in range(result.shape[1]):
        pivot = int(np.argmax(np.abs(result[:, column])))
        if result[pivot, column] < 0.0:
            result[:, column] *= -1.0
    return result


def _validate_training_problem(samples: object, rank: int) -> tuple[np.ndarray, int]:
    matrix = _matrix(samples, name="adjoint samples")
    checked_rank = validate_supported_rank(rank)
    if checked_rank > min(matrix.shape):
        raise ValueError(
            "rank cannot exceed both the number of samples and adjoint dimension"
        )
    return matrix, checked_rank


def validate_orthonormal_basis(basis: object, *, tolerance: float = 1e-10) -> np.ndarray:
    matrix = _matrix(basis, name="adjoint basis")
    validate_supported_rank(matrix.shape[1])
    if matrix.shape[1] > matrix.shape[0]:
        raise ValueError("basis rank cannot exceed its output dimension")
    gram = matrix.T @ matrix
    defect = float(np.max(np.abs(gram - np.eye(matrix.shape[1]))))
    if not np.isfinite(defect) or defect > tolerance:
        raise ValueError(f"basis is not orthonormal (max defect {defect:.3e})")
    return matrix


def orthonormal_pca(
    samples: object, rank: int, *, normalize_samples: bool = False
) -> np.ndarray:
    """Fit an uncentred PCA basis, optionally normalizing every sample.

    Uncentred PCA is intentional because the runtime decomposition is linear
    through the origin: ``q = B (B.T q) + q_perp``.
    """

    matrix, checked_rank = _validate_training_problem(samples, rank)
    work = matrix.copy()
    if normalize_samples:
        norms = np.linalg.norm(work, axis=1)
        if np.any(~np.isfinite(norms)) or np.any(norms == 0.0):
            raise ValueError("normalized PCA requires every sample to be nonzero")
        work /= norms[:, None]
    _, singular_values, right = np.linalg.svd(work, full_matrices=False)
    rank_floor = (
        np.finfo(np.float64).eps
        * max(work.shape)
        * (float(singular_values[0]) if singular_values.size else 0.0)
    )
    if (
        singular_values.size < checked_rank
        or singular_values[checked_rank - 1] <= rank_floor
    ):
        raise ValueError("samples do not span the requested PCA rank")
    return _canonicalize_columns(right[:checked_rank].T)


def _operators(
    values: Iterable[object], *, adjoint_dimension: int
) -> tuple[np.ndarray, ...]:
    operators = tuple(_matrix(value, name="residual operator") for value in values)
    if not operators:
        raise ValueError("at least one residual operator is required")
    for operator in operators:
        if operator.shape[0] != adjoint_dimension:
            raise ValueError(
                "every residual operator must have shape [adjoint_dimension, input_width]"
            )
    return operators


def residual_induced_pca(
    samples: object, residual_operators: Iterable[object], rank: int
) -> np.ndarray:
    """Fit a q-space basis using variance in concatenated ``R.T @ q`` space.

    The left singular vectors rank training samples by residual-induced
    variation.  Mapping those directions back through the sample matrix and
    QR produces an orthonormal q-space basis suitable for runtime projection.
    This is a controlled hook, not a claim of certificate optimality.
    """

    matrix, checked_rank = _validate_training_problem(samples, rank)
    operators = _operators(residual_operators, adjoint_dimension=matrix.shape[1])
    features = np.concatenate([matrix @ operator for operator in operators], axis=1)
    require_finite(features, what="residual-induced features")
    left, singular_values, _ = np.linalg.svd(features, full_matrices=False)
    rank_floor = (
        np.finfo(np.float64).eps
        * max(features.shape)
        * (float(singular_values[0]) if singular_values.size else 0.0)
    )
    if (
        singular_values.size < checked_rank
        or singular_values[checked_rank - 1] <= rank_floor
    ):
        raise ValueError("residual-induced samples do not span the requested rank")
    q_directions = matrix.T @ left[:, :checked_rank]
    q_basis, triangular = np.linalg.qr(q_directions, mode="reduced")
    if q_basis.shape[1] != checked_rank:
        raise ValueError("could not construct the requested q-space rank")
    diagonal = np.abs(np.diag(triangular))
    scale = max(1.0, float(np.linalg.norm(q_directions, ord=2)))
    if np.any(diagonal <= np.finfo(np.float64).eps * scale):
        raise ValueError("residual-induced q-space directions are rank deficient")
    return _canonicalize_columns(q_basis)


def _induced_score(vector: np.ndarray, operators: Sequence[np.ndarray]) -> float:
    return max(float(np.linalg.norm(operator.T @ vector)) for operator in operators)


def certificate_greedy_basis(
    samples: object, residual_operators: Iterable[object], rank: int
) -> np.ndarray:
    """Greedily reduce the largest observed ``max_R ||R.T q_perp||_2``.

    Lowest sample index resolves exact ties, making controlled runs
    deterministic.  Failure to find a new independent direction is reported
    rather than silently padding the basis.
    """

    matrix, checked_rank = _validate_training_problem(samples, rank)
    operators = _operators(residual_operators, adjoint_dimension=matrix.shape[1])
    columns: list[np.ndarray] = []
    for _ in range(checked_rank):
        best_index = -1
        best_score = -1.0
        best_residual: np.ndarray | None = None
        for index, sample in enumerate(matrix):
            residual = sample.copy()
            if columns:
                current = np.column_stack(columns)
                residual -= current @ (current.T @ residual)
                # Reorthogonalize once to limit accumulated projection error.
                residual -= current @ (current.T @ residual)
            score = _induced_score(residual, operators)
            if score > best_score:
                best_index, best_score, best_residual = index, score, residual
        if best_index < 0 or best_residual is None:
            raise RuntimeError("certificate-greedy selection failed")
        norm = float(np.linalg.norm(best_residual))
        scale = max(1.0, float(np.linalg.norm(matrix[best_index])))
        if not np.isfinite(norm) or norm <= np.finfo(np.float64).eps * scale:
            raise ValueError("samples cannot supply the requested greedy rank")
        column = best_residual / norm
        pivot = int(np.argmax(np.abs(column)))
        if column[pivot] < 0.0:
            column = -column
        columns.append(column)
    return validate_orthonormal_basis(np.column_stack(columns), tolerance=2e-10)


def fit_basis(
    samples: object,
    rank: int,
    *,
    family: str,
    residual_operators: Iterable[object] | None = None,
) -> BasisFit:
    normalized_family = family.strip().lower().replace("-", "_")
    if normalized_family == "pca":
        basis = orthonormal_pca(samples, rank)
    elif normalized_family in ("normalized_pca", "normalised_pca"):
        basis = orthonormal_pca(samples, rank, normalize_samples=True)
        normalized_family = "normalized_pca"
    elif normalized_family == "residual_induced_pca":
        if residual_operators is None:
            raise ValueError("residual-induced PCA requires residual operators")
        basis = residual_induced_pca(samples, residual_operators, rank)
    elif normalized_family == "certificate_greedy":
        if residual_operators is None:
            raise ValueError("certificate-greedy fitting requires residual operators")
        basis = certificate_greedy_basis(samples, residual_operators, rank)
    else:
        raise ValueError(f"unsupported basis family: {family!r}")
    return BasisFit(family=normalized_family, rank=int(rank), basis=basis)


def decompose_adjoint(q: object, basis: object) -> AdjointDecomposition:
    vector = _vector(q, name="adjoint")
    matrix = validate_orthonormal_basis(basis)
    if matrix.shape[0] != vector.size:
        raise ValueError("adjoint and basis output dimensions differ")
    coefficients = matrix.T @ vector
    reconstruction = matrix @ coefficients
    residual = vector - reconstruction
    require_finite(coefficients, reconstruction, residual, what="adjoint decomposition")
    return AdjointDecomposition(
        coefficients=coefficients,
        reconstruction=reconstruction,
        residual=residual,
        residual_l2_upper=float(l2_norm_upper(residual)),
    )


def residual_induced_radius(
    residual: object, residual_operator: object, activation: object
) -> float:
    q_perp = _vector(residual, name="adjoint residual")
    operator = _matrix(residual_operator, name="residual operator")
    x = _vector(activation, name="activation")
    if operator.shape != (q_perp.size, x.size):
        raise ValueError(
            "residual operator must have shape [adjoint_dimension, activation_dimension]"
        )
    induced_abs_upper = _induced_coordinate_abs_upper(q_perp, operator)
    radius = upper_product(l2_norm_upper(induced_abs_upper), l2_norm_upper(x))
    if np.ndim(radius) != 0 or not np.isfinite(radius):
        raise FloatingPointError("residual containment radius is not finite")
    return float(radius)


def _induced_coordinate_intervals(
    q: np.ndarray, operator: np.ndarray
) -> tuple[Interval, ...]:
    return tuple(
        interval_dot(Interval.point(q), Interval.point(operator[:, column]))
        for column in range(operator.shape[1])
    )


def _induced_coordinate_abs_upper(q: np.ndarray, operator: np.ndarray) -> np.ndarray:
    values = np.asarray(
        [float(interval.max_abs()) for interval in _induced_coordinate_intervals(q, operator)],
        dtype=np.float64,
    )
    require_finite(values, what="interval-enclosed induced residual")
    return values


def residual_scalar_interval(
    q: object, residual_operator: object, activation: object
) -> Interval:
    """Outward binary64 enclosure of ``q.T @ R @ x`` for fixed inputs."""

    vector = _vector(q, name="adjoint")
    operator = _matrix(residual_operator, name="residual operator")
    x = _vector(activation, name="activation")
    if operator.shape != (vector.size, x.size):
        raise ValueError(
            "residual operator must have shape [adjoint_dimension, activation_dimension]"
        )
    induced = _induced_coordinate_intervals(vector, operator)
    lower = np.asarray([float(value.lower) for value in induced], dtype=np.float64)
    upper = np.asarray([float(value.upper) for value in induced], dtype=np.float64)
    return interval_dot(Interval(lower, upper), Interval.point(x))


def audit_residual_containment(
    residual: object, residual_operator: object, activation: object
) -> ResidualContainment:
    q_perp = _vector(residual, name="adjoint residual")
    operator = _matrix(residual_operator, name="residual operator")
    x = _vector(activation, name="activation")
    if operator.shape != (q_perp.size, x.size):
        raise ValueError(
            "residual operator must have shape [adjoint_dimension, activation_dimension]"
        )
    induced_abs_upper = _induced_coordinate_abs_upper(q_perp, operator)
    induced_norm = float(l2_norm_upper(induced_abs_upper))
    activation_norm = float(l2_norm_upper(x))
    radius = float(upper_product(induced_norm, activation_norm))
    exact_interval = residual_scalar_interval(q_perp, operator, x)
    exact = float(q_perp @ (operator @ x))
    if not np.isfinite(exact):
        raise FloatingPointError("exact residual scalar is not finite")
    return ResidualContainment(
        exact_residual_scalar=exact,
        exact_interval_lower=float(exact_interval.lower),
        exact_interval_upper=float(exact_interval.upper),
        radius=radius,
        contained=(
            float(exact_interval.lower) >= -radius
            and float(exact_interval.upper) <= radius
        ),
        induced_residual_l2_upper=induced_norm,
        activation_l2_upper=activation_norm,
    )


__all__ = [
    "AdjointDecomposition",
    "BasisFit",
    "CONTROLLED_EVIDENCE",
    "ResidualContainment",
    "SUPPORTED_RANKS",
    "audit_residual_containment",
    "certificate_greedy_basis",
    "decompose_adjoint",
    "fit_basis",
    "orthonormal_pca",
    "residual_induced_pca",
    "residual_induced_radius",
    "residual_scalar_interval",
    "validate_orthonormal_basis",
    "validate_supported_rank",
]

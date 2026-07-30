"""Flat cumulative token-directed basis training.

Only caller-supplied training records are consumed.  The module does not know
or inspect target-test labels, and it refuses unsupported rank completion
instead of filling PCA bases with arbitrary orthogonal columns.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Sequence

import numpy as np

from rankbounds_nvme.bounds import assert_orthonormal, orthonormalize


BASIS_METHODS = (
    "activation_pca",
    "residual_svd",
    "joint_greedy",
    "random",
    "dual_pca",
    "primal_dual_pca",
    "certificate_greedy",
)


@dataclass(frozen=True)
class CertificateTrainingPair:
    activation: np.ndarray
    dual: np.ndarray
    shadow_margin: float
    byte_cost: float = 1.0


@dataclass(frozen=True)
class BasisTrainingResult:
    method: str
    requested_rank: int
    supported_rank: int
    available: bool
    reason: str
    basis: np.ndarray
    training_sequences: tuple[str, ...]
    training_samples: int
    basis_sha256: str | None


def _hash_basis(basis: np.ndarray) -> str:
    value = np.ascontiguousarray(np.asarray(basis, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode("ascii"))
    if value.size:
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("sample matrix must be two-dimensional")
    norms = np.linalg.norm(a, axis=1)
    keep = norms > 0
    if not np.any(keep):
        return np.empty((0, a.shape[1]), dtype=np.float64)
    return a[keep] / norms[keep, np.newaxis]


def _covariance_eigenvectors(
    covariance: np.ndarray, requested: int
) -> tuple[np.ndarray, int]:
    c = np.asarray(covariance, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("covariance must be square")
    symmetric = (c + c.T) * 0.5
    values, vectors = np.linalg.eigh(symmetric)
    order = np.argsort(values, kind="stable")[::-1]
    values = np.maximum(values[order], 0.0)
    vectors = vectors[:, order]
    threshold = (
        0.0
        if values.size == 0 or values[0] == 0
        else values[0] * max(c.shape) * np.finfo(np.float64).eps * 16.0
    )
    supported = int(np.count_nonzero(values > threshold))
    take = min(requested, supported)
    basis = orthonormalize(vectors[:, :take]) if take else vectors[:, :0]
    return basis, supported


def _sample_covariance(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError("samples must be a finite two-dimensional array")
    return x.T @ x


def _residual_covariance(
    residuals: Sequence[np.ndarray], width: int
) -> np.ndarray:
    covariance = np.zeros((width, width), dtype=np.float64)
    for residual in residuals:
        value = np.asarray(residual, dtype=np.float64)
        if value.ndim != 2 or value.shape[1] != width:
            raise ValueError("residual matrix has incompatible input width")
        if not np.all(np.isfinite(value)):
            raise ValueError("residual matrices must be finite")
        covariance += value.T @ value
    return covariance


def deterministic_random_basis(width: int, rank: int, seed: int) -> np.ndarray:
    if not 0 <= rank <= width:
        raise ValueError("random basis rank is invalid")
    if rank == 0:
        return np.empty((width, 0), dtype=np.float64)
    random = np.random.default_rng(seed)
    basis = orthonormalize(random.standard_normal((width, rank)))
    if basis.shape[1] != rank:
        raise RuntimeError("deterministic random candidates lost rank")
    return basis


def _joint_greedy(
    activations: np.ndarray,
    residual_covariance: np.ndarray,
    requested: int,
) -> tuple[np.ndarray, int]:
    width = activations.shape[1]
    activation_candidates, activation_support = _covariance_eigenvectors(
        _sample_covariance(activations), min(width, max(2 * requested, requested))
    )
    residual_candidates, residual_support = _covariance_eigenvectors(
        residual_covariance, min(width, max(2 * requested, requested))
    )
    candidates = np.concatenate(
        (activation_candidates, residual_candidates), axis=1
    )
    support = min(
        width,
        int(np.linalg.matrix_rank(candidates))
        if candidates.size
        else 0,
    )
    selected = np.empty((width, 0), dtype=np.float64)
    for _ in range(min(requested, support)):
        best_score = -np.inf
        best: np.ndarray | None = None
        for column in range(candidates.shape[1]):
            direction = orthonormalize(
                candidates[:, column : column + 1], against=selected
            )
            if direction.shape[1] == 0:
                continue
            activation_energy = float(np.sum((activations @ direction) ** 2))
            residual_energy = float(
                direction[:, 0] @ residual_covariance @ direction[:, 0]
            )
            score = activation_energy * residual_energy
            if score > best_score:
                best_score = score
                best = direction
        if best is None:
            break
        selected = np.concatenate((selected, best), axis=1)
    return selected, min(support, selected.shape[1] if selected.shape[1] < requested else support)


def _certificate_objective(
    pairs: Sequence[CertificateTrainingPair], basis: np.ndarray
) -> float:
    total = 0.0
    for pair in pairs:
        x = np.asarray(pair.activation, dtype=np.float64)
        v = np.asarray(pair.dual, dtype=np.float64)
        if basis.shape[1]:
            x = x - basis @ (basis.T @ x)
            v = v - basis @ (basis.T @ v)
        product = float(np.linalg.norm(x) * np.linalg.norm(v))
        deficit = max(product - float(pair.shadow_margin), 0.0)
        total += deficit / float(pair.byte_cost)
    return total


def _certificate_greedy(
    activations: np.ndarray,
    duals: np.ndarray,
    residual_covariance: np.ndarray | None,
    pairs: Sequence[CertificateTrainingPair],
    requested: int,
) -> tuple[np.ndarray, int]:
    width = activations.shape[1]
    pool_parts: list[np.ndarray] = []
    for samples in (activations, _normalize_rows(duals)):
        if samples.size:
            directions, _ = _covariance_eigenvectors(
                _sample_covariance(samples), min(width, max(requested * 2, requested))
            )
            pool_parts.append(directions)
    if residual_covariance is not None:
        directions, _ = _covariance_eigenvectors(
            residual_covariance, min(width, max(requested, 1))
        )
        pool_parts.append(directions)
    if not pool_parts or not pairs:
        return np.empty((width, 0), dtype=np.float64), 0
    pool = np.concatenate(pool_parts, axis=1)
    support = int(np.linalg.matrix_rank(pool))
    selected = np.empty((width, 0), dtype=np.float64)
    objective = _certificate_objective(pairs, selected)
    for _ in range(min(requested, support)):
        best_reduction = -np.inf
        best: np.ndarray | None = None
        best_objective = objective
        for column in range(pool.shape[1]):
            direction = orthonormalize(
                pool[:, column : column + 1], against=selected
            )
            if direction.shape[1] == 0:
                continue
            proposal = np.concatenate((selected, direction), axis=1)
            proposal_objective = _certificate_objective(pairs, proposal)
            reduction = objective - proposal_objective
            if reduction > best_reduction:
                best_reduction = reduction
                best = direction
                best_objective = proposal_objective
        if best is None:
            break
        selected = np.concatenate((selected, best), axis=1)
        objective = best_objective
    return selected, min(support, selected.shape[1] if selected.shape[1] < requested else support)


def train_basis(
    method: str,
    requested_rank: int,
    activations: np.ndarray,
    *,
    training_sequences: Iterable[str],
    residuals: Sequence[np.ndarray] = (),
    residual_covariance: np.ndarray | None = None,
    dual_vectors: np.ndarray | None = None,
    certificate_pairs: Sequence[CertificateTrainingPair] = (),
    random_seed: int = 20260730,
) -> BasisTrainingResult:
    if method not in BASIS_METHODS:
        raise ValueError(f"unknown basis method {method!r}")
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        raise ValueError("training activations must be [samples,width]")
    if not np.all(np.isfinite(x)):
        raise ValueError("training activations must be finite")
    if not 0 <= requested_rank <= x.shape[1]:
        raise ValueError("requested basis rank is invalid")
    sequences = tuple(sorted(set(map(str, training_sequences))))
    if not sequences:
        raise ValueError("at least one training sequence must be declared")
    dual = (
        np.empty((0, x.shape[1]), dtype=np.float64)
        if dual_vectors is None
        else np.asarray(dual_vectors, dtype=np.float64)
    )
    if dual.ndim != 2 or dual.shape[1] != x.shape[1]:
        raise ValueError("dual vectors have incompatible shape")
    if not np.all(np.isfinite(dual)):
        raise ValueError("dual vectors must be finite")

    if residual_covariance is not None and residuals:
        raise ValueError(
            "supply residual matrices or a pre-accumulated covariance, not both"
        )
    if residual_covariance is not None:
        residual_covariance_value = np.asarray(
            residual_covariance, dtype=np.float64
        )
        if residual_covariance_value.shape != (x.shape[1], x.shape[1]):
            raise ValueError("residual covariance has incompatible shape")
        if not np.all(np.isfinite(residual_covariance_value)):
            raise ValueError("residual covariance must be finite")
    else:
        residual_covariance_value = (
            _residual_covariance(residuals, x.shape[1]) if residuals else None
        )
    reason = "available"
    if requested_rank == 0:
        basis = np.empty((x.shape[1], 0), dtype=np.float64)
        supported = x.shape[1]
    elif method == "activation_pca":
        basis, supported = _covariance_eigenvectors(
            _sample_covariance(x), requested_rank
        )
    elif method == "residual_svd":
        if residual_covariance_value is None:
            basis, supported, reason = (
                np.empty((x.shape[1], 0)),
                0,
                "no authoritative residual matrices were supplied",
            )
        else:
            basis, supported = _covariance_eigenvectors(
                residual_covariance_value, requested_rank
            )
    elif method == "joint_greedy":
        if residual_covariance_value is None:
            basis, supported, reason = (
                np.empty((x.shape[1], 0)),
                0,
                "joint_greedy requires authoritative residual matrices",
            )
        else:
            basis, supported = _joint_greedy(
                x, residual_covariance_value, requested_rank
            )
    elif method == "random":
        basis = deterministic_random_basis(
            x.shape[1], requested_rank, random_seed
        )
        supported = x.shape[1]
    elif method == "dual_pca":
        normalized_dual = _normalize_rows(dual)
        if normalized_dual.shape[0] == 0:
            basis, supported, reason = (
                np.empty((x.shape[1], 0)),
                0,
                "dual_pca requires nonzero R.T@a training vectors",
            )
        else:
            basis, supported = _covariance_eigenvectors(
                _sample_covariance(normalized_dual), requested_rank
            )
    elif method == "primal_dual_pca":
        normalized_x = _normalize_rows(x)
        normalized_dual = _normalize_rows(dual)
        if normalized_dual.shape[0] == 0:
            basis, supported, reason = (
                np.empty((x.shape[1], 0)),
                0,
                "primal_dual_pca requires nonzero R.T@a training vectors",
            )
        else:
            combined = np.concatenate((normalized_x, normalized_dual), axis=0)
            basis, supported = _covariance_eigenvectors(
                _sample_covariance(combined), requested_rank
            )
    else:
        if dual.shape[0] == 0 or not certificate_pairs:
            basis, supported, reason = (
                np.empty((x.shape[1], 0)),
                0,
                "certificate_greedy requires training duals and deficits",
            )
        else:
            basis, supported = _certificate_greedy(
                x,
                dual,
                residual_covariance_value,
                certificate_pairs,
                requested_rank,
            )

    available = basis.shape[1] == requested_rank
    if not available and reason == "available":
        reason = (
            f"requested rank {requested_rank} exceeds data-supported rank "
            f"{supported}; arbitrary orthogonal completion is forbidden"
        )
    if basis.shape[1]:
        assert_orthonormal(basis)
    return BasisTrainingResult(
        method=method,
        requested_rank=requested_rank,
        supported_rank=int(supported),
        available=available,
        reason=reason,
        basis=basis,
        training_sequences=sequences,
        training_samples=int(x.shape[0]),
        basis_sha256=_hash_basis(basis) if available else None,
    )

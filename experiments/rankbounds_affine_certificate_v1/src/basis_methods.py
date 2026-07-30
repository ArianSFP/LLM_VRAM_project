"""Deterministic, streaming right-basis construction for the affine study.

This module intentionally has no trace-loader dependency.  Callers must pass
training-only arrays after enforcing the experiment's whole-sequence split.
All covariance accumulators consume inputs in caller order and use float64
compensated summation.  Learned bases stop at their numerical sample support;
arbitrary orthogonal completion is never reported as learned evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Iterable, Mapping, Sequence

import numpy as np


DEFAULT_RANK_TOLERANCE_FACTOR = 16.0
DEFAULT_DIRECTION_NORM_THRESHOLD = 1e-12


def _finite_matrix(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _finite_vector(name: str, value: np.ndarray, width: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if width is not None and array.shape != (width,):
        raise ValueError(f"{name} must have shape {(width,)}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def normalize_rows(samples: np.ndarray) -> np.ndarray:
    """Return unit-norm nonzero rows, preserving their original order."""

    values = _finite_matrix("samples", samples)
    norms = np.linalg.norm(values, axis=1)
    keep = norms > 0.0
    if not np.any(keep):
        return np.empty((0, values.shape[1]), dtype=np.float64)
    return values[keep] / norms[keep, np.newaxis]


def orthogonality_defect(basis: np.ndarray) -> float:
    """Return ``||P.T P - I||_2`` for a column basis."""

    p = _finite_matrix("basis", basis)
    if p.shape[1] == 0:
        return 0.0
    gram_error = p.T @ p - np.eye(p.shape[1], dtype=np.float64)
    return float(np.linalg.norm(gram_error, ord=2))


def assert_orthonormal(basis: np.ndarray, *, tolerance: float = 1e-10) -> None:
    defect = orthogonality_defect(basis)
    if defect > tolerance:
        raise ValueError(
            f"basis orthogonality defect {defect:.6g} exceeds {tolerance:.6g}"
        )


def _canonicalize_column_signs(vectors: np.ndarray) -> np.ndarray:
    """Resolve the sign ambiguity of real eigenvectors deterministically."""

    result = np.array(vectors, dtype=np.float64, order="C", copy=True)
    for column in range(result.shape[1]):
        vector = result[:, column]
        pivot = int(np.argmax(np.abs(vector)))
        if vector[pivot] < 0.0:
            result[:, column] = -vector
    return result


def orthogonalize_direction(
    direction: np.ndarray,
    against: np.ndarray,
    *,
    norm_threshold: float = DEFAULT_DIRECTION_NORM_THRESHOLD,
) -> np.ndarray | None:
    """Twice orthogonalize one direction; return ``None`` if unsupported."""

    vector = _finite_vector("direction", direction)
    basis = _finite_matrix("against", against)
    if basis.shape[0] != vector.size:
        raise ValueError("direction and basis widths differ")
    if norm_threshold <= 0.0:
        raise ValueError("norm_threshold must be positive")
    residual = vector.copy()
    if basis.shape[1]:
        residual -= basis @ (basis.T @ residual)
        residual -= basis @ (basis.T @ residual)
    norm = float(np.linalg.norm(residual))
    reference = max(float(np.linalg.norm(vector)), 1.0)
    if norm <= norm_threshold * reference:
        return None
    normalized = residual / norm
    pivot = int(np.argmax(np.abs(normalized)))
    if normalized[pivot] < 0.0:
        normalized = -normalized
    return normalized


def basis_sha256(basis: np.ndarray) -> str:
    """Hash the shape and canonical little-endian float64 basis payload."""

    values = np.ascontiguousarray(_finite_matrix("basis", basis), dtype="<f8")
    digest = hashlib.sha256()
    digest.update(f"{values.shape[0]}x{values.shape[1]}:<f8".encode("ascii"))
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


@dataclass
class StreamingSecondMoment:
    """Compensated float64 accumulator for ``sum X.T @ X``.

    Updates are applied in caller order.  Each update may contain a bounded row
    chunk, so a 512-by-512 covariance is resident while residual matrices are
    streamed one expert at a time.
    """

    width: int
    matrix: np.ndarray
    compensation: np.ndarray
    sample_count: int = 0
    update_count: int = 0

    @classmethod
    def create(cls, width: int) -> "StreamingSecondMoment":
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            raise ValueError("width must be a positive integer")
        return cls(
            width=width,
            matrix=np.zeros((width, width), dtype=np.float64),
            compensation=np.zeros((width, width), dtype=np.float64),
        )

    def add_gram(self, gram: np.ndarray, *, samples: int = 0) -> None:
        value = _finite_matrix("gram", gram)
        if value.shape != (self.width, self.width):
            raise ValueError("gram has incompatible shape")
        if not isinstance(samples, int) or isinstance(samples, bool) or samples < 0:
            raise ValueError("samples must be a nonnegative integer")
        # Kahan's compensated summation, element by element through NumPy.
        adjusted = value - self.compensation
        updated = self.matrix + adjusted
        self.compensation[...] = (updated - self.matrix) - adjusted
        self.matrix[...] = updated
        self.sample_count += samples
        self.update_count += 1

    def add_rows(self, rows: np.ndarray, *, normalize: bool = False) -> None:
        values = _finite_matrix("rows", rows)
        if values.shape[1] != self.width:
            raise ValueError("rows have incompatible width")
        if normalize:
            values = normalize_rows(values)
        self.add_gram(values.T @ values, samples=int(values.shape[0]))

    def value(self, *, symmetrize: bool = True) -> np.ndarray:
        result = np.array(self.matrix, copy=True)
        if symmetrize:
            result = 0.5 * (result + result.T)
        return result


def streaming_sample_covariance(
    row_chunks: Iterable[np.ndarray],
    *,
    width: int,
    normalize: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Accumulate a sample second moment without concatenating row chunks."""

    accumulator = StreamingSecondMoment.create(width)
    for rows in row_chunks:
        accumulator.add_rows(rows, normalize=normalize)
    return accumulator.value(), accumulator.sample_count, accumulator.update_count


def streaming_residual_covariance(
    residuals: Iterable[np.ndarray],
    *,
    input_width: int,
) -> tuple[np.ndarray, int, int]:
    """Accumulate ``sum_e R_e.T R_e`` one residual matrix at a time."""

    accumulator = StreamingSecondMoment.create(input_width)
    expert_count = 0
    row_count = 0
    for residual in residuals:
        matrix = _finite_matrix("residual", residual)
        if matrix.shape[1] != input_width:
            raise ValueError("residual has incompatible input width")
        accumulator.add_gram(matrix.T @ matrix, samples=int(matrix.shape[0]))
        expert_count += 1
        row_count += int(matrix.shape[0])
    return accumulator.value(), expert_count, row_count


@dataclass(frozen=True)
class Eigensystem:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    numerical_rank: int
    rank_threshold: float
    cumulative_explained_variance: np.ndarray


def covariance_eigensystem(
    covariance: np.ndarray,
    *,
    tolerance_factor: float = DEFAULT_RANK_TOLERANCE_FACTOR,
) -> Eigensystem:
    """Diagonalize a symmetric PSD covariance with deterministic ordering."""

    matrix = _finite_matrix("covariance", covariance)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be square")
    if tolerance_factor <= 0.0:
        raise ValueError("tolerance_factor must be positive")
    symmetric = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(symmetric)
    order = np.argsort(-values, kind="stable")
    values = values[order]
    vectors = _canonicalize_column_signs(vectors[:, order])
    largest = max(float(values[0]) if values.size else 0.0, 0.0)
    threshold = (
        largest
        * max(matrix.shape)
        * np.finfo(np.float64).eps
        * tolerance_factor
    )
    # Roundoff can create tiny negative values in a PSD second moment.
    if values.size and float(np.min(values)) < -max(threshold, 1e-14 * largest):
        raise ValueError("covariance is not positive semidefinite within tolerance")
    values = np.maximum(values, 0.0)
    numerical_rank = int(np.count_nonzero(values > threshold))
    total = float(np.sum(values))
    explained = (
        np.cumsum(values) / total
        if total > 0.0
        else np.zeros_like(values)
    )
    return Eigensystem(
        eigenvalues=values,
        eigenvectors=vectors,
        numerical_rank=numerical_rank,
        rank_threshold=float(threshold),
        cumulative_explained_variance=explained,
    )


@dataclass(frozen=True)
class BasisResult:
    method: str
    requested_rank: int
    learned_rank: int
    numerical_rank: int
    basis: np.ndarray
    eigenvalues: np.ndarray
    cumulative_explained_variance: np.ndarray
    rank_threshold: float
    available_at_requested_rank: bool
    unsupported_completion_count: int
    basis_hash: str
    normalization: str
    parameters: Mapping[str, object]


def basis_from_covariance(
    covariance: np.ndarray,
    *,
    requested_rank: int,
    method: str,
    normalization: str,
    parameters: Mapping[str, object] | None = None,
) -> BasisResult:
    system = covariance_eigensystem(covariance)
    width = system.eigenvectors.shape[0]
    if (
        not isinstance(requested_rank, int)
        or isinstance(requested_rank, bool)
        or not 0 <= requested_rank <= width
    ):
        raise ValueError("requested_rank is invalid")
    learned = min(requested_rank, system.numerical_rank)
    basis = np.ascontiguousarray(system.eigenvectors[:, :learned])
    if basis.shape[1]:
        assert_orthonormal(basis)
    return BasisResult(
        method=method,
        requested_rank=requested_rank,
        learned_rank=learned,
        numerical_rank=system.numerical_rank,
        basis=basis,
        eigenvalues=system.eigenvalues,
        cumulative_explained_variance=system.cumulative_explained_variance,
        rank_threshold=system.rank_threshold,
        available_at_requested_rank=learned == requested_rank,
        unsupported_completion_count=max(requested_rank - learned, 0),
        basis_hash=basis_sha256(basis),
        normalization=normalization,
        parameters={} if parameters is None else dict(parameters),
    )


def activation_pca(
    activations: np.ndarray | Iterable[np.ndarray],
    requested_rank: int,
    *,
    normalize: bool = False,
    width: int | None = None,
) -> BasisResult:
    """Build activation PCA; optionally use the normalized endpoint contract."""

    if isinstance(activations, np.ndarray):
        values = _finite_matrix("activations", activations)
        width_value = values.shape[1]
        chunks: Iterable[np.ndarray] = (values,)
    else:
        if width is None:
            raise ValueError("width is required for streaming activations")
        width_value = width
        chunks = activations
    covariance, sample_count, update_count = streaming_sample_covariance(
        chunks, width=width_value, normalize=normalize
    )
    return basis_from_covariance(
        covariance,
        requested_rank=requested_rank,
        method="activation_pca",
        normalization="unit_l2_rows" if normalize else "raw_second_moment",
        parameters={
            "sample_count": sample_count,
            "stream_updates": update_count,
        },
    )


def residual_svd_shared(
    residuals: Iterable[np.ndarray] | None,
    requested_rank: int,
    *,
    input_width: int,
    covariance: np.ndarray | None = None,
    expert_count: int | None = None,
) -> BasisResult:
    """Build shared right singular directions from ``sum R_e.T R_e``."""

    if covariance is not None and residuals is not None:
        raise ValueError("provide residuals or covariance, not both")
    if covariance is None:
        if residuals is None:
            raise ValueError("residuals or covariance are required")
        matrix, observed_experts, rows = streaming_residual_covariance(
            residuals, input_width=input_width
        )
    else:
        matrix = _finite_matrix("covariance", covariance)
        if matrix.shape != (input_width, input_width):
            raise ValueError("residual covariance has incompatible shape")
        observed_experts = 0 if expert_count is None else int(expert_count)
        rows = 0
    return basis_from_covariance(
        matrix,
        requested_rank=requested_rank,
        method="residual_svd_shared",
        normalization="weight_second_moment",
        parameters={
            "expert_count": observed_experts,
            "residual_row_count": rows,
            "support_kind": "weight_derived",
        },
    )


def dual_pca(
    dual_vectors: np.ndarray | Iterable[np.ndarray],
    requested_rank: int,
    *,
    normalized: bool,
    width: int | None = None,
) -> BasisResult:
    """PCA of raw or unit-normalized ``R.T @ a`` training vectors."""

    if isinstance(dual_vectors, np.ndarray):
        values = _finite_matrix("dual_vectors", dual_vectors)
        width_value = values.shape[1]
        chunks: Iterable[np.ndarray] = (values,)
    else:
        if width is None:
            raise ValueError("width is required for streaming dual vectors")
        width_value = width
        chunks = dual_vectors
    covariance, count, updates = streaming_sample_covariance(
        chunks, width=width_value, normalize=normalized
    )
    return basis_from_covariance(
        covariance,
        requested_rank=requested_rank,
        method="dual_pca_normalized" if normalized else "dual_pca_raw",
        normalization="unit_l2_rows" if normalized else "raw_second_moment",
        parameters={"sample_count": count, "stream_updates": updates},
    )


def trace_normalized_covariance(covariance: np.ndarray) -> np.ndarray:
    matrix = _finite_matrix("covariance", covariance)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("covariance must be square")
    trace = float(np.trace(matrix))
    if trace <= 0.0:
        raise ValueError("covariance trace must be positive")
    return matrix / trace


def primal_dual_pca(
    activations: np.ndarray | Iterable[np.ndarray],
    dual_vectors: np.ndarray | Iterable[np.ndarray],
    requested_rank: int,
    *,
    alpha: float,
    width: int,
) -> BasisResult:
    """Trace-normalized blend of normalized primal and dual covariances."""

    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0,1]")
    activation_chunks = (
        (activations,) if isinstance(activations, np.ndarray) else activations
    )
    dual_chunks = (
        (dual_vectors,) if isinstance(dual_vectors, np.ndarray) else dual_vectors
    )
    cx, x_count, x_updates = streaming_sample_covariance(
        activation_chunks, width=width, normalize=True
    )
    cv, v_count, v_updates = streaming_sample_covariance(
        dual_chunks, width=width, normalize=True
    )
    cx_normalized = trace_normalized_covariance(cx)
    cv_normalized = trace_normalized_covariance(cv)
    combined = alpha * cx_normalized + (1.0 - alpha) * cv_normalized
    return basis_from_covariance(
        combined,
        requested_rank=requested_rank,
        method="primal_dual_pca",
        normalization="unit_rows_then_trace_normalized_covariances",
        parameters={
            "alpha": float(alpha),
            "activation_samples": x_count,
            "dual_samples": v_count,
            "activation_stream_updates": x_updates,
            "dual_stream_updates": v_updates,
        },
    )


def deterministic_random_control(width: int, rank: int, *, seed: int) -> BasisResult:
    """Return a deterministic orthonormal control, explicitly not learned."""

    if not isinstance(width, int) or width <= 0:
        raise ValueError("width must be positive")
    if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank <= width:
        raise ValueError("rank is invalid")
    generator = np.random.default_rng(seed)
    if rank:
        raw = generator.standard_normal((width, rank))
        basis, _ = np.linalg.qr(raw, mode="reduced")
        basis = _canonicalize_column_signs(basis)
        assert_orthonormal(basis)
    else:
        basis = np.empty((width, 0), dtype=np.float64)
    return BasisResult(
        method="deterministic_random_control",
        requested_rank=rank,
        learned_rank=rank,
        numerical_rank=width,
        basis=np.ascontiguousarray(basis),
        eigenvalues=np.empty(0, dtype=np.float64),
        cumulative_explained_variance=np.empty(0, dtype=np.float64),
        rank_threshold=0.0,
        available_at_requested_rank=True,
        unsupported_completion_count=0,
        basis_hash=basis_sha256(basis),
        normalization="not_applicable_random_control",
        parameters={"seed": int(seed), "support_kind": "random_control_not_learned"},
    )


@dataclass(frozen=True)
class CertificateDeficitSample:
    activation: np.ndarray
    dual: np.ndarray
    shadow_margin: float


@dataclass(frozen=True)
class DirectionCandidate:
    source: str
    original_index: int
    vector: np.ndarray
    encoded_bytes: int = 1
    macs: int = 0
    latency: float = 0.0


@dataclass(frozen=True)
class GreedyDirectionRecord:
    selected_rank: int
    source: str
    original_index: int
    vector_hash: str
    objective_before: float
    objective_after: float
    robust_deficit_reduction: float
    action_cost: float
    score: float


@dataclass(frozen=True)
class CertificateGreedyResult:
    basis_result: BasisResult
    directions: tuple[GreedyDirectionRecord, ...]
    initial_objective: float
    final_objective: float


def _vector_sha256(vector: np.ndarray) -> str:
    value = np.ascontiguousarray(vector, dtype="<f8")
    return hashlib.sha256(memoryview(value).cast("B")).hexdigest()


def certificate_deficits(
    samples: Sequence[CertificateDeficitSample], basis: np.ndarray
) -> np.ndarray:
    p = _finite_matrix("basis", basis)
    deficits = np.empty(len(samples), dtype=np.float64)
    for index, sample in enumerate(samples):
        x = _finite_vector("activation", sample.activation, p.shape[0])
        v = _finite_vector("dual", sample.dual, p.shape[0])
        margin = float(sample.shadow_margin)
        if not np.isfinite(margin):
            raise ValueError("shadow margins must be finite")
        if p.shape[1]:
            x = x - p @ (p.T @ x)
            v = v - p @ (p.T @ v)
        bound = float(np.linalg.norm(x) * np.linalg.norm(v))
        deficits[index] = max(bound - margin, 0.0)
    return deficits


def robust_deficit_objective(
    deficits: np.ndarray,
    *,
    lambda_p90: float,
    lambda_worst: float,
) -> float:
    values = np.asarray(deficits, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("deficits must be a nonempty finite vector")
    if np.any(values < 0.0):
        raise ValueError("deficits must be nonnegative")
    if lambda_p90 < 0.0 or lambda_worst < 0.0:
        raise ValueError("objective weights must be nonnegative")
    return float(
        np.mean(values)
        + lambda_p90 * np.quantile(values, 0.90)
        + lambda_worst * np.max(values)
    )


def certificate_greedy_dictionary(
    samples: Sequence[CertificateDeficitSample],
    candidates: Sequence[DirectionCandidate],
    requested_rank: int,
    *,
    lambda_p90: float = 1.0,
    lambda_worst: float = 1.0,
    lambda_macs: float = 0.0,
    lambda_latency: float = 0.0,
    norm_threshold: float = DEFAULT_DIRECTION_NORM_THRESHOLD,
) -> CertificateGreedyResult:
    """Select deterministic deficit-reduction-per-cost directions.

    Exact score ties are resolved lexicographically by candidate source,
    original index, and the canonical vector hash, as required by the study
    contract.  Candidate labels and costs are caller-provided training data;
    this routine never reads validation or test records.
    """

    if not samples:
        raise ValueError("certificate-greedy requires training samples")
    if not candidates:
        raise ValueError("certificate-greedy requires candidate directions")
    if not isinstance(requested_rank, int) or requested_rank < 0:
        raise ValueError("requested_rank must be a nonnegative integer")
    width = _finite_vector("first activation", samples[0].activation).size
    selected = np.empty((width, 0), dtype=np.float64)
    available = set(range(len(candidates)))
    current_deficits = certificate_deficits(samples, selected)
    current_objective = robust_deficit_objective(
        current_deficits,
        lambda_p90=lambda_p90,
        lambda_worst=lambda_worst,
    )
    initial_objective = current_objective
    records: list[GreedyDirectionRecord] = []

    for _ in range(requested_rank):
        options: list[
            tuple[
                float,
                tuple[str, int, str],
                int,
                np.ndarray,
                float,
                float,
                float,
            ]
        ] = []
        for candidate_index in sorted(available):
            candidate = candidates[candidate_index]
            raw = _finite_vector("candidate vector", candidate.vector, width)
            direction = orthogonalize_direction(
                raw, selected, norm_threshold=norm_threshold
            )
            if direction is None:
                continue
            if candidate.encoded_bytes < 0 or candidate.macs < 0:
                raise ValueError("candidate byte and MAC costs must be nonnegative")
            if candidate.latency < 0.0 or not np.isfinite(candidate.latency):
                raise ValueError("candidate latency must be finite and nonnegative")
            action_cost = (
                float(candidate.encoded_bytes)
                + lambda_macs * float(candidate.macs)
                + lambda_latency * float(candidate.latency)
            )
            if action_cost <= 0.0 or not np.isfinite(action_cost):
                raise ValueError("weighted candidate action cost must be positive")
            proposal = np.column_stack((selected, direction))
            objective_after = robust_deficit_objective(
                certificate_deficits(samples, proposal),
                lambda_p90=lambda_p90,
                lambda_worst=lambda_worst,
            )
            reduction = current_objective - objective_after
            score = reduction / action_cost
            vector_hash = _vector_sha256(direction)
            tie_key = (
                str(candidate.source),
                int(candidate.original_index),
                vector_hash,
            )
            options.append(
                (
                    score,
                    tie_key,
                    candidate_index,
                    direction,
                    objective_after,
                    reduction,
                    action_cost,
                )
            )
        if not options:
            break
        # Maximize score, then use the prescribed ascending deterministic key.
        best_score = max(option[0] for option in options)
        tolerance = 32.0 * np.finfo(np.float64).eps * max(abs(best_score), 1.0)
        tied = [option for option in options if best_score - option[0] <= tolerance]
        best = min(tied, key=lambda option: option[1])
        (
            score,
            tie_key,
            candidate_index,
            direction,
            objective_after,
            reduction,
            action_cost,
        ) = best
        objective_before = current_objective
        selected = np.column_stack((selected, direction))
        current_objective = objective_after
        available.remove(candidate_index)
        records.append(
            GreedyDirectionRecord(
                selected_rank=selected.shape[1],
                source=tie_key[0],
                original_index=tie_key[1],
                vector_hash=tie_key[2],
                objective_before=objective_before,
                objective_after=objective_after,
                robust_deficit_reduction=reduction,
                action_cost=action_cost,
                score=score,
            )
        )

    if selected.shape[1]:
        assert_orthonormal(selected)
    learned = selected.shape[1]
    basis_result = BasisResult(
        method="certificate_greedy_dictionary",
        requested_rank=requested_rank,
        learned_rank=learned,
        numerical_rank=learned,
        basis=np.ascontiguousarray(selected),
        eigenvalues=np.empty(0, dtype=np.float64),
        cumulative_explained_variance=np.empty(0, dtype=np.float64),
        rank_threshold=norm_threshold,
        available_at_requested_rank=learned == requested_rank,
        unsupported_completion_count=max(requested_rank - learned, 0),
        basis_hash=basis_sha256(selected),
        normalization="candidate_specific_then_twice_orthogonalized",
        parameters={
            "lambda_p90": lambda_p90,
            "lambda_worst": lambda_worst,
            "lambda_macs": lambda_macs,
            "lambda_latency": lambda_latency,
            "candidate_count": len(candidates),
        },
    )
    return CertificateGreedyResult(
        basis_result=basis_result,
        directions=tuple(records),
        initial_objective=initial_objective,
        final_objective=current_objective,
    )


@dataclass(frozen=True)
class BasisSampleSupportAudit:
    method: str
    independent_sequences: int
    token_positions: int
    expert_occurrences: int
    competitor_pairs: int
    numerical_sample_rank: int
    learned_rank: int
    requested_rank: int
    unsupported_completion_directions: int
    support_kind: str
    eigenvalues: tuple[float, ...]
    cumulative_explained_variance: tuple[float, ...]
    orthogonality_defect: float
    basis_hash: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def audit_basis_sample_support(
    result: BasisResult,
    *,
    sequence_ids: Iterable[str],
    token_positions: int,
    expert_occurrences: int,
    competitor_pairs: int,
    support_kind: str,
) -> BasisSampleSupportAudit:
    sequences = tuple(sorted(set(map(str, sequence_ids))))
    counts = {
        "token_positions": token_positions,
        "expert_occurrences": expert_occurrences,
        "competitor_pairs": competitor_pairs,
    }
    for name, value in counts.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not sequences:
        raise ValueError("at least one independent sequence is required")
    return BasisSampleSupportAudit(
        method=result.method,
        independent_sequences=len(sequences),
        token_positions=token_positions,
        expert_occurrences=expert_occurrences,
        competitor_pairs=competitor_pairs,
        numerical_sample_rank=result.numerical_rank,
        learned_rank=result.learned_rank,
        requested_rank=result.requested_rank,
        unsupported_completion_directions=result.unsupported_completion_count,
        support_kind=str(support_kind),
        eigenvalues=tuple(map(float, result.eigenvalues)),
        cumulative_explained_variance=tuple(
            map(float, result.cumulative_explained_variance)
        ),
        orthogonality_defect=orthogonality_defect(result.basis),
        basis_hash=result.basis_hash,
    )


__all__ = [
    "BasisResult",
    "BasisSampleSupportAudit",
    "CertificateDeficitSample",
    "CertificateGreedyResult",
    "DirectionCandidate",
    "Eigensystem",
    "GreedyDirectionRecord",
    "StreamingSecondMoment",
    "activation_pca",
    "assert_orthonormal",
    "audit_basis_sample_support",
    "basis_from_covariance",
    "basis_sha256",
    "certificate_deficits",
    "certificate_greedy_dictionary",
    "covariance_eigensystem",
    "deterministic_random_control",
    "dual_pca",
    "normalize_rows",
    "orthogonality_defect",
    "primal_dual_pca",
    "residual_svd_shared",
    "robust_deficit_objective",
    "streaming_residual_covariance",
    "streaming_sample_covariance",
    "trace_normalized_covariance",
]

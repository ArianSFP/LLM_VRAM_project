"""Matrix-free shared-left factor construction.

The direction finder may be randomized; no residual bound in this experiment
depends on a randomized singular-value estimate.  After a basis is selected,
deployed cores and residuals are recomputed explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Callable, Iterable, Sequence

import numpy as np


Array = np.ndarray


def deterministic_seed(master_seed: int, *labels: object) -> int:
    payload = "\0".join([str(master_seed), *(str(x) for x in labels)]).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def orthonormalize(matrix: Array, tolerance: float = 1e-12) -> Array:
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or not np.all(np.isfinite(a)):
        raise ValueError("matrix must be finite and two-dimensional")
    q, r = np.linalg.qr(a, mode="reduced")
    diagonal = np.abs(np.diag(r))
    if diagonal.size and np.any(diagonal <= tolerance * max(1.0, diagonal.max())):
        keep = diagonal > tolerance * max(1.0, diagonal.max())
        q = q[:, keep]
    if q.shape[1] == 0:
        raise ValueError("matrix has no numerically nonzero direction")
    # Fix QR sign ambiguity for deterministic checkpoints.
    for column in range(q.shape[1]):
        pivot = int(np.argmax(np.abs(q[:, column])))
        if q[pivot, column] < 0.0:
            q[:, column] *= -1.0
    return np.ascontiguousarray(q)


def orthogonality_defect(h: Array) -> float:
    basis = np.asarray(h, dtype=np.float64)
    if basis.ndim != 2:
        raise ValueError("H must be two-dimensional")
    return float(
        np.linalg.norm(
            basis.T @ basis - np.eye(basis.shape[1], dtype=np.float64),
            ord=2,
        )
    )


@dataclass(frozen=True)
class FactorBuild:
    h: Array
    core: Array
    residual: Array
    singular_values: Array
    seed: int
    oversampling: int
    power_iterations: int
    matrix_passes: int


def randomized_dense_factor(
    operator: Array,
    rank: int,
    *,
    seed: int = 20260730,
    oversampling: int = 8,
    power_iterations: int = 0,
) -> FactorBuild:
    """Controlled dense reference for a shared-left randomized SVD."""

    a = np.asarray(operator, dtype=np.float64)
    if a.ndim != 2 or not np.all(np.isfinite(a)):
        raise ValueError("operator must be finite and two-dimensional")
    if not 0 < rank <= min(a.shape):
        raise ValueError("rank outside operator dimensions")
    width = min(a.shape[1], rank + max(0, int(oversampling)))
    rng = np.random.default_rng(deterministic_seed(seed, "dense_factor", a.shape))
    omega = rng.standard_normal((a.shape[1], width), dtype=np.float64)
    q = orthonormalize(a @ omega)
    passes = 1
    for _ in range(int(power_iterations)):
        q = orthonormalize(a @ (a.T @ q))
        passes += 2
    b = np.asarray(q.T @ a, dtype=np.float64)
    passes += 1
    u_small, singular, _ = np.linalg.svd(b, full_matrices=False)
    h = np.asarray(q @ u_small[:, :rank], dtype=np.float64)
    core = np.asarray(h.T @ a, dtype=np.float64)
    residual = np.asarray(a - h @ core, dtype=np.float64)
    return FactorBuild(
        h=h,
        core=core,
        residual=residual,
        singular_values=np.asarray(singular[:rank], dtype=np.float64),
        seed=int(seed),
        oversampling=int(oversampling),
        power_iterations=int(power_iterations),
        matrix_passes=passes + 1,
    )


def horizontal_family_factor(
    family: Sequence[Array],
    rank: int,
    *,
    weights: Sequence[float] | None = None,
    seed: int = 20260730,
    oversampling: int = 8,
    power_iterations: int = 0,
) -> FactorBuild:
    """Dense controlled implementation of correction/joint family factoring."""

    if not family:
        raise ValueError("operator family is empty")
    matrices = [np.asarray(item, dtype=np.float64) for item in family]
    rows = matrices[0].shape[0]
    if any(m.ndim != 2 or m.shape[0] != rows for m in matrices):
        raise ValueError("family row dimensions differ")
    if weights is None:
        scale = np.ones(len(matrices), dtype=np.float64)
    else:
        scale = np.asarray(weights, dtype=np.float64)
        if scale.shape != (len(matrices),) or np.any(scale < 0.0):
            raise ValueError("weights must be nonnegative per family member")
        scale = np.sqrt(scale)
    joined = np.concatenate(
        [factor * matrix for factor, matrix in zip(scale, matrices, strict=True)],
        axis=1,
    )
    return randomized_dense_factor(
        joined,
        rank,
        seed=seed,
        oversampling=oversampling,
        power_iterations=power_iterations,
    )


def matrix_free_range(
    row_chunks: Iterable[tuple[int, int, Array]],
    right_probe: Array,
    total_rows: int,
) -> Array:
    """Apply a row-streamed matrix to a bounded probe matrix."""

    z = np.asarray(right_probe, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("right_probe must be two-dimensional")
    y = np.empty((int(total_rows), z.shape[1]), dtype=np.float64)
    covered = np.zeros(int(total_rows), dtype=bool)
    for start, stop, rows in row_chunks:
        block = np.asarray(rows, dtype=np.float64)
        if not 0 <= start < stop <= total_rows:
            raise ValueError("invalid row chunk")
        if block.shape != (stop - start, z.shape[0]):
            raise ValueError("row chunk/probe dimensions differ")
        if np.any(covered[start:stop]):
            raise ValueError("overlapping row chunks")
        y[start:stop] = block @ z
        covered[start:stop] = True
    if not np.all(covered):
        raise ValueError("row chunks do not cover the operator exactly")
    return y


def minimax_greedy_basis(
    directions: Array,
    deficits: Array,
    max_rank: int,
    *,
    tolerance: float = 1e-12,
) -> tuple[Array, tuple[int, ...]]:
    """Deterministic worst-deficit reduced basis used by controlled pilots."""

    vectors = np.asarray(directions, dtype=np.float64)
    scores = np.asarray(deficits, dtype=np.float64)
    if vectors.ndim != 2 or scores.shape != (vectors.shape[1],):
        raise ValueError("directions/deficits dimensions differ")
    remaining = np.ones(vectors.shape[1], dtype=bool)
    selected: list[int] = []
    h = np.empty((vectors.shape[0], 0), dtype=np.float64)
    for _ in range(min(int(max_rank), vectors.shape[1])):
        residual_norms = np.empty(vectors.shape[1], dtype=np.float64)
        for index in range(vectors.shape[1]):
            v = vectors[:, index]
            residual = v if h.shape[1] == 0 else v - h @ (h.T @ v)
            residual_norms[index] = np.linalg.norm(residual)
        objective = np.where(remaining, scores * residual_norms, -np.inf)
        choice = int(np.argmax(objective))  # lowest index breaks exact ties.
        if not np.isfinite(objective[choice]) or residual_norms[choice] <= tolerance:
            break
        v = vectors[:, choice]
        residual = v if h.shape[1] == 0 else v - h @ (h.T @ v)
        new_column = residual / np.linalg.norm(residual)
        h = orthonormalize(np.column_stack([h, new_column]))
        selected.append(choice)
        remaining[choice] = False
    if not selected:
        raise ValueError("no minimax direction was numerically nonzero")
    return h, tuple(selected)


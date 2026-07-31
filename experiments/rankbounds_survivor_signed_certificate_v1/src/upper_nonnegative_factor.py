"""Sound one-sided nonnegative factorisation of an absolute residual tail.

An approximate NMF is never treated as a proof.  The builder computes a
conservative lower bound on ``P @ Q`` and adds an authenticated nonnegative
correction ``S`` until ``A <= P @ Q + S`` is verified elementwise.  Runtime
matvecs are accumulated upward for nonnegative inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


class DominationError(ArithmeticError):
    """Raised when a claimed one-sided factor underestimates its target."""


def _matrix(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite matrix")
    return np.ascontiguousarray(result)


def _nonnegative_matrix(value: object, *, name: str) -> np.ndarray:
    result = _matrix(value, name=name)
    if np.any(result < 0.0):
        raise ValueError(f"{name} must be nonnegative")
    return result


def _nonnegative_vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError(f"{name} must be a finite nonnegative vector")
    return np.ascontiguousarray(result)


def _up(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def _down(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def nonnegative_matmul_interval(
    left: object, right: object
) -> tuple[np.ndarray, np.ndarray]:
    """Outward interval for a nonnegative dense matrix product."""

    first = _nonnegative_matrix(left, name="left")
    second = _nonnegative_matrix(right, name="right")
    if first.shape[1] != second.shape[0]:
        raise ValueError("nonnegative matrix product dimensions differ")
    lower = np.zeros((first.shape[0], second.shape[1]), dtype=np.float64)
    upper = np.zeros_like(lower)
    sum_exact_zero = np.ones_like(lower, dtype=bool)
    for coordinate in range(first.shape[1]):
        left_column = first[:, coordinate, None]
        right_row = second[coordinate, None, :]
        product = left_column * right_row
        product_lower = _down(product)
        product_upper = _up(product)
        # Products containing a zero are exactly zero.
        exact_zero = (left_column == 0.0) | (right_row == 0.0)
        product_lower[exact_zero] = 0.0
        product_upper[exact_zero] = 0.0
        lower = _down(lower + product_lower)
        upper = _up(upper + product_upper)
        sum_exact_zero &= exact_zero
        lower[sum_exact_zero] = 0.0
        upper[sum_exact_zero] = 0.0
    return lower, upper


def nonnegative_matvec_up(matrix: object, vector: object) -> np.ndarray:
    """Outward upper endpoint for a nonnegative matrix-vector product."""

    values = _nonnegative_matrix(matrix, name="matrix")
    query = _nonnegative_vector(vector, name="vector")
    if values.shape[1] != query.size:
        raise ValueError("nonnegative matrix/vector dimensions differ")
    result = np.zeros(values.shape[0], dtype=np.float64)
    sum_exact_zero = np.ones(values.shape[0], dtype=bool)
    for coordinate in range(query.size):
        product = values[:, coordinate] * query[coordinate]
        product = _up(product)
        exact_zero = (values[:, coordinate] == 0.0) | (query[coordinate] == 0.0)
        product[exact_zero] = 0.0
        result = _up(result + product)
        sum_exact_zero &= exact_zero
        result[sum_exact_zero] = 0.0
    return result


@dataclass(frozen=True)
class SparsePositiveCorrection:
    shape: tuple[int, int]
    row: np.ndarray
    column: np.ndarray
    value: np.ndarray

    def __post_init__(self) -> None:
        rows, columns = map(int, self.shape)
        row = np.asarray(self.row, dtype=np.int64)
        column = np.asarray(self.column, dtype=np.int64)
        value = np.asarray(self.value, dtype=np.float64)
        if rows < 0 or columns < 0 or row.ndim != 1:
            raise ValueError("sparse correction shape is invalid")
        if column.shape != row.shape or value.shape != row.shape:
            raise ValueError("sparse correction arrays differ")
        if np.any(row < 0) or np.any(row >= rows) or np.any(column < 0) or np.any(column >= columns):
            raise ValueError("sparse correction index is outside its matrix")
        if np.any(value <= 0.0) or not np.all(np.isfinite(value)):
            raise ValueError("sparse correction values must be finite and positive")
        object.__setattr__(self, "shape", (rows, columns))
        object.__setattr__(self, "row", np.ascontiguousarray(row))
        object.__setattr__(self, "column", np.ascontiguousarray(column))
        object.__setattr__(self, "value", np.ascontiguousarray(value))

    @classmethod
    def from_dense(cls, correction: object) -> "SparsePositiveCorrection":
        dense = _nonnegative_matrix(correction, name="correction")
        row, column = np.nonzero(dense > 0.0)
        return cls(dense.shape, row, column, dense[row, column])

    def dense(self) -> np.ndarray:
        result = np.zeros(self.shape, dtype=np.float64)
        result[self.row, self.column] = self.value
        return result

    @property
    def nnz(self) -> int:
        return int(self.value.size)


@dataclass(frozen=True)
class UpperNonnegativeFactor:
    target_shape: tuple[int, int]
    p: np.ndarray
    q: np.ndarray
    correction: np.ndarray
    correction_mode: str
    sparse_correction: SparsePositiveCorrection | None
    target_sha256: str
    seal_sha256: str

    def __post_init__(self) -> None:
        p = _nonnegative_matrix(self.p, name="p")
        q = _nonnegative_matrix(self.q, name="q")
        correction = _nonnegative_matrix(self.correction, name="correction")
        shape = tuple(map(int, self.target_shape))
        if p.shape[1] != q.shape[0] or (p.shape[0], q.shape[1]) != shape:
            raise ValueError("upper-factor dimensions differ from target")
        if correction.shape != shape:
            raise ValueError("upper-factor correction has the wrong shape")
        if self.correction_mode not in {"none", "dense", "sparse", "row_max"}:
            raise ValueError("unknown upper-factor correction mode")
        if self.correction_mode == "sparse":
            if self.sparse_correction is None:
                raise ValueError("sparse correction metadata is absent")
            if not np.array_equal(self.sparse_correction.dense(), correction):
                raise ValueError("sparse and dense correction representations differ")
        expected_seal = _factor_digest(
            p, q, correction, str(self.target_sha256), str(self.correction_mode)
        )
        if str(self.seal_sha256) != expected_seal:
            raise DominationError("upper-factor seal mismatch")
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "correction", correction)

    @property
    def rank(self) -> int:
        return int(self.p.shape[1])

    @property
    def correction_nnz(self) -> int:
        return int(np.count_nonzero(self.correction))


def _target_digest(target: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(b"upper-nonnegative-target-v1\0")
    digest.update(np.asarray(target.shape, dtype="<i8").tobytes())
    digest.update(target.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def _factor_digest(
    p: np.ndarray,
    q: np.ndarray,
    correction: np.ndarray,
    target_sha256: str,
    correction_mode: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"upper-nonnegative-factor-seal-v1\0")
    digest.update(str(target_sha256).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(correction_mode).encode("ascii"))
    for array in (p, q, correction):
        values = np.ascontiguousarray(array, dtype="<f8")
        digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _lower_with_correction(lower_product: np.ndarray, correction: np.ndarray) -> np.ndarray:
    lower = _down(lower_product + correction)
    exact_zero = (lower_product == 0.0) & (correction == 0.0)
    lower[exact_zero] = 0.0
    return lower


def _sound_correction(target: np.ndarray, lower_product: np.ndarray) -> np.ndarray:
    correction = _up(np.maximum(target - lower_product, 0.0))
    correction[target <= lower_product] = 0.0
    for _ in range(32):
        represented_lower = _lower_with_correction(lower_product, correction)
        bad = represented_lower < target
        if not np.any(bad):
            return correction
        scale = np.maximum.reduce(
            [np.abs(target[bad]), np.abs(lower_product[bad]), correction[bad], np.ones(np.count_nonzero(bad))]
        )
        increment = 8.0 * np.spacing(scale)
        correction[bad] = _up(correction[bad] + increment)
    raise DominationError("unable to construct an outward positive correction")


def build_upper_nonnegative_factor(
    target: object,
    p: object,
    q: object,
    *,
    correction_mode: str = "sparse",
) -> UpperNonnegativeFactor:
    """Seal an approximate NMF into an elementwise upper factorisation."""

    matrix = _nonnegative_matrix(target, name="target")
    left = _nonnegative_matrix(p, name="p")
    right = _nonnegative_matrix(q, name="q")
    if left.shape[1] != right.shape[0] or (left.shape[0], right.shape[1]) != matrix.shape:
        raise ValueError("target and NMF factor dimensions differ")
    lower_product, _ = nonnegative_matmul_interval(left, right)
    mode = str(correction_mode)
    if mode == "none":
        correction = np.zeros_like(matrix)
        represented_lower = lower_product
        if np.any(represented_lower < matrix):
            row, column = map(int, np.argwhere(represented_lower < matrix)[0])
            raise DominationError(
                f"uncorrected NMF underestimates target at ({row}, {column})"
            )
    elif mode in {"dense", "sparse"}:
        correction = _sound_correction(matrix, lower_product)
    elif mode == "row_max":
        dense = _sound_correction(matrix, lower_product)
        row_correction = np.max(dense, axis=1, keepdims=True)
        correction = np.broadcast_to(_up(row_correction), matrix.shape).copy()
        correction[row_correction[:, 0] == 0.0] = 0.0
        # Seal again because broadcasting and addition are part of the proof.
        represented_lower = _lower_with_correction(lower_product, correction)
        if np.any(represented_lower < matrix):
            correction += _sound_correction(matrix, represented_lower)
    else:
        raise ValueError("correction_mode must be none, dense, sparse, or row_max")
    sparse = SparsePositiveCorrection.from_dense(correction) if mode == "sparse" else None
    target_sha256 = _target_digest(matrix)
    result = UpperNonnegativeFactor(
        matrix.shape,
        left,
        right,
        correction,
        mode,
        sparse,
        target_sha256,
        _factor_digest(left, right, correction, target_sha256, mode),
    )
    audit_domination(result, matrix)
    return result


def audit_domination(factor: UpperNonnegativeFactor, target: object) -> np.ndarray:
    """Return outward domination slack or raise on the first underestimation."""

    matrix = _nonnegative_matrix(target, name="target")
    if matrix.shape != factor.target_shape or _target_digest(matrix) != factor.target_sha256:
        raise DominationError("upper-factor target identity mismatch")
    lower_product, _ = nonnegative_matmul_interval(factor.p, factor.q)
    represented_lower = _lower_with_correction(lower_product, factor.correction)
    bad = represented_lower < matrix
    if np.any(bad):
        row, column = map(int, np.argwhere(bad)[0])
        raise DominationError(f"upper factor does not dominate ({row}, {column})")
    return represented_lower - matrix


def evaluate_upper_factor(
    factor: UpperNonnegativeFactor,
    positive_query: object,
    *,
    expected_target_sha256: str,
) -> np.ndarray:
    """Compute an outward upper vector for ``A @ positive_query``."""

    if str(expected_target_sha256) != factor.target_sha256:
        raise DominationError("upper-factor runtime target identity mismatch")
    query = _nonnegative_vector(positive_query, name="positive_query")
    if query.size != factor.target_shape[1]:
        raise ValueError("upper-factor query has the wrong width")
    core_query = nonnegative_matvec_up(factor.q, query)
    core = nonnegative_matvec_up(factor.p, core_query)
    correction = nonnegative_matvec_up(factor.correction, query)
    return _up(core + correction)


def fit_nonnegative_factor(
    target: object,
    rank: int,
    *,
    iterations: int = 100,
    seed: int = 20260730,
    correction_mode: str = "sparse",
) -> UpperNonnegativeFactor:
    """Deterministic multiplicative-update pilot followed by sound sealing."""

    matrix = _nonnegative_matrix(target, name="target")
    resolved_rank = int(rank)
    if not (1 <= resolved_rank <= min(matrix.shape)):
        raise ValueError("NMF rank is outside the target dimensions")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    rng = np.random.default_rng(int(seed))
    floor = np.finfo(np.float64).tiny
    p = rng.random((matrix.shape[0], resolved_rank)) + 1e-6
    q = rng.random((resolved_rank, matrix.shape[1])) + 1e-6
    for _ in range(int(iterations)):
        q *= (p.T @ matrix) / np.maximum((p.T @ p) @ q, floor)
        p *= (matrix @ q.T) / np.maximum(p @ (q @ q.T), floor)
    return build_upper_nonnegative_factor(
        matrix, p, q, correction_mode=correction_mode
    )


__all__ = [
    "DominationError",
    "SparsePositiveCorrection",
    "UpperNonnegativeFactor",
    "audit_domination",
    "build_upper_nonnegative_factor",
    "evaluate_upper_factor",
    "fit_nonnegative_factor",
    "nonnegative_matmul_interval",
    "nonnegative_matvec_up",
]

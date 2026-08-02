"""Fail-closed one-sided activation covers for nonnegative tail queries."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Sequence

import numpy as np

from upper_nonnegative_factor import nonnegative_matvec_up


class ActivationDominationError(ArithmeticError):
    """Raised when a proposed codeword fails coordinatewise domination."""


class ActivationCoverAuthenticationError(ArithmeticError):
    """Raised when stored codeword bounds do not match the authenticated matrix."""


def _nonnegative_vector(value: object, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f"{name} must be a finite nonnegative vector")
    return np.ascontiguousarray(array)


def _nonnegative_matrix(value: object, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or not np.all(np.isfinite(array)) or np.any(array < 0.0):
        raise ValueError(f"{name} must be a finite nonnegative matrix")
    return np.ascontiguousarray(array)


def _matrix_digest(matrix: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(b"activation-cover-matrix-v1\0")
    digest.update(np.asarray(matrix.shape, dtype="<i8").tobytes())
    digest.update(matrix.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class DominatingCodeword:
    codeword_id: str
    value: np.ndarray
    stored_upper: np.ndarray
    matrix_sha256: str
    expert_id: int
    candidate_id: int

    def __post_init__(self) -> None:
        value = _nonnegative_vector(self.value, name="codeword")
        upper = _nonnegative_vector(self.stored_upper, name="stored_upper")
        if not self.codeword_id:
            raise ValueError("codeword_id cannot be empty")
        if len(str(self.matrix_sha256)) != 64:
            raise ValueError("matrix_sha256 is invalid")
        if isinstance(self.expert_id, bool) or isinstance(self.candidate_id, bool):
            raise ValueError("activation-cover identity must use integer IDs")
        if int(self.expert_id) < -1 or int(self.candidate_id) < -1:
            raise ValueError("activation-cover identity IDs are invalid")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "stored_upper", upper)
        object.__setattr__(self, "expert_id", int(self.expert_id))
        object.__setattr__(self, "candidate_id", int(self.candidate_id))


def build_dominating_codeword(
    absolute_matrix: object,
    codeword: object,
    *,
    codeword_id: str,
    expert_id: int,
    candidate_id: int,
) -> DominatingCodeword:
    matrix = _nonnegative_matrix(absolute_matrix, name="absolute_matrix")
    value = _nonnegative_vector(codeword, name="codeword")
    if matrix.shape[1] != value.size:
        raise ValueError("matrix/codeword dimensions differ")
    return DominatingCodeword(
        str(codeword_id),
        value,
        nonnegative_matvec_up(matrix, value),
        _matrix_digest(matrix),
        expert_id,
        candidate_id,
    )


def training_envelope_codeword(
    absolute_queries: object,
) -> np.ndarray:
    """Coordinatewise training maximum, rounded outward."""

    queries = _nonnegative_matrix(absolute_queries, name="absolute_queries")
    maximum = np.max(queries, axis=0)
    outward = np.nextafter(maximum, np.inf)
    outward[maximum == 0.0] = 0.0
    return outward


def verify_domination(codeword: object, positive_query: object) -> bool:
    value = _nonnegative_vector(codeword, name="codeword")
    query = _nonnegative_vector(positive_query, name="positive_query")
    if value.shape != query.shape:
        raise ValueError("codeword/query dimensions differ")
    failed = value < query
    if np.any(failed):
        first = int(np.flatnonzero(failed)[0])
        raise ActivationDominationError(
            f"codeword fails to dominate query coordinate {first}: "
            f"{value[first]} < {query[first]}"
        )
    return True


def audit_codeword(
    record: DominatingCodeword,
    absolute_matrix: object,
) -> bool:
    matrix = _nonnegative_matrix(absolute_matrix, name="absolute_matrix")
    if _matrix_digest(matrix) != record.matrix_sha256:
        raise ActivationCoverAuthenticationError("activation-cover matrix hash mismatch")
    if matrix.shape[1] != record.value.size or matrix.shape[0] != record.stored_upper.size:
        raise ActivationCoverAuthenticationError("activation-cover dimensions differ")
    reference_upper = nonnegative_matvec_up(matrix, record.value)
    if np.any(record.stored_upper < reference_upper):
        first = int(np.flatnonzero(record.stored_upper < reference_upper)[0])
        raise ActivationCoverAuthenticationError(
            f"stored codeword upper vector underestimates row {first}"
        )
    return True


def evaluate_codeword(
    record: DominatingCodeword,
    positive_query: object,
    *,
    expected_matrix_sha256: str,
    expected_expert_id: int,
    expected_candidate_id: int,
) -> np.ndarray:
    """Verify membership exactly before returning the stored upper vector."""

    if str(expected_matrix_sha256) != record.matrix_sha256:
        raise ActivationCoverAuthenticationError("unexpected activation-cover matrix hash")
    if int(expected_expert_id) != record.expert_id:
        raise ActivationCoverAuthenticationError("unexpected activation-cover expert ID")
    if int(expected_candidate_id) != record.candidate_id:
        raise ActivationCoverAuthenticationError("unexpected activation-cover candidate ID")
    verify_domination(record.value, positive_query)
    return record.stored_upper.copy()


def select_first_dominating_codeword(
    positive_query: object,
    proposals: Sequence[DominatingCodeword],
    *,
    expected_matrix_sha256: str,
    expected_expert_id: int,
    expected_candidate_id: int,
) -> DominatingCodeword | None:
    """Treat retrieval as a proposal: wrong cells simply fail membership."""

    query = _nonnegative_vector(positive_query, name="positive_query")
    for record in proposals:
        if (
            record.matrix_sha256 != str(expected_matrix_sha256)
            or record.expert_id != int(expected_expert_id)
            or record.candidate_id != int(expected_candidate_id)
        ):
            continue
        try:
            verify_domination(record.value, query)
        except ActivationDominationError:
            continue
        return record
    return None


@dataclass(frozen=True)
class BlockCodeword:
    start: int
    stop: int
    value: np.ndarray

    def __post_init__(self) -> None:
        start, stop = int(self.start), int(self.stop)
        value = _nonnegative_vector(self.value, name="block codeword")
        if start < 0 or stop <= start or value.size != stop - start:
            raise ValueError("block codeword range/value is invalid")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "stop", stop)
        object.__setattr__(self, "value", value)


def compose_blockwise_codeword(
    blocks: Sequence[BlockCodeword],
    width: int,
) -> np.ndarray:
    """Compose non-overlapping blocks; uncovered coordinates fail closed."""

    resolved_width = int(width)
    if resolved_width <= 0:
        raise ValueError("codeword width must be positive")
    value = np.empty(resolved_width, dtype=np.float64)
    covered = np.zeros(resolved_width, dtype=bool)
    for block in blocks:
        if block.stop > resolved_width or np.any(covered[block.start : block.stop]):
            raise ValueError("block codeword ranges overlap or exceed the width")
        value[block.start : block.stop] = block.value
        covered[block.start : block.stop] = True
    if not np.all(covered):
        first = int(np.flatnonzero(~covered)[0])
        raise ValueError(f"block codewords omit coordinate {first}")
    return value


__all__ = [
    "ActivationCoverAuthenticationError",
    "ActivationDominationError",
    "BlockCodeword",
    "DominatingCodeword",
    "audit_codeword",
    "build_dominating_codeword",
    "compose_blockwise_codeword",
    "evaluate_codeword",
    "select_first_dominating_codeword",
    "training_envelope_codeword",
    "verify_domination",
]

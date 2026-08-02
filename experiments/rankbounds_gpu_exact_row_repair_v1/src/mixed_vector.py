"""Strict sealed/repaired vector merge and exact stored-bit audit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class MixedVectorError(ValueError):
    pass


def _bits(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype == np.dtype(np.float32):
        return np.asarray(values, dtype=dtype).view(np.uint32)
    if dtype == np.dtype(np.float16):
        return np.asarray(values, dtype=dtype).view(np.uint16)
    raise MixedVectorError("mixed-vector bit audit supports float16/float32")


@dataclass(frozen=True)
class MixedVectorAudit:
    vector: np.ndarray
    assigned: np.ndarray
    repaired_rows: np.ndarray
    all_rows_accounted: bool
    mismatch_rows: np.ndarray | None
    exact_stored_match: bool | None
    evidence_grade: str


def merge_sealed_and_repaired(
    sealed_mask: np.ndarray,
    sealed_words: np.ndarray,
    repaired_rows: np.ndarray,
    repaired_words: np.ndarray,
    *,
    authoritative_words: np.ndarray | None = None,
    dtype: object = np.float32,
    evidence_grade: str = "continuous_mathematical_row_oracle",
) -> MixedVectorAudit:
    """Merge exactly once per coordinate and optionally compare stored bits."""

    target = np.dtype(dtype)
    sealed = np.asarray(sealed_mask, dtype=bool)
    if sealed.ndim != 1:
        raise MixedVectorError("sealed mask must be one-dimensional")
    rows = sealed.size
    sealed_values = np.asarray(sealed_words, dtype=target)
    if sealed_values.shape == (rows,):
        values_for_sealed = sealed_values[sealed]
    elif sealed_values.shape == (int(np.count_nonzero(sealed)),):
        values_for_sealed = sealed_values
    else:
        raise MixedVectorError("sealed words must be full-length or sealed-only")
    repair_indices = np.asarray(repaired_rows)
    if repair_indices.dtype.kind not in "iu" or repair_indices.ndim != 1:
        raise MixedVectorError("repair rows must be a one-dimensional integer array")
    repair_indices = repair_indices.astype(np.int64)
    repair_values = np.asarray(repaired_words, dtype=target)
    if repair_values.shape != repair_indices.shape:
        raise MixedVectorError("repair word count does not match repair rows")
    if (
        np.any(repair_indices < 0)
        or np.any(repair_indices >= rows)
        or np.unique(repair_indices).size != repair_indices.size
    ):
        raise MixedVectorError("repair rows are duplicated or out of range")
    required = np.flatnonzero(~sealed)
    if not np.array_equal(np.sort(repair_indices), required):
        raise MixedVectorError("repair rows must equal the complete ambiguity set")
    vector = np.empty(rows, dtype=target)
    assigned = np.zeros(rows, dtype=bool)
    vector[sealed] = values_for_sealed
    assigned[sealed] = True
    vector[repair_indices] = repair_values
    assigned[repair_indices] = True
    all_rows = bool(np.all(assigned))
    if not all_rows:  # pragma: no cover - required-set check already guarantees it
        raise MixedVectorError("not every mixed-vector coordinate was assigned")
    mismatches = None
    exact = None
    if authoritative_words is not None:
        authoritative = np.asarray(authoritative_words, dtype=target)
        if authoritative.shape != (rows,):
            raise MixedVectorError("authoritative vector has the wrong shape")
        mismatches = np.flatnonzero(_bits(vector, target) != _bits(authoritative, target))
        exact = mismatches.size == 0
    return MixedVectorAudit(
        vector=vector,
        assigned=assigned,
        repaired_rows=repair_indices,
        all_rows_accounted=all_rows,
        mismatch_rows=mismatches,
        exact_stored_match=exact,
        evidence_grade=evidence_grade,
    )


__all__ = ["MixedVectorAudit", "MixedVectorError", "merge_sealed_and_repaired"]

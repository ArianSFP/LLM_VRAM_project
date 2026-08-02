"""Deterministic 2,048-bit ambiguity masks and survivor compaction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class AmbiguityMaskError(ValueError):
    pass


@dataclass(frozen=True)
class AmbiguityMask:
    ambiguous: np.ndarray
    packed_little_endian: bytes
    compacted_rows: np.ndarray

    @property
    def row_count(self) -> int:
        return int(self.ambiguous.size)

    @property
    def ambiguous_count(self) -> int:
        return int(self.compacted_rows.size)

    @property
    def ambiguity_fraction(self) -> float:
        return self.ambiguous_count / self.row_count if self.row_count else 0.0


def build_ambiguity_mask(ambiguous: np.ndarray, *, require_rows: int | None = None) -> AmbiguityMask:
    values = np.asarray(ambiguous, dtype=bool)
    if values.ndim != 1:
        raise AmbiguityMaskError("ambiguity mask must be one-dimensional")
    if require_rows is not None and values.size != require_rows:
        raise AmbiguityMaskError(f"expected {require_rows} rows, got {values.size}")
    packed = np.packbits(values.astype(np.uint8), bitorder="little").tobytes()
    rows = np.flatnonzero(values).astype(np.int32)
    values = values.copy()
    values.setflags(write=False)
    rows.setflags(write=False)
    return AmbiguityMask(values, packed, rows)


def ambiguity_from_sealed(sealed: np.ndarray, *, require_rows: int | None = None) -> AmbiguityMask:
    return build_ambiguity_mask(~np.asarray(sealed, dtype=bool), require_rows=require_rows)


def unpack_ambiguity_mask(payload: bytes, row_count: int) -> AmbiguityMask:
    if row_count < 0 or len(payload) != (row_count + 7) // 8:
        raise AmbiguityMaskError("packed mask byte count does not match row count")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), bitorder="little")[:row_count]
    return build_ambiguity_mask(bits.astype(bool), require_rows=row_count)


def assert_survivors_do_not_grow(previous: np.ndarray, current: np.ndarray) -> None:
    before = np.asarray(previous, dtype=bool)
    after = np.asarray(current, dtype=bool)
    if before.shape != after.shape:
        raise AmbiguityMaskError("survivor mask shapes differ")
    grown = after & ~before
    if np.any(grown):
        rows = np.flatnonzero(grown)[:16].tolist()
        raise AmbiguityMaskError(f"ambiguity set grew at rows {rows}")


def monotone_survivors(previous: np.ndarray, currently_ambiguous: np.ndarray) -> np.ndarray:
    """Retain only rows that were previously unresolved and remain ambiguous."""

    before = np.asarray(previous, dtype=bool)
    current = np.asarray(currently_ambiguous, dtype=bool)
    if before.shape != current.shape:
        raise AmbiguityMaskError("survivor mask shapes differ")
    result = before & current
    assert_survivors_do_not_grow(before, result)
    return result


__all__ = [
    "AmbiguityMask",
    "AmbiguityMaskError",
    "ambiguity_from_sealed",
    "assert_survivors_do_not_grow",
    "build_ambiguity_mask",
    "monotone_survivors",
    "unpack_ambiguity_mask",
]

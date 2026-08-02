"""Exact static and runtime traffic accounting.

All counts are integer byte counts.  Page and extent counts are conservative:
partial units are rounded up and independent records can request per-record
rounding when a layout does not permit page sharing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable, Mapping


PAGE_4K = 4 * 1024
EXTENT_64K = 64 * 1024


def _nonnegative(name: str, value: int) -> int:
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def units_for_bytes(byte_count: int, unit_bytes: int) -> int:
    """Return the number of complete storage units covering ``byte_count``."""

    byte_count = _nonnegative("byte_count", byte_count)
    unit_bytes = int(unit_bytes)
    if unit_bytes <= 0:
        raise ValueError("unit_bytes must be positive")
    return 0 if byte_count == 0 else math.ceil(byte_count / unit_bytes)


@dataclass(frozen=True)
class StorageProjection:
    """Auditable database or runtime-record size projection."""

    value_count: int
    scalar_bytes: int
    scale_bytes: int = 0
    header_bytes: int = 0
    checksum_bytes: int = 0
    index_bytes: int = 0
    padding_bytes: int = 0
    record_count: int = 1
    page_round_each_record: bool = False

    def __post_init__(self) -> None:
        for field, value in asdict(self).items():
            if field == "page_round_each_record":
                continue
            _nonnegative(field, value)
        if self.value_count and self.scalar_bytes == 0:
            raise ValueError("nonempty values require positive scalar_bytes")
        if self.record_count == 0 and self.total_bytes:
            raise ValueError("nonempty projection requires at least one record")

    @property
    def value_bytes(self) -> int:
        return self.value_count * self.scalar_bytes

    @property
    def total_bytes(self) -> int:
        return (
            self.value_bytes
            + self.scale_bytes
            + self.header_bytes
            + self.checksum_bytes
            + self.index_bytes
            + self.padding_bytes
        )

    @property
    def pages_4k(self) -> int:
        if self.page_round_each_record and self.record_count:
            return self.record_count * units_for_bytes(
                math.ceil(self.total_bytes / self.record_count), PAGE_4K
            )
        return units_for_bytes(self.total_bytes, PAGE_4K)

    @property
    def extents_64k(self) -> int:
        if self.page_round_each_record and self.record_count:
            return self.record_count * units_for_bytes(
                math.ceil(self.total_bytes / self.record_count), EXTENT_64K
            )
        return units_for_bytes(self.total_bytes, EXTENT_64K)

    def to_row(self) -> dict[str, int | bool]:
        row: dict[str, int | bool] = asdict(self)
        row.update(
            value_bytes=self.value_bytes,
            total_bytes=self.total_bytes,
            pages_4k=self.pages_4k,
            extents_64k=self.extents_64k,
        )
        return row


def project_dense_array(
    shape: Iterable[int],
    scalar_bytes: int,
    *,
    scales: int = 0,
    scale_scalar_bytes: int = 4,
    header_bytes: int = 128,
    checksum_bytes: int = 32,
    index_bytes: int = 0,
) -> StorageProjection:
    """Project a dense array while exposing every non-value overhead."""

    count = 1
    for axis, size in enumerate(shape):
        size = int(size)
        if size < 0:
            raise ValueError(f"shape axis {axis} is negative")
        count *= size
    return StorageProjection(
        value_count=count,
        scalar_bytes=scalar_bytes,
        scale_bytes=_nonnegative("scales", scales)
        * _nonnegative("scale_scalar_bytes", scale_scalar_bytes),
        header_bytes=header_bytes,
        checksum_bytes=checksum_bytes,
        index_bytes=index_bytes,
    )


def candidate_major_pair_projection(
    vocabulary_rows: int,
    candidates: int,
    experts: int,
    components: int,
    scalar_bytes: int,
    *,
    bytes_per_candidate_header: int = 128,
    checksum_bytes_per_candidate_expert: int = 32,
    index_bytes_per_candidate: int = 16,
) -> StorageProjection:
    """Project candidate-major pair metadata without materialising it."""

    dimensions = {
        "vocabulary_rows": vocabulary_rows,
        "candidates": candidates,
        "experts": experts,
        "components": components,
    }
    if any(int(value) <= 0 for value in dimensions.values()):
        raise ValueError("all projection dimensions must be positive")
    return StorageProjection(
        value_count=(
            int(vocabulary_rows)
            * int(candidates)
            * int(experts)
            * int(components)
        ),
        scalar_bytes=scalar_bytes,
        header_bytes=int(candidates) * int(bytes_per_candidate_header),
        checksum_bytes=(
            int(candidates) * int(experts) * int(checksum_bytes_per_candidate_expert)
        ),
        index_bytes=int(candidates) * int(index_bytes_per_candidate),
        record_count=int(candidates) * int(experts),
    )


def vocabulary_column_projection(
    vocabulary_rows: int,
    candidates: int,
    experts: int,
    coordinates: int,
    scalar_bytes: int,
) -> StorageProjection:
    """Project the complete candidate/expert/coordinate column database."""

    return candidate_major_pair_projection(
        vocabulary_rows,
        candidates,
        experts,
        coordinates,
        scalar_bytes,
        bytes_per_candidate_header=256,
        index_bytes_per_candidate=experts * coordinates * 16,
    )


def sum_traffic(records: Iterable[Mapping[str, int]]) -> dict[str, int]:
    """Sum logical traffic and independently supplied physical page counts."""

    logical = 0
    pages = 0
    extents = 0
    macs = 0
    for record in records:
        logical += _nonnegative("logical_bytes", record.get("logical_bytes", 0))
        pages += _nonnegative("pages_4k", record.get("pages_4k", 0))
        extents += _nonnegative("extents_64k", record.get("extents_64k", 0))
        macs += _nonnegative("macs", record.get("macs", 0))
    return {
        "logical_bytes": logical,
        "pages_4k": pages,
        "extents_64k": extents,
        "macs": macs,
    }

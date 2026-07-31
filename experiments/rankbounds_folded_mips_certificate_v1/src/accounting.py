"""Static and runtime byte/page accounting."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class StorageProjection:
    value_count: int
    scalar_bytes: int
    scale_bytes: int = 0
    header_bytes: int = 0
    checksum_bytes: int = 32
    index_bytes: int = 0
    padding_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        values = self.value_count * self.scalar_bytes
        return (
            values
            + self.scale_bytes
            + self.header_bytes
            + self.checksum_bytes
            + self.index_bytes
            + self.padding_bytes
        )

    @property
    def pages_4k(self) -> int:
        return math.ceil(self.total_bytes / 4096)

    @property
    def extents_64k(self) -> int:
        return math.ceil(self.total_bytes / 65536)


def candidate_major_pair_norm_projection(
    vocabulary_rows: int,
    candidates: int,
    experts: int,
    blocks: int,
    scalar_bytes: int,
) -> StorageProjection:
    if min(vocabulary_rows, candidates, experts, blocks, scalar_bytes) <= 0:
        raise ValueError("projection dimensions must be positive")
    return StorageProjection(
        value_count=vocabulary_rows * candidates * experts * blocks,
        scalar_bytes=scalar_bytes,
        header_bytes=candidates * 128,
        checksum_bytes=candidates * experts * 32,
        index_bytes=candidates * 16,
    )


"""Deterministic storage and runtime-traffic accounting for pair metadata."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Mapping


PAGE_BYTES: Final[int] = 4096
EXTENT_BYTES: Final[int] = 65536


@dataclass(frozen=True)
class ScalarFormat:
    name: str
    value_bytes: int
    scale_bytes_per_group: int = 0
    overflow_bytes_per_group: int = 0


SCALAR_FORMATS: Final[Mapping[str, ScalarFormat]] = {
    "float64": ScalarFormat("float64", 8),
    "float32_upward": ScalarFormat("float32_upward", 4),
    "binary16_upward": ScalarFormat("binary16_upward", 2),
    "uint16_log_radius": ScalarFormat("uint16_log_radius", 2),
    "uint16_shared_exponent": ScalarFormat(
        "uint16_shared_exponent",
        2,
        scale_bytes_per_group=2,
        overflow_bytes_per_group=1,
    ),
}


@dataclass(frozen=True)
class StorageProjection:
    value_count: int
    scalar_format: str
    value_bytes: int
    scale_bytes: int
    overflow_metadata_bytes: int
    header_bytes: int
    checksum_bytes: int
    index_bytes: int
    padding_bytes: int
    shard_count: int
    pages_4k: int
    extents_64k: int
    total_bytes: int

    @property
    def gib(self) -> float:
        return self.total_bytes / (1024**3)

    @property
    def tib(self) -> float:
        return self.total_bytes / (1024**4)


@dataclass(frozen=True)
class RuntimeTrafficProjection:
    rows_touched: int
    experts_touched: int
    blocks_per_row: int
    logical_value_bytes: int
    logical_metadata_bytes: int
    logical_bytes: int
    pages_4k: int
    extents_64k: int
    physical_page_bytes: int


@dataclass(frozen=True)
class BuildOperationProjection:
    vocabulary_rows: int
    candidates: int
    experts: int
    residual_width: int
    blocks_per_row: int
    pair_coefficients: int
    squared_terms: int
    block_reductions: int


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def scalar_format(name: str) -> ScalarFormat:
    try:
        return SCALAR_FORMATS[str(name)]
    except KeyError as error:
        raise ValueError(f"unknown scalar format {name!r}") from error


def _groups(value_count: int, group_size: int, fmt: ScalarFormat) -> int:
    if not (fmt.scale_bytes_per_group or fmt.overflow_bytes_per_group):
        return 0
    return math.ceil(value_count / group_size)


def project_candidate_major_norm_database(
    *,
    vocabulary_rows: int,
    candidates: int,
    experts: int,
    blocks_per_row: int,
    scalar_representation: str,
    shard_rows: int = 4096,
    group_size: int = 128,
    header_bytes_per_shard: int = 512,
    checksum_bytes_per_shard: int = 32,
    index_bytes_per_shard: int = 32,
    candidate_index_bytes: int = 64,
    align_shards_to_4k: bool = True,
) -> StorageProjection:
    """Project a complete candidate-major ``[d,e,j,block]`` database.

    Grouped-format scale counts restart at shard boundaries, matching a
    resumable independently decodable shard layout.
    """

    rows = _positive_integer(vocabulary_rows, "vocabulary_rows")
    candidate_count = _positive_integer(candidates, "candidates")
    expert_count = _positive_integer(experts, "experts")
    blocks = _positive_integer(blocks_per_row, "blocks_per_row")
    shard_capacity = _positive_integer(shard_rows, "shard_rows")
    group_capacity = _positive_integer(group_size, "group_size")
    header = _nonnegative_integer(header_bytes_per_shard, "header_bytes_per_shard")
    checksum = _nonnegative_integer(
        checksum_bytes_per_shard, "checksum_bytes_per_shard"
    )
    shard_index = _nonnegative_integer(
        index_bytes_per_shard, "index_bytes_per_shard"
    )
    candidate_index = _nonnegative_integer(
        candidate_index_bytes, "candidate_index_bytes"
    )
    fmt = scalar_format(scalar_representation)

    full_shards, remainder = divmod(rows, shard_capacity)
    shard_row_counts = [shard_capacity] * full_shards
    if remainder:
        shard_row_counts.append(remainder)
    shards_per_candidate_expert = len(shard_row_counts)
    shard_count = candidate_count * expert_count * shards_per_candidate_expert

    values_per_candidate_expert = rows * blocks
    value_count = candidate_count * expert_count * values_per_candidate_expert
    value_bytes = value_count * fmt.value_bytes

    groups_per_candidate_expert = sum(
        _groups(shard_row_count * blocks, group_capacity, fmt)
        for shard_row_count in shard_row_counts
    )
    group_count = candidate_count * expert_count * groups_per_candidate_expert
    scale_bytes = group_count * fmt.scale_bytes_per_group
    overflow_bytes = group_count * fmt.overflow_bytes_per_group
    header_bytes = shard_count * header
    checksum_bytes = shard_count * checksum
    index_bytes = shard_count * shard_index + candidate_count * candidate_index

    padding_per_candidate_expert = 0
    if align_shards_to_4k:
        for shard_row_count in shard_row_counts:
            shard_values = shard_row_count * blocks
            shard_groups = _groups(shard_values, group_capacity, fmt)
            unpadded = (
                shard_values * fmt.value_bytes
                + shard_groups * fmt.scale_bytes_per_group
                + shard_groups * fmt.overflow_bytes_per_group
                + header
                + checksum
            )
            padding_per_candidate_expert += (-unpadded) % PAGE_BYTES
    padding_bytes = candidate_count * expert_count * padding_per_candidate_expert
    total = (
        value_bytes
        + scale_bytes
        + overflow_bytes
        + header_bytes
        + checksum_bytes
        + index_bytes
        + padding_bytes
    )
    return StorageProjection(
        value_count=value_count,
        scalar_format=fmt.name,
        value_bytes=value_bytes,
        scale_bytes=scale_bytes,
        overflow_metadata_bytes=overflow_bytes,
        header_bytes=header_bytes,
        checksum_bytes=checksum_bytes,
        index_bytes=index_bytes,
        padding_bytes=padding_bytes,
        shard_count=shard_count,
        pages_4k=math.ceil(total / PAGE_BYTES),
        extents_64k=math.ceil(total / EXTENT_BYTES),
        total_bytes=total,
    )


def project_runtime_norm_reads(
    *,
    rows_touched: int,
    experts_touched: int,
    blocks_per_row: int,
    scalar_representation: str,
    group_size: int = 128,
    header_bytes: int = 512,
    checksum_bytes: int = 32,
    index_bytes: int = 32,
) -> RuntimeTrafficProjection:
    """Project logical and page-rounded reads for one token query."""

    rows = _nonnegative_integer(rows_touched, "rows_touched")
    experts = _nonnegative_integer(experts_touched, "experts_touched")
    blocks = _positive_integer(blocks_per_row, "blocks_per_row")
    group_capacity = _positive_integer(group_size, "group_size")
    fmt = scalar_format(scalar_representation)
    for value, name in (
        (header_bytes, "header_bytes"),
        (checksum_bytes, "checksum_bytes"),
        (index_bytes, "index_bytes"),
    ):
        _nonnegative_integer(value, name)
    values = rows * experts * blocks
    value_bytes = values * fmt.value_bytes
    groups = _groups(values, group_capacity, fmt)
    metadata = (
        groups * (fmt.scale_bytes_per_group + fmt.overflow_bytes_per_group)
        + (header_bytes + checksum_bytes + index_bytes if values else 0)
    )
    logical = value_bytes + metadata
    pages = math.ceil(logical / PAGE_BYTES) if logical else 0
    extents = math.ceil(logical / EXTENT_BYTES) if logical else 0
    return RuntimeTrafficProjection(
        rows_touched=rows,
        experts_touched=experts,
        blocks_per_row=blocks,
        logical_value_bytes=value_bytes,
        logical_metadata_bytes=metadata,
        logical_bytes=logical,
        pages_4k=pages,
        extents_64k=extents,
        physical_page_bytes=pages * PAGE_BYTES,
    )


def project_pair_norm_build_operations(
    *,
    vocabulary_rows: int,
    candidates: int,
    experts: int,
    residual_width: int = 512,
    blocks_per_row: int = 1,
) -> BuildOperationProjection:
    """Count the dominant coefficient and reduction operations."""

    rows = _positive_integer(vocabulary_rows, "vocabulary_rows")
    candidate_count = _positive_integer(candidates, "candidates")
    expert_count = _positive_integer(experts, "experts")
    width = _positive_integer(residual_width, "residual_width")
    blocks = _positive_integer(blocks_per_row, "blocks_per_row")
    if width % blocks:
        raise ValueError("blocks_per_row must divide residual_width")
    pairs = rows * candidate_count * expert_count
    coefficients = pairs * width
    return BuildOperationProjection(
        vocabulary_rows=rows,
        candidates=candidate_count,
        experts=expert_count,
        residual_width=width,
        blocks_per_row=blocks,
        pair_coefficients=coefficients,
        squared_terms=coefficients,
        block_reductions=pairs * blocks,
    )


__all__ = [
    "BuildOperationProjection",
    "EXTENT_BYTES",
    "PAGE_BYTES",
    "RuntimeTrafficProjection",
    "SCALAR_FORMATS",
    "ScalarFormat",
    "StorageProjection",
    "project_candidate_major_norm_database",
    "project_pair_norm_build_operations",
    "project_runtime_norm_reads",
    "scalar_format",
]

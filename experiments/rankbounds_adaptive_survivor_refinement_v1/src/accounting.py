"""Exact integer byte accounting for adaptive survivor proofs.

This module deliberately separates logical proof-database payload from
runtime-resident shadow values and from storage-page traffic.  None of the
functions reads model or trace data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


VOCABULARY_ROWS = 248_320
COMPETITOR_ROWS = VOCABULARY_ROWS - 1
SELECTED_EXPERTS = 8
RESIDUAL_WIDTH = 2_048
EXPERT_INTERMEDIATE_WIDTH = 512
PAGE_BYTES = 4_096
EXTENT_BYTES = 65_536
Q8_0_BLOCK_VALUES = 32
Q8_0_BLOCK_BYTES = 34  # binary16 scale plus 32 signed int8 codes


def _integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def ceil_div(numerator: int, denominator: int) -> int:
    numerator = _integer(numerator, "numerator")
    denominator = _integer(denominator, "denominator", minimum=1)
    return (numerator + denominator - 1) // denominator


def align_up(value: int, alignment: int) -> int:
    value = _integer(value, "value")
    alignment = _integer(alignment, "alignment", minimum=1)
    return ceil_div(value, alignment) * alignment


def packed_bits_bytes(value_count: int, bits_per_value: int) -> int:
    value_count = _integer(value_count, "value_count")
    bits_per_value = _integer(bits_per_value, "bits_per_value", minimum=1)
    return ceil_div(value_count * bits_per_value, 8)


def blocks_per_row(block_width: int) -> int:
    width = _integer(block_width, "block_width", minimum=1)
    if EXPERT_INTERMEDIATE_WIDTH % width:
        raise ValueError("block_width must divide 512")
    return EXPERT_INTERMEDIATE_WIDTH // width


@dataclass(frozen=True)
class Traffic:
    logical_bytes: int
    pages_4k: int
    page_bytes: int
    extents_64k: int
    extent_bytes: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def traffic(logical_bytes: int) -> Traffic:
    logical = _integer(logical_bytes, "logical_bytes")
    pages = ceil_div(logical, PAGE_BYTES) if logical else 0
    extents = ceil_div(logical, EXTENT_BYTES) if logical else 0
    return Traffic(logical, pages, pages * PAGE_BYTES, extents, extents * EXTENT_BYTES)


def coarse_norm_value_count(
    block_width: int,
    *,
    competitors: int = COMPETITOR_ROWS,
    experts: int = SELECTED_EXPERTS,
) -> int:
    return (
        _integer(competitors, "competitors")
        * _integer(experts, "experts")
        * blocks_per_row(block_width)
    )


def coarse_norm_logical_bytes(
    block_width: int,
    *,
    bytes_per_norm: int = 4,
    competitors: int = COMPETITOR_ROWS,
    experts: int = SELECTED_EXPERTS,
) -> int:
    return coarse_norm_value_count(
        block_width, competitors=competitors, experts=experts
    ) * _integer(bytes_per_norm, "bytes_per_norm", minimum=1)


def resident_base_score_interval_bytes(
    *, vocabulary_rows: int = VOCABULARY_ROWS, endpoint_bytes: int = 8
) -> int:
    """Bytes charged by the source table for two binary64 endpoints per row.

    This is *not* proof-database traffic in the corrected economic contract:
    shadow/base scores already exist at runtime.
    """

    return (
        _integer(vocabulary_rows, "vocabulary_rows")
        * 2
        * _integer(endpoint_bytes, "endpoint_bytes", minimum=1)
    )


def source_coarse_logical_bytes(block_width: int) -> int:
    """Exactly reproduce the source experiment's logical-byte convention."""

    return coarse_norm_logical_bytes(block_width) + resident_base_score_interval_bytes()


def expert_major_stream_pages(
    block_width: int,
    *,
    bytes_per_norm: int = 4,
    competitors: int = COMPETITOR_ROWS,
    experts: int = SELECTED_EXPERTS,
) -> int:
    """Page count when each selected expert is an independent cold stream."""

    count = _integer(competitors, "competitors") * blocks_per_row(block_width)
    per_expert = count * _integer(bytes_per_norm, "bytes_per_norm", minimum=1)
    return _integer(experts, "experts") * ceil_div(per_expert, PAGE_BYTES)


def packed_route_stream_pages(
    block_width: int,
    *,
    bytes_per_norm: int = 4,
    competitors: int = COMPETITOR_ROWS,
    experts: int = SELECTED_EXPERTS,
) -> int:
    return ceil_div(
        coarse_norm_logical_bytes(
            block_width,
            bytes_per_norm=bytes_per_norm,
            competitors=competitors,
            experts=experts,
        ),
        PAGE_BYTES,
    )


def q8_0_bytes(value_count: int) -> int:
    count = _integer(value_count, "value_count")
    if count % Q8_0_BLOCK_VALUES:
        raise ValueError("Q8_0 value count must be divisible by 32")
    return (count // Q8_0_BLOCK_VALUES) * Q8_0_BLOCK_BYTES


def complete_selected_down_q8_0_bytes(
    *,
    experts: int = SELECTED_EXPERTS,
    residual_width: int = RESIDUAL_WIDTH,
    intermediate_width: int = EXPERT_INTERMEDIATE_WIDTH,
) -> int:
    values = _integer(residual_width, "residual_width", minimum=1) * _integer(
        intermediate_width, "intermediate_width", minimum=1
    )
    return _integer(experts, "experts", minimum=1) * q8_0_bytes(values)


def complete_selected_down_packed_residual_bytes(
    bits: int,
    *,
    experts: int = SELECTED_EXPERTS,
    residual_width: int = RESIDUAL_WIDTH,
    intermediate_width: int = EXPERT_INTERMEDIATE_WIDTH,
    scale_bytes_per_expert: int = 8,
) -> int:
    """Declared packed residual baseline with one scale per expert matrix.

    It is a comparison format, not an authenticated tensor in the GGUF.
    The result excludes any interval/proof metadata and therefore is not a
    certificate database size.
    """

    values = _integer(residual_width, "residual_width", minimum=1) * _integer(
        intermediate_width, "intermediate_width", minimum=1
    )
    per_expert = packed_bits_bytes(values, bits) + _integer(
        scale_bytes_per_expert, "scale_bytes_per_expert"
    )
    return _integer(experts, "experts", minimum=1) * per_expert


def direct_d_stage_bytes_per_survivor(
    stage: str,
    *,
    experts: int = SELECTED_EXPERTS,
    width: int = EXPERT_INTERMEDIATE_WIDTH,
) -> int:
    """Logical bytes for the authenticated source progressive-D formats."""

    expert_count = _integer(experts, "experts", minimum=1)
    coefficient_count = _integer(width, "width", minimum=1)
    normalized = str(stage).upper()
    if normalized == "D4":
        per_expert = packed_bits_bytes(coefficient_count, 4) + 8
    elif normalized == "D6":
        # Source semantics: independent complete six-bit fetch.
        per_expert = packed_bits_bytes(coefficient_count, 6) + 8
    elif normalized in {"DEXACT", "EXACT"}:
        # Binary64 lower and upper endpoints for every coefficient.
        per_expert = coefficient_count * 16
    else:
        raise ValueError(f"unknown direct-D stage: {stage!r}")
    return expert_count * per_expert


def direct_d_pages_per_survivor(
    stage: str,
    *,
    layout: str = "expert_major_random_rows",
    experts: int = SELECTED_EXPERTS,
    width: int = EXPERT_INTERMEDIATE_WIDTH,
) -> int:
    expert_count = _integer(experts, "experts", minimum=1)
    normalized = str(stage).upper()
    if normalized == "D4":
        per_expert = packed_bits_bytes(width, 4) + 8
    elif normalized == "D6":
        per_expert = packed_bits_bytes(width, 6) + 8
    elif normalized in {"DEXACT", "EXACT"}:
        per_expert = _integer(width, "width", minimum=1) * 16
    else:
        raise ValueError(f"unknown direct-D stage: {stage!r}")
    if layout == "expert_major_random_rows":
        return expert_count * ceil_div(per_expert, PAGE_BYTES)
    if layout == "route_bundle":
        return ceil_div(expert_count * per_expert, PAGE_BYTES)
    raise ValueError(f"unknown direct-D layout: {layout!r}")


def useful_fraction(logical_bytes: int, physical_bytes: int) -> float:
    logical = _integer(logical_bytes, "logical_bytes")
    physical = _integer(physical_bytes, "physical_bytes")
    if not physical:
        return 1.0 if not logical else 0.0
    if logical > physical:
        raise ValueError("logical bytes cannot exceed physical bytes")
    return logical / physical


__all__ = [
    "COMPETITOR_ROWS",
    "EXTENT_BYTES",
    "EXPERT_INTERMEDIATE_WIDTH",
    "PAGE_BYTES",
    "RESIDUAL_WIDTH",
    "SELECTED_EXPERTS",
    "Traffic",
    "VOCABULARY_ROWS",
    "align_up",
    "blocks_per_row",
    "ceil_div",
    "coarse_norm_logical_bytes",
    "coarse_norm_value_count",
    "complete_selected_down_packed_residual_bytes",
    "complete_selected_down_q8_0_bytes",
    "direct_d_pages_per_survivor",
    "direct_d_stage_bytes_per_survivor",
    "expert_major_stream_pages",
    "packed_bits_bytes",
    "packed_route_stream_pages",
    "q8_0_bytes",
    "resident_base_score_interval_bytes",
    "source_coarse_logical_bytes",
    "traffic",
    "useful_fraction",
]

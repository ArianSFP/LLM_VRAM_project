"""Exact logical and physical traffic accounting for DOWN row repair.

The authoritative Q8_0 source uses 32 signed int8 codes plus one binary16
scale: 34 bytes per 32 coefficients.  The selected resident decomposition is
``high2_centered``: one two-bit P2 prefix and three two-bit residual bands.
Scales remain resident with P2.  D4 and D6 each reveal one band; final Q8 row
repair reveals the last band and recomputes the original Q8 operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable, Mapping

try:  # package import
    from .row_layout import (
        EXTENT_BYTES,
        PAGE_BYTES,
        Coverage,
        PackedRowLayout,
        align_up,
        normalized_rows,
        physical_coverage,
    )
except ImportError:  # direct script/test import with src on sys.path
    from row_layout import (  # type: ignore
        EXTENT_BYTES,
        PAGE_BYTES,
        Coverage,
        PackedRowLayout,
        align_up,
        normalized_rows,
        physical_coverage,
    )


Q8_0_BLOCK_COEFFICIENTS = 32
Q8_0_CODE_BYTES_PER_BLOCK = 32
Q8_0_SCALE_BYTES_PER_BLOCK = 2
Q8_0_BYTES_PER_BLOCK = 34
DEFAULT_EXPERT_STREAM_HEADER_BYTES = 8
NESTED_STAGE_BITS: Mapping[str, int] = {"R0": 2, "D4": 4, "D6": 6, "Q8": 8}
NORM_ENCODING_BYTES: Mapping[str, int] = {
    "float64_reference": 8,
    "float32_upward": 4,
    "float16_upward": 2,
    "uint16_shared_exponent": 2,
    "uint16_log_upward": 2,
}


def _integer(name: str, value: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def packed_bytes(value_count: int, bits_per_value: int) -> int:
    _integer("value_count", value_count)
    _integer("bits_per_value", bits_per_value, minimum=1)
    return ceil(value_count * bits_per_value / 8)


@dataclass(frozen=True)
class DownGeometry:
    layers: int = 40
    routed_experts_per_layer: int = 256
    selected_experts: int = 8
    output_rows: int = 2048
    input_columns: int = 512

    def __post_init__(self) -> None:
        for name in (
            "layers",
            "routed_experts_per_layer",
            "selected_experts",
            "output_rows",
            "input_columns",
        ):
            _integer(name, getattr(self, name), minimum=1)
        if self.selected_experts > self.routed_experts_per_layer:
            raise ValueError("selected_experts exceeds routed_experts_per_layer")
        if self.input_columns % Q8_0_BLOCK_COEFFICIENTS:
            raise ValueError("Q8_0 DOWN rows must be a multiple of 32 coefficients")

    @property
    def blocks_per_row(self) -> int:
        return self.input_columns // Q8_0_BLOCK_COEFFICIENTS

    @property
    def coefficients_per_expert(self) -> int:
        return self.output_rows * self.input_columns

    @property
    def selected_coefficients_per_layer(self) -> int:
        return self.selected_experts * self.coefficients_per_expert

    @property
    def all_down_coefficients(self) -> int:
        return self.layers * self.routed_experts_per_layer * self.coefficients_per_expert


@dataclass(frozen=True)
class ResidualFormat:
    name: str = "high2_centered_nested_two_bit_bands_v1"
    resident_prefix_bits: int = 2
    residual_bits: int = 6
    band_bits: int = 2
    expert_stream_header_bytes: int = DEFAULT_EXPERT_STREAM_HEADER_BYTES
    resident_scale_bytes_per_q8_block: int = Q8_0_SCALE_BYTES_PER_BLOCK

    def __post_init__(self) -> None:
        if (self.resident_prefix_bits, self.residual_bits, self.band_bits) != (2, 6, 2):
            raise ValueError("v1 format is exactly P2 plus three two-bit residual bands")
        _integer("expert_stream_header_bytes", self.expert_stream_header_bytes)


@dataclass(frozen=True)
class TrafficBaselines:
    q2_resident_per_layer_bytes: int
    complete_six_bit_residual_per_layer_bytes: int
    split_three_band_residual_per_layer_bytes: int
    complete_q8_per_layer_bytes: int
    complete_six_bit_residual_all_layers_bytes: int
    complete_q8_all_layers_bytes: int
    coefficient_only_six_bit_per_layer_bytes: int
    stream_header_six_bit_per_layer_bytes: int


def traffic_baselines(
    geometry: DownGeometry = DownGeometry(), residual_format: ResidualFormat = ResidualFormat()
) -> TrafficBaselines:
    """Derive authenticated geometry baselines without nominal rounding."""

    weights = geometry.selected_coefficients_per_layer
    scale_bytes = (
        geometry.selected_experts
        * geometry.output_rows
        * geometry.blocks_per_row
        * residual_format.resident_scale_bytes_per_q8_block
    )
    per_stream_headers = geometry.selected_experts * residual_format.expert_stream_header_bytes
    p2_payload = packed_bytes(weights, 2)
    six_payload = packed_bytes(weights, 6)
    q8 = (
        geometry.selected_experts
        * geometry.output_rows
        * geometry.blocks_per_row
        * Q8_0_BYTES_PER_BLOCK
    )
    six_monolithic = six_payload + per_stream_headers
    return TrafficBaselines(
        q2_resident_per_layer_bytes=p2_payload + scale_bytes + per_stream_headers,
        complete_six_bit_residual_per_layer_bytes=six_monolithic,
        split_three_band_residual_per_layer_bytes=six_payload + 3 * per_stream_headers,
        complete_q8_per_layer_bytes=q8,
        complete_six_bit_residual_all_layers_bytes=geometry.layers * six_monolithic,
        complete_q8_all_layers_bytes=geometry.layers * q8,
        coefficient_only_six_bit_per_layer_bytes=six_payload,
        stream_header_six_bit_per_layer_bytes=per_stream_headers,
    )


def q8_row_bytes(geometry: DownGeometry = DownGeometry()) -> int:
    return geometry.blocks_per_row * Q8_0_BYTES_PER_BLOCK


def residual_row_payload_bytes(
    bits: int, geometry: DownGeometry = DownGeometry()
) -> int:
    """Packed payload for one expert row, excluding resident scales."""

    if bits not in {2, 4, 6}:
        raise ValueError("residual payload bits must be 2, 4, or 6")
    return packed_bytes(geometry.input_columns, bits)


def incremental_stage_row_bytes(
    stage: str, geometry: DownGeometry = DownGeometry()
) -> int:
    """Bytes newly fetched at D4, D6, or Q8 in the nested cascade."""

    if stage not in {"D4", "D6", "Q8"}:
        raise ValueError("incremental stage must be D4, D6, or Q8")
    return packed_bytes(geometry.input_columns, 2)


@dataclass(frozen=True)
class NormMetadataAccounting:
    block_width: int
    block_count: int
    encoding: str
    encoded_bytes_per_norm: int
    residual_row_norm_entries: int
    activation_norm_entries: int
    header_bytes: int
    logical_runtime_bytes: int
    page_padded_runtime_bytes: int
    static_all_expert_bytes: int


def norm_metadata_accounting(
    block_width: int,
    encoding: str,
    geometry: DownGeometry = DownGeometry(),
    *,
    header_bytes: int = 64,
) -> NormMetadataAccounting:
    """Account row norms plus per-token activation norms for selected experts."""

    _integer("block_width", block_width, minimum=1)
    _integer("header_bytes", header_bytes)
    if geometry.input_columns % block_width:
        raise ValueError("block_width must divide the 512-column DOWN row")
    try:
        bytes_per_norm = NORM_ENCODING_BYTES[encoding]
    except KeyError as exc:
        raise ValueError(f"unknown norm encoding {encoding!r}") from exc
    blocks = geometry.input_columns // block_width
    row_entries = geometry.selected_experts * geometry.output_rows * blocks
    activation_entries = geometry.selected_experts * blocks
    logical = header_bytes + (row_entries + activation_entries) * bytes_per_norm
    static_entries = (
        geometry.layers
        * geometry.routed_experts_per_layer
        * geometry.output_rows
        * blocks
    )
    return NormMetadataAccounting(
        block_width=block_width,
        block_count=blocks,
        encoding=encoding,
        encoded_bytes_per_norm=bytes_per_norm,
        residual_row_norm_entries=row_entries,
        activation_norm_entries=activation_entries,
        header_bytes=header_bytes,
        logical_runtime_bytes=logical,
        page_padded_runtime_bytes=align_up(logical, PAGE_BYTES),
        static_all_expert_bytes=static_entries * bytes_per_norm,
    )


@dataclass(frozen=True)
class StaticDownStorage:
    q8_down_bytes: int
    q2_resident_bytes: int
    residual_six_bit_monolithic_bytes: int
    residual_three_split_bands_bytes: int
    one_two_bit_band_bytes: int
    resident_scale_bytes: int
    resident_prefix_payload_bytes: int


def static_down_storage(
    geometry: DownGeometry = DownGeometry(), residual_format: ResidualFormat = ResidualFormat()
) -> StaticDownStorage:
    """Storage for all 40x256 routed-expert DOWN matrices only."""

    weights = geometry.all_down_coefficients
    blocks = weights // Q8_0_BLOCK_COEFFICIENTS
    streams = geometry.layers * geometry.routed_experts_per_layer
    headers = streams * residual_format.expert_stream_header_bytes
    scale_bytes = blocks * residual_format.resident_scale_bytes_per_q8_block
    p2 = packed_bytes(weights, 2)
    one_band = packed_bytes(weights, 2)
    six = packed_bytes(weights, 6)
    return StaticDownStorage(
        q8_down_bytes=blocks * Q8_0_BYTES_PER_BLOCK,
        q2_resident_bytes=p2 + scale_bytes + headers,
        residual_six_bit_monolithic_bytes=six + headers,
        residual_three_split_bands_bytes=six + 3 * headers,
        one_two_bit_band_bytes=one_band + headers,
        resident_scale_bytes=scale_bytes,
        resident_prefix_payload_bytes=p2,
    )


def make_stage_layout(
    stage: str,
    kind: str,
    geometry: DownGeometry = DownGeometry(),
    *,
    base_offset: int = 0,
) -> PackedRowLayout:
    """Build a concrete fixed-stride layout for a refinement stream."""

    payload = incremental_stage_row_bytes(stage, geometry)
    if kind == "row_major_by_expert":
        return PackedRowLayout(
            kind=kind,
            payload_bytes_per_expert_row=payload,
            row_count=geometry.output_rows,
            expert_count=geometry.selected_experts,
            row_alignment_bytes=128,
            expert_header_bytes=8,
            expert_alignment_bytes=EXTENT_BYTES,
            base_offset=base_offset,
        )
    if kind == "tile_major_by_expert":
        return PackedRowLayout(
            kind=kind,
            payload_bytes_per_expert_row=payload,
            row_count=geometry.output_rows,
            expert_count=geometry.selected_experts,
            row_alignment_bytes=128,
            expert_header_bytes=8,
            expert_alignment_bytes=PAGE_BYTES,
            tile_rows=32,
            tile_header_bytes=64,
            base_offset=base_offset,
        )
    if kind in {"aggregate_coordinate_bundle", "route_bundle"}:
        return PackedRowLayout(
            kind=kind,
            payload_bytes_per_expert_row=payload,
            row_count=geometry.output_rows,
            expert_count=geometry.selected_experts,
            row_alignment_bytes=128,
            expert_header_bytes=0,
            expert_alignment_bytes=128,
            bundle_header_bytes=0,
            base_offset=base_offset,
        )
    raise ValueError(f"unsupported layout {kind!r}")


@dataclass(frozen=True)
class SparseStageTraffic:
    stage: str
    ambiguous_rows_entering: int
    expert_rows_fetched: int
    coefficient_payload_bytes: int
    packed_requested_bytes: int
    unique_requested_bytes: int
    index_bytes: int
    index_page_bytes: int
    index_extent_bytes: int
    dma_padded_bytes: int
    page_bytes: int
    extent_bytes: int
    distinct_pages: int
    distinct_extents: int
    useful_page_fraction: float | None
    page_read_amplification: float | None


def sparse_stage_traffic(
    stage: str,
    rows: Iterable[int],
    layout: PackedRowLayout,
    *,
    index_bytes_per_coordinate: int = 4,
    dma_alignment_bytes: int = 128,
) -> SparseStageTraffic:
    """Account one stage; matrix arithmetic remains a GPU responsibility."""

    if stage not in {"D4", "D6", "Q8"}:
        raise ValueError("sparse refinement stage must be D4, D6, or Q8")
    _integer("index_bytes_per_coordinate", index_bytes_per_coordinate)
    _integer("dma_alignment_bytes", dma_alignment_bytes, minimum=1)
    selected = normalized_rows(rows, row_count=layout.row_count)
    ranges = layout.ranges_for_rows(selected)
    coverage: Coverage = physical_coverage(ranges)
    index_bytes = len(selected) * index_bytes_per_coordinate
    # The v1 layout uses a host-staged uint32 coordinate descriptor for each
    # sparse row.  It is not part of the immutable coefficient file ranges,
    # but it still occupies physical staging pages/extents and travels with the
    # DMA request.  Account it separately so physical totals cannot silently
    # omit indexes that are present in logical/DMA totals.
    index_page_bytes = align_up(index_bytes, PAGE_BYTES) if index_bytes else 0
    index_extent_bytes = align_up(index_bytes, EXTENT_BYTES) if index_bytes else 0
    requested_plus_index = coverage.requested_bytes + index_bytes
    return SparseStageTraffic(
        stage=stage,
        ambiguous_rows_entering=len(selected),
        expert_rows_fetched=len(selected) * layout.expert_count,
        coefficient_payload_bytes=coverage.useful_bytes,
        packed_requested_bytes=coverage.requested_bytes,
        unique_requested_bytes=coverage.unique_requested_bytes,
        index_bytes=index_bytes,
        index_page_bytes=index_page_bytes,
        index_extent_bytes=index_extent_bytes,
        dma_padded_bytes=align_up(requested_plus_index, dma_alignment_bytes),
        page_bytes=coverage.page_bytes + index_page_bytes,
        extent_bytes=coverage.extent_bytes + index_extent_bytes,
        distinct_pages=coverage.distinct_pages,
        distinct_extents=coverage.distinct_extents,
        useful_page_fraction=coverage.useful_page_fraction,
        page_read_amplification=coverage.page_read_amplification,
    )


def _require_subset(child: tuple[int, ...], parent: tuple[int, ...], label: str) -> None:
    if not set(child).issubset(parent):
        raise ValueError(f"ambiguity set grows at {label}")


@dataclass(frozen=True)
class CascadeTraffic:
    metadata_logical_bytes: int
    metadata_page_bytes: int
    d4: SparseStageTraffic
    d6: SparseStageTraffic
    q8: SparseStageTraffic
    logical_total_bytes: int
    dma_total_bytes: int
    page_total_bytes: int
    extent_total_bytes: int
    ratio_to_complete_six_bit: float
    ratio_to_complete_q8: float


def cascade_traffic(
    r0_ambiguous_rows: Iterable[int],
    d4_ambiguous_rows: Iterable[int],
    d6_ambiguous_rows: Iterable[int],
    *,
    metadata_logical_bytes: int,
    layout_kind: str = "aggregate_coordinate_bundle",
    geometry: DownGeometry = DownGeometry(),
) -> CascadeTraffic:
    """Account nested D4 -> D6 -> final Q8-band repair traffic.

    Rows entering D4 are the R0 survivors; rows entering D6 are D4 survivors;
    rows entering Q8 are D6 survivors.  The final stage fetches the remaining
    two-bit band because P2/scales are resident and D4/D6 bands are already on
    device for those rows.  A standalone-Q8 comparison is reported separately
    by :func:`traffic_baselines`.
    """

    _integer("metadata_logical_bytes", metadata_logical_bytes)
    r0 = normalized_rows(r0_ambiguous_rows, row_count=geometry.output_rows)
    d4_rows = normalized_rows(d4_ambiguous_rows, row_count=geometry.output_rows)
    d6_rows = normalized_rows(d6_ambiguous_rows, row_count=geometry.output_rows)
    _require_subset(d4_rows, r0, "D4")
    _require_subset(d6_rows, d4_rows, "D6")
    d4 = sparse_stage_traffic("D4", r0, make_stage_layout("D4", layout_kind, geometry))
    d6 = sparse_stage_traffic("D6", d4_rows, make_stage_layout("D6", layout_kind, geometry))
    q8 = sparse_stage_traffic("Q8", d6_rows, make_stage_layout("Q8", layout_kind, geometry))
    stages = (d4, d6, q8)
    logical = metadata_logical_bytes + sum(
        item.packed_requested_bytes + item.index_bytes for item in stages
    )
    dma = align_up(metadata_logical_bytes, 128) + sum(item.dma_padded_bytes for item in stages)
    page_total = align_up(metadata_logical_bytes, PAGE_BYTES) + sum(item.page_bytes for item in stages)
    extent_total = align_up(metadata_logical_bytes, EXTENT_BYTES) + sum(item.extent_bytes for item in stages)
    baseline = traffic_baselines(geometry)
    return CascadeTraffic(
        metadata_logical_bytes=metadata_logical_bytes,
        metadata_page_bytes=align_up(metadata_logical_bytes, PAGE_BYTES),
        d4=d4,
        d6=d6,
        q8=q8,
        logical_total_bytes=logical,
        dma_total_bytes=dma,
        page_total_bytes=page_total,
        extent_total_bytes=extent_total,
        ratio_to_complete_six_bit=logical / baseline.complete_six_bit_residual_per_layer_bytes,
        ratio_to_complete_q8=logical / baseline.complete_q8_per_layer_bytes,
    )


def baseline_manifest() -> dict[str, object]:
    """Machine-readable derivation suitable for provenance/reporting."""

    geometry = DownGeometry()
    baselines = traffic_baselines(geometry)
    storage = static_down_storage(geometry)
    return {
        "schema": "rankbounds-down-traffic-baseline-v1",
        "status": "derived_from_authenticated_geometry_not_runtime_measurement",
        "q8_0": {
            "coefficients_per_block": Q8_0_BLOCK_COEFFICIENTS,
            "code_bytes_per_block": Q8_0_CODE_BYTES_PER_BLOCK,
            "scale_bytes_per_block": Q8_0_SCALE_BYTES_PER_BLOCK,
            "total_bytes_per_block": Q8_0_BYTES_PER_BLOCK,
        },
        "geometry": geometry.__dict__,
        "per_layer": baselines.__dict__,
        "all_down_static": storage.__dict__,
        "nested_row_bytes_per_expert": {
            "D4_incremental": incremental_stage_row_bytes("D4", geometry),
            "D6_incremental": incremental_stage_row_bytes("D6", geometry),
            "Q8_incremental_final_band": incremental_stage_row_bytes("Q8", geometry),
            "complete_six_bit_residual": residual_row_payload_bytes(6, geometry),
            "standalone_q8_0": q8_row_bytes(geometry),
        },
    }

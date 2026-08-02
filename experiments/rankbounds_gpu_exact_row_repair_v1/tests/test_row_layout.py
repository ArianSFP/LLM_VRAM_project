from __future__ import annotations

import pytest

from src.row_layout import (
    PackedRowLayout,
    TransferRange,
    align_up,
    coalesce_ranges,
    contiguous_runs,
    physical_coverage,
    summarize_ambiguity_layout,
    tile_occupancy,
)


def test_align_and_contiguous_runs_are_deterministic() -> None:
    assert align_up(129, 128) == 256
    runs = contiguous_runs([8, 2, 3, 3, 4, 10])
    assert [(item.start, item.stop, item.length) for item in runs] == [
        (2, 5, 3),
        (8, 9, 1),
        (10, 11, 1),
    ]


def test_tile_occupancy_charges_only_touched_tile_capacity() -> None:
    result = tile_occupancy([0, 1, 32], tile_rows=32, row_count=64)
    assert result.total_tiles == 2
    assert result.occupied_tiles == 2
    assert result.selected_rows == 3
    assert result.occupied_capacity_rows == 64
    assert result.mean_occupied_tile_fraction == pytest.approx(3 / 64)
    assert result.p95_occupied_tile_fraction == pytest.approx(2 / 32)


def test_physical_coverage_separates_useful_page_and_extent_bytes() -> None:
    ranges = (
        TransferRange(0, 128, 128, "a"),
        TransferRange(4096, 128, 128, "b"),
    )
    result = physical_coverage(ranges)
    assert result.useful_bytes == 256
    assert result.requested_bytes == 256
    assert result.distinct_pages == 2
    assert result.page_bytes == 8192
    assert result.distinct_extents == 1
    assert result.extent_bytes == 65536
    assert result.page_read_amplification == 32
    assert result.extent_read_amplification == 256


def test_coalesce_counts_gaps_as_transfer_overhead() -> None:
    merged = coalesce_ranges(
        [TransferRange(0, 128, 128), TransferRange(256, 128, 128)],
        maximum_gap_bytes=128,
    )
    assert len(merged) == 1
    assert merged[0].length == 384
    assert merged[0].useful_bytes == 256


def test_aggregate_bundle_places_all_eight_expert_rows_together() -> None:
    layout = PackedRowLayout(
        kind="aggregate_coordinate_bundle",
        payload_bytes_per_expert_row=128,
        expert_count=8,
        row_alignment_bytes=128,
        expert_header_bytes=0,
        expert_alignment_bytes=128,
    )
    ranges = layout.ranges_for_rows([0])
    assert len(ranges) == 8
    assert sum(item.useful_bytes for item in ranges) == 1024
    assert len(coalesce_ranges(ranges)) == 1
    summary = summarize_ambiguity_layout([0], layout)
    assert summary.coverage.distinct_pages == 1
    assert summary.coverage.page_read_amplification == 4


def test_row_major_one_coordinate_touches_eight_distant_pages() -> None:
    layout = PackedRowLayout(
        kind="row_major_by_expert",
        payload_bytes_per_expert_row=128,
        expert_count=8,
        row_alignment_bytes=128,
        expert_header_bytes=8,
        expert_alignment_bytes=65536,
    )
    summary = summarize_ambiguity_layout([0], layout)
    assert summary.coverage.useful_bytes == 8 * 128
    assert summary.coverage.distinct_pages == 8
    assert summary.coverage.page_read_amplification == 32


def test_invalid_rows_and_layouts_fail_closed() -> None:
    with pytest.raises(ValueError):
        contiguous_runs([-1])
    with pytest.raises(ValueError):
        PackedRowLayout(kind="unknown", payload_bytes_per_expert_row=128)  # type: ignore[arg-type]


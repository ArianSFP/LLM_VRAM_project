"""Concrete sparse-row packing and physical-transfer accounting.

This module deliberately separates three byte counts:

* ``useful_bytes``: coefficient payload requested by the repair algorithm;
* ``transfer_bytes``: record/header/alignment bytes in the packed database;
* page/extent bytes: unique 4-KiB pages or 64-KiB extents touched.

It performs no matrix arithmetic and is suitable for both offline accounting
and the intended host-side page/cache manager.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable, Literal, Sequence


PAGE_BYTES = 4 * 1024
EXTENT_BYTES = 64 * 1024
LayoutKind = Literal[
    "row_major_by_expert",
    "tile_major_by_expert",
    "aggregate_coordinate_bundle",
    "route_bundle",
]


def _integer(name: str, value: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def align_up(value: int, alignment: int) -> int:
    """Return ``value`` rounded up to a positive byte alignment."""

    _integer("value", value)
    _integer("alignment", alignment, minimum=1)
    return ((value + alignment - 1) // alignment) * alignment


def normalized_rows(rows: Iterable[int], *, row_count: int = 2048) -> tuple[int, ...]:
    """Validate, sort, and deduplicate output-coordinate indexes."""

    _integer("row_count", row_count, minimum=1)
    result: set[int] = set()
    for row in rows:
        _integer("row", row)
        if row >= row_count:
            raise ValueError(f"row {row} is outside [0, {row_count})")
        result.add(row)
    return tuple(sorted(result))


@dataclass(frozen=True)
class RowRun:
    start: int
    stop: int

    @property
    def length(self) -> int:
        return self.stop - self.start


def contiguous_runs(rows: Iterable[int], *, row_count: int = 2048) -> tuple[RowRun, ...]:
    """Return half-open contiguous runs for an ambiguity set."""

    ordered = normalized_rows(rows, row_count=row_count)
    if not ordered:
        return ()
    runs: list[RowRun] = []
    start = previous = ordered[0]
    for row in ordered[1:]:
        if row != previous + 1:
            runs.append(RowRun(start, previous + 1))
            start = row
        previous = row
    runs.append(RowRun(start, previous + 1))
    return tuple(runs)


def _nearest_rank(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, ceil(probability * len(ordered)) - 1)
    return float(ordered[index])


@dataclass(frozen=True)
class TileOccupancy:
    tile_rows: int
    total_tiles: int
    occupied_tiles: int
    selected_rows: int
    occupied_capacity_rows: int
    mean_occupied_tile_fraction: float | None
    p95_occupied_tile_fraction: float | None
    global_capacity_fraction: float


def tile_occupancy(
    rows: Iterable[int], *, tile_rows: int, row_count: int = 2048
) -> TileOccupancy:
    """Summarize occupancy without pretending unselected tiles were fetched."""

    ordered = normalized_rows(rows, row_count=row_count)
    _integer("tile_rows", tile_rows, minimum=1)
    total_tiles = ceil(row_count / tile_rows)
    counts: dict[int, int] = {}
    for row in ordered:
        tile = row // tile_rows
        counts[tile] = counts.get(tile, 0) + 1
    fractions: list[float] = []
    capacity = 0
    for tile, count in counts.items():
        tile_capacity = min(tile_rows, row_count - tile * tile_rows)
        capacity += tile_capacity
        fractions.append(count / tile_capacity)
    return TileOccupancy(
        tile_rows=tile_rows,
        total_tiles=total_tiles,
        occupied_tiles=len(counts),
        selected_rows=len(ordered),
        occupied_capacity_rows=capacity,
        mean_occupied_tile_fraction=(sum(fractions) / len(fractions) if fractions else None),
        p95_occupied_tile_fraction=_nearest_rank(fractions, 0.95),
        global_capacity_fraction=len(ordered) / row_count,
    )


@dataclass(frozen=True)
class TransferRange:
    """One byte range requested from a packed database."""

    offset: int
    length: int
    useful_bytes: int
    label: str = ""

    def __post_init__(self) -> None:
        _integer("offset", self.offset)
        _integer("length", self.length, minimum=1)
        _integer("useful_bytes", self.useful_bytes)
        if self.useful_bytes > self.length:
            raise ValueError("useful_bytes cannot exceed transfer length")

    @property
    def end(self) -> int:
        return self.offset + self.length


def coalesce_ranges(
    ranges: Iterable[TransferRange], *, maximum_gap_bytes: int = 0
) -> tuple[TransferRange, ...]:
    """Coalesce overlapping/nearby DMA ranges and charge any intervening gap."""

    _integer("maximum_gap_bytes", maximum_gap_bytes)
    ordered = sorted(ranges, key=lambda item: (item.offset, item.end))
    if not ordered:
        return ()
    merged: list[TransferRange] = []
    start = ordered[0].offset
    end = ordered[0].end
    useful = ordered[0].useful_bytes
    labels = [ordered[0].label]
    for item in ordered[1:]:
        if item.offset <= end + maximum_gap_bytes:
            end = max(end, item.end)
            useful += item.useful_bytes
            labels.append(item.label)
        else:
            merged.append(TransferRange(start, end - start, min(useful, end - start), "+".join(labels)))
            start, end, useful, labels = item.offset, item.end, item.useful_bytes, [item.label]
    merged.append(TransferRange(start, end - start, min(useful, end - start), "+".join(labels)))
    return tuple(merged)


def _covered_units(ranges: Sequence[TransferRange], unit_bytes: int) -> frozenset[int]:
    _integer("unit_bytes", unit_bytes, minimum=1)
    units: set[int] = set()
    for item in ranges:
        first = item.offset // unit_bytes
        last = (item.end - 1) // unit_bytes
        units.update(range(first, last + 1))
    return frozenset(units)


def _union_bytes(ranges: Sequence[TransferRange]) -> int:
    if not ranges:
        return 0
    spans = sorted((item.offset, item.end) for item in ranges)
    total = 0
    start, end = spans[0]
    for next_start, next_end in spans[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


@dataclass(frozen=True)
class Coverage:
    range_count: int
    useful_bytes: int
    requested_bytes: int
    unique_requested_bytes: int
    distinct_pages: int
    page_bytes: int
    distinct_extents: int
    extent_bytes: int
    useful_page_fraction: float | None
    page_read_amplification: float | None
    useful_extent_fraction: float | None
    extent_read_amplification: float | None


def physical_coverage(
    ranges: Iterable[TransferRange],
    *,
    page_bytes: int = PAGE_BYTES,
    extent_bytes: int = EXTENT_BYTES,
) -> Coverage:
    """Count unique pages/extents touched by byte ranges."""

    items = tuple(ranges)
    pages = _covered_units(items, page_bytes)
    extents = _covered_units(items, extent_bytes)
    useful = sum(item.useful_bytes for item in items)
    requested = sum(item.length for item in items)
    page_total = len(pages) * page_bytes
    extent_total = len(extents) * extent_bytes
    return Coverage(
        range_count=len(items),
        useful_bytes=useful,
        requested_bytes=requested,
        unique_requested_bytes=_union_bytes(items),
        distinct_pages=len(pages),
        page_bytes=page_total,
        distinct_extents=len(extents),
        extent_bytes=extent_total,
        useful_page_fraction=(useful / page_total if page_total else None),
        page_read_amplification=(page_total / useful if useful else None),
        useful_extent_fraction=(useful / extent_total if extent_total else None),
        extent_read_amplification=(extent_total / useful if useful else None),
    )


@dataclass(frozen=True)
class PackedRowLayout:
    """Deterministic offsets for one refinement stream.

    ``payload_bytes_per_expert_row`` is 128 for one two-bit band and 384 for
    the complete six-bit residual of a 512-coefficient row.
    """

    kind: LayoutKind
    payload_bytes_per_expert_row: int
    row_count: int = 2048
    expert_count: int = 8
    row_header_bytes: int = 0
    row_alignment_bytes: int = 1
    expert_header_bytes: int = 8
    expert_alignment_bytes: int = 1
    bundle_header_bytes: int = 0
    tile_rows: int = 32
    tile_header_bytes: int = 0
    base_offset: int = 0

    def __post_init__(self) -> None:
        if self.kind not in {
            "row_major_by_expert",
            "tile_major_by_expert",
            "aggregate_coordinate_bundle",
            "route_bundle",
        }:
            raise ValueError(f"unsupported layout kind {self.kind!r}")
        for name in (
            "payload_bytes_per_expert_row",
            "row_count",
            "expert_count",
            "row_alignment_bytes",
            "expert_alignment_bytes",
            "tile_rows",
        ):
            _integer(name, getattr(self, name), minimum=1)
        for name in (
            "row_header_bytes",
            "expert_header_bytes",
            "bundle_header_bytes",
            "tile_header_bytes",
            "base_offset",
        ):
            _integer(name, getattr(self, name))

    @property
    def record_stride(self) -> int:
        return align_up(
            self.row_header_bytes + self.payload_bytes_per_expert_row,
            self.row_alignment_bytes,
        )

    @property
    def expert_section_stride(self) -> int:
        if self.kind == "tile_major_by_expert":
            tile_stride = align_up(
                self.tile_header_bytes + self.tile_rows * self.record_stride,
                self.expert_alignment_bytes,
            )
            body = ceil(self.row_count / self.tile_rows) * tile_stride
        else:
            body = self.row_count * self.record_stride
        return align_up(self.expert_header_bytes + body, self.expert_alignment_bytes)

    @property
    def bundle_stride(self) -> int:
        return align_up(
            self.bundle_header_bytes + self.expert_count * self.record_stride,
            self.expert_alignment_bytes,
        )

    def _experts(self, experts: Iterable[int] | None) -> tuple[int, ...]:
        values = tuple(range(self.expert_count)) if experts is None else tuple(sorted(set(experts)))
        for expert in values:
            _integer("expert", expert)
            if expert >= self.expert_count:
                raise ValueError(f"expert {expert} is outside [0, {self.expert_count})")
        return values

    def ranges_for_rows(
        self,
        rows: Iterable[int],
        *,
        experts: Iterable[int] | None = None,
        include_headers: bool = True,
    ) -> tuple[TransferRange, ...]:
        """Return record ranges for selected aggregate output coordinates."""

        selected_rows = normalized_rows(rows, row_count=self.row_count)
        selected_experts = self._experts(experts)
        if not selected_rows or not selected_experts:
            return ()
        result: list[TransferRange] = []
        if self.kind in {"row_major_by_expert", "tile_major_by_expert"}:
            for expert in selected_experts:
                expert_base = self.base_offset + expert * self.expert_section_stride
                if include_headers and self.expert_header_bytes:
                    result.append(TransferRange(expert_base, self.expert_header_bytes, 0, f"expert-{expert}-header"))
                touched_tiles: set[int] = set()
                for row in selected_rows:
                    if self.kind == "tile_major_by_expert":
                        tile = row // self.tile_rows
                        local = row % self.tile_rows
                        tile_stride = align_up(
                            self.tile_header_bytes + self.tile_rows * self.record_stride,
                            self.expert_alignment_bytes,
                        )
                        offset = (
                            expert_base
                            + self.expert_header_bytes
                            + tile * tile_stride
                            + self.tile_header_bytes
                            + local * self.record_stride
                        )
                        touched_tiles.add(tile)
                    else:
                        offset = expert_base + self.expert_header_bytes + row * self.record_stride
                    result.append(
                        TransferRange(
                            offset,
                            self.record_stride,
                            self.payload_bytes_per_expert_row,
                            f"expert-{expert}-row-{row}",
                        )
                    )
                if include_headers and self.kind == "tile_major_by_expert" and self.tile_header_bytes:
                    tile_stride = align_up(
                        self.tile_header_bytes + self.tile_rows * self.record_stride,
                        self.expert_alignment_bytes,
                    )
                    for tile in touched_tiles:
                        result.append(
                            TransferRange(
                                expert_base + self.expert_header_bytes + tile * tile_stride,
                                self.tile_header_bytes,
                                0,
                                f"expert-{expert}-tile-{tile}-header",
                            )
                        )
        else:
            for row in selected_rows:
                bundle_base = self.base_offset + row * self.bundle_stride
                if include_headers and self.bundle_header_bytes:
                    result.append(TransferRange(bundle_base, self.bundle_header_bytes, 0, f"row-{row}-bundle-header"))
                for expert in selected_experts:
                    result.append(
                        TransferRange(
                            bundle_base + self.bundle_header_bytes + expert * self.record_stride,
                            self.record_stride,
                            self.payload_bytes_per_expert_row,
                            f"row-{row}-expert-{expert}",
                        )
                    )
        return tuple(sorted(result, key=lambda item: (item.offset, item.end, item.label)))


@dataclass(frozen=True)
class SpatialSummary:
    selected_rows: int
    contiguous_row_runs: int
    mean_run_length: float | None
    p95_run_length: float | None
    dma_runs: int
    coverage: Coverage
    occupancy_32: TileOccupancy
    occupancy_64: TileOccupancy
    occupancy_128: TileOccupancy


def summarize_ambiguity_layout(
    rows: Iterable[int], layout: PackedRowLayout
) -> SpatialSummary:
    """Compute the required run, tile, page, and extent statistics."""

    ordered = normalized_rows(rows, row_count=layout.row_count)
    runs = contiguous_runs(ordered, row_count=layout.row_count)
    lengths = [float(item.length) for item in runs]
    ranges = layout.ranges_for_rows(ordered)
    dma = coalesce_ranges(ranges)
    return SpatialSummary(
        selected_rows=len(ordered),
        contiguous_row_runs=len(runs),
        mean_run_length=(sum(lengths) / len(lengths) if lengths else None),
        p95_run_length=_nearest_rank(lengths, 0.95),
        dma_runs=len(dma),
        coverage=physical_coverage(ranges),
        occupancy_32=tile_occupancy(ordered, tile_rows=32, row_count=layout.row_count),
        occupancy_64=tile_occupancy(ordered, tile_rows=64, row_count=layout.row_count),
        occupancy_128=tile_occupancy(ordered, tile_rows=128, row_count=layout.row_count),
    )


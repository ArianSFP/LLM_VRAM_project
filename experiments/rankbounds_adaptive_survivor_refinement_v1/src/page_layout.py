"""Exact byte/page accounting for proof-database layout projections.

The simulator never charges one page per scalar.  It maps every requested byte
range into an explicit file/page namespace, unions the touched page numbers,
and reports both useful logical bytes and physical read amplification.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Iterable, Mapping, Sequence

import numpy as np


PAGE_4K = 4096
EXTENT_64K = 65536


class LayoutError(ValueError):
    pass


@dataclass(frozen=True)
class LayoutResult:
    layout: str
    logical_bytes: int
    pages_4k: int
    extents_64k: int
    physical_page_bytes: int
    physical_extent_bytes: int
    useful_byte_fraction_4k: float
    read_amplification_4k: float
    static_bytes: int
    requested_records: int
    assumptions: str


def _positive_integer(value: int, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or int(value) != value:
        raise LayoutError(f"{name} must be an integer")
    value = int(value)
    if value < 0 or (value == 0 and not allow_zero):
        raise LayoutError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return value


def _pages_for_range(offset: int, length: int, unit: int) -> range:
    if length == 0:
        return range(0)
    first = offset // unit
    last = (offset + length - 1) // unit
    return range(first, last + 1)


def simulate_named_ranges(
    ranges: Iterable[tuple[str, int, int]],
    *,
    logical_bytes: int | None = None,
    static_bytes: int = 0,
    layout: str = "named_ranges",
    requested_records: int = 0,
    assumptions: str = "explicit byte ranges",
) -> LayoutResult:
    """Union exact requested pages; separate names denote separate files."""

    page_set: set[tuple[str, int]] = set()
    extent_set: set[tuple[str, int]] = set()
    summed = 0
    for namespace, offset_raw, length_raw in ranges:
        if not namespace:
            raise LayoutError("range namespace must be nonempty")
        offset = _positive_integer(offset_raw, "offset", allow_zero=True)
        length = _positive_integer(length_raw, "length", allow_zero=True)
        summed += length
        page_set.update((namespace, page) for page in _pages_for_range(offset, length, PAGE_4K))
        extent_set.update((namespace, page) for page in _pages_for_range(offset, length, EXTENT_64K))
    useful = summed if logical_bytes is None else _positive_integer(
        logical_bytes, "logical_bytes", allow_zero=True
    )
    page_bytes = len(page_set) * PAGE_4K
    extent_bytes = len(extent_set) * EXTENT_64K
    fraction = 1.0 if page_bytes == 0 and useful == 0 else useful / page_bytes
    amplification = 1.0 if useful == 0 and page_bytes == 0 else page_bytes / max(useful, 1)
    return LayoutResult(
        layout=layout,
        logical_bytes=useful,
        pages_4k=len(page_set),
        extents_64k=len(extent_set),
        physical_page_bytes=page_bytes,
        physical_extent_bytes=extent_bytes,
        useful_byte_fraction_4k=float(fraction),
        read_amplification_4k=float(amplification),
        static_bytes=_positive_integer(static_bytes, "static_bytes", allow_zero=True),
        requested_records=_positive_integer(
            requested_records, "requested_records", allow_zero=True
        ),
        assumptions=assumptions,
    )


def simulate_expert_major_coarse(
    *,
    vocabulary_rows: int,
    selected_experts: int = 8,
    blocks_per_expert: int = 1,
    bytes_per_value: int = 2,
    stream_header_bytes: int = 64,
    stream_checksum_bytes: int = 32,
    scale_bytes_per_stream: int = 0,
) -> LayoutResult:
    """Cache-cold reads of contiguous candidate/expert norm streams."""

    rows = _positive_integer(vocabulary_rows, "vocabulary_rows")
    experts = _positive_integer(selected_experts, "selected_experts")
    blocks = _positive_integer(blocks_per_expert, "blocks_per_expert")
    value_bytes = _positive_integer(bytes_per_value, "bytes_per_value")
    overhead = sum(
        _positive_integer(value, name, allow_zero=True)
        for value, name in (
            (stream_header_bytes, "stream_header_bytes"),
            (stream_checksum_bytes, "stream_checksum_bytes"),
            (scale_bytes_per_stream, "scale_bytes_per_stream"),
        )
    )
    payload = rows * blocks * value_bytes
    ranges: list[tuple[str, int, int]] = []
    for expert in range(experts):
        name = f"expert_{expert:03d}"
        ranges.append((name, 0, overhead + payload))
    logical = experts * (overhead + payload)
    return simulate_named_ranges(
        ranges,
        logical_bytes=logical,
        static_bytes=logical,
        layout="expert_major_streams",
        requested_records=rows * experts,
        assumptions="each selected expert stream is contiguous and independently page aligned",
    )


def simulate_route_bundle_coarse(
    *,
    vocabulary_rows: int,
    selected_experts: int = 8,
    blocks_per_expert: int = 1,
    bytes_per_value: int = 2,
    bundle_header_bytes: int = 128,
    bundle_checksum_bytes: int = 32,
    scale_bytes: int = 0,
) -> LayoutResult:
    """Route-specific projection with selected-expert values interleaved by row."""

    rows = _positive_integer(vocabulary_rows, "vocabulary_rows")
    experts = _positive_integer(selected_experts, "selected_experts")
    blocks = _positive_integer(blocks_per_expert, "blocks_per_expert")
    value_bytes = _positive_integer(bytes_per_value, "bytes_per_value")
    overhead = sum(
        _positive_integer(value, name, allow_zero=True)
        for value, name in (
            (bundle_header_bytes, "bundle_header_bytes"),
            (bundle_checksum_bytes, "bundle_checksum_bytes"),
            (scale_bytes, "scale_bytes"),
        )
    )
    payload = rows * experts * blocks * value_bytes
    logical = overhead + payload
    return simulate_named_ranges(
        [("route_bundle", 0, logical)],
        logical_bytes=logical,
        static_bytes=logical,
        layout="interleaved_selected_expert_emulation",
        requested_records=rows,
        assumptions=(
            "one route-specific packed stream; static size is per candidate/route and is a projection"
        ),
    )


def _validated_ids(competitor_ids: Sequence[int], vocabulary_rows: int) -> tuple[int, ...]:
    rows = _positive_integer(vocabulary_rows, "vocabulary_rows")
    ids = tuple(int(value) for value in competitor_ids)
    if len(set(ids)) != len(ids):
        raise LayoutError("competitor IDs must be unique")
    if any(value < 0 or value >= rows for value in ids):
        raise LayoutError("competitor ID outside vocabulary")
    return tuple(sorted(ids))


def simulate_expert_major_survivors(
    competitor_ids: Sequence[int],
    *,
    vocabulary_rows: int,
    selected_experts: int = 8,
    record_bytes: int,
    stream_header_bytes: int = 64,
) -> LayoutResult:
    """Random survivor rows in separate selected-expert files."""

    ids = _validated_ids(competitor_ids, vocabulary_rows)
    experts = _positive_integer(selected_experts, "selected_experts")
    size = _positive_integer(record_bytes, "record_bytes")
    header = _positive_integer(stream_header_bytes, "stream_header_bytes", allow_zero=True)
    ranges = [
        (f"expert_{expert:03d}", header + competitor * size, size)
        for expert in range(experts)
        for competitor in ids
    ]
    logical = len(ids) * experts * size
    static = experts * (header + vocabulary_rows * size)
    return simulate_named_ranges(
        ranges,
        logical_bytes=logical,
        static_bytes=static,
        layout="expert_major_random_rows",
        requested_records=len(ids) * experts,
        assumptions="one dense vocabulary-indexed file per selected expert",
    )


def simulate_competitor_bundle_survivors(
    competitor_ids: Sequence[int],
    *,
    vocabulary_rows: int,
    selected_expert_ids: Sequence[int],
    total_experts: int = 256,
    record_bytes: int,
    file_header_bytes: int = 128,
) -> LayoutResult:
    """Candidate/competitor bundles containing records for all experts."""

    ids = _validated_ids(competitor_ids, vocabulary_rows)
    total = _positive_integer(total_experts, "total_experts")
    selected = tuple(int(value) for value in selected_expert_ids)
    if len(set(selected)) != len(selected) or any(value < 0 or value >= total for value in selected):
        raise LayoutError("selected expert IDs invalid")
    size = _positive_integer(record_bytes, "record_bytes")
    header = _positive_integer(file_header_bytes, "file_header_bytes", allow_zero=True)
    bundle_bytes = total * size
    ranges = [
        (
            "candidate_competitor_bundles",
            header + competitor * bundle_bytes + expert * size,
            size,
        )
        for competitor in ids
        for expert in selected
    ]
    logical = len(ids) * len(selected) * size
    static = header + vocabulary_rows * bundle_bytes
    return simulate_named_ranges(
        ranges,
        logical_bytes=logical,
        static_bytes=static,
        layout="competitor_bundle_all_experts",
        requested_records=len(ids) * len(selected),
        assumptions="one candidate file; each competitor bundle contains all routed experts",
    )


def simulate_route_bundle_survivors(
    competitor_ids: Sequence[int],
    *,
    vocabulary_rows: int,
    selected_experts: int = 8,
    record_bytes: int,
    file_header_bytes: int = 128,
) -> LayoutResult:
    """Candidate/route/competitor bundles containing exactly selected experts."""

    ids = _validated_ids(competitor_ids, vocabulary_rows)
    experts = _positive_integer(selected_experts, "selected_experts")
    size = _positive_integer(record_bytes, "record_bytes")
    header = _positive_integer(file_header_bytes, "file_header_bytes", allow_zero=True)
    bundle_bytes = experts * size
    ranges = [
        ("route_bundle", header + competitor * bundle_bytes, bundle_bytes)
        for competitor in ids
    ]
    logical = len(ids) * bundle_bytes
    static = header + vocabulary_rows * bundle_bytes
    return simulate_named_ranges(
        ranges,
        logical_bytes=logical,
        static_bytes=static,
        layout="route_bundle_selected_experts",
        requested_records=len(ids),
        assumptions=(
            "route-specific projection packs exactly eight expert records per competitor"
        ),
    )


def _validated_stage_ids(
    stage_competitors: Mapping[str, Sequence[int]],
    stage_record_bytes: Mapping[str, int],
    vocabulary_rows: int,
) -> dict[str, tuple[int, ...]]:
    if set(stage_competitors) != set(stage_record_bytes):
        raise LayoutError("stage competitor/record schemas differ")
    output = {
        stage: _validated_ids(stage_competitors[stage], vocabulary_rows)
        for stage in stage_record_bytes
    }
    ordered = tuple(stage_record_bytes)
    for previous, current in zip(ordered, ordered[1:]):
        if not set(output[current]).issubset(output[previous]):
            raise LayoutError("later direct-D stage is not a survivor subset")
    return output


def simulate_expert_major_cascade(
    stage_competitors: Mapping[str, Sequence[int]],
    *,
    vocabulary_rows: int,
    selected_experts: int = 8,
    stage_record_bytes: Mapping[str, int],
    stream_header_bytes: int = 64,
) -> LayoutResult:
    """Separate expert/stage streams with exact cross-stage page union."""

    ids = _validated_stage_ids(stage_competitors, stage_record_bytes, vocabulary_rows)
    experts = _positive_integer(selected_experts, "selected_experts")
    header = _positive_integer(stream_header_bytes, "stream_header_bytes", allow_zero=True)
    sizes = {
        stage: _positive_integer(size, f"{stage}_record_bytes")
        for stage, size in stage_record_bytes.items()
    }
    ranges = [
        (f"{stage}_expert_{expert:03d}", header + competitor * sizes[stage], sizes[stage])
        for stage in stage_record_bytes
        for expert in range(experts)
        for competitor in ids[stage]
    ]
    logical = sum(len(ids[stage]) * experts * sizes[stage] for stage in sizes)
    static = sum(experts * (header + vocabulary_rows * sizes[stage]) for stage in sizes)
    return simulate_named_ranges(
        ranges,
        logical_bytes=logical,
        static_bytes=static,
        layout="expert_major_random_rows_cascade",
        requested_records=sum(len(ids[stage]) * experts for stage in sizes),
        assumptions="separate dense vocabulary-indexed file for each expert and precision stage",
    )


def simulate_competitor_bundle_cascade(
    stage_competitors: Mapping[str, Sequence[int]],
    *,
    vocabulary_rows: int,
    selected_expert_ids: Sequence[int],
    total_experts: int = 256,
    stage_record_bytes: Mapping[str, int],
    file_header_bytes: int = 128,
) -> LayoutResult:
    """All precision stages contiguous per candidate/competitor/expert."""

    ids = _validated_stage_ids(stage_competitors, stage_record_bytes, vocabulary_rows)
    total = _positive_integer(total_experts, "total_experts")
    selected = tuple(int(value) for value in selected_expert_ids)
    if len(set(selected)) != len(selected) or any(value < 0 or value >= total for value in selected):
        raise LayoutError("selected expert IDs invalid")
    sizes = {
        stage: _positive_integer(size, f"{stage}_record_bytes")
        for stage, size in stage_record_bytes.items()
    }
    offsets: dict[str, int] = {}
    cursor = 0
    for stage, size in sizes.items():
        offsets[stage] = cursor
        cursor += size
    per_expert = cursor
    per_competitor = total * per_expert
    header = _positive_integer(file_header_bytes, "file_header_bytes", allow_zero=True)
    ranges = [
        (
            "candidate_competitor_precision_bundles",
            header
            + competitor * per_competitor
            + expert * per_expert
            + offsets[stage],
            sizes[stage],
        )
        for stage in sizes
        for competitor in ids[stage]
        for expert in selected
    ]
    logical = sum(len(ids[stage]) * len(selected) * sizes[stage] for stage in sizes)
    return simulate_named_ranges(
        ranges,
        logical_bytes=logical,
        static_bytes=header + vocabulary_rows * per_competitor,
        layout="competitor_bundle_all_experts_cascade",
        requested_records=sum(len(ids[stage]) * len(selected) for stage in sizes),
        assumptions="all precision stages contiguous per competitor/expert; bundle retains all 256 experts",
    )


def simulate_route_bundle_cascade(
    stage_competitors: Mapping[str, Sequence[int]],
    *,
    vocabulary_rows: int,
    selected_experts: int = 8,
    stage_record_bytes: Mapping[str, int],
    file_header_bytes: int = 128,
) -> LayoutResult:
    """All precision stages contiguous in a selected-route projection."""

    ids = _validated_stage_ids(stage_competitors, stage_record_bytes, vocabulary_rows)
    experts = _positive_integer(selected_experts, "selected_experts")
    sizes = {
        stage: _positive_integer(size, f"{stage}_record_bytes")
        for stage, size in stage_record_bytes.items()
    }
    offsets: dict[str, int] = {}
    cursor = 0
    for stage, size in sizes.items():
        offsets[stage] = cursor
        cursor += size
    per_expert = cursor
    per_competitor = experts * per_expert
    header = _positive_integer(file_header_bytes, "file_header_bytes", allow_zero=True)
    ranges = [
        (
            "route_precision_bundle",
            header
            + competitor * per_competitor
            + expert * per_expert
            + offsets[stage],
            sizes[stage],
        )
        for stage in sizes
        for competitor in ids[stage]
        for expert in range(experts)
    ]
    logical = sum(len(ids[stage]) * experts * sizes[stage] for stage in sizes)
    return simulate_named_ranges(
        ranges,
        logical_bytes=logical,
        static_bytes=header + vocabulary_rows * per_competitor,
        layout="route_bundle_selected_experts_cascade",
        requested_records=sum(len(ids[stage]) * experts for stage in sizes),
        assumptions="route-specific projection; all precision stages contiguous per selected expert",
    )


def page_round(logical_bytes: int, page_size: int = PAGE_4K) -> int:
    logical = _positive_integer(logical_bytes, "logical_bytes", allow_zero=True)
    unit = _positive_integer(page_size, "page_size")
    return math.ceil(logical / unit) * unit


def parse_competitor_ids(value: object) -> tuple[int, ...]:
    """Parse the canonical semicolon-separated survivor representation.

    Empty fields represent an empty survivor set.  Duplicate or out-of-range
    IDs are rejected rather than silently normalized.
    """

    text = str(value).strip()
    if not text:
        return ()
    try:
        values = tuple(int(part) for part in text.split(";") if part != "")
    except ValueError as exc:
        raise LayoutError("survivor_ids contains a non-integer") from exc
    if len(set(values)) != len(values):
        raise LayoutError("survivor_ids contains duplicates")
    if any(value < 0 or value >= 248_320 for value in values):
        raise LayoutError("survivor_ids contains an out-of-vocabulary ID")
    return tuple(sorted(values))


def load_survivor_sets(
    survivor_path: Path,
    routes: Mapping[tuple[str, int, int], Sequence[int]],
    *,
    starting_width: int,
) -> dict[tuple[str, int, int], tuple[int, ...]]:
    """Load either source row-major or adaptive aggregate survivor tables."""

    output: dict[tuple[str, int, int], list[int]] = {key: [] for key in routes}
    seen_aggregate: set[tuple[str, int, int]] = set()
    with survivor_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        aggregate = "survivor_ids" in fields
        row_major = "competitor" in fields
        if aggregate == row_major:
            raise LayoutError(
                "survivor table must contain exactly one of survivor_ids or competitor"
            )
        for row in reader:
            declared_width = row.get("starting_width", row.get("block_width", ""))
            if declared_width not in {"", "not_applicable"} and int(declared_width) != starting_width:
                continue
            declared_stage = row.get("D_stage", row.get("stage", "D0"))
            if declared_stage not in {"", "D0", "COARSE"}:
                continue
            key = (row["sequence"], int(row["token_position"]), int(row["candidate"]))
            if key not in output:
                raise LayoutError("survivor row has no authenticated route")
            if aggregate:
                if key in seen_aggregate:
                    raise LayoutError("duplicate aggregate survivor row")
                ids = parse_competitor_ids(row.get("survivor_ids", ""))
                declared_count = row.get("survivor_count", "")
                if declared_count not in {"", "not_applicable"} and int(declared_count) != len(ids):
                    raise LayoutError("aggregate survivor count differs from survivor_ids")
                output[key].extend(ids)
                seen_aggregate.add(key)
            else:
                if row.get("survivor", "True").lower() not in {"true", "1", "yes"}:
                    continue
                output[key].append(int(row["competitor"]))
    if aggregate and seen_aggregate != set(routes):
        missing = sorted(set(routes) - seen_aggregate)
        raise LayoutError(f"aggregate survivor table lacks {len(missing)} route rows")
    normalized: dict[tuple[str, int, int], tuple[int, ...]] = {}
    for key, values in output.items():
        normalized[key] = _validated_ids(values, 248_320)
    return normalized


def load_pair_stage_sets(
    pair_stage_path: Path,
    routes: Mapping[tuple[str, int, int], Sequence[int]],
) -> dict[tuple[str, int, int], dict[str, set[int]]]:
    """Load the authenticated pair-stage cache used by every starting width."""

    output = {
        key: {"D4": set(), "D6": set(), "DEXACT": set()} for key in routes
    }
    seen: set[tuple[tuple[str, int, int], str, int]] = set()
    with pair_stage_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sequence", "token_position", "candidate", "competitor", "D_stage"}
        if not required.issubset(set(reader.fieldnames or ())):
            raise LayoutError("pair-stage table schema is incomplete")
        for row in reader:
            stage = row["D_stage"]
            if stage not in {"D4", "D6", "DEXACT"}:
                continue
            key = (row["sequence"], int(row["token_position"]), int(row["candidate"]))
            if key not in output:
                raise LayoutError("pair-stage row has no authenticated route")
            competitor = int(row["competitor"])
            if competitor < 0 or competitor >= 248_320 or competitor == key[2]:
                raise LayoutError("pair-stage competitor is invalid")
            identity = (key, stage, competitor)
            if identity in seen:
                raise LayoutError("duplicate pair-stage row")
            seen.add(identity)
            output[key][stage].add(competitor)
    for key, stages in output.items():
        if not stages["DEXACT"].issubset(stages["D6"]):
            raise LayoutError(f"DEXACT pair lacks D6 predecessor for {key}")
        if not stages["D6"].issubset(stages["D4"]):
            raise LayoutError(f"D6 pair lacks D4 predecessor for {key}")
    return output


__all__ = [
    "EXTENT_64K",
    "LayoutError",
    "LayoutResult",
    "PAGE_4K",
    "page_round",
    "parse_competitor_ids",
    "load_pair_stage_sets",
    "load_survivor_sets",
    "simulate_competitor_bundle_survivors",
    "simulate_competitor_bundle_cascade",
    "simulate_expert_major_coarse",
    "simulate_expert_major_cascade",
    "simulate_expert_major_survivors",
    "simulate_named_ranges",
    "simulate_route_bundle_coarse",
    "simulate_route_bundle_cascade",
    "simulate_route_bundle_survivors",
]


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise LayoutError(f"refusing to write empty table {path.name}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _layout_row(
    result: LayoutResult,
    *,
    sequence: str,
    position: object,
    candidate: object,
    encoding: str,
    stage: str,
    survivors: int,
    starting_width: int = 512,
    survivor_width: int = 32,
    trace_sha: str = "not_applicable",
) -> dict[str, object]:
    return {
        "run_id": "genuine_page_layout_pilot",
        "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
        "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
        "model_sha": "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
        "trace_sha": trace_sha,
        "split": "validation",
        "sequence": sequence,
        "token_position": position,
        "candidate": candidate,
        "expert": "selected_8",
        "starting_width": starting_width,
        "current_width": starting_width if stage == "D0" else survivor_width,
        "action_path": (
            f"W{starting_width}_coarse_scan"
            if stage == "D0"
            else f"W{starting_width}_survivors_to_{stage}"
        ),
        "norm_encoding": encoding,
        "page_layout": result.layout,
        "D_stage": stage,
        "upper_factor_rank": "not_applicable",
        "evidence_grade": "GRADE_B_oracle_or_incomplete_geometry",
        "complete_vocabulary_status": (
            "complete_248319_competitors" if stage == "D0" else "authenticated_survivor_IDs"
        ),
        "containment_status": "not_applicable_layout_only",
        "test_opened_status": False,
        "survivors": survivors,
        "logical_bytes": result.logical_bytes,
        "pages_4k": result.pages_4k,
        "extents_64k": result.extents_64k,
        "page_bytes": result.physical_page_bytes,
        "extent_bytes": result.physical_extent_bytes,
        "useful_byte_fraction": result.useful_byte_fraction_4k,
        "read_amplification": result.read_amplification_4k,
        "static_bytes_per_candidate_or_route": result.static_bytes,
        "requested_records": result.requested_records,
        "assumptions": result.assumptions,
    }


def run_genuine_page_layout_pilot(
    work_dir: Path,
    source_dir: Path,
    *,
    survivor_table: Path | None = None,
    pair_stage_table: Path | None = None,
    starting_width: int = 32,
) -> dict[str, object]:
    """Simulate packed layouts using genuine validation survivor IDs."""

    if starting_width not in {512, 256, 128, 64, 32}:
        raise LayoutError("starting_width is not a fixed-width operating point")

    tables = source_dir / "runs" / "validation" / "tables"
    survivor_path = (
        tables / "full_vocabulary_survivors.csv"
        if survivor_table is None
        else survivor_table.resolve()
    )
    inventory_path = tables / "candidate_expert_inventory.csv"
    if not survivor_path.is_file() or not inventory_path.is_file():
        raise LayoutError("authenticated source layout inputs are missing")
    routes: dict[tuple[str, int, int], list[int]] = {}
    route_traces: dict[tuple[str, int, int], str] = {}
    with inventory_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["sequence"], int(row["token_position"]), int(row["candidate"]))
            routes.setdefault(key, []).append(int(row["expert"]))
            route_traces[key] = row["trace_sha"]
    for key, experts in routes.items():
        if len(experts) != 8 or len(set(experts)) != 8:
            raise LayoutError(f"route {key} does not contain eight unique experts")
    survivors = load_survivor_sets(
        survivor_path, routes, starting_width=starting_width
    )
    pair_stages = None
    pair_path: Path | None = None
    if pair_stage_table is not None:
        pair_path = pair_stage_table.resolve()
        if not pair_path.is_file():
            raise LayoutError("pair-stage table is missing")
        pair_stages = load_pair_stage_sets(pair_path, routes)
    run_name = "page_layout_pilot" if survivor_table is None else f"page_layout_fixed_width_{starting_width}"
    run_dir = work_dir / "runs" / run_name
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    value_count = 248_319
    blocks_per_expert = 512 // starting_width
    group_count = math.ceil(value_count * blocks_per_expert / 128)
    encoding_metadata = {
        "FLOAT32_UPWARD": (4, 0),
        "FLOAT16_UPWARD": (2, 0),
        "UINT16_LOG_UPPER": (2, 0),
        "SHARED_EXPONENT_UINT16_G128": (2, group_count * 2 + math.ceil(group_count / 8)),
        "BLOCK_SCALE_UINT16_G128": (2, group_count * 4 + math.ceil(group_count / 8)),
    }
    for encoding, (bytes_per_value, per_stream_metadata) in encoding_metadata.items():
        expert = simulate_expert_major_coarse(
            vocabulary_rows=value_count,
            blocks_per_expert=blocks_per_expert,
            bytes_per_value=bytes_per_value,
            scale_bytes_per_stream=per_stream_metadata,
        )
        route = simulate_route_bundle_coarse(
            vocabulary_rows=value_count,
            blocks_per_expert=blocks_per_expert,
            bytes_per_value=bytes_per_value,
            scale_bytes=per_stream_metadata * 8,
        )
        rows.append(
            _layout_row(
                expert,
                sequence="aggregate",
                position="aggregate",
                candidate="all_runtime_candidates",
                encoding=encoding,
                stage="D0",
                survivors=value_count,
                starting_width=starting_width,
                survivor_width=starting_width,
            )
        )
        rows.append(
            _layout_row(
                route,
                sequence="aggregate",
                position="aggregate",
                candidate="all_runtime_candidates",
                encoding=encoding,
                stage="D0",
                survivors=value_count,
                starting_width=starting_width,
                survivor_width=starting_width,
            )
        )
    stage_record_bytes = {"D4": 264, "D6": 392, "DEXACT": 8192}
    for key in sorted(routes):
        sequence, position, candidate = key
        coarse_ids = survivors[key]
        if pair_stages is None:
            stage_ids = {stage: coarse_ids for stage in stage_record_bytes}
        else:
            cache = pair_stages[key]
            if not set(coarse_ids).issubset(cache["D4"]):
                raise LayoutError(f"coarse survivor lacks D4 cache row for {key}")
            stage_ids = {
                "D4": coarse_ids,
                "D6": tuple(value for value in coarse_ids if value in cache["D6"]),
                "DEXACT": tuple(value for value in coarse_ids if value in cache["DEXACT"]),
            }
        for stage, record_bytes in stage_record_bytes.items():
            ids = stage_ids[stage]
            alternatives = (
                simulate_expert_major_survivors(
                    ids, vocabulary_rows=248_320, record_bytes=record_bytes
                ),
                simulate_competitor_bundle_survivors(
                    ids,
                    vocabulary_rows=248_320,
                    selected_expert_ids=routes[key],
                    record_bytes=record_bytes,
                ),
                simulate_route_bundle_survivors(
                    ids, vocabulary_rows=248_320, record_bytes=record_bytes
                ),
            )
            for result in alternatives:
                rows.append(
                    _layout_row(
                        result,
                        sequence=sequence,
                        position=position,
                        candidate=candidate,
                        encoding="not_applicable",
                        stage=stage,
                        survivors=len(ids),
                        starting_width=starting_width,
                        survivor_width=starting_width,
                        trace_sha=route_traces[key],
                    )
                )
        cascade_alternatives = (
            simulate_expert_major_cascade(
                stage_ids,
                vocabulary_rows=248_320,
                stage_record_bytes=stage_record_bytes,
            ),
            simulate_competitor_bundle_cascade(
                stage_ids,
                vocabulary_rows=248_320,
                selected_expert_ids=routes[key],
                stage_record_bytes=stage_record_bytes,
            ),
            simulate_route_bundle_cascade(
                stage_ids,
                vocabulary_rows=248_320,
                stage_record_bytes=stage_record_bytes,
            ),
        )
        for result in cascade_alternatives:
            row = _layout_row(
                result,
                sequence=sequence,
                position=position,
                candidate=candidate,
                encoding="not_applicable",
                stage="D_CASCADE",
                survivors=len(coarse_ids),
                starting_width=starting_width,
                survivor_width=starting_width,
                trace_sha=route_traces[key],
            )
            row["stage_survivor_counts"] = json.dumps(
                {stage: len(stage_ids[stage]) for stage in stage_record_bytes},
                sort_keys=True,
            )
            rows.append(row)
    layout_table = run_dir / "tables" / "page_layouts.csv"
    traffic_table = run_dir / "tables" / "page_traffic.csv"
    _write_rows(layout_table, rows)
    _write_rows(traffic_table, rows)
    table_hashes = {
        layout_table.name: _sha256(layout_table),
        traffic_table.name: _sha256(traffic_table),
    }
    direct_rows = [row for row in rows if row["D_stage"] in stage_record_bytes]
    layout_stage_medians = {
        stage: {
            layout: statistics.median(
                int(row["page_bytes"])
                for row in direct_rows
                if row["D_stage"] == stage and row["page_layout"] == layout
            )
            for layout in sorted({str(row["page_layout"]) for row in direct_rows})
        }
        for stage in stage_record_bytes
    }
    layout_medians = layout_stage_medians["D4"]
    best = min(layout_medians, key=layout_medians.get)
    cascade_rows = [row for row in rows if row["D_stage"] == "D_CASCADE"]
    cascade_medians = {
        layout: statistics.median(
            int(row["page_bytes"])
            for row in cascade_rows
            if row["page_layout"] == layout
        )
        for layout in sorted({str(row["page_layout"]) for row in cascade_rows})
    }
    cascade_p95 = {
        layout: float(
            np.quantile(
                np.asarray(
                    [
                        int(row["page_bytes"])
                        for row in cascade_rows
                        if row["page_layout"] == layout
                    ],
                    dtype=np.float64,
                ),
                0.95,
            )
        )
        for layout in cascade_medians
    }
    best_cascade = min(
        cascade_medians,
        key=lambda layout: (cascade_medians[layout], cascade_p95[layout], layout),
    )
    summary: dict[str, object] = {
        "schema": "rankbounds-adaptive-genuine-page-layout-pilot-v1",
        "status": "complete",
        "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
        "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
        "model_sha": "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59",
        "positions": len(routes),
        "survivor_ids": sum(len(value) for value in survivors.values()),
        "stage_survivor_ids": {
            stage: sum(
                int(row["survivors"])
                for row in direct_rows
                if row["D_stage"] == stage
                and row["page_layout"] == "route_bundle_selected_experts"
            )
            for stage in stage_record_bytes
        },
        "source_survivor_width": starting_width,
        "d4_median_page_bytes": layout_medians,
        "stage_median_page_bytes": layout_stage_medians,
        "best_d4_layout": best,
        "cascade_median_page_bytes": cascade_medians,
        "cascade_p95_page_bytes": cascade_p95,
        "cascade_selection_rule": "minimum_median_then_minimum_p95_then_layout_ID",
        "best_cascade_layout": best_cascade,
        "route_bundle_is_projection": True,
        "stage_membership": (
            "authenticated_pair_stage_cache"
            if pair_stages is not None
            else "coarse_survivor_upper_projection_for_every_D_stage"
        ),
        "table_hashes": table_hashes,
        "test_opened": False,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "resolved_config.json").write_text(
        json.dumps(
            {
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "page": PAGE_4K,
                "extent": EXTENT_64K,
                "starting_width": starting_width,
                "pair_stage_table": (
                    str(pair_path) if pair_path is not None else None
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "provenance.json").write_text(
        json.dumps(
            {
                "survivor_table": str(survivor_path),
                "survivor_table_sha256": _sha256(survivor_path),
                "route_inventory": str(inventory_path),
                "route_inventory_sha256": _sha256(inventory_path),
                "pair_stage_table": (
                    str(pair_path) if pair_path is not None else None
                ),
                "pair_stage_table_sha256": (
                    _sha256(pair_path) if pair_path is not None else None
                ),
                "table_hashes": table_hashes,
                "source_commit": "2258680e8fe888429012ff5741b54bef45ef2144",
                "source_result_commit": "013917e61d733e1a2dbfd2603b1314a10a47d8a0",
                "test_opened": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    status = (
        f"Complete: {len(rows)} exact layout simulations; best D4 projection {best}; "
        f"best cumulative cascade projection {best_cascade}."
    )
    (run_dir / "STATUS.md").write_text(status + "\n", encoding="utf-8")
    (run_dir / "REPORT.md").write_text(
        "# Genuine page-layout pilot\n\n" + status + " Route bundles are explicitly projections.\n",
        encoding="utf-8",
    )
    (run_dir / "checkpoints" / "complete.json").write_text(
        json.dumps({"status": "complete", "test_opened": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _main() -> int:
    parser = argparse.ArgumentParser(description="Simulate proof-database page layouts")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--survivor-table", type=Path)
    parser.add_argument("--pair-stage-table", type=Path)
    parser.add_argument("--starting-width", type=int, default=32)
    args = parser.parse_args()
    print(
        json.dumps(
            run_genuine_page_layout_pilot(
                args.work_dir.resolve(),
                args.source_dir.resolve(),
                survivor_table=args.survivor_table,
                pair_stage_table=args.pair_stage_table,
                starting_width=args.starting_width,
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

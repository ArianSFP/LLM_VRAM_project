"""Final two-layer analysis, clustered intervals, storage tables, and SVG plots.

The only language-sample cluster currently available is the authenticated
``replay-inputs-20260802-01`` sequence.  Bootstrap resampling therefore
produces a deliberately explicit degenerate interval.  Rows and layers are
never resampled as independent language samples.

This is offline scientific/reporting code.  It performs no intended-runtime
expert matrix arithmetic and makes no production GPU timing claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence
from xml.etree import ElementTree

import numpy as np

from .common import (
    EXPECTED_MODEL_SHA256,
    SOURCE_COMMIT,
    WORK_DIR,
    canonical_json_sha256,
    make_run_directory,
    sha256_file,
    utc_now,
    write_csv,
    write_json,
    write_text,
)
from .reporting import COMMON_COLUMNS, TABLE_EXTRA_COLUMNS, scaffold_required_tables
from .row_layout import EXTENT_BYTES, PAGE_BYTES, align_up
from .traffic_accounting import (
    DownGeometry,
    NORM_ENCODING_BYTES,
    cascade_traffic,
    make_stage_layout,
    norm_metadata_accounting,
    sparse_stage_traffic,
    static_down_storage,
    traffic_baselines,
)


TRACE_SHA256 = "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"
SEQUENCE = "replay-inputs-20260802-01"
SMOKE_RUN_ID = "genuine-k2-all-widths-20260802-01"
EXACT_BLOCK_RUN_ID = "genuine-l39-b32-exact-block-full-20260802-01"
DEFAULT_RUN_ID = "final-analysis-20260802-01"
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20_260_802
WIDTHS = (512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
ENCODINGS = ("float64_reference", "float32_upward", "float16_upward")
BEST_WIDTH = 512
BEST_ENCODING = "float16_upward"
PLOT_WIDTH = 1200
PLOT_HEIGHT = 720


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _number(value: str | int | float | None) -> float:
    if value is None or value == "":
        raise ValueError("numeric value is unavailable")
    return float(value)


def _integer(value: str | int | float | None) -> int:
    return int(_number(value))


def _is_observed(row: Mapping[str, str]) -> bool:
    return row.get("status") not in {"", "UNAVAILABLE_NOT_RUN"}


def _columns(filename: str, rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    base = list(COMMON_COLUMNS)
    base.extend(column for column in TABLE_EXTRA_COLUMNS[filename] if column not in base)
    extras = sorted({key for row in rows for key in row if key not in base})
    return tuple([*base, *extras])


def _write_table(path: Path, filename: str, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table {filename}")
    write_csv(path, _columns(filename, rows), rows)


def _observed_base(
    *,
    run_id: str,
    grade: str,
    layer: str | int = "38;39",
    location: str = "H",
    block_width: str | int = BEST_WIDTH,
    encoding: str = BEST_ENCODING,
    stage: str = "cascade",
    status: str = "DERIVED_FROM_AUTHENTICATED_SMOKE",
    reason: str = "",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": TRACE_SHA256,
        "split": "smoke",
        "sequence": SEQUENCE,
        "token": 0,
        "layer": layer,
        "row": "not_applicable_aggregate",
        "selected_expert_set_order": "L38:209;30;9;101;234;120;0;195|L39:250;248;9;246;1;92;75;241",
        "evidence_grade": grade,
        "sealing_location": location,
        "block_width": block_width,
        "norm_encoding": encoding,
        "refinement_stage": stage,
        "target_dtype": "float32",
        "ambiguity_status": "aggregate_statistic",
        "containment_status": "pass",
        "heldout_opened": "false",
        "status": status,
        "unavailable_reason": reason,
    }


def _unavailable_base(
    *,
    run_id: str,
    stage: str,
    reason: str,
    grade: str = "UNAVAILABLE_NOT_RUN",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": "UNAVAILABLE",
        "split": "UNAVAILABLE_NOT_OPENED",
        "sequence": "UNAVAILABLE_NOT_OPENED",
        "token": "UNAVAILABLE",
        "layer": "UNAVAILABLE",
        "row": "UNAVAILABLE",
        "selected_expert_set_order": "UNAVAILABLE",
        "evidence_grade": grade,
        "sealing_location": "UNAVAILABLE",
        "block_width": "UNAVAILABLE",
        "norm_encoding": "UNAVAILABLE",
        "refinement_stage": stage,
        "target_dtype": "UNAVAILABLE",
        "ambiguity_status": "UNAVAILABLE",
        "containment_status": "UNAVAILABLE",
        "heldout_opened": "false",
        "status": "UNAVAILABLE_NOT_RUN",
        "unavailable_reason": reason,
    }


def clustered_bootstrap_interval(
    cluster_values: Mapping[str, float],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Bootstrap a mean by whole-sequence cluster.

    With one cluster, every replicate is necessarily identical; that fact is
    returned explicitly rather than presenting a zero-width interval as strong
    population precision.
    """

    if replicates <= 0:
        raise ValueError("replicates must be positive")
    if not cluster_values:
        raise ValueError("at least one whole-sequence cluster is required")
    keys = sorted(cluster_values)
    values = np.asarray([float(cluster_values[key]) for key in keys], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("cluster values must be finite")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    draws = np.mean(values[indices], axis=1)
    estimate = float(np.mean(values))
    return {
        "estimate": estimate,
        "lower_95": float(np.quantile(draws, 0.025)),
        "upper_95": float(np.quantile(draws, 0.975)),
        "replicates": replicates,
        "seed": seed,
        "cluster_count": len(values),
        "degenerate_one_cluster": len(values) == 1,
        "replicate_sha256": hashlib.sha256(draws.astype("<f8").tobytes()).hexdigest(),
    }


def _metadata_lines(
    *,
    grade: str,
    layers: str,
    block_width: str,
    stages: str,
    split: str = "smoke",
    sequences: int = 1,
    tokens: int = 1,
    target_dtype: str = "float32",
    heldout: str = "false",
) -> tuple[str, str]:
    return (
        f"Evidence: {grade} | split={split} | sequences/tokens={sequences}/{tokens} | layers={layers}",
        f"block width={block_width} | target dtype={target_dtype} | stage={stages} | heldout_opened={heldout}",
    )


def _svg_header(title: str, description: str, metadata: Sequence[str]) -> list[str]:
    safe_title = escape(title)
    safe_description = escape(description)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{PLOT_WIDTH}" height="{PLOT_HEIGHT}" viewBox="0 0 {PLOT_WIDTH} {PLOT_HEIGHT}" role="img" aria-labelledby="plot-title plot-desc">',
        f'<title id="plot-title">{safe_title}</title>',
        f'<desc id="plot-desc">{safe_description}</desc>',
        '<rect x="0" y="0" width="1200" height="720" fill="#ffffff"/>',
        f'<text x="60" y="46" font-family="Segoe UI, Arial, sans-serif" font-size="26" font-weight="600" fill="#172033">{safe_title}</text>',
    ]
    y = 76
    for line in metadata:
        lines.append(
            f'<text x="60" y="{y}" font-family="Segoe UI, Arial, sans-serif" font-size="14" fill="#4d5b73">{escape(line)}</text>'
        )
        y += 21
    return lines


def _nice_range(values: Iterable[float], *, include_zero: bool = True) -> tuple[float, float]:
    vals = [float(value) for value in values if math.isfinite(float(value))]
    if not vals:
        return 0.0, 1.0
    low, high = min(vals), max(vals)
    if include_zero:
        low, high = min(low, 0.0), max(high, 0.0)
    if low == high:
        pad = max(abs(low) * 0.1, 1.0)
        return low - pad, high + pad
    pad = (high - low) * 0.1
    return low - pad, high + pad


def write_line_plot(
    path: Path,
    *,
    title: str,
    description: str,
    metadata: Sequence[str],
    x_labels: Sequence[str],
    series: Mapping[str, Sequence[float]],
    y_label: str,
    include_zero: bool = True,
) -> None:
    if not x_labels or not series:
        raise ValueError("line plot requires labels and series")
    if any(len(values) != len(x_labels) for values in series.values()):
        raise ValueError("each series must match x-label count")
    left, right, top, bottom = 100.0, 1130.0, 150.0, 610.0
    all_values = [float(value) for values in series.values() for value in values]
    y_min, y_max = _nice_range(all_values, include_zero=include_zero)
    x_positions = (
        [left + (right - left) / 2]
        if len(x_labels) == 1
        else [left + index * (right - left) / (len(x_labels) - 1) for index in range(len(x_labels))]
    )
    scale_y = lambda value: bottom - (float(value) - y_min) * (bottom - top) / (y_max - y_min)
    colors = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2")
    svg = _svg_header(title, description, metadata)
    svg.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#526078" stroke-width="1"/>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#526078" stroke-width="1"/>',
        ]
    )
    for tick in range(6):
        value = y_min + tick * (y_max - y_min) / 5
        y = scale_y(value)
        svg.append(f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#e3e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="12" fill="#4d5b73">{value:.4g}</text>')
    for x, label in zip(x_positions, x_labels):
        svg.append(f'<text x="{x:.2f}" y="{bottom + 28}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="12" fill="#344258">{escape(str(label))}</text>')
    for series_index, (name, values) in enumerate(series.items()):
        color = colors[series_index % len(colors)]
        points = " ".join(f"{x:.2f},{scale_y(value):.2f}" for x, value in zip(x_positions, values))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, value in zip(x_positions, values):
            svg.append(f'<circle cx="{x:.2f}" cy="{scale_y(value):.2f}" r="5" fill="{color}"><title>{escape(name)}: {float(value):.8g}</title></circle>')
    legend_x, legend_y = 105.0, 690.0
    for series_index, name in enumerate(series):
        color = colors[series_index % len(colors)]
        svg.append(f'<line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 24}" y2="{legend_y}" stroke="{color}" stroke-width="4"/>')
        svg.append(f'<text x="{legend_x + 31}" y="{legend_y + 5}" font-family="Segoe UI, Arial" font-size="13" fill="#344258">{escape(name)}</text>')
        legend_x += max(150.0, len(name) * 8.3 + 58)
    svg.append(f'<text x="22" y="{(top + bottom) / 2}" transform="rotate(-90 22 {(top + bottom) / 2})" text-anchor="middle" font-family="Segoe UI, Arial" font-size="14" fill="#344258">{escape(y_label)}</text>')
    svg.append("</svg>\n")
    write_text(path, "\n".join(svg))


def write_bar_plot(
    path: Path,
    *,
    title: str,
    description: str,
    metadata: Sequence[str],
    categories: Sequence[str],
    series: Mapping[str, Sequence[float]],
    y_label: str,
    include_zero: bool = True,
) -> None:
    if not categories or not series:
        raise ValueError("bar plot requires categories and series")
    if any(len(values) != len(categories) for values in series.values()):
        raise ValueError("each series must match category count")
    left, right, top, bottom = 100.0, 1130.0, 150.0, 600.0
    all_values = [float(value) for values in series.values() for value in values]
    y_min, y_max = _nice_range(all_values, include_zero=include_zero)
    scale_y = lambda value: bottom - (float(value) - y_min) * (bottom - top) / (y_max - y_min)
    colors = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706")
    svg = _svg_header(title, description, metadata)
    svg.extend([
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#526078"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#526078"/>',
    ])
    for tick in range(6):
        value = y_min + tick * (y_max - y_min) / 5
        y = scale_y(value)
        svg.append(f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#e3e8f0"/>')
        svg.append(f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="12" fill="#4d5b73">{value:.4g}</text>')
    group_width = (right - left) / len(categories)
    bar_width = group_width * 0.72 / len(series)
    zero_y = scale_y(0.0)
    for category_index, category in enumerate(categories):
        group_left = left + category_index * group_width + group_width * 0.14
        for series_index, (name, values) in enumerate(series.items()):
            value = float(values[category_index])
            y = scale_y(value)
            x = group_left + series_index * bar_width
            height = max(1.0, abs(zero_y - y))
            bar_y = min(y, zero_y)
            color = colors[series_index % len(colors)]
            svg.append(f'<rect x="{x:.2f}" y="{bar_y:.2f}" width="{bar_width * 0.86:.2f}" height="{height:.2f}" fill="{color}"><title>{escape(name)} / {escape(category)}: {value:.8g}</title></rect>')
        svg.append(f'<text x="{left + (category_index + 0.5) * group_width:.2f}" y="{bottom + 27}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="12" fill="#344258">{escape(category)}</text>')
    legend_x, legend_y = 105.0, 680.0
    for series_index, name in enumerate(series):
        color = colors[series_index % len(colors)]
        svg.append(f'<rect x="{legend_x}" y="{legend_y - 11}" width="18" height="12" fill="{color}"/>')
        svg.append(f'<text x="{legend_x + 25}" y="{legend_y}" font-family="Segoe UI, Arial" font-size="13" fill="#344258">{escape(name)}</text>')
        legend_x += max(160.0, len(name) * 8.3 + 55)
    svg.append(f'<text x="22" y="{(top + bottom) / 2}" transform="rotate(-90 22 {(top + bottom) / 2})" text-anchor="middle" font-family="Segoe UI, Arial" font-size="14" fill="#344258">{escape(y_label)}</text>')
    svg.append("</svg>\n")
    write_text(path, "\n".join(svg))


def write_status_plot(
    path: Path,
    *,
    title: str,
    status: str,
    reason: str,
    metadata: Sequence[str],
) -> None:
    svg = _svg_header(title, f"{status}: {reason}", metadata)
    svg.extend([
        '<rect x="170" y="210" width="860" height="310" rx="16" fill="#f7f8fb" stroke="#c7cfdd" stroke-width="2"/>',
        f'<text x="600" y="315" text-anchor="middle" font-family="Segoe UI, Arial" font-size="34" font-weight="600" fill="#8b1e2d">{escape(status)}</text>',
    ])
    words = reason.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        if len(" ".join([*current, word])) > 92 and current:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    for index, line in enumerate(lines[:5]):
        svg.append(f'<text x="600" y="{375 + index * 28}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="17" fill="#344258">{escape(line)}</text>')
    svg.append("</svg>\n")
    write_text(path, "\n".join(svg))


def validate_svg(path: Path, *, required_fragments: Sequence[str]) -> None:
    root = ElementTree.parse(path).getroot()
    if not root.tag.endswith("svg"):
        raise ValueError(f"{path.name} is not SVG")
    text = path.read_text(encoding="utf-8")
    for fragment in required_fragments:
        if fragment not in text:
            raise ValueError(f"{path.name} lacks required metadata {fragment!r}")


def refresh_physical_traffic(
    table_dir: Path,
    checkpoint_dir: Path,
) -> dict[str, Any]:
    """Include sparse coordinate-index staging pages in physical traffic.

    Logical coefficient, index, DMA, ambiguity, and ratio fields are unchanged.
    The completed smoke has all 2,048 rows surviving R0/D4/D6, so the exact
    ambiguity identities are known without inference.
    """

    runtime_path = table_dir / "runtime_traffic.csv"
    page_path = table_dir / "page_traffic.csv"
    token_path = table_dir / "ambiguity_by_token.csv"
    for source in (runtime_path, page_path, token_path):
        backup = checkpoint_dir / f"before_physical_refresh.{source.name}"
        if not backup.exists():
            write_text(backup, source.read_text(encoding="utf-8"))

    runtime_rows = read_csv_rows(runtime_path)
    corrected_by_key: dict[tuple[str, str, str], int] = {}
    for row in runtime_rows:
        if not _is_observed(row):
            continue
        metadata = _integer(row["metadata_bytes"])
        cascade = cascade_traffic(
            range(2048),
            range(2048),
            range(2048),
            metadata_logical_bytes=metadata,
            layout_kind="aggregate_coordinate_bundle",
            geometry=DownGeometry(),
        )
        old_page = _integer(row["page_bytes"])
        if cascade.page_total_bytes < old_page:
            raise AssertionError("physical accounting refresh may not reduce page bytes")
        row["page_bytes"] = str(cascade.page_total_bytes)
        row["extent_bytes"] = str(cascade.extent_total_bytes)
        row["physical_accounting_revision"] = "index_staging_pages_included_v2"
        row["physical_page_delta_bytes"] = str(cascade.page_total_bytes - old_page)
        corrected_by_key[(row["layer"], row["block_width"], row["norm_encoding"])] = cascade.page_total_bytes
    _write_table(runtime_path, "runtime_traffic.csv", runtime_rows)

    page_rows = read_csv_rows(page_path)
    stage_cache: dict[str, Any] = {}
    for stage in ("D4", "D6", "Q8"):
        stage_cache[stage] = sparse_stage_traffic(
            stage,
            range(2048),
            make_stage_layout(stage, "aggregate_coordinate_bundle"),
        )
    for row in page_rows:
        if not _is_observed(row):
            continue
        stage = row["refinement_stage"]
        physical = stage_cache[stage]
        useful = _integer(row["useful_bytes"])
        row["distinct_4k_pages"] = str(physical.page_bytes // PAGE_BYTES)
        row["page_bytes"] = str(physical.page_bytes)
        row["distinct_64k_extents"] = str(physical.extent_bytes // EXTENT_BYTES)
        row["extent_bytes"] = str(physical.extent_bytes)
        row["read_amplification"] = repr(physical.page_bytes / useful)
        row["index_bytes"] = str(physical.index_bytes)
        row["index_page_bytes"] = str(physical.index_page_bytes)
        row["index_extent_bytes"] = str(physical.index_extent_bytes)
        row["requested_plus_index_bytes"] = str(physical.packed_requested_bytes + physical.index_bytes)
        row["physical_accounting_revision"] = "index_staging_pages_included_v2"
    _write_table(page_path, "page_traffic.csv", page_rows)

    token_rows = read_csv_rows(token_path)
    for row in token_rows:
        if not _is_observed(row):
            continue
        key = (row["layer"], row["block_width"], row["norm_encoding"])
        if key in corrected_by_key:
            row["page_bytes"] = str(corrected_by_key[key])
            row["physical_accounting_revision"] = "index_staging_pages_included_v2"
    _write_table(token_path, "ambiguity_by_token.csv", token_rows)
    return {
        "runtime_rows_refreshed": sum(_is_observed(row) for row in runtime_rows),
        "page_rows_refreshed": sum(_is_observed(row) for row in page_rows),
        "token_rows_refreshed": sum(_is_observed(row) for row in token_rows),
        "logical_values_changed": False,
        "revision": "index_staging_pages_included_v2",
    }


def build_confidence_rows(
    *,
    run_id: str,
    table_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ambiguity = [
        row for row in read_csv_rows(table_dir / "ambiguity_by_layer_stage.csv")
        if _is_observed(row)
        and row["block_width"] == str(BEST_WIDTH)
        and row["norm_encoding"] == BEST_ENCODING
    ]
    traffic = [
        row for row in read_csv_rows(table_dir / "runtime_traffic.csv")
        if _is_observed(row)
        and row["block_width"] == str(BEST_WIDTH)
        and row["norm_encoding"] == BEST_ENCODING
    ]
    cancellation = [
        row for row in read_csv_rows(table_dir / "cancellation_by_layer.csv")
        if _is_observed(row) and row["block_width"] == "32"
    ]
    metrics: list[tuple[str, float, str, str, str, str]] = []
    for stage in ("R0", "D4", "D6"):
        values = [_number(row["ambiguity_fraction"]) for row in ambiguity if row["refinement_stage"] == stage]
        metrics.append((f"mean_ambiguity_fraction_{stage}", mean(values), "GRADE B1", stage, str(BEST_WIDTH), BEST_ENCODING))
    metrics.extend(
        [
            ("zero_repair_layer_rate_after_D6", 0.0, "GRADE B1", "D6", str(BEST_WIDTH), BEST_ENCODING),
            ("two_layer_total_exact_row_bytes", sum(_number(row["exact_row_bytes"]) for row in traffic), "traffic model from Grade-B1 masks", "cascade", str(BEST_WIDTH), BEST_ENCODING),
            ("two_layer_total_metadata_bytes", sum(_number(row["metadata_bytes"]) for row in traffic), "traffic model from Grade-B1 masks", "cascade", str(BEST_WIDTH), BEST_ENCODING),
            ("two_layer_total_page_bytes", sum(_number(row["page_bytes"]) for row in traffic), "traffic model from Grade-B1 masks", "cascade", str(BEST_WIDTH), BEST_ENCODING),
            ("p50_layer_traffic_ratio_to_six_bit", float(np.quantile([_number(row["ratio_to_six_bit"]) for row in traffic], 0.50)), "traffic model from Grade-B1 masks", "cascade", str(BEST_WIDTH), BEST_ENCODING),
            ("p95_layer_traffic_ratio_to_six_bit", float(np.quantile([_number(row["ratio_to_six_bit"]) for row in traffic], 0.95)), "traffic model from Grade-B1 masks", "cascade", str(BEST_WIDTH), BEST_ENCODING),
        ]
    )
    for field in ("within_block_gain", "cross_block_gain", "cross_expert_gain", "total_gain"):
        metrics.append((f"mean_{field}_B32", mean(_number(row[field]) for row in cancellation), "GRADE B diagnostic oracle (not deployable)", "R0", "32", "float64_diagnostic"))

    rows: list[dict[str, Any]] = []
    checkpoint: dict[str, Any] = {}
    reason = "one_authenticated_sequence;_2000_whole-sequence_bootstrap_replicates_are_identical_and_do_not_estimate_population_uncertainty"
    for metric, value, grade, stage, width, encoding in metrics:
        interval = clustered_bootstrap_interval({SEQUENCE: value})
        checkpoint[metric] = interval
        rows.append(
            {
                **_observed_base(
                    run_id=run_id,
                    grade=grade,
                    block_width=width,
                    encoding=encoding,
                    stage=stage,
                    status="OBSERVED_DEGENERATE_ONE_SEQUENCE_BOOTSTRAP",
                    reason=reason,
                ),
                "metric": metric,
                "estimate": interval["estimate"],
                "lower_95": interval["lower_95"],
                "upper_95": interval["upper_95"],
                "replicates": interval["replicates"],
                "seed": interval["seed"],
                "cluster_unit": "whole_sequence_n=1_degenerate",
                "cluster_count": 1,
                "degenerate_interval": True,
                "replicate_sha256": interval["replicate_sha256"],
            }
        )
    return rows, checkpoint


def build_static_and_pareto_rows(
    *,
    run_id: str,
    table_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    geometry = DownGeometry()
    storage = static_down_storage(geometry)
    model_bytes = 36_903_140_320
    streams = geometry.layers * geometry.routed_experts_per_layer
    headers = streams * 8
    components = [
        ("comparison_authoritative_q8_down_all_experts", storage.q8_down_bytes),
        ("database_resident_p2_prefix_payload", storage.resident_prefix_payload_bytes),
        ("database_resident_q8_scale_bits", storage.resident_scale_bytes),
        ("database_stream_headers_per_two_bit_band", headers),
        ("database_D4_two_bit_band_payload_plus_headers", storage.one_two_bit_band_bytes),
        ("database_D6_two_bit_band_payload_plus_headers", storage.one_two_bit_band_bytes),
        ("database_Q8_final_two_bit_band_payload_plus_headers", storage.one_two_bit_band_bytes),
        ("comparison_complete_six_bit_residual_monolithic", storage.residual_six_bit_monolithic_bytes),
        ("database_exact_row_offsets_fixed_stride_formula_no_table", 0),
    ]
    static_rows: list[dict[str, Any]] = []
    for component, logical in components:
        static_rows.append(
            {
                **_observed_base(
                    run_id=run_id,
                    grade="STATIC FORMAT DERIVATION",
                    layer="all_40",
                    location="NOT_APPLICABLE",
                    block_width="ALL",
                    encoding="NOT_APPLICABLE",
                    stage="static_storage",
                    status="DERIVED_AUTHENTICATED_GEOMETRY",
                ),
                "trace_sha256": "NOT_APPLICABLE_STATIC_GEOMETRY",
                "split": "static_geometry",
                "sequence": "NOT_APPLICABLE",
                "token": "NOT_APPLICABLE",
                "selected_expert_set_order": "all_256_routed_experts_per_layer",
                "component": component,
                "logical_bytes": logical,
                "aligned_bytes": align_up(logical, EXTENT_BYTES) if logical else 0,
                "gib": logical / (1024**3),
                "ratio_to_model_size": logical / model_bytes,
            }
        )
    traffic_rows = [row for row in read_csv_rows(table_dir / "runtime_traffic.csv") if _is_observed(row)]
    pareto_rows: list[dict[str, Any]] = []
    base_static = storage.q2_resident_bytes + storage.residual_three_split_bands_bytes
    six_baseline = traffic_baselines(geometry).complete_six_bit_residual_per_layer_bytes
    for width in WIDTHS:
        for encoding in ENCODINGS:
            metadata = norm_metadata_accounting(width, encoding, geometry)
            static_rows.append(
                {
                    **_observed_base(
                        run_id=run_id,
                        grade="STATIC FORMAT DERIVATION",
                        layer="all_40",
                        location="H",
                        block_width=width,
                        encoding=encoding,
                        stage="R0_norm_metadata",
                        status="DERIVED_AUTHENTICATED_GEOMETRY",
                    ),
                    "trace_sha256": "NOT_APPLICABLE_STATIC_GEOMETRY",
                    "split": "static_geometry",
                    "sequence": "NOT_APPLICABLE",
                    "token": "NOT_APPLICABLE",
                    "selected_expert_set_order": "all_256_routed_experts_per_layer",
                    "component": f"row_norms_B{width}_{encoding}",
                    "logical_bytes": metadata.static_all_expert_bytes,
                    "aligned_bytes": align_up(metadata.static_all_expert_bytes, EXTENT_BYTES),
                    "gib": metadata.static_all_expert_bytes / (1024**3),
                    "ratio_to_model_size": metadata.static_all_expert_bytes / model_bytes,
                }
            )
            matching = [
                row for row in traffic_rows
                if row["block_width"] == str(width) and row["norm_encoding"] == encoding
            ]
            runtime = mean(_number(row["logical_bytes"]) for row in matching)
            static_bytes = base_static + metadata.static_all_expert_bytes
            saved = six_baseline - runtime
            pareto_rows.append(
                {
                    **_observed_base(
                        run_id=run_id,
                        grade="traffic model from Grade-B1 survivor masks plus static format derivation",
                        block_width=width,
                        encoding=encoding,
                        stage="cascade",
                    ),
                    "operating_point": f"B{width}:{encoding}",
                    "static_gib": static_bytes / (1024**3),
                    "runtime_bytes": runtime,
                    "runtime_bytes_saved": saved,
                    "bytes_saved_per_static_gib": saved / (static_bytes / (1024**3)),
                    "runtime_ratio_to_six_bit": runtime / six_baseline,
                    "ratio_to_model_size": static_bytes / model_bytes,
                    "within_1x_model_size": static_bytes <= model_bytes,
                    "within_3x_model_size": static_bytes <= 3 * model_bytes,
                    "screening_only_not_validation": True,
                }
            )
    return static_rows, pareto_rows


def build_status_tables(
    *,
    run_id: str,
    pareto_rows: Sequence[Mapping[str, Any]],
    final_wall_seconds: float,
    final_cpu_seconds: float,
) -> dict[str, list[dict[str, Any]]]:
    validation: list[dict[str, Any]] = []
    ordered = sorted(pareto_rows, key=lambda row: float(row["runtime_ratio_to_six_bit"]))
    for rank, candidate in enumerate(ordered, start=1):
        validation.append(
            {
                **_observed_base(
                    run_id=run_id,
                    grade="screening traffic model; not validation evidence",
                    block_width=candidate["block_width"],
                    encoding=str(candidate["norm_encoding"]),
                    stage="screening_only",
                    status="SCREENING_ONLY_NOT_VALIDATION",
                    reason="one_sequence_two_layer_smoke_cannot_select_or_freeze_a_validation_operating_point",
                ),
                "candidate": candidate["operating_point"],
                "metric": "mean_layer_logical_traffic_ratio_to_six_bit",
                "value": candidate["runtime_ratio_to_six_bit"],
                "selected": False,
                "selection_reason": (
                    "lowest_smoke_traffic_only_not_selected" if rank == 1 else "screening_rank_only"
                ),
                "screening_rank": rank,
            }
        )

    codebook_reason = "conditional_stage_stop_rule_triggered:_D4_and_D6_sealed_zero_rows_and_f_remained_1.0;_row_streaming_not_improved"
    heldout_reason = "operating_point_not_frozen;_fresh_heldout_not_authorized_or_opened"
    gpu_reason = "pod_powered_off_before_GPU_pilot_launch;_no_kernel_or_H2D_timing_observed"
    frozen_reason = "validation_selection_unavailable;_frozen_operating_point_status_is_NOT_FROZEN"
    codebook_results = [{
        **_unavailable_base(run_id=run_id, stage="OPTIONAL_ACTIVATION_CODEBOOKS", reason=codebook_reason),
        "codebook_size": "UNAVAILABLE",
        "codebook_block_width": "UNAVAILABLE",
        "stages": "UNAVAILABLE_NOT_RUN",
        "ambiguity_fraction": "",
        "fallback_bytes": "",
        "benefit_per_static_gib": "",
    }]
    codebook_storage = [{
        **_unavailable_base(run_id=run_id, stage="OPTIONAL_ACTIVATION_CODEBOOKS", reason=codebook_reason),
        "codebook_size": "UNAVAILABLE",
        "codebook_block_width": "UNAVAILABLE",
        "lookup_bytes": "",
        "static_bytes": "",
        "static_gib": "",
    }]
    heldout = [{
        **_unavailable_base(run_id=run_id, stage="STAGE_H_FRESH_HELDOUT", reason=heldout_reason),
        "metric": "all_required_heldout_metrics",
        "estimate": "",
        "lower_95": "",
        "upper_95": "",
    }]
    gpu = [{
        **_unavailable_base(run_id=run_id, stage="STAGE_I_GPU_POC", reason=gpu_reason),
        "kernel_id": "K1-K6",
        "kernel_name": "complete_GPU_only_exact_row_pipeline",
        "hardware": "last_observed_RTX_PRO_4500_Blackwell_32623_MiB_not_used_for_pilot",
        "kernel_time_ms": "",
        "h2d_time_ms": "",
        "compaction_time_ms": "",
        "occupancy": "",
        "effective_bytes": "",
        "rows_repaired": "",
    }]
    frozen = [{
        **_unavailable_base(run_id=run_id, stage="FREEZE_VALIDATION_OPERATING_POINT", reason=frozen_reason),
        "field": "frozen",
        "value": "false",
        "freeze_sha256": "UNAVAILABLE_NOT_FROZEN",
        "frozen": False,
    }]
    resource = [
        {
            **_observed_base(run_id=run_id, grade="OFFLINE RESOURCE DIAGNOSTIC", stage="K2_all_widths", status="OBSERVED_PARTIAL_RESOURCE_ACCOUNTING"),
            "stage": "genuine_K2_all_widths_offline_CPU_reference",
            "hardware": "local_CPU;_exact_model_not_recorded_in_run_summary",
            "wall_seconds": 571.0030139999999,
            "cpu_seconds": "",
            "peak_ram_bytes": "",
            "peak_vram_bytes": "",
            "read_bytes": "",
            "written_bytes": "",
            "billable_cost": "",
        },
        {
            **_observed_base(run_id=run_id, grade="OFFLINE RESOURCE DIAGNOSTIC", layer=39, block_width=32, encoding="float64_directed_block_norms", stage="exact_block", status="OBSERVED_PARTIAL_RESOURCE_ACCOUNTING"),
            "stage": "exact_block_full_2048_rows_all_policies_offline_CPU_reference",
            "hardware": "local_CPU;_exact_model_not_recorded_in_run_summary",
            "wall_seconds": 302.81859749999967,
            "cpu_seconds": "",
            "peak_ram_bytes": "",
            "peak_vram_bytes": "",
            "read_bytes": "",
            "written_bytes": "",
            "billable_cost": "",
        },
        {
            **_observed_base(run_id=run_id, grade="REPORTING RESOURCE DIAGNOSTIC", stage="final_analysis", status="OBSERVED_PARTIAL_RESOURCE_ACCOUNTING"),
            "stage": "final_analysis_tables_and_SVG",
            "hardware": "local_CPU_standard_library_and_NumPy",
            "wall_seconds": final_wall_seconds,
            "cpu_seconds": final_cpu_seconds,
            "peak_ram_bytes": "",
            "peak_vram_bytes": "",
            "read_bytes": "",
            "written_bytes": "",
            "billable_cost": "",
        },
        {
            **_unavailable_base(run_id=run_id, stage="STAGE_I_GPU_POC", reason=gpu_reason),
            "stage": "GPU_pilot",
            "hardware": "last_observed_RTX_PRO_4500_Blackwell_32623_MiB",
            "wall_seconds": "",
            "cpu_seconds": "",
            "peak_ram_bytes": "",
            "peak_vram_bytes": "",
            "read_bytes": "",
            "written_bytes": "",
            "billable_cost": "",
        },
    ]
    return {
        "validation_selection.csv": validation,
        "codebook_results.csv": codebook_results,
        "codebook_storage.csv": codebook_storage,
        "heldout_results.csv": heldout,
        "gpu_kernel_results.csv": gpu,
        "frozen_operating_point.csv": frozen,
        "resource_usage.csv": resource,
    }


def generate_plots(
    *,
    plot_dir: Path,
    table_dir: Path,
    pareto_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    ambiguity = [row for row in read_csv_rows(table_dir / "ambiguity_by_layer_stage.csv") if _is_observed(row)]
    traffic = [row for row in read_csv_rows(table_dir / "runtime_traffic.csv") if _is_observed(row)]
    cancellation = [row for row in read_csv_rows(table_dir / "cancellation_by_layer.csv") if _is_observed(row)]
    slack = [row for row in read_csv_rows(table_dir / "sealing_slack.csv") if _is_observed(row)]
    expert = [row for row in read_csv_rows(table_dir / "per_expert_sealing.csv") if _is_observed(row)]
    aggregate = [row for row in read_csv_rows(table_dir / "routed_aggregate_sealing.csv") if _is_observed(row)]
    post = [row for row in read_csv_rows(table_dir / "post_residual_sealing.csv") if _is_observed(row)]
    page = [row for row in read_csv_rows(table_dir / "page_traffic.csv") if _is_observed(row)]
    runs = [row for row in read_csv_rows(table_dir / "row_runs.csv") if _is_observed(row)]
    d4 = [row for row in read_csv_rows(table_dir / "d4_refinement.csv") if _is_observed(row)]
    d6 = [row for row in read_csv_rows(table_dir / "d6_refinement.csv") if _is_observed(row)]
    exact_block = [row for row in read_csv_rows(table_dir / "exact_block_refinement.csv") if _is_observed(row)]
    manifest: list[dict[str, Any]] = []

    def record(path: Path, *, status: str, grade: str, layers: str, width: str, stages: str, split: str = "smoke", sequences: int = 1, tokens: int = 1, target: str = "float32", heldout: str = "false") -> None:
        required = [f"Evidence: {grade}", f"split={split}", f"layers={layers}", f"block width={width}", f"target dtype={target}", f"stage={stages}", f"heldout_opened={heldout}"]
        validate_svg(path, required_fragments=required)
        manifest.append({"filename": path.name, "status": status, "evidence_grade": grade, "split": split, "sequence_count": sequences, "token_count": tokens, "layers": layers, "block_width": width, "target_dtype": target, "refinement_stage": stages, "heldout_opened": heldout, "sha256": sha256_file(path)})

    meta_best = _metadata_lines(grade="GRADE B1 exact-activation local certificate", layers="38,39 only", block_width="512", stages="R0,D4,D6,Q8")
    best = [row for row in ambiguity if row["block_width"] == "512" and row["norm_encoding"] == BEST_ENCODING]
    layer_labels = ["38", "39"]
    by_stage = {stage: [_number(next(row["ambiguity_fraction"] for row in best if row["layer"] == layer and row["refinement_stage"] == stage)) for layer in layer_labels] for stage in ("R0", "D4", "D6", "Q8")}
    p = plot_dir / "ambiguity_fraction_vs_layer.svg"
    write_line_plot(p, title="Ambiguity fraction versus available layer", description="Only authenticated layers 38 and 39; no all-layer extrapolation.", metadata=meta_best, x_labels=layer_labels, series=by_stage, y_label="ambiguous coordinates / 2048")
    record(p, status="OBSERVED_TWO_LAYER_ONLY", grade="GRADE B1 exact-activation local certificate", layers="38,39 only", width="512", stages="R0,D4,D6,Q8")

    p = plot_dir / "ambiguity_fraction_by_refinement_stage.svg"
    write_bar_plot(p, title="Ambiguity fraction by refinement stage", description="D4 and D6 seal no coordinates; Q8 fallback repairs all.", metadata=meta_best, categories=["R0", "D4", "D6", "Q8"], series={f"layer {layer}": [_number(next(row["ambiguity_fraction"] for row in best if row["layer"] == layer and row["refinement_stage"] == stage)) for stage in ("R0", "D4", "D6", "Q8")] for layer in layer_labels}, y_label="ambiguity fraction")
    record(p, status="OBSERVED_TWO_LAYER_ONLY", grade="GRADE B1 exact-activation local certificate", layers="38,39 only", width="512", stages="R0,D4,D6,Q8")

    stage_rows = [row for row in ambiguity if row["refinement_stage"] == "D6" and row["norm_encoding"] == BEST_ENCODING]
    p50 = []; p95 = []
    for width in WIDTHS:
        values = [_number(row["ambiguity_fraction"]) for row in stage_rows if row["block_width"] == str(width)]
        p50.append(float(np.quantile(values, .5))); p95.append(float(np.quantile(values, .95)))
    meta_width = _metadata_lines(grade="GRADE B1 exact-activation local certificate", layers="38,39 only", block_width="sweep 512..1", stages="D6")
    p = plot_dir / "p50_p95_ambiguity_vs_block_width.svg"
    write_line_plot(p, title="p50/p95 ambiguity versus block width", description="Percentiles are across two available layers within one sequence, not independent language samples.", metadata=meta_width, x_labels=[str(w) for w in WIDTHS], series={"p50": p50, "p95": p95}, y_label="ambiguity fraction")
    record(p, status="OBSERVED_TWO_LAYER_ONLY", grade="GRADE B1 exact-activation local certificate", layers="38,39 only", width="sweep 512..1", stages="D6")

    p = plot_dir / "zero_repair_layer_rate.svg"
    write_bar_plot(p, title="Zero-repair layer rate", description="No available layer reaches zero fallback before authoritative Q8 repair.", metadata=meta_best, categories=["R0", "D4", "D6"], series={"zero-repair fraction": [0, 0, 0]}, y_label="fraction of available layers")
    record(p, status="OBSERVED_TWO_LAYER_ONLY", grade="GRADE B1 exact-activation local certificate", layers="38,39 only", width="512", stages="R0,D4,D6")

    loc_series: dict[str, list[float]] = {"expert mean E": [], "aggregate A": [], "post-add H": []}
    for layer in layer_labels:
        filt = lambda row: row["layer"] == layer and row["block_width"] == "512" and row["norm_encoding"] == BEST_ENCODING and row["refinement_stage"] == "R0"
        loc_series["expert mean E"].append(mean(_number(row["ambiguity_fraction"]) for row in expert if filt(row)))
        loc_series["aggregate A"].append(_number(next(row["ambiguity_fraction"] for row in aggregate if filt(row))))
        loc_series["post-add H"].append(_number(next(row["ambiguity_fraction"] for row in post if filt(row))))
    p = plot_dir / "per_expert_vs_aggregate_vs_post_residual_sealing.svg"
    write_bar_plot(p, title="Per-expert versus aggregate versus post-residual sealing", description="Aggregation and the authoritative residual addition do not seal any coordinate at R0.", metadata=_metadata_lines(grade="GRADE B1 continuous certificate", layers="38,39 only", block_width="512", stages="R0 at E,A,H"), categories=layer_labels, series=loc_series, y_label="ambiguity fraction")
    record(p, status="OBSERVED_TWO_LAYER_ONLY", grade="GRADE B1 continuous certificate", layers="38,39 only", width="512", stages="R0 at E,A,H")

    slack_sel = [row for row in slack if row["block_width"] == "32" and row["norm_encoding"] == "float32_upward"]
    qs: dict[str, list[float]] = {"p10": [], "p50": [], "p90": []}
    for stage in ("R0", "D4", "D6"):
        values = [_number(row["sealing_slack"]) for row in slack_sel if row["refinement_stage"] == stage]
        for name, q in (("p10", .1), ("p50", .5), ("p90", .9)):
            qs[name].append(float(np.quantile(values, q)))
    meta_slack = _metadata_lines(grade="GRADE B1 continuous certificate", layers="38,39 only", block_width="32", stages="R0,D4,D6")
    p = plot_dir / "sealing_slack_distributions.svg"
    write_line_plot(p, title="Sealing-slack distributions", description="All displayed quantiles remain below zero.", metadata=meta_slack, x_labels=["R0", "D4", "D6"], series=qs, y_label="clearance minus radius", include_zero=False)
    record(p, status="OBSERVED_TWO_LAYER_ONLY", grade="GRADE B1 continuous certificate", layers="38,39 only", width="32", stages="R0,D4,D6")

    wrong = []; wide = []
    for stage in ("R0", "D4", "D6"):
        rows = [row for row in slack_sel if row["refinement_stage"] == stage]
        wrong.append(sum(row["centre_cell_status"] == "wrong" for row in rows) / len(rows))
        wide.append(sum(row["failure_class"] == "bound_too_wide" for row in rows) / len(rows))
    p = plot_dir / "wrong_centre_vs_loose_bound_cases.svg"
    write_bar_plot(p, title="Wrong-centre versus loose-bound cases", description="The smoke classification marks every coordinate centre as outside the authoritative target cell.", metadata=meta_slack, categories=["R0", "D4", "D6"], series={"centre wrong": wrong, "correct centre / bound wide": wide}, y_label="fraction of coordinates")
    record(p, status="OBSERVED_TWO_LAYER_ONLY", grade="GRADE B1 continuous certificate", layers="38,39 only", width="32", stages="R0,D4,D6")

    canc_meta = _metadata_lines(grade="GRADE B diagnostic oracle (not deployable)", layers="38,39 only", block_width="sweep 512..1", stages="R0 cancellation decomposition")
    for field, filename, title in (("within_block_gain", "within_block_cauchy_gap.svg", "Within-block Cauchy gap"), ("cross_block_gain", "cross_block_cancellation.svg", "Cross-block cancellation gain"), ("cross_expert_gain", "cross_expert_cancellation.svg", "Cross-expert cancellation gain")):
        series = {f"layer {layer}": [_number(next(row[field] for row in cancellation if row["layer"] == layer and row["block_width"] == str(width))) for width in WIDTHS] for layer in layer_labels}
        p = plot_dir / filename
        write_line_plot(p, title=title, description="Post-hoc exact signed diagnostic; never used to shrink deployment bounds.", metadata=canc_meta, x_labels=[str(w) for w in WIDTHS], series=series, y_label="gain ratio ×")
        record(p, status="OBSERVED_DIAGNOSTIC_ONLY", grade="GRADE B diagnostic oracle (not deployable)", layers="38,39 only", width="sweep 512..1", stages="R0 cancellation decomposition")

    d4_best = [row for row in d4 if row["block_width"] == "512" and row["norm_encoding"] == BEST_ENCODING]
    d6_best = [row for row in d6 if row["block_width"] == "512" and row["norm_encoding"] == BEST_ENCODING]
    p = plot_dir / "cancellation_recovered_by_d4_d6.svg"
    write_bar_plot(p, title="Signed information recovered by D4/D6", description="Shows median centre movement and radius reduction; no cancellation-only attribution or sealing benefit is claimed.", metadata=_metadata_lines(grade="GRADE B1 signed refinement diagnostic", layers="38,39 only", block_width="512", stages="D4,D6"), categories=["D4", "D6"], series={"median |centre movement|": [mean(_number(r["signed_centre_change"]) for r in d4_best), mean(_number(r["signed_centre_change"]) for r in d6_best)], "median radius reduction": [mean(_number(r["radius_reduction"]) for r in d4_best), mean(_number(r["radius_reduction"]) for r in d6_best)]}, y_label="continuous value units")
    record(p, status="OBSERVED_TWO_LAYER_ONLY", grade="GRADE B1 signed refinement diagnostic", layers="38,39 only", width="512", stages="D4,D6")

    tr_f16 = [row for row in traffic if row["norm_encoding"] == BEST_ENCODING]
    exact = [mean(_number(row["exact_row_bytes"]) for row in tr_f16 if row["block_width"] == str(w)) / (1024**2) for w in WIDTHS]
    p = plot_dir / "exact_row_bytes_vs_ambiguity_fraction.svg"
    write_line_plot(p, title="Exact-row bytes versus ambiguity fraction", description="D6 ambiguity remains 1.0, hence final-band bytes stay at 2 MiB per layer.", metadata=_metadata_lines(grade="traffic model from Grade-B1 masks", layers="38,39 only", block_width="sweep 512..1", stages="D6→Q8"), x_labels=[str(w) for w in WIDTHS], series={"exact-row MiB": exact, "D6 ambiguity": p50}, y_label="MiB or fraction (direct labels)")
    record(p, status="OBSERVED_TRAFFIC_MODEL", grade="traffic model from Grade-B1 masks", layers="38,39 only", width="sweep 512..1", stages="D6→Q8")

    meta_bytes = _metadata_lines(grade="traffic model from Grade-B1 masks", layers="38,39 only", block_width="sweep 512..1", stages="cascade")
    for field, divisor, filename, title, ylabel in (("metadata_bytes", 1024, "metadata_bytes_vs_block_width.svg", "Metadata bytes versus block width", "KiB per layer"), ("ratio_to_six_bit", 1, "total_traffic_vs_six_bit_residual.svg", "Total traffic versus complete six-bit residual", "logical traffic ratio"), ("ratio_to_q8", 1, "total_traffic_vs_q8.svg", "Total traffic versus complete Q8 DOWN", "logical traffic ratio")):
        series = {encoding: [mean(_number(row[field]) for row in traffic if row["block_width"] == str(w) and row["norm_encoding"] == encoding) / divisor for w in WIDTHS] for encoding in ENCODINGS}
        p = plot_dir / filename
        write_line_plot(p, title=title, description="Available two-layer screening traffic; all rows survive to Q8.", metadata=meta_bytes, x_labels=[str(w) for w in WIDTHS], series=series, y_label=ylabel)
        record(p, status="OBSERVED_TRAFFIC_MODEL", grade="traffic model from Grade-B1 masks", layers="38,39 only", width="sweep 512..1", stages="cascade")

    page_best = [row for row in page if row["block_width"] == "512" and row["norm_encoding"] == BEST_ENCODING]
    run_best = [row for row in runs if row["block_width"] == "512" and row["norm_encoding"] == BEST_ENCODING]
    categories = ["D4", "D6", "Q8"]
    p = plot_dir / "row_run_and_page_amplification_distributions.svg"
    write_bar_plot(p, title="Row-run and page-amplification distributions", description="Every stage is one contiguous 2,048-row run per layer; index staging raises page amplification slightly above one.", metadata=_metadata_lines(grade="traffic model from Grade-B1 masks", layers="38,39 only", block_width="512", stages="D4,D6,Q8"), categories=categories, series={"page read amplification ×": [mean(_number(r["read_amplification"]) for r in page_best if r["refinement_stage"] == s) for s in categories], "contiguous runs": [mean(_number(r["contiguous_runs"]) for r in run_best if r["refinement_stage"] == s) for s in categories]}, y_label="ratio or run count")
    record(p, status="OBSERVED_PHYSICAL_TRAFFIC", grade="traffic model from Grade-B1 masks", layers="38,39 only", width="512", stages="D4,D6,Q8")

    p = plot_dir / "storage_vs_runtime_pareto_frontier.svg"
    series = {encoding: [float(next(row["runtime_ratio_to_six_bit"] for row in pareto_rows if row["block_width"] == w and row["norm_encoding"] == encoding)) for w in WIDTHS] for encoding in ENCODINGS}
    write_line_plot(p, title="Storage-versus-runtime Pareto screening", description="X labels are block widths; all candidates exceed the complete six-bit runtime baseline, so none is a beneficial frontier point.", metadata=_metadata_lines(grade="static derivation + traffic model from Grade-B1 masks", layers="38,39 only runtime / all 40 static", block_width="sweep 512..1", stages="cascade"), x_labels=[str(w) for w in WIDTHS], series=series, y_label="runtime ratio to six-bit")
    record(p, status="OBSERVED_SCREENING_NOT_VALIDATION", grade="static derivation + traffic model from Grade-B1 masks", layers="38,39 only runtime / all 40 static", width="sweep 512..1", stages="cascade")

    policies = ("largest_bound_contribution", "expert_major_contiguous", "block_major_contiguous", "byte_normalized_greedy", "oracle_signed_diagnostic")
    p = plot_dir / "exact_block_refinement.svg"
    write_bar_plot(p, title="Full exact-block refinement", description="All 2,048 rows and every policy require all 128 expert/block candidates (3,072 logical bytes) before sealing.", metadata=_metadata_lines(grade="GRADE B1; oracle policy Grade B diagnostic", layers="39 only", block_width="32", stages="exact blocks from R0"), categories=["largest", "expert-major", "block-major", "byte-greedy", "oracle"], series={"p50 blocks": [median(_number(r["blocks_fetched"]) for r in exact_block if r["policy"] == policy) for policy in policies], "p95 blocks": [float(np.quantile([_number(r["blocks_fetched"]) for r in exact_block if r["policy"] == policy], .95)) for policy in policies]}, y_label="blocks fetched / 128")
    record(p, status="OBSERVED_FULL_2048_ROWS", grade="GRADE B1; oracle policy Grade B diagnostic", layers="39 only", width="32", stages="exact blocks from R0")

    statuses = [
        ("all_layer_ambiguity_unavailable.svg", "All-layer ambiguity distribution", "authenticated all-40-layer trace does not exist; only layers 38 and 39 are available", "all 40 unavailable"),
        ("activation_codebooks_unavailable.svg", "Activation-codebook results", "conditional stage not justified because D4/D6 sealed zero rows and f remained 1.0", "unavailable"),
        ("heldout_evaluation_unavailable.svg", "Fresh held-out evaluation", "operating point is not frozen and held-out data was not opened", "unavailable"),
        ("validation_vs_heldout.svg", "Validation versus held-out", "neither a whole-sequence validation run nor a fresh held-out run was authorized or opened", "unavailable"),
    ]
    for filename, title, reason, layers in statuses:
        p = plot_dir / filename
        meta = _metadata_lines(grade="UNAVAILABLE_NOT_RUN", layers=layers, block_width="UNAVAILABLE", stages="UNAVAILABLE_NOT_RUN", split="UNAVAILABLE_NOT_OPENED", sequences=0, tokens=0, target_dtype="UNAVAILABLE")
        write_status_plot(p, title=title, status="UNAVAILABLE_NOT_RUN", reason=reason, metadata=meta)
        record(p, status="UNAVAILABLE_NOT_RUN", grade="UNAVAILABLE_NOT_RUN", layers=layers, width="UNAVAILABLE", stages="UNAVAILABLE_NOT_RUN", split="UNAVAILABLE_NOT_OPENED", sequences=0, tokens=0, target="UNAVAILABLE")
    return manifest


def run(*, run_id: str = DEFAULT_RUN_ID) -> dict[str, Any]:
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    artifact_tables = WORK_DIR / "artifacts" / "tables"
    run_dir = make_run_directory("final_analysis", run_id)
    checkpoint_dir = run_dir / "checkpoints"
    scaffold_required_tables(run_dir / "tables", run_id=run_id, reason="stage_not_part_of_final_analysis")

    required_inputs = [
        "ambiguity_by_layer_stage.csv", "runtime_traffic.csv", "page_traffic.csv",
        "ambiguity_by_token.csv", "cancellation_by_layer.csv", "sealing_slack.csv",
        "per_expert_sealing.csv", "routed_aggregate_sealing.csv",
        "post_residual_sealing.csv", "row_runs.csv", "d4_refinement.csv",
        "d6_refinement.csv", "exact_block_refinement.csv",
    ]
    input_hashes = {name: sha256_file(artifact_tables / name) for name in required_inputs}
    write_json(checkpoint_dir / "input_table_hashes_before.json", input_hashes)
    refresh = refresh_physical_traffic(artifact_tables, checkpoint_dir)

    confidence_rows, bootstrap_checkpoint = build_confidence_rows(run_id=run_id, table_dir=artifact_tables)
    static_rows, pareto_rows = build_static_and_pareto_rows(run_id=run_id, table_dir=artifact_tables)
    provisional_wall = time.perf_counter() - wall_start
    provisional_cpu = time.process_time() - cpu_start
    status_tables = build_status_tables(
        run_id=run_id,
        pareto_rows=pareto_rows,
        final_wall_seconds=provisional_wall,
        final_cpu_seconds=provisional_cpu,
    )
    generated_tables: dict[str, Sequence[Mapping[str, Any]]] = {
        "confidence_intervals.csv": confidence_rows,
        "static_storage.csv": static_rows,
        "storage_pareto.csv": pareto_rows,
        **status_tables,
    }
    for filename, rows in generated_tables.items():
        _write_table(artifact_tables / filename, filename, rows)
        _write_table(run_dir / "tables" / filename, filename, rows)

    plot_manifest = generate_plots(
        plot_dir=WORK_DIR / "plots",
        table_dir=artifact_tables,
        pareto_rows=pareto_rows,
    )
    for plot in plot_manifest:
        source = WORK_DIR / "plots" / plot["filename"]
        write_text(run_dir / "plots" / plot["filename"], source.read_text(encoding="utf-8"))
    manifest_columns = (
        "filename", "status", "evidence_grade", "split", "sequence_count",
        "token_count", "layers", "block_width", "target_dtype",
        "refinement_stage", "heldout_opened", "sha256",
    )
    write_csv(WORK_DIR / "plots" / "plot_manifest.csv", manifest_columns, plot_manifest)
    write_csv(run_dir / "plots" / "plot_manifest.csv", manifest_columns, plot_manifest)

    write_json(checkpoint_dir / "bootstrap_2000_whole_sequence.json", bootstrap_checkpoint)
    after_hashes = {name: sha256_file(artifact_tables / name) for name in required_inputs}
    write_json(checkpoint_dir / "input_table_hashes_after.json", after_hashes)
    changed_inputs = sorted(name for name in required_inputs if input_hashes[name] != after_hashes[name])
    expected_changed = {"runtime_traffic.csv", "page_traffic.csv", "ambiguity_by_token.csv"}
    if set(changed_inputs) not in (expected_changed, set()):
        raise RuntimeError(f"unexpected core-table mutation set: {changed_inputs}")

    best = min(pareto_rows, key=lambda row: float(row["runtime_ratio_to_six_bit"]))
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    summary = {
        "schema": "rankbounds-final-two-layer-analysis-v1",
        "run_id": run_id,
        "status": "pass",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": TRACE_SHA256,
        "available_scope": {"sequences": 1, "tokens": 1, "layers": [38, 39]},
        "all_layer_scope": "UNAVAILABLE_NOT_RUN",
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "cluster_unit": "whole_sequence",
            "cluster_count": 1,
            "degenerate": True,
            "interpretation": "zero-width intervals do not estimate language-population uncertainty",
        },
        "physical_traffic_refresh": refresh,
        "best_screening_candidate_not_validation": {
            "operating_point": best["operating_point"],
            "runtime_ratio_to_six_bit": best["runtime_ratio_to_six_bit"],
            "runtime_bytes_per_layer": best["runtime_bytes"],
            "static_gib": best["static_gib"],
        },
        "screening_verdict": "INEFFECTIVE",
        "reason": "every row survives R0, D4, and D6; best logical traffic exceeds complete six-bit residual",
        "static_storage_trade": "NO_USEFUL_RETURN",
        "storage_budget_evaluation": {
            "1x_model_size": {"candidates_within_budget": sum(float(row["ratio_to_model_size"]) <= 1 for row in pareto_rows), "candidate_count": len(pareto_rows)},
            "3x_model_size": {"candidates_within_budget": sum(float(row["ratio_to_model_size"]) <= 3 for row in pareto_rows), "candidate_count": len(pareto_rows)},
            "10x_model_size": {"candidates_within_budget": sum(float(row["ratio_to_model_size"]) <= 10 for row in pareto_rows), "candidate_count": len(pareto_rows)},
            "30x_model_size": {"candidates_within_budget": sum(float(row["ratio_to_model_size"]) <= 30 for row in pareto_rows), "candidate_count": len(pareto_rows)},
        },
        "codebooks": "UNAVAILABLE_NOT_RUN_STOP_RULE",
        "heldout": "UNAVAILABLE_NOT_RUN_NOT_OPENED",
        "gpu_pilot": "UNAVAILABLE_NOT_RUN_POD_POWERED_OFF",
        "plot_count": len(plot_manifest),
        "observed_plot_count": sum(plot["status"] != "UNAVAILABLE_NOT_RUN" for plot in plot_manifest),
        "unavailable_status_plot_count": sum(plot["status"] == "UNAVAILABLE_NOT_RUN" for plot in plot_manifest),
        "core_tables_changed_only_for_physical_accounting": changed_inputs,
        "heldout_opened": False,
        "wall_seconds": wall_seconds,
        "cpu_seconds": cpu_seconds,
    }
    resolved = {
        "schema": "rankbounds-final-analysis-resolved-config-v1",
        "run_id": run_id,
        "smoke_run_id": SMOKE_RUN_ID,
        "exact_block_run_id": EXACT_BLOCK_RUN_ID,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "best_screening_width": BEST_WIDTH,
        "best_screening_encoding": BEST_ENCODING,
        "plot_format": "SVG",
        "heldout_opened": False,
    }
    provenance = {
        "schema": "rankbounds-final-analysis-provenance-v1",
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": TRACE_SHA256,
        "input_hashes_before": input_hashes,
        "input_hashes_after": after_hashes,
        "intentional_physical_accounting_changes": changed_inputs,
        "analysis_source_sha256": sha256_file(Path(__file__)),
        "heldout_opened": False,
    }
    write_json(run_dir / "resolved_config.json", resolved)
    write_json(run_dir / "provenance.json", provenance)
    write_json(run_dir / "summary.json", summary)
    write_text(
        run_dir / "STATUS.md",
        "# Final analysis status\n\nStatus: `PASS` for the available two-layer analysis.\n\n"
        "Scientific scope remains layers 38 and 39 of one authenticated sequence. "
        "All-layer, validation, held-out, codebook, and GPU timing claims are unavailable.\n",
    )
    write_text(
        run_dir / "REPORT.md",
        "# Final two-layer analysis\n\n"
        "The complete two-layer sweep is mathematically sound but economically ineffective: "
        "R0, D4, and D6 each leave all 2,048 coordinates ambiguous in both available layers. "
        "Full Q8 fallback reconstructs the mixed vectors exactly. The lowest observed logical "
        f"traffic ratio is {float(best['runtime_ratio_to_six_bit']):.6f} of the complete six-bit baseline.\n\n"
        "The 95% intervals are degenerate because only one whole-sequence cluster is available; "
        "they are not population uncertainty estimates.\n",
    )
    write_text(run_dir / "logs" / "final_analysis.log", json.dumps(summary, sort_keys=True) + "\n")
    write_text(run_dir / "failures" / "README.md", "No final-analysis execution failure. Unavailable stages are recorded in status tables.\n")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    args = parser.parse_args(argv)
    summary = run(run_id=args.run_id)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Dependency-free, evidence-only SVG plots for a completed screening run.

This module deliberately uses only the Python standard library.  It consumes
post-processed CSV tables, partitions them into scientifically coherent
operating points, and writes a plot only when the table contains the evidence
needed for that plot.  Missing, header-only, or insufficiently granular data
is recorded in ``plot_availability.csv`` rather than represented by a
placeholder graphic.

Run it directly with::

    python -m rankbounds_nvme.screening_plots --run-dir <RUN_DIR>

Use explicit filters (especially ``--split validation`` or ``--split test``)
when a compact plot suite is preferred.  Without filters, separate plots are
generated for every coherent operating-point group; train, validation, and
test evidence are never merged.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
from typing import Any


CONFIG_KEYS = (
    "split",
    "evidence_grade",
    "codec",
    "basis_method",
    "rank",
    "coefficient_precision",
    "target_dtype",
)

VISIBLE_KEYS = (
    "split",
    "evidence_grade",
    "codec",
    "basis_method",
    "coefficient_precision",
    "target_dtype",
)

PLOT_FAMILIES = (
    "unresolved_fraction_vs_rank",
    "complete_vector_seal_fraction_vs_rank",
    "gate_up_joint_seal_fraction_vs_rank",
    "down_expert_vs_down_aggregate",
    "first_seal_rank_histogram",
    "fallback_row_histogram",
    "fallback_bytes_per_token_distribution",
    "total_bytes_vs_rank",
    "total_bytes_vs_sealed_fraction",
    "traffic_pareto_frontier",
    "per_layer_rank_needed_heatmap",
    "per_layer_fallback_byte_heatmap",
    "hard_expert_concentration_curve",
    "error_budget_stacked",
    "codec_comparison",
    "basis_method_comparison",
    "coefficient_precision_comparison",
    "ideal_geometry_vs_deployable_metadata",
    "seal_deficit_vs_rank",
    "routing_weight_vs_sealing_difficulty",
    "activation_norm_vs_sealing_difficulty",
    "nvme_reads_and_wall_time_per_token",
)

AVAILABILITY_COLUMNS = (
    "family",
    "status",
    "svg_path",
    "source_tables",
    "split",
    "evidence_grade",
    "codec",
    "basis_method",
    "coefficient_precision",
    "target_dtype",
    "sample_count",
    "sample_count_kind",
    "reason",
)

_COLORS = (
    "#2563eb",
    "#dc2626",
    "#059669",
    "#7c3aed",
    "#d97706",
    "#0891b2",
    "#be185d",
    "#4b5563",
)


class ScreeningPlotError(ValueError):
    """Raised for invalid evidence or a conflicting immutable output."""


class EvidenceUnavailable(ScreeningPlotError):
    """Raised when a plot cannot honestly be supported by available tables."""


@dataclass(frozen=True, slots=True)
class Series:
    label: str
    points: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class PlotPlan:
    family: str
    title: str
    kind: str
    configuration: Mapping[str, str]
    sample_count: int
    sample_count_kind: str
    source_tables: tuple[str, ...]
    x_label: str
    y_label: str
    series: tuple[Series, ...] = ()
    categories: tuple[str, ...] = ()
    stacks: tuple[tuple[str, tuple[float, ...]], ...] = ()
    heat_columns: tuple[str, ...] = ()
    heat_rows: tuple[str, ...] = ()
    heat_values: tuple[tuple[float | None, ...], ...] = ()
    heat_labels: tuple[tuple[str, ...], ...] = ()
    y_domain: tuple[float, float] | None = None
    y_scale: str = "linear"
    note: str = ""


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _number(value: object, *, name: str) -> float:
    text = str(value).strip()
    if not text:
        raise EvidenceUnavailable(f"{name} is blank")
    try:
        result = float(text)
    except ValueError as exc:
        raise EvidenceUnavailable(f"{name} is not numeric: {text!r}") from exc
    if not math.isfinite(result):
        raise EvidenceUnavailable(f"{name} is nonfinite")
    return result


def _integer(value: object, *, name: str) -> int:
    result = _number(value, name=name)
    rounded = int(result)
    if result != rounded:
        raise EvidenceUnavailable(f"{name} is not an integer: {result}")
    return rounded


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _format_number(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000_000:
        return f"{value / 1_000_000_000:.3g}G"
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.3g}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:.3g}k"
    if magnitude != 0 and magnitude < 0.001:
        return f"{value:.2e}"
    return f"{value:.4g}"


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return cleaned[:48] or "plot"


def _atomic_write(path: Path, payload: bytes, *, replace: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == payload:
            return
        if not replace:
            raise ScreeningPlotError(
                f"refusing to replace different immutable output: {path}"
            )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


class _Tables:
    def __init__(
        self,
        tables_dir: Path,
        filters: Mapping[str, str],
    ) -> None:
        self.tables_dir = tables_dir
        self.filters = dict(filters)
        self._cache: dict[str, tuple[tuple[str, ...], list[dict[str, str]]]] = {}

    def read(
        self,
        filename: str,
        required: Iterable[str],
        *,
        allow_empty: bool = False,
    ) -> list[dict[str, str]]:
        if filename not in self._cache:
            path = self.tables_dir / filename
            if not path.is_file():
                raise EvidenceUnavailable(f"{filename} is absent")
            try:
                with path.open(newline="", encoding="utf-8") as stream:
                    reader = csv.DictReader(stream)
                    if reader.fieldnames is None:
                        raise EvidenceUnavailable(f"{filename} has no header")
                    header = tuple(reader.fieldnames)
                    if len(header) != len(set(header)):
                        raise EvidenceUnavailable(
                            f"{filename} has duplicate columns"
                        )
                    rows = [
                        {
                            str(key): "" if value is None else str(value).strip()
                            for key, value in row.items()
                        }
                        for row in reader
                    ]
            except (OSError, UnicodeError, csv.Error) as exc:
                raise EvidenceUnavailable(
                    f"{filename} could not be read: {exc}"
                ) from exc
            self._cache[filename] = (header, rows)

        header, rows = self._cache[filename]
        needed = tuple(dict.fromkeys((*CONFIG_KEYS, *tuple(required))))
        missing = [column for column in needed if column not in header]
        if missing:
            raise EvidenceUnavailable(
                f"{filename} is missing columns: {', '.join(missing)}"
            )
        filtered = [
            row
            for row in rows
            if all(row.get(key, "") == value for key, value in self.filters.items())
        ]
        if not filtered and not allow_empty:
            qualifier = (
                " after the requested filters" if self.filters else ""
            )
            raise EvidenceUnavailable(
                f"{filename} is header-only or has no evidence{qualifier}"
            )
        for row_index, row in enumerate(filtered, start=2):
            for key in CONFIG_KEYS:
                if not row.get(key, ""):
                    raise EvidenceUnavailable(
                        f"{filename}:{row_index} has blank {key}"
                    )
        return filtered

    def exists(self, filename: str) -> bool:
        return (self.tables_dir / filename).is_file()


def _partitions(
    rows: Sequence[dict[str, str]],
    *,
    varying: Iterable[str] = (),
) -> list[list[dict[str, str]]]:
    variable = set(varying)
    fixed = tuple(key for key in CONFIG_KEYS if key not in variable)
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in fixed)].append(row)
    return [grouped[key] for key in sorted(grouped)]


def _configuration(
    rows: Sequence[dict[str, str]],
    *,
    varying: Iterable[str] = (),
) -> dict[str, str]:
    variable = set(varying)
    result: dict[str, str] = {}
    for key in CONFIG_KEYS:
        values = sorted({row[key] for row in rows})
        if not values:
            raise EvidenceUnavailable(f"no values for {key}")
        if len(values) == 1:
            result[key] = values[0]
        elif key in variable:
            axis = "x-axis" if key == "rank" else "shown series"
            result[key] = f"multiple ({axis})"
        else:
            raise EvidenceUnavailable(
                f"unlabelled mixed {key}: {', '.join(values)}"
            )
    return result


def _sample_count(
    rows: Sequence[dict[str, str]],
    support_column: str,
    *,
    repeated_by: str | None = None,
) -> int:
    if repeated_by is None:
        total = sum(
            _integer(row[support_column], name=support_column) for row in rows
        )
    else:
        by_repeat: dict[str, int] = defaultdict(int)
        for row in rows:
            by_repeat[row[repeated_by]] += _integer(
                row[support_column], name=support_column
            )
        total = max(by_repeat.values(), default=0)
    if total <= 0:
        raise EvidenceUnavailable(
            f"{support_column} does not provide positive sample support"
        )
    return total


def _weighted_series(
    rows: Sequence[dict[str, str]],
    *,
    x_column: str,
    y_column: str,
    weight_column: str,
    series_column: str,
) -> tuple[Series, ...]:
    totals: dict[tuple[str, float], list[float]] = defaultdict(
        lambda: [0.0, 0.0]
    )
    for row in rows:
        x = _number(row[x_column], name=x_column)
        y = _number(row[y_column], name=y_column)
        weight = _number(row[weight_column], name=weight_column)
        if weight < 0:
            raise EvidenceUnavailable(f"{weight_column} contains a negative value")
        key = (row[series_column], x)
        totals[key][0] += y * weight
        totals[key][1] += weight
    by_series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (label, x), (weighted, weight) in totals.items():
        if weight > 0:
            by_series[label].append((x, weighted / weight))
    series = tuple(
        Series(label, tuple(sorted(points)))
        for label, points in sorted(by_series.items())
        if points
    )
    if not series:
        raise EvidenceUnavailable("no positive-weight observations")
    return series


def _sum_series(
    rows: Sequence[dict[str, str]],
    *,
    x_column: str,
    y_column: str,
    series_column: str,
) -> tuple[Series, ...]:
    totals: dict[tuple[str, float], float] = defaultdict(float)
    for row in rows:
        totals[
            (row[series_column], _number(row[x_column], name=x_column))
        ] += _number(row[y_column], name=y_column)
    by_series: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (label, x), value in totals.items():
        by_series[label].append((x, value))
    result = tuple(
        Series(label, tuple(sorted(points)))
        for label, points in sorted(by_series.items())
    )
    if not result:
        raise EvidenceUnavailable("no numeric observations")
    return result


def _line_plans(
    tables: _Tables,
    *,
    family: str,
    filename: str,
    title: str,
    y_column: str,
    weight_column: str,
    y_label: str,
    y_domain: tuple[float, float] | None = None,
) -> list[PlotPlan]:
    rows = tables.read(
        filename,
        ("projection", weight_column, y_column),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows, varying=("rank",)):
        plans.append(
            PlotPlan(
                family=family,
                title=title,
                kind="line",
                configuration=_configuration(group, varying=("rank",)),
                sample_count=_sample_count(
                    group, weight_column, repeated_by="rank"
                ),
                sample_count_kind=weight_column,
                source_tables=(filename,),
                x_label="Cumulative rank",
                y_label=y_label,
                series=_weighted_series(
                    group,
                    x_column="rank",
                    y_column=y_column,
                    weight_column=weight_column,
                    series_column="projection",
                ),
                y_domain=y_domain,
            )
        )
    return plans


def _unresolved(tables: _Tables) -> list[PlotPlan]:
    return _line_plans(
        tables,
        family="unresolved_fraction_vs_rank",
        filename="row_sealing_by_rank.csv",
        title="Unresolved fraction versus cumulative rank",
        y_column="unresolved_fraction",
        weight_column="rows_evaluated",
        y_label="Unresolved fraction",
        y_domain=(0.0, 1.0),
    )


def _complete_vector(tables: _Tables) -> list[PlotPlan]:
    return _line_plans(
        tables,
        family="complete_vector_seal_fraction_vs_rank",
        filename="complete_vector_sealing.csv",
        title="Complete-vector seal fraction versus cumulative rank",
        y_column="complete_vector_seal_fraction",
        weight_column="occurrences",
        y_label="Complete-vector seal fraction",
        y_domain=(0.0, 1.0),
    )


def _gate_up(tables: _Tables) -> list[PlotPlan]:
    rows = tables.read(
        "gate_up_joint_sealing.csv",
        ("occurrences", "both_complete_fraction"),
    )
    tagged: list[dict[str, str]] = []
    for row in rows:
        item = dict(row)
        item["_series"] = "Gate and up jointly"
        tagged.append(item)
    plans: list[PlotPlan] = []
    for group in _partitions(tagged, varying=("rank",)):
        plans.append(
            PlotPlan(
                family="gate_up_joint_seal_fraction_vs_rank",
                title="Both-gate-and-up seal fraction versus cumulative rank",
                kind="line",
                configuration=_configuration(group, varying=("rank",)),
                sample_count=_sample_count(
                    group, "occurrences", repeated_by="rank"
                ),
                sample_count_kind="gate/up occurrence pairs",
                source_tables=("gate_up_joint_sealing.csv",),
                x_label="Cumulative rank",
                y_label="Both vectors sealed fraction",
                series=_weighted_series(
                    group,
                    x_column="rank",
                    y_column="both_complete_fraction",
                    weight_column="occurrences",
                    series_column="_series",
                ),
                y_domain=(0.0, 1.0),
            )
        )
    return plans


def _down_compare(tables: _Tables) -> list[PlotPlan]:
    expert = tables.read(
        "down_expert_sealing.csv",
        ("occurrences", "complete_vector_fraction"),
    )
    aggregate = tables.read(
        "down_aggregate_sealing.csv",
        ("occurrences", "aggregate_complete_fraction"),
    )
    tagged: list[dict[str, str]] = []
    for row in expert:
        item = dict(row)
        item["_series"] = "Individual down expert"
        item["_value"] = row["complete_vector_fraction"]
        tagged.append(item)
    for row in aggregate:
        item = dict(row)
        item["_series"] = "Routed down aggregate"
        item["_value"] = row["aggregate_complete_fraction"]
        tagged.append(item)
    plans: list[PlotPlan] = []
    for group in _partitions(tagged, varying=("rank",)):
        labels = {row["_series"] for row in group}
        if labels != {"Individual down expert", "Routed down aggregate"}:
            continue
        plans.append(
            PlotPlan(
                family="down_expert_vs_down_aggregate",
                title="Down expert versus routed-aggregate sealing",
                kind="line",
                configuration=_configuration(group, varying=("rank",)),
                sample_count=_sample_count(
                    [row for row in group if row["_series"] == "Routed down aggregate"],
                    "occurrences",
                    repeated_by="rank",
                ),
                sample_count_kind="routed aggregate occurrences",
                source_tables=(
                    "down_expert_sealing.csv",
                    "down_aggregate_sealing.csv",
                ),
                x_label="Cumulative rank",
                y_label="Complete seal fraction",
                series=_weighted_series(
                    group,
                    x_column="rank",
                    y_column="_value",
                    weight_column="occurrences",
                    series_column="_series",
                ),
                y_domain=(0.0, 1.0),
            )
        )
    if not plans:
        raise EvidenceUnavailable(
            "down expert and routed-aggregate tables have no matching "
            "operating point"
        )
    return plans


def _rank_sort(value: str) -> tuple[int, float, str]:
    try:
        return (0, float(value), value)
    except ValueError:
        return (1, math.inf, value)


def _first_seal(tables: _Tables) -> list[PlotPlan]:
    rows = tables.read(
        "first_seal_waterfall.csv",
        ("first_seal_rank", "rows"),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows):
        totals: dict[str, float] = defaultdict(float)
        for row in group:
            totals[row["first_seal_rank"]] += _number(row["rows"], name="rows")
        categories = tuple(sorted(totals, key=_rank_sort))
        values = tuple(totals[category] for category in categories)
        support = int(sum(values))
        if support <= 0:
            continue
        plans.append(
            PlotPlan(
                family="first_seal_rank_histogram",
                title="First-seal-rank histogram",
                kind="bar",
                configuration=_configuration(group),
                sample_count=support,
                sample_count_kind="rows",
                source_tables=("first_seal_waterfall.csv",),
                x_label="First seal rank",
                y_label="Rows",
                categories=categories,
                series=(Series("Rows", tuple((i, v) for i, v in enumerate(values))),),
            )
        )
    if not plans:
        raise EvidenceUnavailable("first_seal_waterfall.csv has no positive rows")
    return plans


def _histogram_plan(
    tables: _Tables,
    *,
    family: str,
    filename: str,
    column: str,
    title: str,
    x_label: str,
) -> list[PlotPlan]:
    rows = tables.read(filename, (column,))
    plans: list[PlotPlan] = []
    for group in _partitions(rows):
        values = [_number(row[column], name=column) for row in group]
        if not values:
            continue
        minimum, maximum = min(values), max(values)
        bin_count = max(1, min(20, int(math.ceil(math.sqrt(len(values))))))
        width = (maximum - minimum) / bin_count if maximum > minimum else 1.0
        counts = [0] * bin_count
        for value in values:
            index = (
                min(bin_count - 1, int((value - minimum) / width))
                if maximum > minimum
                else 0
            )
            counts[index] += 1
        categories = tuple(
            (
                _format_number(minimum)
                if bin_count == 1
                else f"{_format_number(minimum + i * width)}–"
                f"{_format_number(minimum + (i + 1) * width)}"
            )
            for i in range(bin_count)
        )
        plans.append(
            PlotPlan(
                family=family,
                title=title,
                kind="bar",
                configuration=_configuration(group),
                sample_count=len(values),
                sample_count_kind="raw observations",
                source_tables=(filename,),
                x_label=x_label,
                y_label="Count",
                categories=categories,
                series=(
                    Series(
                        "Occurrences",
                        tuple((i, float(value)) for i, value in enumerate(counts)),
                    ),
                ),
                note="Bins are computed from raw post-processed observations.",
            )
        )
    return plans


def _fallback_rows_histogram(tables: _Tables) -> list[PlotPlan]:
    if not tables.exists("fallback_rows_per_occurrence.csv"):
        raise EvidenceUnavailable(
            "fallback_distribution.csv contains percentile summaries only; "
            "a histogram would require raw fallback_rows_per_occurrence.csv"
        )
    return _histogram_plan(
        tables,
        family="fallback_row_histogram",
        filename="fallback_rows_per_occurrence.csv",
        column="fallback_rows",
        title="Fallback rows per occurrence",
        x_label="Fallback rows",
    )


def _fallback_bytes_token_histogram(tables: _Tables) -> list[PlotPlan]:
    if not tables.exists("fallback_bytes_per_token.csv"):
        raise EvidenceUnavailable(
            "no raw fallback_bytes_per_token.csv is available; per-occurrence "
            "percentiles cannot be relabelled as a token distribution"
        )
    return _histogram_plan(
        tables,
        family="fallback_bytes_per_token_distribution",
        filename="fallback_bytes_per_token.csv",
        column="fallback_bytes_per_token",
        title="Fallback bytes per token distribution",
        x_label="Fallback bytes per token",
    )


def _traffic_line(
    tables: _Tables,
    *,
    family: str,
    title: str,
    x_column: str,
    x_label: str,
) -> list[PlotPlan]:
    rows = tables.read(
        "traffic_pareto.csv",
        (x_column, "total_repair_bytes", "occurrences"),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows, varying=("rank",)):
        # The projection is normally a single aggregate label.  Keeping it as
        # a visible series also makes the function safe for richer tables.
        plans.append(
            PlotPlan(
                family=family,
                title=title,
                kind="line",
                configuration=_configuration(group, varying=("rank",)),
                sample_count=_sample_count(
                    group, "occurrences", repeated_by="rank"
                ),
                sample_count_kind="projection occurrences",
                source_tables=("traffic_pareto.csv",),
                x_label=x_label,
                y_label="Total repair bytes",
                series=_sum_series(
                    group,
                    x_column=x_column,
                    y_column="total_repair_bytes",
                    series_column="projection",
                ),
            )
        )
    return plans


def _bytes_rank(tables: _Tables) -> list[PlotPlan]:
    return _traffic_line(
        tables,
        family="total_bytes_vs_rank",
        title="Total repair bytes versus cumulative rank",
        x_column="rank",
        x_label="Cumulative rank",
    )


def _bytes_sealed(tables: _Tables) -> list[PlotPlan]:
    return _traffic_line(
        tables,
        family="total_bytes_vs_sealed_fraction",
        title="Total repair bytes versus sealed fraction",
        x_column="sealed_fraction",
        x_label="Sealed fraction",
    )


def _pareto(tables: _Tables) -> list[PlotPlan]:
    rows = tables.read(
        "traffic_pareto.csv",
        (
            "sealed_fraction",
            "total_repair_bytes",
            "occurrences",
            "pareto_optimal",
        ),
    )
    # Rank and basis are visible.  Codec and precision remain fixed so labels
    # stay readable and no operating-point dimension is hidden in dense marks.
    fixed = (
        "split",
        "evidence_grade",
        "codec",
        "coefficient_precision",
        "target_dtype",
    )
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in fixed)].append(row)
    plans: list[PlotPlan] = []
    for key in sorted(grouped):
        group = grouped[key]
        tagged: list[dict[str, str]] = []
        for row in group:
            item = dict(row)
            item["_series"] = (
                f"{row['codec']} / {row['basis_method']} / "
                f"{row['coefficient_precision']}-bit"
            )
            tagged.append(item)
        configuration = _configuration(
            tagged,
            varying=("basis_method", "rank"),
        )
        plans.append(
            PlotPlan(
                family="traffic_pareto_frontier",
                title="Traffic Pareto frontier",
                kind="line",
                configuration=configuration,
                sample_count=max(
                    _integer(row["occurrences"], name="occurrences")
                    for row in tagged
                ),
                sample_count_kind="projection occurrences",
                source_tables=("traffic_pareto.csv",),
                x_label="Sealed fraction",
                y_label="Total repair bytes",
                series=_sum_series(
                    tagged,
                    x_column="sealed_fraction",
                    y_column="total_repair_bytes",
                    series_column="_series",
                ),
                note=(
                    "All supplied points are shown; the source table's "
                    "pareto_optimal field remains authoritative."
                ),
            )
        )
    return plans


def _rank_cell(value: str, max_rank: int) -> tuple[float, str]:
    text = value.strip()
    if text == ">max_rank":
        return float(max_rank + 1), f">{max_rank}"
    return _number(text, name="rank requirement"), text


def _layer_rank_heatmap(tables: _Tables) -> list[PlotPlan]:
    rows = tables.read(
        "layer_rank_requirements.csv",
        (
            "layer",
            "projection",
            "rows_evaluated",
            "rank_for_90_percent",
            "rank_for_99_percent",
            "rank_for_99_9_percent",
        ),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows):
        layers = sorted({_integer(row["layer"], name="layer") for row in group})
        projections = sorted({row["projection"] for row in group})
        lookup = {
            (_integer(row["layer"], name="layer"), row["projection"]): row
            for row in group
        }
        row_labels: list[str] = []
        matrix: list[tuple[float | None, ...]] = []
        text_matrix: list[tuple[str, ...]] = []
        max_rank = _integer(group[0]["rank"], name="rank")
        thresholds = (
            ("90%", "rank_for_90_percent"),
            ("99%", "rank_for_99_percent"),
            ("99.9%", "rank_for_99_9_percent"),
        )
        for projection in projections:
            for threshold, column in thresholds:
                row_labels.append(f"{projection} {threshold}")
                values: list[float | None] = []
                labels: list[str] = []
                for layer in layers:
                    source = lookup.get((layer, projection))
                    if source is None:
                        values.append(None)
                        labels.append("NA")
                    else:
                        value, label = _rank_cell(source[column], max_rank)
                        values.append(value)
                        labels.append(label)
                matrix.append(tuple(values))
                text_matrix.append(tuple(labels))
        plans.append(
            PlotPlan(
                family="per_layer_rank_needed_heatmap",
                title="Per-layer rank needed for row sealing thresholds",
                kind="heatmap",
                configuration=_configuration(group),
                sample_count=_sample_count(group, "rows_evaluated"),
                sample_count_kind="rows evaluated",
                source_tables=("layer_rank_requirements.csv",),
                x_label="Layer",
                y_label="Projection and threshold",
                heat_columns=tuple(str(layer) for layer in layers),
                heat_rows=tuple(row_labels),
                heat_values=tuple(matrix),
                heat_labels=tuple(text_matrix),
                note=f"Cells labelled >{max_rank} did not meet the threshold.",
            )
        )
    return plans


def _layer_fallback_heatmap(tables: _Tables) -> list[PlotPlan]:
    rows = tables.read(
        "hard_layers.csv",
        ("projection", "layer", "occurrences", "fallback_bytes"),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows):
        layers = sorted({_integer(row["layer"], name="layer") for row in group})
        projections = sorted({row["projection"] for row in group})
        totals: dict[tuple[str, int], float] = defaultdict(float)
        for row in group:
            totals[(row["projection"], _integer(row["layer"], name="layer"))] += (
                _number(row["fallback_bytes"], name="fallback_bytes")
            )
        matrix = tuple(
            tuple(totals.get((projection, layer)) for layer in layers)
            for projection in projections
        )
        labels = tuple(
            tuple(
                _format_number(totals[(projection, layer)])
                if (projection, layer) in totals
                else "NA"
                for layer in layers
            )
            for projection in projections
        )
        plans.append(
            PlotPlan(
                family="per_layer_fallback_byte_heatmap",
                title="Per-layer fallback-byte heatmap",
                kind="heatmap",
                configuration=_configuration(group),
                sample_count=_sample_count(group, "occurrences"),
                sample_count_kind="projection occurrences",
                source_tables=("hard_layers.csv",),
                x_label="Layer",
                y_label="Projection",
                heat_columns=tuple(str(layer) for layer in layers),
                heat_rows=tuple(projections),
                heat_values=matrix,
                heat_labels=labels,
            )
        )
    return plans


def _hard_expert(tables: _Tables) -> list[PlotPlan]:
    rows = tables.read(
        "hard_experts.csv",
        (
            "projection",
            "occurrences",
            "difficulty_rank",
            "cumulative_fallback_fraction",
        ),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows):
        plans.append(
            PlotPlan(
                family="hard_expert_concentration_curve",
                title="Hard-expert fallback concentration",
                kind="line",
                configuration=_configuration(group),
                sample_count=_sample_count(group, "occurrences"),
                sample_count_kind="selected expert occurrences",
                source_tables=("hard_experts.csv",),
                x_label="Experts ordered by fallback difficulty",
                y_label="Cumulative fallback fraction",
                series=_weighted_series(
                    group,
                    x_column="difficulty_rank",
                    y_column="cumulative_fallback_fraction",
                    weight_column="occurrences",
                    series_column="projection",
                ),
                y_domain=(0.0, 1.0),
            )
        )
    return plans


def _error_budget(tables: _Tables) -> list[PlotPlan]:
    component_columns = (
        ("Coefficient", "coefficient_error_mean"),
        ("Residual tail", "residual_tail_mean"),
        ("Arithmetic", "arithmetic_error_mean"),
        ("Backend", "backend_error_mean"),
    )
    rows = tables.read(
        "error_budget.csv",
        ("rows", *(column for _, column in component_columns)),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows, varying=("rank",)):
        ranks = sorted({_number(row["rank"], name="rank") for row in group})
        stacks: list[tuple[str, tuple[float, ...]]] = []
        for label, column in component_columns:
            values: list[float] = []
            for rank in ranks:
                selected = [
                    row
                    for row in group
                    if _number(row["rank"], name="rank") == rank
                ]
                numerator = sum(
                    _number(row[column], name=column)
                    * _number(row["rows"], name="rows")
                    for row in selected
                )
                denominator = sum(
                    _number(row["rows"], name="rows") for row in selected
                )
                if denominator <= 0:
                    raise EvidenceUnavailable("error budget has zero row support")
                values.append(numerator / denominator)
            stacks.append((label, tuple(values)))
        plans.append(
            PlotPlan(
                family="error_budget_stacked",
                title="Mean error-budget contributions by rank",
                kind="stacked",
                configuration=_configuration(group, varying=("rank",)),
                sample_count=_sample_count(group, "rows", repeated_by="rank"),
                sample_count_kind="rows",
                source_tables=("error_budget.csv",),
                x_label="Cumulative rank",
                y_label="Mean radius contribution",
                categories=tuple(_format_number(rank) for rank in ranks),
                stacks=tuple(stacks),
            )
        )
    return plans


def _comparison(
    tables: _Tables,
    *,
    family: str,
    filename: str,
    varying_key: str,
    title: str,
    value_mode: str,
) -> list[PlotPlan]:
    rows = tables.read(
        filename,
        (
            "occurrences",
            "total_repair_bytes",
            *(
                ("complete_residual_bytes",)
                if value_mode == "reduction"
                else ()
            ),
        ),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows, varying=(varying_key,)):
        categories = tuple(sorted({row[varying_key] for row in group}, key=_rank_sort))
        if len(categories) < 2:
            continue
        values: list[float] = []
        for category in categories:
            selected = [row for row in group if row[varying_key] == category]
            total = sum(
                _number(row["total_repair_bytes"], name="total_repair_bytes")
                for row in selected
            )
            if value_mode == "reduction":
                complete = sum(
                    _number(
                        row["complete_residual_bytes"],
                        name="complete_residual_bytes",
                    )
                    for row in selected
                )
                if complete <= 0:
                    raise EvidenceUnavailable(
                        f"{filename} has no complete-residual denominator"
                    )
                values.append(1.0 - total / complete)
            else:
                occurrences = sum(
                    _number(row["occurrences"], name="occurrences")
                    for row in selected
                )
                if occurrences <= 0:
                    raise EvidenceUnavailable(f"{filename} has no occurrences")
                values.append(total / occurrences)
        plans.append(
            PlotPlan(
                family=family,
                title=title,
                kind="bar",
                configuration=_configuration(group, varying=(varying_key,)),
                sample_count=_sample_count(
                    group, "occurrences", repeated_by=varying_key
                ),
                sample_count_kind="projection occurrences",
                source_tables=(filename,),
                x_label=varying_key.replace("_", " ").title(),
                y_label=(
                    "Byte reduction fraction"
                    if value_mode == "reduction"
                    else "Repair bytes per occurrence"
                ),
                categories=categories,
                series=(
                    Series(
                        "Byte reduction" if value_mode == "reduction" else "Bytes",
                        tuple((i, value) for i, value in enumerate(values)),
                    ),
                ),
                y_domain=(-1.0, 1.0) if value_mode == "reduction" else None,
            )
        )
    if not plans:
        raise EvidenceUnavailable(
            f"{filename} does not contain at least two {varying_key} values "
            "within a matching operating point"
        )
    return plans


def _codec(tables: _Tables) -> list[PlotPlan]:
    return _comparison(
        tables,
        family="codec_comparison",
        filename="codec_comparison.csv",
        varying_key="codec",
        title="Codec comparison after counted repair traffic",
        value_mode="reduction",
    )


def _basis(tables: _Tables) -> list[PlotPlan]:
    return _comparison(
        tables,
        family="basis_method_comparison",
        filename="basis_comparison.csv",
        varying_key="basis_method",
        title="Basis-method comparison after counted repair traffic",
        value_mode="reduction",
    )


def _precision(tables: _Tables) -> list[PlotPlan]:
    return _comparison(
        tables,
        family="coefficient_precision_comparison",
        filename="precision_comparison.csv",
        varying_key="coefficient_precision",
        title="Coefficient-precision comparison",
        value_mode="bytes_per_occurrence",
    )


def _legacy_grade_comparison(tables: _Tables) -> list[PlotPlan]:
    rows = tables.read(
        "traffic_pareto.csv",
        ("occurrences", "total_repair_bytes"),
    )
    required_grades = {"ideal_geometry", "deployable_metadata"}
    # Evidence grade varies; rank is shown on the x-axis.
    fixed_keys = (
        "split",
        "codec",
        "basis_method",
        "coefficient_precision",
        "target_dtype",
    )
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in fixed_keys)].append(row)
    plans: list[PlotPlan] = []
    for key in sorted(grouped):
        group = grouped[key]
        if not required_grades.issubset({row["evidence_grade"] for row in group}):
            continue
        plans.append(
            PlotPlan(
                family="ideal_geometry_vs_deployable_metadata",
                title="Ideal geometry versus deployable metadata",
                kind="line",
                configuration=_configuration(
                    group, varying=("evidence_grade", "rank")
                ),
                sample_count=max(
                    _integer(row["occurrences"], name="occurrences")
                    for row in group
                ),
                sample_count_kind="projection occurrences",
                source_tables=("traffic_pareto.csv",),
                x_label="Cumulative rank",
                y_label="Total repair bytes",
                series=_sum_series(
                    group,
                    x_column="rank",
                    y_column="total_repair_bytes",
                    series_column="evidence_grade",
                ),
            )
        )
    if not plans:
        raise EvidenceUnavailable(
            "traffic_pareto.csv has no matched ideal_geometry and "
            "deployable_metadata operating points"
        )
    return plans


def _grade_comparison(tables: _Tables) -> list[PlotPlan]:
    """Compare the losslessly paired ideal and deployable occurrence rows."""

    if not tables.exists("ideal_vs_deployable.csv"):
        return _legacy_grade_comparison(tables)
    rows = tables.read(
        "ideal_vs_deployable.csv",
        (
            "projection",
            "deployable_total_repair_bytes",
            "ideal_total_repair_bytes",
        ),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows, varying=("rank",)):
        totals: dict[tuple[str, float], float] = defaultdict(float)
        support_by_rank: dict[float, int] = defaultdict(int)
        for row in group:
            rank = _number(row["rank"], name="rank")
            deployable = _number(
                row["deployable_total_repair_bytes"],
                name="deployable_total_repair_bytes",
            )
            ideal = _number(
                row["ideal_total_repair_bytes"],
                name="ideal_total_repair_bytes",
            )
            if deployable < 0 or ideal < 0:
                raise EvidenceUnavailable(
                    "ideal_vs_deployable.csv contains negative repair bytes"
                )
            totals[("Deployable metadata", rank)] += deployable
            totals[("Ideal geometry", rank)] += ideal
            support_by_rank[rank] += 1
        series = tuple(
            Series(
                label,
                tuple(
                    sorted(
                        (rank, total)
                        for (series_label, rank), total in totals.items()
                        if series_label == label
                    )
                ),
            )
            for label in ("Ideal geometry", "Deployable metadata")
        )
        if not all(item.points for item in series):
            continue
        plans.append(
            PlotPlan(
                family="ideal_geometry_vs_deployable_metadata",
                title="Ideal geometry versus deployable metadata",
                kind="line",
                configuration=_configuration(group, varying=("rank",)),
                sample_count=max(support_by_rank.values(), default=0),
                sample_count_kind="paired projection occurrences",
                source_tables=("ideal_vs_deployable.csv",),
                x_label="Cumulative rank",
                y_label="Total repair bytes",
                series=series,
                note=(
                    "Each ideal control is losslessly paired with the same "
                    "occurrence and rank under deployable metadata."
                ),
            )
        )
    if not plans:
        raise EvidenceUnavailable(
            "ideal_vs_deployable.csv has no matched numeric operating points"
        )
    return plans


def _seal_deficit(tables: _Tables) -> list[PlotPlan]:
    """Plot unresolved-row seal deficit percentiles without pooling quantiles."""

    filename = "seal_deficit_by_rank.csv"
    rows = tables.read(filename, ("layer", "projection"))
    available = set(rows[0])
    metric_prefix = next(
        (
            prefix
            for prefix in (
                "endpoint_deficit_local_ulps",
                "required_radius_reduction_ulps",
            )
            if all(
                f"{prefix}_{quantile}" in available
                for quantile in ("p50", "p90", "p99")
            )
        ),
        None,
    )
    if metric_prefix is None:
        raise EvidenceUnavailable(
            f"{filename} has neither endpoint-deficit nor required-radius-"
            "reduction p50/p90/p99 local-ULP columns"
        )
    support_column = next(
        (
            name
            for name in ("rows_unresolved", "unresolved_rows")
            if name in available
        ),
        None,
    )
    if support_column is None:
        raise EvidenceUnavailable(
            f"{filename} has no unresolved-row support column"
        )

    fixed_config = tuple(key for key in CONFIG_KEYS if key != "rank")
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                *(row[key] for key in fixed_config),
                row["layer"],
                row["projection"],
                row.get("bound_grade", ""),
                row.get("metadata_grade", ""),
            )
        ].append(row)

    plans: list[PlotPlan] = []
    for key in sorted(grouped):
        group = grouped[key]
        layer = key[len(fixed_config)]
        projection = key[len(fixed_config) + 1]
        seen_ranks: set[float] = set()
        points: dict[str, list[tuple[float, float]]] = {
            "p50": [],
            "p90": [],
            "p99": [],
        }
        support_by_rank: dict[float, int] = {}
        for row in group:
            rank = _number(row["rank"], name="rank")
            if rank in seen_ranks:
                raise EvidenceUnavailable(
                    f"{filename} repeats layer={layer}, projection={projection}, "
                    f"rank={_format_number(rank)} within one operating point"
                )
            seen_ranks.add(rank)
            support = _integer(row[support_column], name=support_column)
            if support < 0:
                raise EvidenceUnavailable(
                    f"{filename} contains negative unresolved-row support"
                )
            support_by_rank[rank] = support
            if support == 0:
                continue
            for quantile in points:
                value = _number(
                    row[f"{metric_prefix}_{quantile}"],
                    name=f"{metric_prefix}_{quantile}",
                )
                if value < 0:
                    raise EvidenceUnavailable(
                        f"{filename} contains a negative local-ULP deficit"
                    )
                points[quantile].append((rank, value))
        series = tuple(
            Series(quantile, tuple(sorted(points[quantile])))
            for quantile in ("p50", "p90", "p99")
            if points[quantile]
        )
        maximum_support = max(support_by_rank.values(), default=0)
        if not series or maximum_support <= 0:
            continue
        grade_note = ", ".join(
            value
            for value in (
                f"bound_grade={key[-2]}" if key[-2] else "",
                f"metadata_grade={key[-1]}" if key[-1] else "",
            )
            if value
        )
        plans.append(
            PlotPlan(
                family="seal_deficit_vs_rank",
                title=(
                    "Seal deficit versus cumulative rank — "
                    f"layer {layer}, {projection}"
                ),
                kind="line",
                configuration=_configuration(group, varying=("rank",)),
                sample_count=maximum_support,
                sample_count_kind=(
                    "unresolved rows at the most-supported rank"
                ),
                source_tables=(filename,),
                x_label="Cumulative rank",
                y_label="Seal deficit (local ULPs, log10(1+x) scale)",
                series=series,
                y_scale="log1p10",
                note=(
                    f"layer={layer}; projection={projection}; "
                    f"metric={metric_prefix}"
                    + (f"; {grade_note}" if grade_note else "")
                ),
            )
        )
    if not plans:
        raise EvidenceUnavailable(
            f"{filename} has no positive-support deficit observations"
        )
    return plans


def _strata(
    tables: _Tables,
    *,
    family: str,
    filename: str,
    bucket_column: str,
    title: str,
    x_label: str,
) -> list[PlotPlan]:
    rows = tables.read(
        filename,
        ("projection", bucket_column, "occurrences", "unresolved_fraction"),
    )
    plans: list[PlotPlan] = []
    for group in _partitions(rows):
        # Decile labels are expected to contain numeric deciles.  Reject labels
        # that cannot be ordered without guessing.
        numeric_rows: list[dict[str, str]] = []
        for row in group:
            match = re.search(r"\d+(?:\.\d+)?", row[bucket_column])
            if match is None:
                raise EvidenceUnavailable(
                    f"{bucket_column} value cannot be ordered: "
                    f"{row[bucket_column]!r}"
                )
            item = dict(row)
            item["_bucket_number"] = match.group(0)
            numeric_rows.append(item)
        plans.append(
            PlotPlan(
                family=family,
                title=title,
                kind="line",
                configuration=_configuration(group),
                sample_count=_sample_count(group, "occurrences"),
                sample_count_kind="projection occurrences",
                source_tables=(filename,),
                x_label=x_label,
                y_label="Unresolved fraction",
                series=_weighted_series(
                    numeric_rows,
                    x_column="_bucket_number",
                    y_column="unresolved_fraction",
                    weight_column="occurrences",
                    series_column="projection",
                ),
                y_domain=(0.0, 1.0),
            )
        )
    return plans


def _routing_weight(tables: _Tables) -> list[PlotPlan]:
    return _strata(
        tables,
        family="routing_weight_vs_sealing_difficulty",
        filename="routing_weight_strata.csv",
        bucket_column="routing_weight_decile",
        title="Routing weight versus sealing difficulty",
        x_label="Routing-weight decile",
    )


def _activation_norm(tables: _Tables) -> list[PlotPlan]:
    return _strata(
        tables,
        family="activation_norm_vs_sealing_difficulty",
        filename="activation_norm_strata.csv",
        bucket_column="activation_norm_decile",
        title="Activation norm versus sealing difficulty",
        x_label="Activation-norm decile",
    )


def _nvme_time(tables: _Tables) -> list[PlotPlan]:
    rows = tables.read(
        "nvme_io.csv",
        (
            "stage",
            "sequence_id",
            "token_position",
            "observed_read_bytes",
            "elapsed_seconds",
        ),
    )
    usable = [
        row
        for row in rows
        if row["observed_read_bytes"].strip()
        and row["elapsed_seconds"].strip()
        and row["token_position"].strip()
    ]
    if not usable:
        raise EvidenceUnavailable(
            "nvme_io.csv has no per-token observed physical read-byte and "
            "elapsed-time measurements; process I/O counters are not "
            "relabeled as physical NVMe reads"
        )
    plans: list[PlotPlan] = []
    for group in _partitions(usable):
        ordered = sorted(
            group,
            key=lambda row: (
                row["sequence_id"],
                _integer(row["token_position"], name="token_position"),
            ),
        )
        read_points = tuple(
            (index, _number(row["observed_read_bytes"], name="observed_read_bytes"))
            for index, row in enumerate(ordered)
        )
        time_points = tuple(
            (index, _number(row["elapsed_seconds"], name="elapsed_seconds"))
            for index, row in enumerate(ordered)
        )
        plans.append(
            PlotPlan(
                family="nvme_reads_and_wall_time_per_token",
                title="Observed NVMe reads and wall time per captured token",
                kind="dual",
                configuration=_configuration(group),
                sample_count=len(group),
                sample_count_kind="committed tokens",
                source_tables=("nvme_io.csv",),
                x_label="Committed token observation",
                y_label="Observed read bytes / elapsed seconds",
                series=(
                    Series("Observed read bytes", read_points),
                    Series("Elapsed seconds", time_points),
                ),
                note=(
                    "Only explicitly observed physical-read fields are used; "
                    "logical traffic and Windows process I/O counters are excluded."
                ),
            )
        )
    return plans


_HANDLERS: Mapping[str, Callable[[_Tables], list[PlotPlan]]] = {
    "unresolved_fraction_vs_rank": _unresolved,
    "complete_vector_seal_fraction_vs_rank": _complete_vector,
    "gate_up_joint_seal_fraction_vs_rank": _gate_up,
    "down_expert_vs_down_aggregate": _down_compare,
    "first_seal_rank_histogram": _first_seal,
    "fallback_row_histogram": _fallback_rows_histogram,
    "fallback_bytes_per_token_distribution": _fallback_bytes_token_histogram,
    "total_bytes_vs_rank": _bytes_rank,
    "total_bytes_vs_sealed_fraction": _bytes_sealed,
    "traffic_pareto_frontier": _pareto,
    "per_layer_rank_needed_heatmap": _layer_rank_heatmap,
    "per_layer_fallback_byte_heatmap": _layer_fallback_heatmap,
    "hard_expert_concentration_curve": _hard_expert,
    "error_budget_stacked": _error_budget,
    "codec_comparison": _codec,
    "basis_method_comparison": _basis,
    "coefficient_precision_comparison": _precision,
    "ideal_geometry_vs_deployable_metadata": _grade_comparison,
    "seal_deficit_vs_rank": _seal_deficit,
    "routing_weight_vs_sealing_difficulty": _routing_weight,
    "activation_norm_vs_sealing_difficulty": _activation_norm,
    "nvme_reads_and_wall_time_per_token": _nvme_time,
}


def _bounds(values: Sequence[float], requested: tuple[float, float] | None) -> tuple[float, float]:
    if requested is not None:
        return requested
    minimum, maximum = min(values), max(values)
    if minimum == maximum:
        padding = max(1.0, abs(minimum) * 0.1)
        return minimum - padding, maximum + padding
    padding = (maximum - minimum) * 0.08
    return minimum - padding, maximum + padding


def _metadata_lines(plan: PlotPlan) -> tuple[str, str, str]:
    config = plan.configuration
    line1 = (
        f"split={config['split']} | evidence_grade={config['evidence_grade']} | "
        f"codec={config['codec']}"
    )
    line2 = (
        f"basis={config['basis_method']} | coefficient_precision="
        f"{config['coefficient_precision']} | target_dtype="
        f"{config['target_dtype']}"
    )
    line3 = (
        f"sample_count={plan.sample_count} ({plan.sample_count_kind}) | "
        f"source={','.join(plan.source_tables)}"
    )
    return line1, line2, line3


def _svg_header(plan: PlotPlan, width: int, height: int) -> list[str]:
    metadata = {
        "family": plan.family,
        "configuration": dict(plan.configuration),
        "sample_count": plan.sample_count,
        "sample_count_kind": plan.sample_count_kind,
        "source_tables": list(plan.source_tables),
        "y_scale": plan.y_scale,
        "note": plan.note,
    }
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img" aria-labelledby="plot-title plot-desc">'
        ),
        "<style>",
        (
            "text{font-family:Segoe UI,Arial,sans-serif;fill:#111827}"
            ".axis{stroke:#4b5563;stroke-width:1}.grid{stroke:#d1d5db;"
            "stroke-width:1}.muted{fill:#4b5563}.plot-bg{fill:#ffffff}"
            "@media(prefers-color-scheme:dark){text{fill:#f3f4f6}"
            ".axis{stroke:#9ca3af}.grid{stroke:#374151}.muted{fill:#d1d5db}"
            ".plot-bg{fill:#111827}}"
        ),
        "</style>",
        f'<title id="plot-title">{_escape(plan.title)}</title>',
        (
            f'<desc id="plot-desc">{_escape(plan.title)}. '
            f'{_escape(" ".join(_metadata_lines(plan)))}</desc>'
        ),
        f"<metadata>{_escape(json.dumps(metadata, sort_keys=True))}</metadata>",
        f'<rect class="plot-bg" x="0" y="0" width="{width}" height="{height}"/>',
        (
            f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" '
            f'font-size="20" font-weight="600">{_escape(plan.title)}</text>'
        ),
    ]


def _footer(plan: PlotPlan, width: int, start_y: int) -> list[str]:
    lines = list(_metadata_lines(plan))
    if plan.note:
        lines.append(plan.note)
    output: list[str] = []
    for offset, line in enumerate(lines):
        output.append(
            f'<text class="muted" x="{width / 2:.1f}" '
            f'y="{start_y + 18 * offset}" text-anchor="middle" '
            f'font-size="12">{_escape(line)}</text>'
        )
    return output


def _axis_ticks(
    output: list[str],
    *,
    left: float,
    top: float,
    width: float,
    height: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    x_label: str,
    y_label: str,
    y_tick_inverse: Callable[[float], float] | None = None,
) -> None:
    bottom = top + height
    output.append(
        f'<line class="axis" x1="{left}" y1="{bottom}" '
        f'x2="{left + width}" y2="{bottom}"/>'
    )
    output.append(
        f'<line class="axis" x1="{left}" y1="{top}" '
        f'x2="{left}" y2="{bottom}"/>'
    )
    for index in range(6):
        fraction = index / 5
        x = left + fraction * width
        x_value = x_min + fraction * (x_max - x_min)
        output.append(
            f'<line class="grid" x1="{x:.2f}" y1="{top}" '
            f'x2="{x:.2f}" y2="{bottom}"/>'
        )
        output.append(
            f'<text class="muted" x="{x:.2f}" y="{bottom + 22}" '
            f'text-anchor="middle" font-size="11">'
            f"{_escape(_format_number(x_value))}</text>"
        )
        y = bottom - fraction * height
        y_value = y_min + fraction * (y_max - y_min)
        displayed_y = (
            y_tick_inverse(y_value)
            if y_tick_inverse is not None
            else y_value
        )
        output.append(
            f'<line class="grid" x1="{left}" y1="{y:.2f}" '
            f'x2="{left + width}" y2="{y:.2f}"/>'
        )
        output.append(
            f'<text class="muted" x="{left - 10}" y="{y + 4:.2f}" '
            f'text-anchor="end" font-size="11">'
            f"{_escape(_format_number(displayed_y))}</text>"
        )
    output.append(
        f'<text x="{left + width / 2:.2f}" y="{bottom + 48}" '
        f'text-anchor="middle" font-size="13">{_escape(x_label)}</text>'
    )
    output.append(
        f'<text x="18" y="{top + height / 2:.2f}" text-anchor="middle" '
        f'font-size="13" transform="rotate(-90 18 '
        f'{top + height / 2:.2f})">{_escape(y_label)}</text>'
    )


def _legend(
    output: list[str], series: Sequence[Series], *, left: int, y: int
) -> None:
    x = left
    current_y = y
    for index, item in enumerate(series):
        item_width = min(310, 55 + len(item.label) * 7)
        if x + item_width > 1060 and x > left:
            x = left
            current_y += 18
        color = _COLORS[index % len(_COLORS)]
        output.append(
            f'<line x1="{x}" y1="{current_y}" x2="{x + 22}" '
            f'y2="{current_y}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        output.append(
            f'<text x="{x + 28}" y="{current_y + 4}" font-size="12">'
            f"{_escape(item.label)}</text>"
        )
        x += item_width


def _bar_axes(
    output: list[str],
    *,
    left: float,
    top: float,
    width: float,
    height: float,
    y_min: float,
    y_max: float,
    x_label: str,
    y_label: str,
) -> None:
    bottom = top + height
    output.append(
        f'<line class="axis" x1="{left}" y1="{bottom}" '
        f'x2="{left + width}" y2="{bottom}"/>'
    )
    output.append(
        f'<line class="axis" x1="{left}" y1="{top}" '
        f'x2="{left}" y2="{bottom}"/>'
    )
    for index in range(6):
        fraction = index / 5
        y = bottom - fraction * height
        value = y_min + fraction * (y_max - y_min)
        output.append(
            f'<line class="grid" x1="{left}" y1="{y:.2f}" '
            f'x2="{left + width}" y2="{y:.2f}"/>'
        )
        output.append(
            f'<text class="muted" x="{left - 10}" y="{y + 4:.2f}" '
            f'text-anchor="end" font-size="11">'
            f"{_escape(_format_number(value))}</text>"
        )
    output.append(
        f'<text x="{left + width / 2:.2f}" y="{bottom + 65}" '
        f'text-anchor="middle" font-size="13">{_escape(x_label)}</text>'
    )
    output.append(
        f'<text x="18" y="{top + height / 2:.2f}" text-anchor="middle" '
        f'font-size="13" transform="rotate(-90 18 '
        f'{top + height / 2:.2f})">{_escape(y_label)}</text>'
    )


def _render_line(plan: PlotPlan, *, dual: bool = False) -> str:
    if not plan.series or any(not item.points for item in plan.series):
        raise EvidenceUnavailable("line plot has no points")
    width, height = 1120, 680
    left, top, chart_width, chart_height = 88.0, 90.0, 974.0, 430.0
    output = _svg_header(plan, width, height)
    if plan.y_scale == "linear":
        transform_y: Callable[[float], float] = lambda value: value
        inverse_y: Callable[[float], float] | None = None
    elif plan.y_scale == "log1p10":
        if dual:
            raise EvidenceUnavailable(
                "log1p10 scaling is not supported for dual-axis plots"
            )
        if any(y < 0 for item in plan.series for _, y in item.points):
            raise EvidenceUnavailable(
                "log1p10 scaling requires nonnegative values"
            )
        transform_y = lambda value: math.log10(1.0 + value)
        inverse_y = lambda value: 10.0**value - 1.0
    else:
        raise ScreeningPlotError(f"unknown y scale: {plan.y_scale}")
    all_x = [x for item in plan.series for x, _ in item.points]
    all_y = [
        transform_y(y) for item in plan.series for _, y in item.points
    ]
    x_min, x_max = _bounds(all_x, None)
    if dual:
        # The first and second series use independent vertical scales.  Both
        # scales are labelled in the legend and in the axis title.
        left_bounds = _bounds([y for _, y in plan.series[0].points], None)
        right_bounds = _bounds([y for _, y in plan.series[1].points], None)
        y_min, y_max = 0.0, 1.0
    else:
        y_min, y_max = _bounds(all_y, plan.y_domain)
        if plan.y_scale == "log1p10":
            y_min = max(0.0, y_min)
        left_bounds = right_bounds = (y_min, y_max)
    _axis_ticks(
        output,
        left=left,
        top=top,
        width=chart_width,
        height=chart_height,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        x_label=plan.x_label,
        y_label=plan.y_label,
        y_tick_inverse=inverse_y,
    )
    _legend(output, plan.series, left=100, y=62)
    for series_index, item in enumerate(plan.series):
        color = _COLORS[series_index % len(_COLORS)]
        bounds = (
            left_bounds
            if not dual or series_index == 0
            else right_bounds
        )
        series_y_min, series_y_max = bounds
        coordinates: list[str] = []
        for x_value, y_value in item.points:
            displayed_y = transform_y(y_value)
            x = left + (x_value - x_min) / (x_max - x_min) * chart_width
            y = (
                top
                + chart_height
                - (displayed_y - series_y_min)
                / (series_y_max - series_y_min)
                * chart_height
            )
            coordinates.append(f"{x:.2f},{y:.2f}")
            output.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" '
                f'fill="{color}"><title>{_escape(item.label)}: '
                f'x={_escape(_format_number(x_value))}, '
                f'y={_escape(_format_number(y_value))}</title></circle>'
            )
        output.append(
            f'<polyline points="{" ".join(coordinates)}" fill="none" '
            f'stroke="{color}" stroke-width="2"/>'
        )
    if dual:
        output.append(
            f'<text class="muted" x="{left + chart_width - 4}" '
            f'y="{top + 14}" text-anchor="end" font-size="11">'
            f"{_escape(plan.series[0].label)} range "
            f"{_escape(_format_number(left_bounds[0]))}–"
            f"{_escape(_format_number(left_bounds[1]))}; "
            f"{_escape(plan.series[1].label)} range "
            f"{_escape(_format_number(right_bounds[0]))}–"
            f"{_escape(_format_number(right_bounds[1]))}</text>"
        )
    output.extend(_footer(plan, width, 590))
    output.append("</svg>")
    return "\n".join(output) + "\n"


def _render_bar(plan: PlotPlan, *, stacked: bool = False) -> str:
    width, height = 1120, 700
    left, top, chart_width, chart_height = 88.0, 90.0, 974.0, 420.0
    output = _svg_header(plan, width, height)
    if not plan.categories:
        raise EvidenceUnavailable("bar plot has no categories")
    if stacked:
        data = plan.stacks
        if not data:
            raise EvidenceUnavailable("stacked plot has no components")
        totals = [
            sum(component[1][index] for component in data)
            for index in range(len(plan.categories))
        ]
        series_for_legend = tuple(Series(label, ()) for label, _ in data)
    else:
        if not plan.series:
            raise EvidenceUnavailable("bar plot has no series")
        data = tuple(
            (
                item.label,
                tuple(value for _, value in sorted(item.points)),
            )
            for item in plan.series
        )
        totals = [value for _, values in data for value in values]
        series_for_legend = plan.series
    y_min, y_max = _bounds(totals, plan.y_domain)
    # Bars require zero when all values share a sign.
    y_min = min(0.0, y_min)
    y_max = max(0.0, y_max)
    _bar_axes(
        output,
        left=left,
        top=top,
        width=chart_width,
        height=chart_height,
        y_min=y_min,
        y_max=y_max,
        x_label=plan.x_label,
        y_label=plan.y_label,
    )
    _legend(output, series_for_legend, left=100, y=62)
    slot = chart_width / len(plan.categories)
    zero_y = top + chart_height - (0.0 - y_min) / (y_max - y_min) * chart_height
    if stacked:
        bar_width = slot * 0.66
        for category_index, category in enumerate(plan.categories):
            positive_base = 0.0
            negative_base = 0.0
            for component_index, (label, values) in enumerate(data):
                value = values[category_index]
                start = positive_base if value >= 0 else negative_base
                end = start + value
                if value >= 0:
                    positive_base = end
                else:
                    negative_base = end
                y1 = top + chart_height - (start - y_min) / (y_max - y_min) * chart_height
                y2 = top + chart_height - (end - y_min) / (y_max - y_min) * chart_height
                output.append(
                    f'<rect x="{left + category_index * slot + (slot - bar_width) / 2:.2f}" '
                    f'y="{min(y1, y2):.2f}" width="{bar_width:.2f}" '
                    f'height="{max(1.0, abs(y2 - y1)):.2f}" '
                    f'fill="{_COLORS[component_index % len(_COLORS)]}">'
                    f"<title>{_escape(label)}: {_escape(_format_number(value))}"
                    f"</title></rect>"
                )
    else:
        series_count = len(data)
        bar_width = slot * 0.72 / series_count
        for series_index, (label, values) in enumerate(data):
            for category_index, value in enumerate(values):
                y = top + chart_height - (value - y_min) / (y_max - y_min) * chart_height
                x = (
                    left
                    + category_index * slot
                    + slot * 0.14
                    + series_index * bar_width
                )
                output.append(
                    f'<rect x="{x:.2f}" y="{min(y, zero_y):.2f}" '
                    f'width="{bar_width:.2f}" '
                    f'height="{max(1.0, abs(zero_y - y)):.2f}" '
                    f'fill="{_COLORS[series_index % len(_COLORS)]}">'
                    f"<title>{_escape(label)}: {_escape(_format_number(value))}"
                    f"</title></rect>"
                )
    for index, category in enumerate(plan.categories):
        x = left + (index + 0.5) * slot
        label = category if len(category) <= 18 else category[:16] + "…"
        output.append(
            f'<text class="muted" x="{x:.2f}" y="{top + chart_height + 24}" '
            f'text-anchor="middle" font-size="10" '
            f'transform="rotate(-25 {x:.2f} {top + chart_height + 24})">'
            f"{_escape(label)}</text>"
        )
    output.extend(_footer(plan, width, 610))
    output.append("</svg>")
    return "\n".join(output) + "\n"


def _render_heatmap(plan: PlotPlan) -> str:
    if not plan.heat_columns or not plan.heat_rows or not plan.heat_values:
        raise EvidenceUnavailable("heatmap has no cells")
    width = 1180
    height = max(650, 250 + 42 * len(plan.heat_rows))
    left, top = 180.0, 90.0
    chart_width = 940.0
    chart_height = min(470.0, 42.0 * len(plan.heat_rows))
    cell_width = chart_width / len(plan.heat_columns)
    cell_height = chart_height / len(plan.heat_rows)
    numeric = [
        value
        for row in plan.heat_values
        for value in row
        if value is not None
    ]
    if not numeric:
        raise EvidenceUnavailable("heatmap contains no numeric cells")
    minimum, maximum = min(numeric), max(numeric)
    span = maximum - minimum if maximum > minimum else 1.0
    output = _svg_header(plan, width, height)
    for row_index, row_label in enumerate(plan.heat_rows):
        output.append(
            f'<text x="{left - 8}" y="{top + (row_index + 0.65) * cell_height:.2f}" '
            f'text-anchor="end" font-size="11">{_escape(row_label)}</text>'
        )
        for column_index, column_label in enumerate(plan.heat_columns):
            value = plan.heat_values[row_index][column_index]
            label = plan.heat_labels[row_index][column_index]
            x = left + column_index * cell_width
            y = top + row_index * cell_height
            if value is None:
                fill = "#9ca3af"
            else:
                fraction = (value - minimum) / span
                red = int(238 - 165 * fraction)
                green = int(242 - 135 * fraction)
                blue = int(255 - 55 * fraction)
                fill = f"#{red:02x}{green:02x}{blue:02x}"
            output.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_width:.2f}" '
                f'height="{cell_height:.2f}" fill="{fill}" '
                f'stroke="#ffffff" stroke-width="0.5"><title>'
                f"{_escape(row_label)}, layer {_escape(column_label)}: "
                f"{_escape(label)}</title></rect>"
            )
            if cell_width >= 18 and cell_height >= 16:
                output.append(
                    f'<text x="{x + cell_width / 2:.2f}" '
                    f'y="{y + cell_height / 2 + 4:.2f}" '
                    f'text-anchor="middle" font-size="9" '
                    f'fill="#111827">{_escape(label)}</text>'
                )
    for column_index, label in enumerate(plan.heat_columns):
        if len(plan.heat_columns) <= 20 or column_index % 5 == 0:
            x = left + (column_index + 0.5) * cell_width
            output.append(
                f'<text class="muted" x="{x:.2f}" y="{top + chart_height + 18}" '
                f'text-anchor="middle" font-size="10">{_escape(label)}</text>'
            )
    output.append(
        f'<text x="{left + chart_width / 2:.2f}" '
        f'y="{top + chart_height + 43}" text-anchor="middle" '
        f'font-size="13">{_escape(plan.x_label)}</text>'
    )
    output.extend(_footer(plan, width, int(top + chart_height + 85)))
    output.append("</svg>")
    return "\n".join(output) + "\n"


def _render(plan: PlotPlan) -> str:
    if plan.kind == "line":
        return _render_line(plan)
    if plan.kind == "dual":
        return _render_line(plan, dual=True)
    if plan.kind == "bar":
        return _render_bar(plan)
    if plan.kind == "stacked":
        return _render_bar(plan, stacked=True)
    if plan.kind == "heatmap":
        return _render_heatmap(plan)
    raise ScreeningPlotError(f"unknown plot kind: {plan.kind}")


def _availability_row(
    plan: PlotPlan | None,
    *,
    family: str,
    status: str,
    svg_path: str = "",
    reason: str = "",
    filters: Mapping[str, str] | None = None,
) -> dict[str, object]:
    if plan is None:
        config = {
            key: (filters or {}).get(key, "not_available") for key in CONFIG_KEYS
        }
        sources = ""
        sample_count: object = ""
        sample_kind = ""
    else:
        config = dict(plan.configuration)
        sources = ";".join(plan.source_tables)
        sample_count = plan.sample_count
        sample_kind = plan.sample_count_kind
    return {
        "family": family,
        "status": status,
        "svg_path": svg_path,
        "source_tables": sources,
        "split": config["split"],
        "evidence_grade": config["evidence_grade"],
        "codec": config["codec"],
        "basis_method": config["basis_method"],
        "coefficient_precision": config["coefficient_precision"],
        "target_dtype": config["target_dtype"],
        "sample_count": sample_count,
        "sample_count_kind": sample_kind,
        "reason": reason,
    }


def _availability_csv(rows: Sequence[Mapping[str, object]]) -> bytes:
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=AVAILABILITY_COLUMNS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def generate_screening_plots(
    run_dir: str | os.PathLike[str],
    *,
    output_dir: str | os.PathLike[str] | None = None,
    filters: Mapping[str, str] | None = None,
    replace: bool = False,
) -> dict[str, object]:
    """Generate every plot supported by available post-processed evidence.

    Parameters
    ----------
    run_dir:
        Run containing a ``tables`` directory.
    output_dir:
        Destination for SVG files and ``plot_availability.csv``.  Defaults to
        ``<run_dir>/plots``.
    filters:
        Optional exact matches for configuration keys.  A filter cannot mix
        splits because every emitted plan is partitioned by all non-varying
        configuration keys.
    replace:
        By default, a different pre-existing artifact is treated as an
        immutable-output conflict.  Set true only for an intentional,
        atomic regeneration.
    """

    root = Path(run_dir).resolve()
    tables_dir = root / "tables"
    if not tables_dir.is_dir():
        raise ScreeningPlotError(f"tables directory is absent: {tables_dir}")
    destination = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (root / "plots").resolve()
    )
    requested_filters = {
        str(key): str(value)
        for key, value in (filters or {}).items()
        if value is not None
    }
    unknown = sorted(set(requested_filters) - set(CONFIG_KEYS))
    if unknown:
        raise ScreeningPlotError(
            f"unknown configuration filters: {', '.join(unknown)}"
        )
    tables = _Tables(tables_dir, requested_filters)
    availability: list[dict[str, object]] = []
    created: list[str] = []

    for family in PLOT_FAMILIES:
        try:
            plans = _HANDLERS[family](tables)
            if not plans:
                raise EvidenceUnavailable("no coherent plot groups were available")
        except EvidenceUnavailable as exc:
            availability.append(
                _availability_row(
                    None,
                    family=family,
                    status="unavailable",
                    reason=str(exc),
                    filters=requested_filters,
                )
            )
            continue

        for ordinal, plan in enumerate(plans, start=1):
            identity = json.dumps(
                {
                    "family": family,
                    "configuration": dict(plan.configuration),
                    "sources": plan.source_tables,
                    "ordinal": ordinal,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            suffix = hashlib.sha256(identity).hexdigest()[:10]
            filename = f"{_slug(family)}-{ordinal:03d}-{suffix}.svg"
            payload = _render(plan).encode("utf-8")
            _atomic_write(destination / filename, payload, replace=replace)
            created.append(filename)
            availability.append(
                _availability_row(
                    plan,
                    family=family,
                    status="available",
                    svg_path=filename,
                )
            )

    availability.sort(
        key=lambda row: (
            PLOT_FAMILIES.index(str(row["family"])),
            str(row["svg_path"]),
        )
    )
    availability_path = destination / "plot_availability.csv"
    _atomic_write(
        availability_path,
        _availability_csv(availability),
        replace=replace,
    )
    unavailable = sorted(
        {
            str(row["family"])
            for row in availability
            if row["status"] == "unavailable"
        }
    )
    return {
        "run_dir": str(root),
        "output_dir": str(destination),
        "plots_created": len(created),
        "plot_files": tuple(created),
        "families_available": tuple(
            family for family in PLOT_FAMILIES if family not in unavailable
        ),
        "families_unavailable": tuple(unavailable),
        "availability_csv": str(availability_path),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate dependency-free SVG screening plots from post-processed "
            "CSV evidence. Missing evidence is recorded, never fabricated."
        )
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--split")
    parser.add_argument("--evidence-grade")
    parser.add_argument("--codec")
    parser.add_argument("--basis-method")
    parser.add_argument("--rank")
    parser.add_argument("--coefficient-precision")
    parser.add_argument("--target-dtype")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="atomically replace different existing plot artifacts",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    filters = {
        "split": args.split,
        "evidence_grade": args.evidence_grade,
        "codec": args.codec,
        "basis_method": args.basis_method,
        "rank": args.rank,
        "coefficient_precision": args.coefficient_precision,
        "target_dtype": args.target_dtype,
    }
    summary = generate_screening_plots(
        args.run_dir,
        output_dir=args.output_dir,
        filters={key: value for key, value in filters.items() if value is not None},
        replace=args.replace,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = (
    "AVAILABILITY_COLUMNS",
    "CONFIG_KEYS",
    "EvidenceUnavailable",
    "PLOT_FAMILIES",
    "ScreeningPlotError",
    "generate_screening_plots",
    "main",
)

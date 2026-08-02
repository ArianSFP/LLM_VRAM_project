"""Evidence-only plotting helpers for the NVMe sealing study.

Matplotlib is imported lazily so the mathematical and trace tooling remains
usable without the optional plotting dependency.  Every plot:

* requires explicitly supplied, nonempty observations;
* validates the six scientific operating-point keys;
* rejects mixed operating points unless the varying key is a visible series;
* includes the complete configuration and sample count in its title and
  embedded figure metadata; and
* never creates a placeholder plot for an empty/header-only table.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import pandas as pd

from .statistics import (
    CONFIGURATION_KEYS,
    StatisticsInputError,
    configuration_metadata,
    validate_configuration_groups,
)


PathLike: TypeAlias = str | os.PathLike[str]
PlotData: TypeAlias = (
    pd.DataFrame
    | Mapping[str, Sequence[Any]]
    | Iterable[Mapping[str, Any]]
)


class PlotInputError(ValueError):
    """Raised when a supplied evidence table cannot support a plot."""


class PlotBackendUnavailable(ImportError):
    """Raised when the optional Matplotlib dependency is unavailable."""


@dataclass(frozen=True, slots=True)
class PlotMetadata:
    family: str
    title: str
    configuration: dict[str, str]
    sample_count: int
    sample_count_source: str
    table_rows: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


PLOT_FAMILIES: tuple[str, ...] = (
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
    "routing_weight_vs_sealing_difficulty",
    "activation_norm_vs_sealing_difficulty",
    "nvme_reads_and_wall_time_per_token",
)


def matplotlib_available() -> bool:
    """Return whether the optional plotting backend can be imported."""

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def _matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise PlotBackendUnavailable(
            "Matplotlib is required for plotting; install the 'plots' extra"
        ) from error
    return plt


def _as_nonempty_frame(data: PlotData, *, family: str) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        frame = data.copy()
    elif isinstance(data, Mapping):
        frame = pd.DataFrame(data)
    else:
        frame = pd.DataFrame.from_records(list(data))
    if frame.empty:
        raise PlotInputError(
            f"{family} requires nonempty evidence; header-only tables are unavailable"
        )
    return frame


def _require_columns(
    frame: pd.DataFrame, columns: Iterable[str], *, family: str
) -> None:
    required = tuple(dict.fromkeys(columns))
    missing = tuple(column for column in required if column not in frame.columns)
    if missing:
        raise PlotInputError(f"{family} is missing columns: {missing!r}")


def _numeric(
    frame: pd.DataFrame,
    column: str,
    *,
    family: str,
    nonnegative: bool = False,
) -> np.ndarray:
    try:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(
            dtype=np.float64
        )
    except (TypeError, ValueError) as error:
        raise PlotInputError(f"{family}: {column!r} must be numeric") from error
    if not np.all(np.isfinite(values)):
        raise PlotInputError(f"{family}: {column!r} contains nonfinite values")
    if nonnegative and np.any(values < 0):
        raise PlotInputError(f"{family}: {column!r} contains negative values")
    return values


def _normalise_series(series: str | Sequence[str] | None) -> tuple[str, ...]:
    if series is None:
        return ()
    if isinstance(series, str):
        return (series,)
    return tuple(series)


def _infer_sample_count(
    frame: pd.DataFrame, sample_count: int | None
) -> tuple[int, str]:
    if sample_count is not None:
        if (
            isinstance(sample_count, bool)
            or not isinstance(sample_count, (int, np.integer))
            or int(sample_count) <= 0
        ):
            raise PlotInputError("sample_count must be a positive integer")
        return int(sample_count), "explicit"

    # These table columns repeat the same support count across ranks or series;
    # max avoids counting the same evidence repeatedly.
    for column in (
        "sample_count",
        "rows_evaluated",
        "rows_total",
        "occurrences",
        "committed_tokens",
        "samples",
        "sequences",
    ):
        if column in frame.columns:
            values = _numeric(
                frame, column, family="sample-count inference", nonnegative=True
            )
            inferred = int(np.max(values))
            if inferred > 0:
                return inferred, column
    # A first-seal waterfall is a disjoint partition, so its row counts add.
    if "rows" in frame.columns:
        values = _numeric(
            frame, "rows", family="sample-count inference", nonnegative=True
        )
        inferred = int(np.sum(values))
        if inferred > 0:
            return inferred, "sum(rows)"
    # Raw observation tables have one plotted observation per row.  The source
    # is stated explicitly so this cannot be mistaken for a sequence count.
    return int(len(frame)), "table_rows"


def build_plot_metadata(
    data: PlotData,
    *,
    family: str,
    display_title: str,
    sample_count: int | None = None,
    labeled_by: Sequence[str] = (),
) -> PlotMetadata:
    """Validate a plot group and construct its auditable title metadata."""

    frame = _as_nonempty_frame(data, family=family)
    configuration = configuration_metadata(frame, labeled_by=labeled_by)
    count, source = _infer_sample_count(frame, sample_count)
    details = " | ".join(
        f"{key}={configuration[key]}" for key in CONFIGURATION_KEYS
    )
    title = (
        f"{display_title}\n{details} | "
        f"sample_count={count} ({source})"
    )
    return PlotMetadata(
        family=family,
        title=title,
        configuration=configuration,
        sample_count=count,
        sample_count_source=source,
        table_rows=len(frame),
    )


def _prepare(
    data: PlotData,
    *,
    family: str,
    display_title: str,
    required: Iterable[str],
    series: str | Sequence[str] | None,
    sample_count: int | None,
) -> tuple[pd.DataFrame, tuple[str, ...], PlotMetadata]:
    frame = _as_nonempty_frame(data, family=family)
    series_columns = _normalise_series(series)
    _require_columns(
        frame, (*required, *series_columns, *CONFIGURATION_KEYS), family=family
    )
    try:
        validate_configuration_groups(
            frame,
            labeled_by=set(series_columns) & set(CONFIGURATION_KEYS),
        )
        metadata = build_plot_metadata(
            frame,
            family=family,
            display_title=display_title,
            sample_count=sample_count,
            labeled_by=tuple(set(series_columns) & set(CONFIGURATION_KEYS)),
        )
    except StatisticsInputError as error:
        raise PlotInputError(f"{family}: {error}") from error
    return frame, series_columns, metadata


def _series_groups(
    frame: pd.DataFrame, series_columns: Sequence[str]
) -> list[tuple[str | None, pd.DataFrame]]:
    if not series_columns:
        return [(None, frame)]
    if frame.loc[:, list(series_columns)].isna().any(axis=None):
        raise PlotInputError("plot series columns must not contain nulls")
    grouper: str | list[str] = (
        series_columns[0]
        if len(series_columns) == 1
        else list(series_columns)
    )
    result: list[tuple[str, pd.DataFrame]] = []
    for key, group in frame.groupby(grouper, sort=True, dropna=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        label = ", ".join(
            f"{column}={value}"
            for column, value in zip(series_columns, key_tuple, strict=True)
        )
        result.append((label, group))
    return result


def _decorate(
    figure: Any,
    axes: Any,
    metadata: PlotMetadata,
    *,
    output_path: PathLike | None,
) -> Any:
    axes.set_title(metadata.title, fontsize=9)
    axes.grid(True, alpha=0.25)
    figure.tight_layout()
    # A stable in-memory metadata hook is useful to tests and notebook callers.
    figure._rankbounds_metadata = metadata.as_dict()
    if output_path is not None:
        destination = Path(output_path)
        if not destination.suffix:
            destination = destination.with_suffix(".png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        description = json.dumps(
            metadata.as_dict(), sort_keys=True, separators=(",", ":")
        )
        suffix = destination.suffix.lower()
        if suffix == ".png":
            embedded = {
                "Title": metadata.title,
                "Description": description,
                "Software": "rankbounds_nvme",
            }
        elif suffix == ".pdf":
            embedded = {
                "Title": metadata.title,
                "Subject": description,
                "Creator": "rankbounds_nvme",
            }
        elif suffix == ".svg":
            embedded = {
                "Title": metadata.title,
                "Description": description,
            }
        else:
            embedded = None
        figure.savefig(
            destination,
            dpi=160,
            bbox_inches="tight",
            metadata=embedded,
        )
    return figure


def _line_plot(
    data: PlotData,
    *,
    family: str,
    display_title: str,
    x_col: str,
    y_cols: Sequence[str],
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    y_limits: tuple[float, float] | None = None,
) -> Any:
    frame, series_columns, metadata = _prepare(
        data,
        family=family,
        display_title=display_title,
        required=(x_col, *y_cols),
        series=series,
        sample_count=sample_count,
    )
    _numeric(frame, x_col, family=family)
    for column in y_cols:
        values = _numeric(frame, column, family=family)
        if y_limits is not None and np.any(
            (values < y_limits[0]) | (values > y_limits[1])
        ):
            raise PlotInputError(
                f"{family}: {column!r} lies outside {y_limits!r}"
            )
    prepared_groups: list[tuple[str | None, pd.DataFrame]] = []
    for series_label, group in _series_groups(frame, series_columns):
        ordered = group.sort_values(x_col, kind="stable")
        if ordered.duplicated(x_col).any():
            raise PlotInputError(
                f"{family}: duplicate {x_col!r} values in one plotted series"
            )
        prepared_groups.append((series_label, ordered))
    plt = _matplotlib()
    figure, axes = plt.subplots(figsize=(8.5, 5.2))
    for series_label, ordered in prepared_groups:
        for y_col in y_cols:
            label_parts = [
                part for part in (series_label, y_col if len(y_cols) > 1 else None)
                if part is not None
            ]
            axes.plot(
                ordered[x_col],
                ordered[y_col],
                marker="o",
                linewidth=1.7,
                label="; ".join(label_parts) if label_parts else None,
            )
    axes.set_xlabel(x_label or x_col)
    axes.set_ylabel(y_label or " / ".join(y_cols))
    if y_limits is not None:
        axes.set_ylim(*y_limits)
    if series_columns or len(y_cols) > 1:
        axes.legend(fontsize=8)
    return _decorate(figure, axes, metadata, output_path=output_path)


def _bar_comparison(
    data: PlotData,
    *,
    family: str,
    display_title: str,
    category_col: str,
    value_col: str,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
    y_label: str | None = None,
) -> Any:
    frame, _, metadata = _prepare(
        data,
        family=family,
        display_title=display_title,
        required=(category_col, value_col),
        series=category_col,
        sample_count=sample_count,
    )
    values = _numeric(frame, value_col, family=family)
    if frame[category_col].isna().any():
        raise PlotInputError(f"{family}: category values contain nulls")
    if frame.duplicated(category_col).any():
        raise PlotInputError(
            f"{family}: one value per {category_col!r} is required"
        )
    plt = _matplotlib()
    figure, axes = plt.subplots(figsize=(8.5, 5.2))
    positions = np.arange(len(frame))
    axes.bar(positions, values)
    axes.set_xticks(positions, frame[category_col].astype(str), rotation=25)
    axes.set_xlabel(category_col)
    axes.set_ylabel(y_label or value_col)
    return _decorate(figure, axes, metadata, output_path=output_path)


def plot_unresolved_fraction_vs_rank(
    data: PlotData,
    *,
    rank_col: str = "rank",
    value_col: str = "unresolved_fraction",
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _line_plot(
        data,
        family="unresolved_fraction_vs_rank",
        display_title="Unresolved fraction versus cumulative rank",
        x_col=rank_col,
        y_cols=(value_col,),
        series=series,
        sample_count=sample_count,
        output_path=output_path,
        x_label="cumulative rank",
        y_label="unresolved fraction",
        y_limits=(0.0, 1.0),
    )


plot_unresolved_vs_rank = plot_unresolved_fraction_vs_rank


def plot_complete_vector_seal_fraction_vs_rank(
    data: PlotData,
    *,
    rank_col: str = "rank",
    value_col: str = "complete_vector_seal_fraction",
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _line_plot(
        data,
        family="complete_vector_seal_fraction_vs_rank",
        display_title="Complete-vector seal fraction versus rank",
        x_col=rank_col,
        y_cols=(value_col,),
        series=series,
        sample_count=sample_count,
        output_path=output_path,
        x_label="cumulative rank",
        y_label="complete-vector seal fraction",
        y_limits=(0.0, 1.0),
    )


plot_complete_vector_vs_rank = plot_complete_vector_seal_fraction_vs_rank


def plot_gate_up_joint_seal_fraction_vs_rank(
    data: PlotData,
    *,
    rank_col: str = "rank",
    value_col: str = "both_complete_fraction",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _line_plot(
        data,
        family="gate_up_joint_seal_fraction_vs_rank",
        display_title="Both-gate-and-up seal fraction versus rank",
        x_col=rank_col,
        y_cols=(value_col,),
        sample_count=sample_count,
        output_path=output_path,
        x_label="cumulative rank",
        y_label="both complete fraction",
        y_limits=(0.0, 1.0),
    )


plot_gate_up_joint_vs_rank = plot_gate_up_joint_seal_fraction_vs_rank


def plot_down_expert_vs_down_aggregate(
    expert_data: PlotData,
    aggregate_data: PlotData,
    *,
    rank_col: str = "rank",
    expert_value_col: str = "complete_vector_fraction",
    aggregate_value_col: str = "aggregate_complete_fraction",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    family = "down_expert_vs_down_aggregate"
    expert = _as_nonempty_frame(expert_data, family=family)
    aggregate = _as_nonempty_frame(aggregate_data, family=family)
    _require_columns(
        expert,
        (*CONFIGURATION_KEYS, rank_col, expert_value_col),
        family=family,
    )
    _require_columns(
        aggregate,
        (*CONFIGURATION_KEYS, rank_col, aggregate_value_col),
        family=family,
    )
    def collapse(frame: pd.DataFrame, value_col: str) -> pd.DataFrame:
        _numeric(frame, rank_col, family=family, nonnegative=True)
        values = _numeric(frame, value_col, family=family)
        if np.any((values < 0.0) | (values > 1.0)):
            raise PlotInputError(f"{family}: {value_col!r} must lie in [0, 1]")
        selected = frame.loc[:, [*CONFIGURATION_KEYS, rank_col]].copy()
        selected["_value"] = values
        if not selected.duplicated(rank_col).any():
            if "occurrences" in frame.columns:
                selected["occurrences"] = _numeric(
                    frame, "occurrences", family=family, nonnegative=True
                )
            return selected
        if "occurrences" not in frame.columns:
            raise PlotInputError(
                f"{family}: duplicate ranks require occurrence weights"
            )
        weights = _numeric(
            frame, "occurrences", family=family, nonnegative=True
        )
        selected["_weighted"] = values * weights
        selected["occurrences"] = weights
        grouped = (
            selected.groupby(
                [*CONFIGURATION_KEYS, rank_col],
                sort=True,
                dropna=False,
                as_index=False,
            )[["_weighted", "occurrences"]]
            .sum()
        )
        if np.any(grouped["occurrences"].to_numpy(dtype=np.float64) <= 0):
            raise PlotInputError(
                f"{family}: every rank requires positive occurrence weight"
            )
        grouped["_value"] = grouped["_weighted"] / grouped["occurrences"]
        return grouped.drop(columns="_weighted")

    left = collapse(expert, expert_value_col)
    left["_down_metric"] = "per_expert"
    right = collapse(aggregate, aggregate_value_col)
    right["_down_metric"] = "routed_aggregate"
    combined = pd.concat([left, right], ignore_index=True)
    return _line_plot(
        combined,
        family=family,
        display_title="Down expert versus routed-aggregate sealing",
        x_col=rank_col,
        y_cols=("_value",),
        series="_down_metric",
        sample_count=sample_count,
        output_path=output_path,
        x_label="cumulative rank",
        y_label="complete seal fraction",
        y_limits=(0.0, 1.0),
    )


plot_down_expert_vs_aggregate = plot_down_expert_vs_down_aggregate


def plot_first_seal_rank_histogram(
    data: PlotData,
    *,
    rank_col: str = "first_seal_rank",
    count_col: str | None = "rows",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    family = "first_seal_rank_histogram"
    required = [rank_col]
    if count_col is not None:
        required.append(count_col)
    frame, _, metadata = _prepare(
        data,
        family=family,
        display_title="First-seal-rank histogram",
        required=required,
        series=None,
        sample_count=sample_count,
    )
    if frame[rank_col].isna().any():
        raise PlotInputError(f"{family}: first-seal ranks contain nulls")
    if count_col is None:
        counts = frame.groupby(rank_col, sort=False, dropna=False).size()
    else:
        _numeric(frame, count_col, family=family, nonnegative=True)
        counts = frame.groupby(rank_col, sort=False, dropna=False)[count_col].sum()
    labels = [str(value) for value in counts.index]
    plt = _matplotlib()
    figure, axes = plt.subplots(figsize=(8.5, 5.2))
    positions = np.arange(len(counts))
    axes.bar(positions, counts.to_numpy(dtype=np.float64))
    axes.set_xticks(positions, labels, rotation=25)
    axes.set_xlabel("first seal rank")
    axes.set_ylabel("rows")
    return _decorate(figure, axes, metadata, output_path=output_path)


plot_first_seal_histogram = plot_first_seal_rank_histogram


def _histogram(
    data: PlotData,
    *,
    family: str,
    display_title: str,
    value_col: str,
    bins: int | Sequence[float] = 30,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
    x_label: str | None = None,
) -> Any:
    frame, _, metadata = _prepare(
        data,
        family=family,
        display_title=display_title,
        required=(value_col,),
        series=None,
        sample_count=sample_count,
    )
    values = _numeric(frame, value_col, family=family, nonnegative=True)
    plt = _matplotlib()
    figure, axes = plt.subplots(figsize=(8.5, 5.2))
    axes.hist(values, bins=bins)
    axes.set_xlabel(x_label or value_col)
    axes.set_ylabel("occurrences")
    return _decorate(figure, axes, metadata, output_path=output_path)


def plot_fallback_row_histogram(
    data: PlotData,
    *,
    value_col: str = "fallback_rows",
    bins: int | Sequence[float] = 30,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _histogram(
        data,
        family="fallback_row_histogram",
        display_title="Fallback-row histogram",
        value_col=value_col,
        bins=bins,
        sample_count=sample_count,
        output_path=output_path,
        x_label="fallback rows per occurrence",
    )


def plot_fallback_bytes_per_token_distribution(
    data: PlotData,
    *,
    value_col: str = "fallback_bytes_per_token",
    bins: int | Sequence[float] = 30,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _histogram(
        data,
        family="fallback_bytes_per_token_distribution",
        display_title="Fallback bytes per token distribution",
        value_col=value_col,
        bins=bins,
        sample_count=sample_count,
        output_path=output_path,
        x_label="fallback bytes per token",
    )


plot_fallback_bytes_per_token = plot_fallback_bytes_per_token_distribution


def plot_total_bytes_vs_rank(
    data: PlotData,
    *,
    rank_col: str = "rank",
    value_col: str = "total_repair_bytes",
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _line_plot(
        data,
        family="total_bytes_vs_rank",
        display_title="Total repair bytes versus rank",
        x_col=rank_col,
        y_cols=(value_col,),
        series=series,
        sample_count=sample_count,
        output_path=output_path,
        x_label="cumulative rank",
        y_label="total repair bytes",
    )


def plot_total_bytes_vs_sealed_fraction(
    data: PlotData,
    *,
    sealed_col: str = "sealed_fraction",
    bytes_col: str = "total_repair_bytes",
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _line_plot(
        data,
        family="total_bytes_vs_sealed_fraction",
        display_title="Total repair bytes versus sealed fraction",
        x_col=sealed_col,
        y_cols=(bytes_col,),
        series=series,
        sample_count=sample_count,
        output_path=output_path,
        x_label="sealed fraction",
        y_label="total repair bytes",
    )


def plot_traffic_pareto_frontier(
    data: PlotData,
    *,
    sealed_col: str = "sealed_fraction",
    bytes_col: str = "total_repair_bytes",
    pareto_col: str = "pareto_optimal",
    label_col: str | None = "rank",
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    family = "traffic_pareto_frontier"
    required = [sealed_col, bytes_col, pareto_col]
    if label_col is not None:
        required.append(label_col)
    frame, series_columns, metadata = _prepare(
        data,
        family=family,
        display_title="Traffic Pareto frontier",
        required=required,
        series=series,
        sample_count=sample_count,
    )
    sealed = _numeric(frame, sealed_col, family=family)
    byte_values = _numeric(frame, bytes_col, family=family, nonnegative=True)
    flags = frame[pareto_col]
    if flags.isna().any() or not flags.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).all():
        raise PlotInputError(f"{family}: {pareto_col!r} must contain booleans")
    prepared_groups = _series_groups(frame, series_columns)
    if not bool(flags.any()):
        raise PlotInputError(f"{family}: no Pareto-optimal rows were supplied")
    plt = _matplotlib()
    figure, axes = plt.subplots(figsize=(8.5, 5.2))
    for series_label, group in prepared_groups:
        prefix = f"{series_label}; " if series_label else ""
        axes.scatter(
            group[sealed_col],
            group[bytes_col],
            alpha=0.35,
            label=f"{prefix}all points",
        )
        frontier = group.loc[group[pareto_col]].sort_values(
            sealed_col, kind="stable"
        )
        if not frontier.empty:
            axes.plot(
                frontier[sealed_col],
                frontier[bytes_col],
                marker="o",
                linewidth=2.0,
                label=f"{prefix}Pareto optimal",
            )
            if label_col is not None:
                for _, row in frontier.iterrows():
                    axes.annotate(
                        str(row[label_col]),
                        (float(row[sealed_col]), float(row[bytes_col])),
                        xytext=(3, 3),
                        textcoords="offset points",
                        fontsize=7,
                    )
    axes.set_xlabel("sealed fraction")
    axes.set_ylabel("total repair bytes")
    axes.legend(fontsize=8)
    return _decorate(figure, axes, metadata, output_path=output_path)


plot_traffic_pareto = plot_traffic_pareto_frontier


def _heatmap(
    data: PlotData,
    *,
    family: str,
    display_title: str,
    row_col: str,
    column_col: str,
    value_col: str,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
    colorbar_label: str | None = None,
) -> Any:
    frame, _, metadata = _prepare(
        data,
        family=family,
        display_title=display_title,
        required=(row_col, column_col, value_col),
        series=None,
        sample_count=sample_count,
    )
    _numeric(frame, row_col, family=family)
    _numeric(frame, column_col, family=family)
    _numeric(frame, value_col, family=family)
    if frame.duplicated([row_col, column_col]).any():
        raise PlotInputError(
            f"{family}: duplicate ({row_col}, {column_col}) heatmap cells"
        )
    pivot = frame.pivot(index=row_col, columns=column_col, values=value_col)
    if pivot.isna().any(axis=None):
        raise PlotInputError(f"{family}: incomplete heatmap grid")
    plt = _matplotlib()
    figure, axes = plt.subplots(figsize=(9.0, 5.5))
    image = axes.imshow(pivot.to_numpy(dtype=np.float64), aspect="auto")
    axes.set_xticks(np.arange(len(pivot.columns)), pivot.columns)
    axes.set_yticks(np.arange(len(pivot.index)), pivot.index)
    axes.set_xlabel(column_col)
    axes.set_ylabel(row_col)
    colorbar = figure.colorbar(image, ax=axes)
    colorbar.set_label(colorbar_label or value_col)
    return _decorate(figure, axes, metadata, output_path=output_path)


def plot_per_layer_rank_needed_heatmap(
    data: PlotData,
    *,
    layer_col: str = "layer",
    target_col: str = "sealing_target",
    rank_col: str = "rank_needed",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _heatmap(
        data,
        family="per_layer_rank_needed_heatmap",
        display_title="Per-layer rank-needed heatmap",
        row_col=layer_col,
        column_col=target_col,
        value_col=rank_col,
        sample_count=sample_count,
        output_path=output_path,
        colorbar_label="rank needed",
    )


plot_layer_rank_heatmap = plot_per_layer_rank_needed_heatmap


def plot_per_layer_fallback_byte_heatmap(
    data: PlotData,
    *,
    layer_col: str = "layer",
    rank_col: str = "rank",
    value_col: str = "fallback_bytes",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _heatmap(
        data,
        family="per_layer_fallback_byte_heatmap",
        display_title="Per-layer fallback-byte heatmap",
        row_col=layer_col,
        column_col=rank_col,
        value_col=value_col,
        sample_count=sample_count,
        output_path=output_path,
        colorbar_label="fallback bytes",
    )


plot_layer_fallback_heatmap = plot_per_layer_fallback_byte_heatmap


def plot_hard_expert_concentration_curve(
    data: PlotData,
    *,
    rank_col: str = "difficulty_rank",
    value_col: str = "cumulative_fallback_fraction",
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _line_plot(
        data,
        family="hard_expert_concentration_curve",
        display_title="Hard-expert fallback concentration curve",
        x_col=rank_col,
        y_cols=(value_col,),
        series=series,
        sample_count=sample_count,
        output_path=output_path,
        x_label="experts ordered hardest first",
        y_label="cumulative fallback-byte fraction",
        y_limits=(0.0, 1.0),
    )


plot_hard_expert_concentration = plot_hard_expert_concentration_curve


def plot_error_budget_stacked(
    data: PlotData,
    *,
    rank_col: str = "rank",
    component_cols: Sequence[str] = (
        "coefficient_error_mean",
        "residual_tail_mean",
        "arithmetic_error_mean",
        "backend_error_mean",
    ),
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    family = "error_budget_stacked"
    frame, _, metadata = _prepare(
        data,
        family=family,
        display_title="Error-budget decomposition",
        required=(rank_col, *component_cols),
        series=None,
        sample_count=sample_count,
    )
    _numeric(frame, rank_col, family=family, nonnegative=True)
    for column in component_cols:
        _numeric(frame, column, family=family, nonnegative=True)
    ordered = frame.sort_values(rank_col, kind="stable")
    if ordered.duplicated(rank_col).any():
        raise PlotInputError(f"{family}: duplicate ranks")
    plt = _matplotlib()
    figure, axes = plt.subplots(figsize=(8.5, 5.2))
    axes.stackplot(
        ordered[rank_col].to_numpy(dtype=np.float64),
        *[
            ordered[column].to_numpy(dtype=np.float64)
            for column in component_cols
        ],
        labels=list(component_cols),
        alpha=0.85,
    )
    axes.set_xlabel("cumulative rank")
    axes.set_ylabel("mean radius contribution")
    axes.legend(fontsize=7, loc="upper right")
    return _decorate(figure, axes, metadata, output_path=output_path)


plot_error_budget = plot_error_budget_stacked


def _comparison_plot(
    data: PlotData,
    *,
    family: str,
    display_title: str,
    comparison_col: str,
    value_col: str,
    rank_col: str,
    sample_count: int | None,
    output_path: PathLike | None,
) -> Any:
    frame = _as_nonempty_frame(data, family=family)
    if rank_col in frame.columns:
        return _line_plot(
            frame,
            family=family,
            display_title=display_title,
            x_col=rank_col,
            y_cols=(value_col,),
            series=comparison_col,
            sample_count=sample_count,
            output_path=output_path,
            x_label="cumulative rank",
            y_label=value_col,
        )
    return _bar_comparison(
        frame,
        family=family,
        display_title=display_title,
        category_col=comparison_col,
        value_col=value_col,
        sample_count=sample_count,
        output_path=output_path,
    )


def plot_codec_comparison(
    data: PlotData,
    *,
    value_col: str = "total_repair_bytes",
    rank_col: str = "rank",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _comparison_plot(
        data,
        family="codec_comparison",
        display_title="Codec comparison",
        comparison_col="codec",
        value_col=value_col,
        rank_col=rank_col,
        sample_count=sample_count,
        output_path=output_path,
    )


def plot_basis_method_comparison(
    data: PlotData,
    *,
    value_col: str = "total_repair_bytes",
    rank_col: str = "rank",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _comparison_plot(
        data,
        family="basis_method_comparison",
        display_title="Basis-method comparison",
        comparison_col="basis_method",
        value_col=value_col,
        rank_col=rank_col,
        sample_count=sample_count,
        output_path=output_path,
    )


plot_basis_comparison = plot_basis_method_comparison


def plot_coefficient_precision_comparison(
    data: PlotData,
    *,
    value_col: str = "total_repair_bytes",
    rank_col: str = "rank",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _comparison_plot(
        data,
        family="coefficient_precision_comparison",
        display_title="Coefficient-precision comparison",
        comparison_col="coefficient_precision",
        value_col=value_col,
        rank_col=rank_col,
        sample_count=sample_count,
        output_path=output_path,
    )


plot_precision_comparison = plot_coefficient_precision_comparison


def plot_ideal_geometry_vs_deployable_metadata(
    data: PlotData,
    *,
    value_col: str = "total_repair_bytes",
    rank_col: str = "rank",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _comparison_plot(
        data,
        family="ideal_geometry_vs_deployable_metadata",
        display_title="Ideal geometry versus deployable metadata",
        comparison_col="evidence_grade",
        value_col=value_col,
        rank_col=rank_col,
        sample_count=sample_count,
        output_path=output_path,
    )


plot_ideal_vs_deployable = plot_ideal_geometry_vs_deployable_metadata


def plot_routing_weight_vs_sealing_difficulty(
    data: PlotData,
    *,
    weight_col: str = "routing_weight_decile",
    difficulty_col: str = "unresolved_fraction",
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _line_plot(
        data,
        family="routing_weight_vs_sealing_difficulty",
        display_title="Routing weight versus sealing difficulty",
        x_col=weight_col,
        y_cols=(difficulty_col,),
        series=series,
        sample_count=sample_count,
        output_path=output_path,
        x_label="routing-weight decile",
        y_label=difficulty_col,
    )


plot_routing_weight_difficulty = plot_routing_weight_vs_sealing_difficulty


def plot_activation_norm_vs_sealing_difficulty(
    data: PlotData,
    *,
    norm_col: str = "activation_norm_decile",
    difficulty_col: str = "unresolved_fraction",
    series: str | Sequence[str] | None = None,
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    return _line_plot(
        data,
        family="activation_norm_vs_sealing_difficulty",
        display_title="Activation norm versus sealing difficulty",
        x_col=norm_col,
        y_cols=(difficulty_col,),
        series=series,
        sample_count=sample_count,
        output_path=output_path,
        x_label="activation-norm decile",
        y_label=difficulty_col,
    )


plot_activation_norm_difficulty = plot_activation_norm_vs_sealing_difficulty


def plot_nvme_reads_and_wall_time_per_token(
    data: PlotData,
    *,
    token_col: str = "token_position",
    reads_col: str = "observed_read_bytes",
    elapsed_col: str = "elapsed_seconds",
    series: str | Sequence[str] | None = "sequence_id",
    sample_count: int | None = None,
    output_path: PathLike | None = None,
) -> Any:
    family = "nvme_reads_and_wall_time_per_token"
    frame, series_columns, metadata = _prepare(
        data,
        family=family,
        display_title="NVMe reads and wall time per captured token",
        required=(token_col, reads_col, elapsed_col),
        series=series,
        sample_count=sample_count,
    )
    _numeric(frame, token_col, family=family)
    _numeric(frame, reads_col, family=family, nonnegative=True)
    _numeric(frame, elapsed_col, family=family, nonnegative=True)
    prepared_groups: list[tuple[str | None, pd.DataFrame]] = []
    for label, group in _series_groups(frame, series_columns):
        ordered = group.sort_values(token_col, kind="stable")
        if ordered.duplicated(token_col).any():
            raise PlotInputError(
                f"{family}: duplicate token positions in one plotted series"
            )
        prepared_groups.append((label, ordered))
    plt = _matplotlib()
    figure, left = plt.subplots(figsize=(9.0, 5.4))
    right = left.twinx()
    for label, ordered in prepared_groups:
        prefix = f"{label}; " if label else ""
        left.plot(
            ordered[token_col],
            ordered[reads_col],
            marker="o",
            label=f"{prefix}NVMe reads",
        )
        right.plot(
            ordered[token_col],
            ordered[elapsed_col],
            marker="s",
            linestyle="--",
            label=f"{prefix}wall time",
        )
    left.set_xlabel("committed token position")
    left.set_ylabel("observed NVMe read bytes")
    right.set_ylabel("elapsed seconds")
    handles_left, labels_left = left.get_legend_handles_labels()
    handles_right, labels_right = right.get_legend_handles_labels()
    left.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        fontsize=7,
    )
    # _decorate expects the title/grid axes; the second axis remains attached
    # to the same figure and its labels are preserved by tight_layout.
    return _decorate(figure, left, metadata, output_path=output_path)


plot_nvme_reads_walltime = plot_nvme_reads_and_wall_time_per_token


PLOT_FUNCTIONS: Mapping[str, Any] = {
    "unresolved_fraction_vs_rank": plot_unresolved_fraction_vs_rank,
    "complete_vector_seal_fraction_vs_rank": (
        plot_complete_vector_seal_fraction_vs_rank
    ),
    "gate_up_joint_seal_fraction_vs_rank": (
        plot_gate_up_joint_seal_fraction_vs_rank
    ),
    "down_expert_vs_down_aggregate": plot_down_expert_vs_down_aggregate,
    "first_seal_rank_histogram": plot_first_seal_rank_histogram,
    "fallback_row_histogram": plot_fallback_row_histogram,
    "fallback_bytes_per_token_distribution": (
        plot_fallback_bytes_per_token_distribution
    ),
    "total_bytes_vs_rank": plot_total_bytes_vs_rank,
    "total_bytes_vs_sealed_fraction": plot_total_bytes_vs_sealed_fraction,
    "traffic_pareto_frontier": plot_traffic_pareto_frontier,
    "per_layer_rank_needed_heatmap": plot_per_layer_rank_needed_heatmap,
    "per_layer_fallback_byte_heatmap": plot_per_layer_fallback_byte_heatmap,
    "hard_expert_concentration_curve": plot_hard_expert_concentration_curve,
    "error_budget_stacked": plot_error_budget_stacked,
    "codec_comparison": plot_codec_comparison,
    "basis_method_comparison": plot_basis_method_comparison,
    "coefficient_precision_comparison": (
        plot_coefficient_precision_comparison
    ),
    "ideal_geometry_vs_deployable_metadata": (
        plot_ideal_geometry_vs_deployable_metadata
    ),
    "routing_weight_vs_sealing_difficulty": (
        plot_routing_weight_vs_sealing_difficulty
    ),
    "activation_norm_vs_sealing_difficulty": (
        plot_activation_norm_vs_sealing_difficulty
    ),
    "nvme_reads_and_wall_time_per_token": (
        plot_nvme_reads_and_wall_time_per_token
    ),
}


def generate_plot_suite(
    specifications: Mapping[str, Mapping[str, Any]],
    output_directory: PathLike,
    *,
    extension: str = "png",
) -> dict[str, Path]:
    """Generate exactly the explicitly specified nonempty plot families.

    A specification is ``{"args": (...), "kwargs": {...}}``.  For ordinary
    one-table plots, ``{"data": frame, "kwargs": {...}}`` is accepted as a
    convenience.  Missing families are left absent; they are never replaced
    by empty figures.
    """

    if not specifications:
        raise PlotInputError("at least one explicit plot specification is required")
    suffix = extension.lstrip(".")
    if not suffix:
        raise PlotInputError("plot extension cannot be empty")
    output_root = Path(output_directory)
    generated: dict[str, Path] = {}
    for family, specification in specifications.items():
        try:
            function = PLOT_FUNCTIONS[family]
        except KeyError as error:
            raise PlotInputError(f"unknown plot family {family!r}") from error
        if not isinstance(specification, Mapping):
            raise TypeError(f"plot specification for {family!r} must be a mapping")
        kwargs = dict(specification.get("kwargs", {}))
        if "args" in specification and "data" in specification:
            raise PlotInputError(
                f"{family}: specify either 'args' or 'data', not both"
            )
        if "args" in specification:
            args = tuple(specification["args"])
        elif "data" in specification:
            args = (specification["data"],)
        else:
            raise PlotInputError(f"{family}: missing explicit data")
        destination = output_root / f"{family}.{suffix}"
        if "output_path" in kwargs:
            raise PlotInputError(
                f"{family}: generate_plot_suite controls output_path"
            )
        kwargs["output_path"] = destination
        function(*args, **kwargs)
        generated[family] = destination
    return generated


__all__ = [
    "PLOT_FAMILIES",
    "PLOT_FUNCTIONS",
    "PlotBackendUnavailable",
    "PlotInputError",
    "PlotMetadata",
    "build_plot_metadata",
    "generate_plot_suite",
    "matplotlib_available",
    "plot_activation_norm_difficulty",
    "plot_activation_norm_vs_sealing_difficulty",
    "plot_basis_comparison",
    "plot_basis_method_comparison",
    "plot_codec_comparison",
    "plot_coefficient_precision_comparison",
    "plot_complete_vector_seal_fraction_vs_rank",
    "plot_complete_vector_vs_rank",
    "plot_down_expert_vs_aggregate",
    "plot_down_expert_vs_down_aggregate",
    "plot_error_budget",
    "plot_error_budget_stacked",
    "plot_fallback_bytes_per_token",
    "plot_fallback_bytes_per_token_distribution",
    "plot_fallback_row_histogram",
    "plot_first_seal_histogram",
    "plot_first_seal_rank_histogram",
    "plot_gate_up_joint_seal_fraction_vs_rank",
    "plot_gate_up_joint_vs_rank",
    "plot_hard_expert_concentration",
    "plot_hard_expert_concentration_curve",
    "plot_ideal_geometry_vs_deployable_metadata",
    "plot_ideal_vs_deployable",
    "plot_layer_fallback_heatmap",
    "plot_layer_rank_heatmap",
    "plot_nvme_reads_and_wall_time_per_token",
    "plot_nvme_reads_walltime",
    "plot_per_layer_fallback_byte_heatmap",
    "plot_per_layer_rank_needed_heatmap",
    "plot_precision_comparison",
    "plot_routing_weight_difficulty",
    "plot_routing_weight_vs_sealing_difficulty",
    "plot_total_bytes_vs_rank",
    "plot_total_bytes_vs_sealed_fraction",
    "plot_traffic_pareto",
    "plot_traffic_pareto_frontier",
    "plot_unresolved_fraction_vs_rank",
    "plot_unresolved_vs_rank",
]

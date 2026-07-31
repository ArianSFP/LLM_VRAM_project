"""Deterministic sequence-clustered intervals and dependency-free SVG plots.

The bootstrap resamples whole sequence clusters, never token rows
independently.  SVG rendering requires every disclosure field mandated by the
experiment contract and uses only the Python standard library plus NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Callable, Hashable, Sequence

import numpy as np


DEFAULT_BOOTSTRAP_REPLICATES = 2_000
DEFAULT_BOOTSTRAP_SEED = 20260730


def arithmetic_mean(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("mean statistic requires finite nonempty values")
    return float(np.mean(array, dtype=np.float64))


def median_statistic(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("median statistic requires finite nonempty values")
    return float(np.median(array))


@dataclass(frozen=True)
class ClusteredBootstrapResult:
    """Screening interval from whole-sequence cluster resampling."""

    metric: str
    statistic_name: str
    point_estimate: float
    lower_95: float
    upper_95: float
    confidence: float
    replicates: int
    seed: int
    sequence_count: int
    observation_count: int
    replicate_estimates: np.ndarray
    method: str = "whole_sequence_cluster_bootstrap_percentile"

    def __post_init__(self) -> None:
        estimates = np.asarray(self.replicate_estimates, dtype=np.float64)
        if (
            not str(self.metric)
            or not str(self.statistic_name)
            or estimates.shape != (int(self.replicates),)
            or not np.all(np.isfinite(estimates))
            or int(self.replicates) <= 0
            or int(self.sequence_count) <= 0
            or int(self.observation_count) <= 0
            or not 0.0 < float(self.confidence) < 1.0
        ):
            raise ValueError("clustered bootstrap result metadata is invalid")
        if not (
            np.isfinite(self.point_estimate)
            and np.isfinite(self.lower_95)
            and np.isfinite(self.upper_95)
            and self.lower_95 <= self.upper_95
        ):
            raise ValueError("clustered bootstrap estimates are invalid")
        frozen = np.array(estimates, copy=True)
        frozen.flags.writeable = False
        object.__setattr__(self, "replicate_estimates", frozen)
        object.__setattr__(self, "metric", str(self.metric))
        object.__setattr__(self, "statistic_name", str(self.statistic_name))
        object.__setattr__(self, "point_estimate", float(self.point_estimate))
        object.__setattr__(self, "lower_95", float(self.lower_95))
        object.__setattr__(self, "upper_95", float(self.upper_95))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "replicates", int(self.replicates))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "sequence_count", int(self.sequence_count))
        object.__setattr__(self, "observation_count", int(self.observation_count))

    def as_dict(self, *, include_replicates: bool = False) -> dict[str, object]:
        result: dict[str, object] = {
            "metric": self.metric,
            "statistic": self.statistic_name,
            "point_estimate": self.point_estimate,
            "lower_95": self.lower_95,
            "upper_95": self.upper_95,
            "confidence": self.confidence,
            "replicates": self.replicates,
            "seed": self.seed,
            "sequence_count": self.sequence_count,
            "observation_count": self.observation_count,
            "method": self.method,
        }
        if include_replicates:
            result["replicate_estimates"] = self.replicate_estimates.tolist()
        return result


def clustered_sequence_bootstrap(
    values: Sequence[float] | np.ndarray,
    sequence_ids: Sequence[Hashable],
    *,
    metric: str,
    statistic: Callable[[np.ndarray], float] = arithmetic_mean,
    statistic_name: str | None = None,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = 0.95,
) -> ClusteredBootstrapResult:
    """Resample complete sequences and pool all rows from sampled clusters."""

    observations = np.asarray(values, dtype=np.float64)
    identifiers = tuple(sequence_ids)
    if (
        observations.ndim != 1
        or observations.size == 0
        or not np.all(np.isfinite(observations))
        or len(identifiers) != observations.size
    ):
        raise ValueError("values and sequence IDs must be aligned finite vectors")
    count = int(replicates)
    if count <= 0 or isinstance(replicates, bool):
        raise ValueError("replicates must be a positive integer")
    confidence_value = float(confidence)
    if not 0.0 < confidence_value < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if not str(metric):
        raise ValueError("metric must be nonempty")

    groups: dict[Hashable, list[int]] = {}
    for index, identifier in enumerate(identifiers):
        try:
            groups.setdefault(identifier, []).append(index)
        except TypeError as error:
            raise ValueError("sequence IDs must be hashable") from error
    if not groups:
        raise ValueError("at least one sequence cluster is required")
    cluster_indices = tuple(
        np.asarray(indices, dtype=np.int64) for indices in groups.values()
    )
    cluster_count = len(cluster_indices)
    rng = np.random.default_rng(int(seed))
    estimates = np.empty(count, dtype=np.float64)
    for replicate in range(count):
        sampled_clusters = rng.integers(
            0, cluster_count, size=cluster_count
        )
        sampled_indices = np.concatenate(
            [cluster_indices[int(index)] for index in sampled_clusters]
        )
        estimate = float(statistic(observations[sampled_indices]))
        if not np.isfinite(estimate):
            raise ValueError("bootstrap statistic returned a nonfinite value")
        estimates[replicate] = estimate
    point = float(statistic(observations))
    if not np.isfinite(point):
        raise ValueError("point statistic returned a nonfinite value")
    tail = (1.0 - confidence_value) / 2.0
    lower, upper = np.quantile(
        estimates, [tail, 1.0 - tail], method="linear"
    )
    name = (
        str(statistic_name)
        if statistic_name is not None
        else getattr(statistic, "__name__", statistic.__class__.__name__)
    )
    return ClusteredBootstrapResult(
        metric=str(metric),
        statistic_name=name,
        point_estimate=point,
        lower_95=float(lower),
        upper_95=float(upper),
        confidence=confidence_value,
        replicates=count,
        seed=int(seed),
        sequence_count=cluster_count,
        observation_count=int(observations.size),
        replicate_estimates=estimates,
    )


@dataclass(frozen=True)
class PlotMetadata:
    """Mandatory visible disclosures for every generated experiment plot."""

    split: str
    evidence_grade: str
    sample_count: int
    candidate_source: str
    representation: str
    precision: str
    full_vocabulary_status: str
    static_storage_assumption: str
    test_opened_status: str

    def __post_init__(self) -> None:
        string_fields = (
            "split",
            "evidence_grade",
            "candidate_source",
            "representation",
            "precision",
            "full_vocabulary_status",
            "static_storage_assumption",
            "test_opened_status",
        )
        for name in string_fields:
            value = str(getattr(self, name))
            if not value.strip():
                raise ValueError(f"plot metadata field {name} must be nonempty")
            object.__setattr__(self, name, value)
        count = int(self.sample_count)
        if count < 0 or isinstance(self.sample_count, bool):
            raise ValueError("sample_count must be a nonnegative integer")
        object.__setattr__(self, "sample_count", count)

    def visible_lines(self) -> tuple[str, ...]:
        return (
            f"split: {self.split}",
            f"evidence grade: {self.evidence_grade}",
            f"sample count: {self.sample_count}",
            f"candidate source: {self.candidate_source}",
            f"representation: {self.representation}",
            f"precision: {self.precision}",
            f"full-vocabulary status: {self.full_vocabulary_status}",
            f"static-storage assumption: {self.static_storage_assumption}",
            f"test-opened status: {self.test_opened_status}",
        )


@dataclass(frozen=True)
class PlotSeries:
    label: str
    x: np.ndarray
    y: np.ndarray
    color: str | None = None
    mode: str = "line_and_points"

    def __post_init__(self) -> None:
        x = np.asarray(self.x, dtype=np.float64)
        y = np.asarray(self.y, dtype=np.float64)
        if (
            not str(self.label)
            or x.ndim != 1
            or y.shape != x.shape
            or x.size == 0
            or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(y))
        ):
            raise ValueError("plot series must contain aligned finite vectors")
        if self.mode not in {"line", "points", "line_and_points"}:
            raise ValueError("unsupported SVG series mode")
        x_copy = np.array(x, copy=True)
        y_copy = np.array(y, copy=True)
        x_copy.flags.writeable = False
        y_copy.flags.writeable = False
        object.__setattr__(self, "label", str(self.label))
        object.__setattr__(self, "x", x_copy)
        object.__setattr__(self, "y", y_copy)
        if self.color is not None:
            object.__setattr__(self, "color", str(self.color))


def _format_number(value: float) -> str:
    return format(float(value), ".8g")


def _expanded_range(minimum: float, maximum: float) -> tuple[float, float]:
    if minimum < maximum:
        padding = (maximum - minimum) * 0.04
        return minimum - padding, maximum + padding
    padding = max(1.0, abs(minimum) * 0.05)
    return minimum - padding, maximum + padding


def render_svg_plot(
    *,
    title: str,
    x_label: str,
    y_label: str,
    series: Sequence[PlotSeries],
    metadata: PlotMetadata,
    width: int = 960,
    height: int = 720,
) -> str:
    """Render a deterministic line/scatter SVG with visible disclosures."""

    records = tuple(series)
    if not str(title) or not str(x_label) or not str(y_label) or not records:
        raise ValueError("plot title, axis labels, and series are required")
    canvas_width = int(width)
    canvas_height = int(height)
    if canvas_width < 640 or canvas_height < 560:
        raise ValueError("SVG canvas is too small for mandatory metadata")
    left = 82.0
    right = 34.0
    top = 68.0
    bottom = 226.0
    plot_width = canvas_width - left - right
    plot_height = canvas_height - top - bottom
    all_x = np.concatenate([record.x for record in records])
    all_y = np.concatenate([record.y for record in records])
    x_min, x_max = _expanded_range(float(np.min(all_x)), float(np.max(all_x)))
    y_min, y_max = _expanded_range(float(np.min(all_y)), float(np.max(all_y)))

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def sy(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_height

    palette = (
        "#0b6e99",
        "#c94c4c",
        "#3a8f5b",
        "#7b5fc6",
        "#cf7f17",
        "#486581",
    )
    output: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{canvas_width}" height="{canvas_height}" '
            f'viewBox="0 0 {canvas_width} {canvas_height}" role="img">'
        ),
        f"<title>{escape(str(title))}</title>",
        "<style>"
        "text{font-family:Segoe UI,Arial,sans-serif;fill:#17212b}"
        ".tick{font-size:11px}.label{font-size:13px;font-weight:600}"
        ".meta{font-size:11px}.legend{font-size:11px}"
        "</style>",
        f'<rect x="0" y="0" width="{canvas_width}" height="{canvas_height}" fill="#ffffff"/>',
        (
            f'<text x="{canvas_width / 2:.2f}" y="30" text-anchor="middle" '
            f'font-size="18" font-weight="700">{escape(str(title))}</text>'
        ),
    ]
    metadata_text = " | ".join(metadata.visible_lines())
    output.append(f"<metadata>{escape(metadata_text)}</metadata>")

    tick_count = 5
    for index in range(tick_count):
        fraction = index / (tick_count - 1)
        x_value = x_min + fraction * (x_max - x_min)
        x_position = sx(x_value)
        output.append(
            f'<line x1="{x_position:.3f}" y1="{top:.3f}" '
            f'x2="{x_position:.3f}" y2="{top + plot_height:.3f}" '
            'stroke="#e5e9ed" stroke-width="1"/>'
        )
        output.append(
            f'<text class="tick" x="{x_position:.3f}" '
            f'y="{top + plot_height + 18:.3f}" text-anchor="middle">'
            f"{escape(_format_number(x_value))}</text>"
        )
        y_value = y_min + fraction * (y_max - y_min)
        y_position = sy(y_value)
        output.append(
            f'<line x1="{left:.3f}" y1="{y_position:.3f}" '
            f'x2="{left + plot_width:.3f}" y2="{y_position:.3f}" '
            'stroke="#e5e9ed" stroke-width="1"/>'
        )
        output.append(
            f'<text class="tick" x="{left - 10:.3f}" '
            f'y="{y_position + 4:.3f}" text-anchor="end">'
            f"{escape(_format_number(y_value))}</text>"
        )
    output.extend(
        [
            (
                f'<line x1="{left:.3f}" y1="{top + plot_height:.3f}" '
                f'x2="{left + plot_width:.3f}" y2="{top + plot_height:.3f}" '
                'stroke="#17212b" stroke-width="1.4"/>'
            ),
            (
                f'<line x1="{left:.3f}" y1="{top:.3f}" '
                f'x2="{left:.3f}" y2="{top + plot_height:.3f}" '
                'stroke="#17212b" stroke-width="1.4"/>'
            ),
            (
                f'<text class="label" x="{left + plot_width / 2:.3f}" '
                f'y="{top + plot_height + 46:.3f}" text-anchor="middle">'
                f"{escape(str(x_label))}</text>"
            ),
            (
                f'<text class="label" x="20" y="{top + plot_height / 2:.3f}" '
                f'text-anchor="middle" transform="rotate(-90 20 '
                f'{top + plot_height / 2:.3f})">{escape(str(y_label))}</text>'
            ),
        ]
    )
    legend_x = left + 10
    legend_y = top + 16
    for index, record in enumerate(records):
        color = record.color or palette[index % len(palette)]
        points = " ".join(
            f"{sx(float(x)):.3f},{sy(float(y)):.3f}"
            for x, y in zip(record.x, record.y, strict=True)
        )
        if record.mode in {"line", "line_and_points"}:
            output.append(
                f'<polyline points="{points}" fill="none" '
                f'stroke="{escape(color)}" stroke-width="2"/>'
            )
        if record.mode in {"points", "line_and_points"}:
            for x, y in zip(record.x, record.y, strict=True):
                output.append(
                    f'<circle cx="{sx(float(x)):.3f}" cy="{sy(float(y)):.3f}" '
                    f'r="3" fill="{escape(color)}"/>'
                )
        current_legend_y = legend_y + 17 * index
        output.append(
            f'<line x1="{legend_x:.3f}" y1="{current_legend_y:.3f}" '
            f'x2="{legend_x + 20:.3f}" y2="{current_legend_y:.3f}" '
            f'stroke="{escape(color)}" stroke-width="2"/>'
        )
        output.append(
            f'<text class="legend" x="{legend_x + 26:.3f}" '
            f'y="{current_legend_y + 4:.3f}">{escape(record.label)}</text>'
        )

    metadata_y = top + plot_height + 78
    for index, line in enumerate(metadata.visible_lines()):
        column = index // 5
        row = index % 5
        x = 24 + column * (canvas_width / 2)
        y = metadata_y + row * 18
        output.append(
            f'<text class="meta" x="{x:.3f}" y="{y:.3f}">'
            f"{escape(line)}</text>"
        )
    output.append("</svg>")
    return "\n".join(output) + "\n"


def write_svg(path: str | Path, svg: str) -> Path:
    """Write a rendered SVG to an existing parent directory."""

    destination = Path(path)
    if not destination.parent.exists():
        raise FileNotFoundError(destination.parent)
    content = str(svg)
    if not content.lstrip().startswith("<svg") or not content.rstrip().endswith(
        "</svg>"
    ):
        raise ValueError("content is not a complete SVG document")
    destination.write_text(content, encoding="utf-8", newline="\n")
    return destination


__all__ = [
    "ClusteredBootstrapResult",
    "DEFAULT_BOOTSTRAP_REPLICATES",
    "DEFAULT_BOOTSTRAP_SEED",
    "PlotMetadata",
    "PlotSeries",
    "arithmetic_mean",
    "clustered_sequence_bootstrap",
    "median_statistic",
    "render_svg_plot",
    "write_svg",
]

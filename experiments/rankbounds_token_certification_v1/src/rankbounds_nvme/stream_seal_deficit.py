"""Authenticated bounded-memory pooling of held-out seal-deficit histograms.

The general supplemental postprocessor materializes every occurrence result.
This module intentionally does one much smaller job: it reads one completed
test-group JSON document at a time, authenticates it against its atomic
checkpoint entry and the compact trace, and merges only fixed-size statistics
and the 192-bin seal-deficit histogram.

Invoke it independently of :mod:`rankbounds_nvme.cli`::

    python -m rankbounds_nvme.stream_seal_deficit \
        --run-dir RUN \
        --down-aggregate-dir RUN/down_aggregate_test \
        --output NEW_OUTPUT/seal_deficit_overall_by_rank.csv

The destination must be new and must not be inside either evidence directory.
No checkpoint, run table, or resource-accounting artifact is modified.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .postprocess_supplemental import (
    DOWN_AGGREGATE_BOUND_EVALUATOR,
    DOWN_AGGREGATE_CHECKPOINT_FORMAT,
    DOWN_AGGREGATE_SUMMARY_FORMAT,
    SEAL_DEFICIT_OVERALL_COLUMNS,
    SEAL_DEFICIT_RANKS,
    SupplementalPostprocessError,
    _SEAL_DEFICIT_STAT_NAMES,
    _SEAL_DEFICIT_THRESHOLD_LABELS,
    _context,
    _histogram_quantile_bounds,
    _validate_deficit_payload,
)
from .trace_v2 import TraceDataset


CHECKPOINT_FORMAT = "rankbounds-out-of-core-checkpoint-v1"
OUTPUT_NAME = "seal_deficit_overall_by_rank.csv"
MATH_GRADE = "mathematical_sound"
IDEAL_GRADE = "ideal_geometry"
EXACT_METADATA_GRADE = "exact_float64_research_control"
DEPLOYABLE_METADATA_GRADE = "deployable_metadata"
PROJECTIONS = ("gate", "up", "down")
OUTPUT_PROJECTIONS = (
    "gate",
    "up",
    "down",
    "gate_up_pooled_rows",
    "down_aggregate",
)
DEFAULT_MAX_JSON_BYTES = 64 * 1024**2


class StreamingSealDeficitError(ValueError):
    """An input failed authentication or the exact pooling contract."""


def _reject_constant(value: str) -> None:
    raise StreamingSealDeficitError(
        f"JSON contains a non-finite numeric constant: {value}"
    )


def _decode_json(data: bytes, *, name: str) -> dict[str, Any]:
    try:
        value = json.loads(
            data,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StreamingSealDeficitError(
            f"{name} is not strict UTF-8 JSON"
        ) from exc
    if not isinstance(value, dict):
        raise StreamingSealDeficitError(f"{name} must be a JSON object")
    return value


@dataclass(slots=True)
class _ReadAudit:
    files: int = 0
    bytes: int = 0
    maximum_single_json_bytes: int = 0

    def record(self, size: int) -> None:
        self.files += 1
        self.bytes += int(size)
        self.maximum_single_json_bytes = max(
            self.maximum_single_json_bytes, int(size)
        )


def _read_json_bounded(
    path: Path,
    *,
    max_bytes: int,
    audit: _ReadAudit,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise StreamingSealDeficitError(
            f"JSON input is absent: {path}"
        ) from exc
    if size > max_bytes:
        raise StreamingSealDeficitError(
            f"JSON input exceeds the per-document memory bound "
            f"({size} > {max_bytes}): {path}"
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise StreamingSealDeficitError(
            f"cannot read JSON input: {path}"
        ) from exc
    audit.record(len(data))
    if expected_sha256 is not None:
        expected = _sha256_text(
            expected_sha256, name=f"{path.name} declared SHA-256"
        )
        observed = hashlib.sha256(data).hexdigest()
        if observed != expected:
            raise StreamingSealDeficitError(
                f"authenticated JSON checksum mismatch: {path}"
            )
    return _decode_json(data, name=str(path))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_text(value: object, *, name: str) -> str:
    if not isinstance(value, str):
        raise StreamingSealDeficitError(f"{name} must be text")
    lowered = value.lower()
    if (
        len(lowered) != 64
        or any(character not in "0123456789abcdef" for character in lowered)
    ):
        raise StreamingSealDeficitError(f"{name} is not a SHA-256 digest")
    return lowered


def _mapping(value: object, *, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise StreamingSealDeficitError(f"{name} must be an object")
    return value


def _sequence(value: object, *, name: str) -> Sequence[Any]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
    ):
        raise StreamingSealDeficitError(f"{name} must be an array")
    return value


def _string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise StreamingSealDeficitError(f"{name} must be non-empty text")
    return value


def _integer(
    value: object,
    *,
    name: str,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise StreamingSealDeficitError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise StreamingSealDeficitError(
            f"{name} must be at least {minimum}"
        )
    return result


def _number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StreamingSealDeficitError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise StreamingSealDeficitError(f"{name} must be finite")
    return result


def _text(value: object) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _safe_relative_result(
    *,
    root: Path,
    allowed_directory: Path,
    raw_path: object,
    name: str,
) -> Path:
    relative = Path(_string(raw_path, name=name).replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        raise StreamingSealDeficitError(f"{name} is unsafe")
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(allowed_directory)
    except ValueError as exc:
        raise StreamingSealDeficitError(
            f"{name} escapes its authenticated result directory"
        ) from exc
    if not resolved.is_file():
        raise StreamingSealDeficitError(
            f"authenticated result file is absent: {resolved}"
        )
    return resolved


def _checkpoint_key(layer: int, projection: str, expert: int) -> str:
    return f"{layer:03d}:{projection}:{expert:04d}"


def _aggregate_record_key(
    sequence_id: str, token_position: int, layer: int
) -> str:
    return f"{len(sequence_id)}:{sequence_id}:{token_position}:{layer}"


@dataclass(frozen=True, slots=True)
class _ExpectedOccurrence:
    sample_id: str
    sequence_id: str
    token_position: int
    context_length: int
    prompt_domain: str
    active_slot: int
    routing_weight: float


@dataclass(frozen=True, slots=True)
class _ExpectedAggregate:
    sample_id: str
    sequence_id: str
    token_position: int
    context_length: int
    prompt_domain: str
    layer: int
    selected_experts: tuple[int, ...]
    routing_weights: tuple[float, ...]


@dataclass(slots=True)
class _ExpectedTrace:
    groups: dict[str, dict[tuple[str, int, int], _ExpectedOccurrence]]
    aggregates: dict[str, _ExpectedAggregate]
    projection_occurrences: dict[str, int]


def _expected_trace_populations(context: Any) -> _ExpectedTrace:
    geometry = _mapping(
        context.resolved.get("geometry"),
        name="resolved_config.geometry",
    )
    expected_geometry = {
        name: _integer(geometry.get(name), name=f"geometry.{name}", minimum=1)
        for name in (
            "layers",
            "experts",
            "experts_per_token",
            "hidden_size",
            "expert_size",
        )
    }
    dataset = TraceDataset.open(
        context.trace_manifest,
        expected_model_sha256=context.model_sha256,
        expected_geometry=expected_geometry,
        allow_legacy_v1=False,
    )
    validation = dataset.validate(
        require_complete_layers=True,
        require_callback_equivalence=True,
    )
    if validation.capture_mode != "compact":
        raise StreamingSealDeficitError(
            "seal-deficit pooling requires the compact scientific trace"
        )

    groups: dict[
        str, dict[tuple[str, int, int], _ExpectedOccurrence]
    ] = {}
    aggregates: dict[str, _ExpectedAggregate] = {}
    projection_occurrences = {projection: 0 for projection in PROJECTIONS}
    test_sequences = {
        sequence
        for sequence, split in context.sequence_splits.items()
        if split == "test"
    }
    if not test_sequences:
        raise StreamingSealDeficitError("resolved config has no test sequences")

    for arrays in dataset.iter_shards():
        records = int(np.asarray(arrays["layer"]).shape[0])
        for row in range(records):
            sequence_id = _text(arrays["sequence_id"][row])
            if sequence_id not in test_sequences:
                continue
            layer = int(arrays["layer"][row])
            token_position = int(arrays["token_position"][row])
            sample_id = _text(arrays["sample_id"][row])
            prompt_domain = _text(arrays["prompt_domain"][row])
            context_length = int(arrays["context_length"][row])
            selected = tuple(
                map(
                    int,
                    np.asarray(
                        arrays["selected_experts"][row],
                        dtype=np.int64,
                    ),
                )
            )
            weights = tuple(
                map(
                    float,
                    np.asarray(
                        arrays["routing_weights"][row],
                        dtype=np.float64,
                    ),
                )
            )
            if len(selected) != expected_geometry["experts_per_token"]:
                raise StreamingSealDeficitError(
                    "trace selected-expert width disagrees with geometry"
                )
            aggregate_key = _aggregate_record_key(
                sequence_id, token_position, layer
            )
            aggregate = _ExpectedAggregate(
                sample_id=sample_id,
                sequence_id=sequence_id,
                token_position=token_position,
                context_length=context_length,
                prompt_domain=prompt_domain,
                layer=layer,
                selected_experts=selected,
                routing_weights=weights,
            )
            previous_aggregate = aggregates.setdefault(
                aggregate_key, aggregate
            )
            if previous_aggregate != aggregate:
                raise StreamingSealDeficitError(
                    "trace repeats an aggregate record with different metadata"
                )
            for slot, (expert, weight) in enumerate(
                zip(selected, weights, strict=True)
            ):
                identity = (sequence_id, token_position, slot)
                expected = _ExpectedOccurrence(
                    sample_id=sample_id,
                    sequence_id=sequence_id,
                    token_position=token_position,
                    context_length=context_length,
                    prompt_domain=prompt_domain,
                    active_slot=slot,
                    routing_weight=weight,
                )
                for projection in PROJECTIONS:
                    key = _checkpoint_key(layer, projection, expert)
                    population = groups.setdefault(key, {})
                    if identity in population:
                        raise StreamingSealDeficitError(
                            "trace repeats a selected expert in one token/layer"
                        )
                    population[identity] = expected
                    projection_occurrences[projection] += 1
    if not groups or not aggregates:
        raise StreamingSealDeficitError(
            "compact trace contains no held-out test records"
        )
    return _ExpectedTrace(
        groups=groups,
        aggregates=aggregates,
        projection_occurrences=projection_occurrences,
    )


def _add_partial(partials: list[float], value: float) -> None:
    """Accumulate like an online fsum without retaining source observations."""

    x = float(value)
    output = 0
    for y in partials:
        if abs(x) < abs(y):
            x, y = y, x
        high = x + y
        low = y - (high - x)
        if low:
            partials[output] = low
            output += 1
        x = high
    partials[output:] = [x]


@dataclass(slots=True)
class _StatsAccumulator:
    count: int = 0
    finite_count: int = 0
    weighted_sum_partials: list[float] = field(default_factory=list)
    minimum: float | None = None
    maximum: float | None = None

    def add(self, value: Mapping[str, Any]) -> None:
        count = int(value["count"])
        finite = int(value["finite_count"])
        self.count += count
        self.finite_count += finite
        if finite:
            mean = float(value["mean"])
            minimum = float(value["minimum"])
            maximum = float(value["maximum"])
            _add_partial(
                self.weighted_sum_partials,
                finite * mean,
            )
            self.minimum = (
                minimum
                if self.minimum is None
                else min(self.minimum, minimum)
            )
            self.maximum = (
                maximum
                if self.maximum is None
                else max(self.maximum, maximum)
            )

    def finish(self) -> dict[str, int | float | str]:
        if self.finite_count == 0:
            return {
                "count": self.count,
                "finite_count": 0,
                "mean": "",
                "minimum": "",
                "maximum": "",
            }
        return {
            "count": self.count,
            "finite_count": self.finite_count,
            "mean": math.fsum(self.weighted_sum_partials)
            / self.finite_count,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }


@dataclass(frozen=True, slots=True)
class _PoolKey:
    codec: str
    basis_method: str
    rank: int
    coefficient_precision: int
    target_dtype: str
    bound_grade: str
    metadata_grade: str
    projection: str


@dataclass(slots=True)
class _PoolAccumulator:
    occurrences: int = 0
    layers: set[int] = field(default_factory=set)
    source_projections: set[str] = field(default_factory=set)
    unresolved_rows: int = 0
    centre_correct: int = 0
    centre_wrong: int = 0
    not_rescuable: int = 0
    stats: dict[str, _StatsAccumulator] = field(
        default_factory=lambda: {
            name: _StatsAccumulator()
            for name in _SEAL_DEFICIT_STAT_NAMES
        }
    )
    histogram_grid: tuple[str, float, float, int] | None = None
    histogram_counts: list[int] = field(default_factory=list)
    histogram_zero: int = 0
    histogram_underflow: int = 0
    histogram_overflow: int = 0
    histogram_finite: int = 0
    histogram_nonfinite: int = 0
    threshold_counts: dict[str, int] = field(
        default_factory=lambda: {
            label: 0 for label in _SEAL_DEFICIT_THRESHOLD_LABELS
        }
    )
    progress_missing: int = 0
    progress_present: int = 0
    previous_rank: int | None = None
    progress_stats: _StatsAccumulator = field(
        default_factory=_StatsAccumulator
    )
    comparable: int = 0
    improved: int = 0
    unchanged: int = 0
    worsened: int = 0

    def add(
        self,
        payload: Mapping[str, Any],
        *,
        layer: int,
        source_projection: str,
    ) -> None:
        self.occurrences += 1
        self.layers.add(int(layer))
        self.source_projections.add(source_projection)
        self.unresolved_rows += int(payload["unresolved_rows"])
        self.centre_correct += int(payload["centre_correct_cell_count"])
        self.centre_wrong += int(payload["centre_wrong_cell_count"])
        self.not_rescuable += int(
            payload[
                "not_rescuable_by_same_centre_radius_shrink_count"
            ]
        )
        for name in _SEAL_DEFICIT_STAT_NAMES:
            self.stats[name].add(
                _mapping(payload["stats"][name], name=f"payload.stats.{name}")
            )

        histogram = _mapping(payload["histogram"], name="payload.histogram")
        grid = (
            str(histogram["scale"]),
            float(histogram["bin_start"]),
            float(histogram["bin_width"]),
            int(histogram["bin_count"]),
        )
        counts = [
            int(value)
            for value in _sequence(
                histogram["counts"], name="payload.histogram.counts"
            )
        ]
        if self.histogram_grid is None:
            self.histogram_grid = grid
            self.histogram_counts = [0] * len(counts)
        elif self.histogram_grid != grid:
            raise StreamingSealDeficitError(
                "histogram grids differ in one pooled operating point"
            )
        if len(counts) != len(self.histogram_counts):
            raise StreamingSealDeficitError(
                "histogram count widths differ in one pooled operating point"
            )
        for index, value in enumerate(counts):
            self.histogram_counts[index] += value
        self.histogram_zero += int(histogram["zero_count"])
        self.histogram_underflow += int(histogram["underflow_count"])
        self.histogram_overflow += int(histogram["overflow_count"])
        self.histogram_finite += int(
            histogram["finite_nonnegative_count"]
        )
        self.histogram_nonfinite += int(histogram["nonfinite_count"])
        for label in _SEAL_DEFICIT_THRESHOLD_LABELS:
            self.threshold_counts[label] += int(
                payload["threshold_counts"][label]
            )

        progress = payload["progress"]
        if progress is None:
            self.progress_missing += 1
        else:
            progress = _mapping(progress, name="payload.progress")
            current_previous = int(progress["previous_rank"])
            if (
                self.previous_rank is not None
                and self.previous_rank != current_previous
            ):
                raise StreamingSealDeficitError(
                    "previous ranks differ in one pooled operating point"
                )
            self.previous_rank = current_previous
            self.progress_present += 1
            self.comparable += int(progress["comparable_unresolved_rows"])
            self.improved += int(progress["improved_count"])
            self.unchanged += int(progress["unchanged_count"])
            self.worsened += int(progress["worsened_count"])
            self.progress_stats.add(
                _mapping(
                    progress["deficit_reduction_local_ulps"],
                    name="payload.progress.deficit_reduction_local_ulps",
                )
            )

    def row(
        self,
        key: _PoolKey,
        *,
        common: Mapping[str, object],
    ) -> dict[str, object]:
        if self.occurrences == 0 or self.histogram_grid is None:
            raise StreamingSealDeficitError("cannot emit an empty accumulator")
        if self.progress_missing and self.progress_present:
            raise StreamingSealDeficitError(
                "progress geometry is missing for only part of a pooled point"
            )
        if (
            self.improved + self.unchanged + self.worsened
            != self.comparable
        ):
            raise StreamingSealDeficitError(
                "pooled progress counts are inconsistent"
            )
        if self.centre_correct + self.centre_wrong != self.unresolved_rows:
            raise StreamingSealDeficitError(
                "pooled centre-cell counts are inconsistent"
            )
        if self.not_rescuable != self.centre_wrong:
            raise StreamingSealDeficitError(
                "pooled non-rescuable count differs from wrong-centre count"
            )

        stats = {name: value.finish() for name, value in self.stats.items()}
        histogram = {
            "scale": self.histogram_grid[0],
            "bin_start": self.histogram_grid[1],
            "bin_width": self.histogram_grid[2],
            "bin_count": self.histogram_grid[3],
            "zero_count": self.histogram_zero,
            "underflow_count": self.histogram_underflow,
            "overflow_count": self.histogram_overflow,
            "finite_nonnegative_count": self.histogram_finite,
            "nonfinite_count": self.histogram_nonfinite,
            "counts": self.histogram_counts,
        }
        if (
            self.histogram_zero
            + self.histogram_underflow
            + self.histogram_overflow
            + sum(self.histogram_counts)
            != self.histogram_finite
            or self.histogram_finite + self.histogram_nonfinite
            != self.unresolved_rows
        ):
            raise StreamingSealDeficitError(
                "pooled histogram population is inconsistent"
            )
        local = stats["endpoint_deficit_local_ulps"]
        quantiles = {
            name: _histogram_quantile_bounds(
                histogram,
                quantile,
                exact_maximum=local["maximum"],
            )
            for name, quantile in (
                ("p50", 0.50),
                ("p90", 0.90),
                ("p95", 0.95),
                ("p99", 0.99),
            )
        }
        absolute = stats["endpoint_deficit_absolute"]
        cell_widths = stats["endpoint_deficit_cell_widths"]
        lower = stats["lower_endpoint_overrun_local_ulps"]
        upper = stats["upper_endpoint_overrun_local_ulps"]
        required = stats[
            "same_centre_required_radius_reduction_local_ulps"
        ]
        centre_distance = stats[
            "centre_distance_to_target_cell_local_ulps"
        ]
        reduction_fraction = stats[
            "required_radius_reduction_fraction"
        ]
        progress_stats = self.progress_stats.finish()
        unresolved = self.unresolved_rows
        projection = key.projection
        output = dict(common)
        output.update(
            {
                "bound_grade": key.bound_grade,
                "metadata_grade": key.metadata_grade,
                "projection": projection,
                "projection_rollup": (
                    "concatenated_projection_row_populations"
                    if projection == "gate_up_pooled_rows"
                    else "single_projection"
                ),
                "source_projections": (
                    "gate+up"
                    if projection == "gate_up_pooled_rows"
                    else projection
                ),
                "layers": len(self.layers),
                "occurrences": self.occurrences,
                "unresolved_rows": unresolved,
                "rows_unresolved": unresolved,
                "centre_correct_cell_count": self.centre_correct,
                "centre_wrong_cell_count": self.centre_wrong,
                "centre_wrong_fraction": (
                    self.centre_wrong / unresolved if unresolved else ""
                ),
                "not_rescuable_by_same_centre_radius_shrink_count": (
                    self.not_rescuable
                ),
                "endpoint_deficit_absolute_mean": absolute["mean"],
                "endpoint_deficit_absolute_max": absolute["maximum"],
                "lower_shortfall_ulps_mean": lower["mean"],
                "lower_shortfall_ulps_max": lower["maximum"],
                "upper_overrun_ulps_mean": upper["mean"],
                "upper_overrun_ulps_max": upper["maximum"],
                "endpoint_deficit_local_ulps_mean": local["mean"],
                "endpoint_deficit_local_ulps_p50": quantiles["p50"][1],
                "endpoint_deficit_local_ulps_p50_lower_bound": (
                    quantiles["p50"][0]
                ),
                "endpoint_deficit_local_ulps_p50_upper_bound": (
                    quantiles["p50"][1]
                ),
                "endpoint_deficit_local_ulps_p90": quantiles["p90"][1],
                "endpoint_deficit_local_ulps_p90_lower_bound": (
                    quantiles["p90"][0]
                ),
                "endpoint_deficit_local_ulps_p90_upper_bound": (
                    quantiles["p90"][1]
                ),
                "endpoint_deficit_local_ulps_p95": quantiles["p95"][1],
                "endpoint_deficit_local_ulps_p95_lower_bound": (
                    quantiles["p95"][0]
                ),
                "endpoint_deficit_local_ulps_p95_upper_bound": (
                    quantiles["p95"][1]
                ),
                "endpoint_deficit_local_ulps_p99": quantiles["p99"][1],
                "endpoint_deficit_local_ulps_p99_lower_bound": (
                    quantiles["p99"][0]
                ),
                "endpoint_deficit_local_ulps_p99_upper_bound": (
                    quantiles["p99"][1]
                ),
                "endpoint_deficit_local_ulps_max": local["maximum"],
                "endpoint_deficit_cell_widths_mean": cell_widths["mean"],
                "endpoint_deficit_cell_widths_max": cell_widths["maximum"],
                "same_centre_required_radius_reduction_ulps_mean": (
                    required["mean"]
                ),
                "same_centre_required_radius_reduction_ulps_max": (
                    required["maximum"]
                ),
                "centre_distance_to_target_cell_ulps_mean": (
                    centre_distance["mean"]
                ),
                "centre_distance_to_target_cell_ulps_max": (
                    centre_distance["maximum"]
                ),
                "required_radius_reduction_fraction_mean": (
                    reduction_fraction["mean"]
                ),
                "required_radius_reduction_fraction_max": (
                    reduction_fraction["maximum"]
                ),
                "quantile_kind": (
                    "conservative_fixed_log2_histogram_upper_bound"
                ),
                "quantile_method": "log2_histogram_bin_bounds",
                "histogram_bin_start_log2": histogram["bin_start"],
                "histogram_bin_width_log2": histogram["bin_width"],
                "histogram_bin_count": histogram["bin_count"],
                "histogram_underflow_count": self.histogram_underflow,
                "histogram_overflow_count": self.histogram_overflow,
                "histogram_nonfinite_count": self.histogram_nonfinite,
                "within_0_25_ulp_count": self.threshold_counts["0.25"],
                "fraction_within_0_25_ulp": (
                    self.threshold_counts["0.25"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_0_5_ulp_count": self.threshold_counts["0.5"],
                "fraction_within_0_5_ulp": (
                    self.threshold_counts["0.5"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_1_ulp_count": self.threshold_counts["1"],
                "fraction_within_1_ulp": (
                    self.threshold_counts["1"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_2_ulp_count": self.threshold_counts["2"],
                "fraction_within_2_ulp": (
                    self.threshold_counts["2"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_4_ulp_count": self.threshold_counts["4"],
                "fraction_within_4_ulp": (
                    self.threshold_counts["4"] / unresolved
                    if unresolved
                    else ""
                ),
                "within_8_ulp_count": self.threshold_counts["8"],
                "fraction_within_8_ulp": (
                    self.threshold_counts["8"] / unresolved
                    if unresolved
                    else ""
                ),
                "previous_rank": (
                    self.previous_rank if self.progress_present else ""
                ),
                "comparable_unresolved_rows": self.comparable,
                "deficit_reduction_from_previous_rank_ulps_mean": (
                    progress_stats["mean"]
                    if self.progress_present
                    else ""
                ),
                "deficit_reduction_from_previous_rank_ulps_min": (
                    progress_stats["minimum"]
                    if self.progress_present
                    else ""
                ),
                "deficit_reduction_from_previous_rank_ulps_max": (
                    progress_stats["maximum"]
                    if self.progress_present
                    else ""
                ),
                "improved_count": self.improved,
                "unchanged_count": self.unchanged,
                "worsened_count": self.worsened,
                "improved_fraction": (
                    self.improved / self.comparable
                    if self.comparable
                    else ""
                ),
                "worsened_fraction": (
                    self.worsened / self.comparable
                    if self.comparable
                    else ""
                ),
            }
        )
        if set(output) != set(SEAL_DEFICIT_OVERALL_COLUMNS):
            missing = sorted(set(SEAL_DEFICIT_OVERALL_COLUMNS) - set(output))
            extra = sorted(set(output) - set(SEAL_DEFICIT_OVERALL_COLUMNS))
            raise StreamingSealDeficitError(
                f"internal output schema mismatch: missing={missing}, extra={extra}"
            )
        return output


@dataclass(frozen=True, slots=True)
class StreamingSealDeficitResult:
    output: Path
    rows: int
    group_files: int
    down_aggregate_files: int
    json_bytes_read: int
    maximum_single_json_bytes: int
    accumulators: int
    down_aggregate_ideal_available: bool
    source_checkpoint_sha256: str
    source_down_aggregate_scientific_sha256: str | None

    def as_dict(self) -> dict[str, object]:
        return {
            "output": str(self.output),
            "rows": self.rows,
            "group_files": self.group_files,
            "down_aggregate_files": self.down_aggregate_files,
            "json_bytes_read": self.json_bytes_read,
            "maximum_single_json_bytes": self.maximum_single_json_bytes,
            "accumulators": self.accumulators,
            "down_aggregate_ideal_available": (
                self.down_aggregate_ideal_available
            ),
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "source_down_aggregate_scientific_sha256": (
                self.source_down_aggregate_scientific_sha256
            ),
            "memory_contract": (
                "one authenticated result JSON plus fixed 192-bin "
                "accumulators; source observations are never retained"
            ),
        }

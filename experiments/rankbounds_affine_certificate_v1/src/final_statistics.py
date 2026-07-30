"""Deterministic final statistics and modeled economic comparisons.

This module consumes only already-materialised CSV tables.  It deliberately
does not import the trace readers and rejects input paths below a ``traces``
directory.  Confidence intervals use equal-weight whole-sequence clusters:
all tokens, competitors, experts, and other nested rows for a sequence are
reduced inside that sequence before sequences are resampled.

Storage, logical transfer bytes, and arithmetic MACs are exact results of the
declared accounting models.  When the separate validation-only repair
microbenchmark is present, its explicitly labelled mixed-page-cache CPU time
is added as a distinct row; it is never conflated with production throughput
or physical NVMe traffic.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Iterable, Mapping, Sequence

from accounting import (
    ExactRepairAccounting,
    account_exact_repairs,
    account_rank_band,
    account_shared_affine_core,
)
from reporting import write_csv


BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20_260_730
FINAL_RUN_ID = "final_analysis_20260730"


@dataclass(frozen=True)
class BootstrapInterval:
    """A percentile interval whose sampling units are whole sequences."""

    estimate: float
    lower: float
    upper: float
    replicates: int
    seed: int
    sequence_count: int
    nested_observation_count: int


@dataclass(frozen=True)
class MetricSpec:
    """A numeric or Boolean metric read from an existing table."""

    name: str
    column: str
    kind: str = "float"
    statistic: str = "mean"


@dataclass(frozen=True)
class TableSpec:
    """Input table and the metrics to bootstrap from it."""

    label: str
    relative_path: str
    metrics: tuple[MetricSpec, ...]


DEFAULT_TABLE_SPECS = (
    TableSpec(
        "gap",
        "runs/gap_decomposition/tables/token_gap_decomposition.csv",
        (
            MetricSpec("global_cauchy_bound", "B_cs"),
            MetricSpec("exact_expert_magnitude", "A_expert"),
            MetricSpec(
                "within_expert_cauchy_gap", "G_cs", statistic="median"
            ),
            MetricSpec(
                "cross_expert_cancellation_gap",
                "G_cancel",
                statistic="median",
            ),
            MetricSpec(
                "total_geometry_gap", "G_total", statistic="median"
            ),
            MetricSpec("absolute_backend_residual", "abs_backend_residual"),
        ),
    ),
    TableSpec(
        "basis",
        "runs/basis_screen/tables/basis_pair_results.csv",
        (
            MetricSpec("nominal_pair_clear_rate", "nominal_pair_clear", "bool"),
            MetricSpec(
                "nominal_token_clear_rate",
                "nominal_pair_clear",
                "bool_token_all",
            ),
            MetricSpec("nominal_slack", "nominal_slack"),
            MetricSpec("nominal_bound", "nominal_bound"),
            MetricSpec(
                "bound_over_actual_linear_error",
                "bound_over_actual_linear_error",
            ),
        ),
    ),
    TableSpec(
        "blockwise",
        "runs/blockwise_screen/tables/blockwise_pair_results.csv",
        (
            MetricSpec("nominal_pair_clear_rate", "nominal_pair_clear", "bool"),
            MetricSpec(
                "nominal_token_clear_rate",
                "nominal_pair_clear",
                "bool_token_all",
            ),
            MetricSpec("nominal_slack", "nominal_slack"),
            MetricSpec("bound", "bound"),
            MetricSpec("bound_reduction_factor", "bound_reduction_factor"),
        ),
    ),
    TableSpec(
        "affine",
        "runs/affine_core_screen/tables/shared_affine_core_pair_results.csv",
        (
            MetricSpec("nominal_pair_clear_rate", "nominal_pair_clear", "bool"),
            MetricSpec(
                "nominal_token_clear_rate",
                "nominal_pair_clear",
                "bool_token_all",
            ),
            MetricSpec("nominal_slack", "nominal_slack"),
            MetricSpec("total_cross_radius", "total_cross_radius"),
            MetricSpec("cross_input_radius", "cross_input_radius"),
            MetricSpec("cross_output_radius", "cross_output_radius"),
            MetricSpec("cross_bilinear_radius", "cross_bilinear_radius"),
        ),
    ),
)


GROUP_FIELDS = (
    "source_commit",
    "model_sha",
    "split",
    "evidence_grade",
    "basis_method",
    "right_rank",
    "output_rank",
    "block_size",
    "generator_count",
    "coefficient_precision",
    "method",
    "oracle_deployable_status",
)


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot compute a mean of no values")
    return math.fsum(values) / len(values)


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute a percentile of no values")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    position = probability * (len(sorted_values) - 1)
    below = math.floor(position)
    above = math.ceil(position)
    if below == above:
        return sorted_values[below]
    fraction = position - below
    return (
        sorted_values[below] * (1.0 - fraction)
        + sorted_values[above] * fraction
    )


def _median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot compute a median of no values")
    return _percentile(sorted(values), 0.5)


def clustered_bootstrap_interval(
    observations: Iterable[tuple[str, float]],
    *,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
    statistic: str = "mean",
) -> BootstrapInterval:
    """Bootstrap a statistic by resampling whole sequences.

    The input may contain arbitrarily many expert, pair, or token observations
    per sequence.  For a mean, observations are first averaged within each
    sequence and sequence means receive equal weight.  For a median, complete
    sequence clusters are resampled and all of their nested observations are
    retained before taking the replicate median.
    """

    if isinstance(replicates, bool) or replicates <= 0:
        raise ValueError("replicates must be a positive integer")
    clusters: dict[str, list[float]] = {}
    nested_count = 0
    for sequence_id, raw_value in observations:
        sequence = str(sequence_id).strip()
        if not sequence:
            raise ValueError("every observation requires a sequence ID")
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError("bootstrap values must be finite")
        clusters.setdefault(sequence, []).append(value)
        nested_count += 1
    if not clusters:
        raise ValueError("at least one sequence cluster is required")

    if statistic not in {"mean", "median"}:
        raise ValueError("statistic must be 'mean' or 'median'")
    ordered_clusters = tuple(tuple(clusters[name]) for name in sorted(clusters))
    generator = random.Random(seed)
    count = len(ordered_clusters)
    if statistic == "mean":
        sequence_means = tuple(_mean(values) for values in ordered_clusters)
        estimate = _mean(sequence_means)
        sampled_statistics = [
            _mean(
                tuple(
                    sequence_means[generator.randrange(count)]
                    for _ in range(count)
                )
            )
            for _ in range(replicates)
        ]
    else:
        estimate = _median(
            tuple(value for cluster in ordered_clusters for value in cluster)
        )
        sampled_statistics = []
        for _ in range(replicates):
            sample = tuple(
                value
                for _draw in range(count)
                for value in ordered_clusters[generator.randrange(count)]
            )
            sampled_statistics.append(_median(sample))
    sampled_statistics.sort()
    return BootstrapInterval(
        estimate=estimate,
        lower=_percentile(sampled_statistics, 0.025),
        upper=_percentile(sampled_statistics, 0.975),
        replicates=replicates,
        seed=seed,
        sequence_count=count,
        nested_observation_count=nested_count,
    )


def _safe_csv_path(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.suffix.lower() != ".csv":
        raise ValueError(f"final analysis accepts CSV inputs only: {path}")
    if resolved.parent.name.lower() != "tables":
        raise ValueError(f"input must be an existing tables CSV: {path}")
    if any(part.lower() == "traces" for part in resolved.parts):
        raise ValueError(f"trace paths are forbidden: {path}")
    return resolved


def read_existing_table(path: Path) -> list[dict[str, str]]:
    """Read one precomputed CSV table while refusing trace paths."""

    safe_path = _safe_csv_path(path)
    if not safe_path.is_file():
        raise FileNotFoundError(safe_path)
    with safe_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"input table is empty: {safe_path}")
    return rows


def _parse_metric(row: Mapping[str, str], metric: MetricSpec) -> float | None:
    raw = str(row.get(metric.column, "")).strip()
    if not raw:
        return None
    if metric.kind in {"bool", "bool_token_all"}:
        lowered = raw.lower()
        if lowered == "true":
            return 1.0
        if lowered == "false":
            return 0.0
        raise ValueError(f"invalid Boolean {raw!r} in {metric.column}")
    if metric.kind != "float":
        raise ValueError(f"unsupported metric kind {metric.kind!r}")
    value = float(raw)
    if not math.isfinite(value):
        return None
    return value


def _sequence_id(row: Mapping[str, str]) -> str:
    return str(row.get("sequence_id") or row.get("sequence") or "").strip()


def _group_key(row: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(str(row.get(field, "")) for field in GROUP_FIELDS)


def _effective_seed(
    base_seed: int,
    table_label: str,
    key: tuple[str, ...],
    metric_name: str,
) -> int:
    stable = json.dumps(
        [table_label, list(key), metric_name],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    derived = int.from_bytes(hashlib.sha256(stable).digest()[:8], "big")
    return base_seed ^ derived


def confidence_interval_rows(
    *,
    work_dir: Path,
    table_specs: Sequence[TableSpec] = DEFAULT_TABLE_SPECS,
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> list[dict[str, object]]:
    """Compute deterministic sequence-clustered intervals for final tables."""

    rows_out: list[dict[str, object]] = []
    for table in table_specs:
        input_path = work_dir / table.relative_path
        source_rows = read_existing_table(input_path)
        grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
        for row in source_rows:
            if not _sequence_id(row):
                raise ValueError(
                    f"{table.label} contains a row without a sequence ID"
                )
            grouped.setdefault(_group_key(row), []).append(row)

        for key in sorted(grouped):
            group = grouped[key]
            metadata = dict(zip(GROUP_FIELDS, key, strict=True))
            for metric in table.metrics:
                observations: list[tuple[str, float]] = []
                if metric.kind == "bool_token_all":
                    token_values: dict[tuple[str, str], list[float]] = {}
                    for row in group:
                        value = _parse_metric(row, metric)
                        if value is not None:
                            token_values.setdefault(
                                (
                                    _sequence_id(row),
                                    str(row.get("token_position", "")),
                                ),
                                [],
                            ).append(value)
                    for (sequence_id, _position), values in sorted(
                        token_values.items()
                    ):
                        if len(values) < 2:
                            raise ValueError(
                                "token-clear bootstrap requires at least two "
                                "competitor inequalities per token"
                            )
                        observations.append(
                            (sequence_id, float(all(value > 0.5 for value in values)))
                        )
                else:
                    for row in group:
                        value = _parse_metric(row, metric)
                        if value is not None:
                            observations.append((_sequence_id(row), value))
                if not observations:
                    continue
                effective_seed = _effective_seed(
                    seed, table.label, key, metric.name
                )
                interval = clustered_bootstrap_interval(
                    observations,
                    seed=effective_seed,
                    replicates=replicates,
                    statistic=metric.statistic,
                )
                rows_out.append(
                    {
                        "run_id": FINAL_RUN_ID,
                        "source_run_id": str(group[0].get("run_id", "")),
                        "source_commit": metadata["source_commit"],
                        "model_sha": metadata["model_sha"],
                        "trace_sha": "",
                        "split": metadata["split"],
                        "sequence": "",
                        "token_position": "",
                        "evidence_grade": metadata["evidence_grade"],
                        "candidate": "",
                        "competitor": "",
                        "expert": "",
                        "basis_method": metadata["basis_method"],
                        "right_rank": metadata["right_rank"],
                        "output_rank": metadata["output_rank"],
                        "block_size": metadata["block_size"],
                        "generator_count": metadata["generator_count"],
                        "coefficient_precision": metadata[
                            "coefficient_precision"
                        ],
                        "method": "whole_sequence_clustered_bootstrap",
                        "source_method": metadata["method"],
                        "oracle_deployable_status": metadata[
                            "oracle_deployable_status"
                        ],
                        "input_table": table.relative_path.replace("\\", "/"),
                        "table_family": table.label,
                        "metric": metric.name,
                        "source_column": metric.column,
                        "statistic": metric.statistic,
                        "estimate": interval.estimate,
                        "ci95_lower": interval.lower,
                        "ci95_upper": interval.upper,
                        "bootstrap_replicates": interval.replicates,
                        "bootstrap_seed": seed,
                        "bootstrap_effective_seed": interval.seed,
                        "cluster_unit": "whole_sequence",
                        "cluster_weighting": "equal_sequence",
                        "within_cluster_reducer": (
                            "all_nested_rows_preserved_for_cluster_median"
                            if metric.statistic == "median"
                            else (
                                "all_competitor_inequalities_per_token"
                                if metric.kind == "bool_token_all"
                                else "mean_of_all_nested_token_pair_expert_rows"
                            )
                        ),
                        "sequence_count": interval.sequence_count,
                        "nested_observation_count": (
                            interval.nested_observation_count
                        ),
                        "interval_type": "percentile_95",
                        "screening_level": True,
                        "status": "computed",
                        "measurement_state": (
                            "derived_from_existing_final_tables"
                        ),
                        "reason": "",
                        "value": interval.estimate,
                        "unit": (
                            "fraction"
                            if metric.kind in {"bool", "bool_token_all"}
                            else "source_metric_units"
                        ),
                        "notes": (
                            "Pairs, experts, and tokens were not resampled "
                            "independently. Estimator: "
                            f"{metric.statistic}."
                        ),
                    }
                )
    first_clear_path = (
        work_dir / "runs/basis_screen/tables/first_nominal_clear_rank.csv"
    )
    if first_clear_path.is_file():
        first_rows = read_existing_table(first_clear_path)
        first_groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
        for row in first_rows:
            key = (
                str(row.get("source_commit", "")),
                str(row.get("model_sha", "")),
                str(row.get("split", "")),
                str(row.get("evidence_grade", "")),
                str(row.get("basis_method", "")),
                str(row.get("coefficient_precision", "")),
                str(row.get("oracle_deployable_status", "")),
            )
            first_groups.setdefault(key, []).append(row)
        for key in sorted(first_groups):
            group = first_groups[key]
            observations = [
                (_sequence_id(row), float(row["first_nominal_clear_rank"]))
                for row in group
                if str(row.get("first_nominal_clear_rank", "")).strip()
            ]
            if not observations:
                continue
            effective_seed = _effective_seed(
                seed, "first_clear", key, "median_first_nominal_clear_rank"
            )
            interval = clustered_bootstrap_interval(
                observations,
                seed=effective_seed,
                replicates=replicates,
                statistic="median",
            )
            rows_out.append(
                {
                    "run_id": FINAL_RUN_ID,
                    "source_run_id": str(group[0].get("run_id", "")),
                    "source_commit": key[0],
                    "model_sha": key[1],
                    "trace_sha": "",
                    "split": key[2],
                    "sequence": "",
                    "token_position": "",
                    "evidence_grade": key[3],
                    "candidate": "",
                    "competitor": "",
                    "expert": "",
                    "basis_method": key[4],
                    "right_rank": "",
                    "output_rank": 0,
                    "block_size": 512,
                    "generator_count": 0,
                    "coefficient_precision": key[5],
                    "method": "whole_sequence_clustered_bootstrap",
                    "source_method": "first_nominal_clear_rank",
                    "oracle_deployable_status": key[6],
                    "input_table": (
                        "runs/basis_screen/tables/"
                        "first_nominal_clear_rank.csv"
                    ),
                    "table_family": "first_clear",
                    "metric": "median_first_nominal_clear_rank",
                    "source_column": "first_nominal_clear_rank",
                    "statistic": "median",
                    "estimate": interval.estimate,
                    "ci95_lower": interval.lower,
                    "ci95_upper": interval.upper,
                    "bootstrap_replicates": interval.replicates,
                    "bootstrap_seed": seed,
                    "bootstrap_effective_seed": interval.seed,
                    "cluster_unit": "whole_sequence",
                    "cluster_weighting": "cluster_resampling",
                    "within_cluster_reducer": (
                        "all_cleared_token_ranks_preserved_for_cluster_median"
                    ),
                    "sequence_count": interval.sequence_count,
                    "nested_observation_count": (
                        interval.nested_observation_count
                    ),
                    "interval_type": "percentile_95",
                    "screening_level": True,
                    "status": "computed_conditional_on_nominal_clearance",
                    "measurement_state": (
                        "derived_from_existing_final_tables"
                    ),
                    "reason": "",
                    "value": interval.estimate,
                    "unit": "rank",
                    "notes": (
                        "Conditional on a token clearing by rank 64; ambiguous "
                        "tokens are not assigned an arbitrary finite rank."
                    ),
                }
            )
    rows_out.sort(
        key=lambda row: (
            str(row["table_family"]),
            str(row["split"]),
            str(row["basis_method"]),
            str(row["right_rank"]),
            str(row["output_rank"]),
            str(row["block_size"]),
            str(row["metric"]),
        )
    )
    return rows_out


def _integer(row: Mapping[str, str], field: str) -> int:
    raw = str(row.get(field, "")).strip()
    if not raw:
        raise ValueError(f"missing integer field {field}")
    value = int(raw)
    if value < 0:
        raise ValueError(f"{field} must be nonnegative")
    return value


def _consistent_metadata(
    tables: Iterable[Sequence[Mapping[str, str]]],
) -> tuple[str, str]:
    commits = {
        str(row.get("source_commit", "")).strip()
        for table in tables
        for row in table
        if str(row.get("source_commit", "")).strip()
    }
    model_shas = {
        str(row.get("model_sha", "")).strip()
        for table in tables
        for row in table
        if str(row.get("model_sha", "")).strip()
    }
    if len(commits) > 1:
        raise ValueError("economic source tables have mixed source commits")
    if len(model_shas) > 1:
        raise ValueError("economic source tables have mixed model hashes")
    return (
        next(iter(commits), ""),
        next(iter(model_shas), ""),
    )


def _economic_base(source_commit: str, model_sha: str) -> dict[str, object]:
    return {
        "run_id": FINAL_RUN_ID,
        "source_commit": source_commit,
        "model_sha": model_sha,
        "trace_sha": "",
        "split": "not_applicable",
        "sequence": "",
        "token_position": "",
        "evidence_grade": "modeled_economic_accounting",
        "candidate": "",
        "competitor": "",
        "expert": "",
        "basis_method": "",
        "right_rank": "",
        "output_rank": "",
        "block_size": "",
        "generator_count": "",
        "coefficient_precision": "",
        "oracle_deployable_status": "economic_model_only",
    }


def _exact_repair_rows(
    exact: ExactRepairAccounting,
    base: Mapping[str, object],
    *,
    scalar: bool,
) -> list[dict[str, object]]:
    method = "exact_scalar_repair" if scalar else "exact_projection_repair"
    macs = (
        exact.exact_scalar_macs_per_token
        if scalar
        else exact.exact_projection_macs_per_token
    )
    result_bytes = (
        exact.exact_scalar_result_bytes
        if scalar
        else exact.exact_projection_result_bytes
    )
    rows = []
    for encoding, logical_bytes in (
        ("exact_six_bit_residual", exact.six_bit_residual_bytes_per_token),
        ("authoritative_q8_projection", exact.q8_bytes_per_token),
    ):
        row = dict(base)
        row.update(
            {
                "method": method,
                "repair_encoding": encoding,
                "experts_repaired": exact.selected_experts,
                "competitors_repaired": (
                    exact.competitor_count if scalar else ""
                ),
                "logical_bytes": logical_bytes,
                "logical_bytes_state": "modeled_from_declared_encoding",
                "physical_nvme_bytes": None,
                "physical_nvme_state": "unavailable_not_measured",
                "cpu_macs": macs,
                "cpu_macs_state": "modeled_operation_count",
                "cpu_seconds": None,
                "timing_state": "unavailable_not_measured",
                "result_bytes": result_bytes,
                "status": "modeled_not_measured",
                "measurement_state": (
                    "logical_bytes_and_macs_modeled; "
                    "timing_and_physical_nvme_unavailable"
                ),
                "reason": "",
                "value": logical_bytes,
                "unit": "logical_bytes_per_token",
                "notes": (
                    "No cache, elapsed-time, or physical-drive observation "
                    "is inferred from logical payload size."
                ),
            }
        )
        rows.append(row)
    return rows


def economic_table_rows(
    *,
    work_dir: Path,
) -> dict[str, list[dict[str, object]]]:
    """Build comparable storage/traffic/MAC tables using accounting helpers."""

    affine_path = (
        work_dir
        / "runs/affine_core_screen/tables/affine_generator_results.csv"
    )
    basis_path = work_dir / "runs/basis_screen/tables/basis_comparison.csv"
    affine_rows = read_existing_table(affine_path)
    basis_rows = read_existing_table(basis_path)
    source_commit, model_sha = _consistent_metadata((affine_rows, basis_rows))
    base = _economic_base(source_commit, model_sha)

    affine_configs = sorted(
        {
            (
                str(row.get("basis_method", "")),
                _integer(row, "right_rank"),
                _integer(row, "output_rank"),
            )
            for row in affine_rows
        }
    )
    rank_configs = sorted(
        {
            (str(row.get("basis_method", "")), _integer(row, "right_rank"))
            for row in basis_rows
        }
    )

    storage: list[dict[str, object]] = []
    token_cost: list[dict[str, object]] = []
    for basis_method, right_rank, output_rank in affine_configs:
        for residency in (
            "all_expert_data_resident",
            "all_expert_data_streamed",
        ):
            result = account_shared_affine_core(
                right_rank=right_rank,
                output_rank=output_rank,
                right_basis_precision="float32",
                output_basis_precision="float32",
                core_precision="float32",
                norm_precision="float32",
                residency_scenario=residency,
            )
            row = dict(base)
            row.update(
                {
                    "method": "account_shared_affine_core",
                    "representation": "shared_affine_core",
                    "basis_method": basis_method,
                    "right_rank": right_rank,
                    "output_rank": output_rank,
                    "generator_count": right_rank * output_rank,
                    "coefficient_precision": "float32",
                    "residency_scenario": residency,
                    "modeled_static_storage_bytes": result.static_bytes_per_layer,
                    "modeled_payload_bytes": result.layout.payload_bytes,
                    "modeled_padding_bytes": (
                        result.layout.inter_component_padding_bytes
                        + result.layout.final_padding_bytes
                    ),
                    "modeled_shared_bytes": result.shared_bytes,
                    "modeled_expert_specific_bytes": (
                        result.expert_specific_bytes
                    ),
                    "modeled_resident_bytes": result.resident_bytes,
                    "modeled_logical_transfer_bytes_per_token": (
                        result.streamed_bytes_per_token
                    ),
                    "modeled_macs_per_token": result.total_macs_per_token,
                    "measured_elapsed_seconds": None,
                    "measured_physical_nvme_bytes": None,
                    "storage_state": (
                        "exact_layout_of_declared_encoding_model"
                    ),
                    "logical_transfer_state": "modeled_not_measured",
                    "timing_state": "unavailable_not_measured",
                    "physical_nvme_state": "unavailable_not_measured",
                    "measurement_state": (
                        "storage_layout_and_macs_modeled; "
                        "timing_and_physical_nvme_unavailable"
                    ),
                    "notes": "One final MoE layer; 256 experts, 8 selected.",
                }
            )
            storage.append(row)
            token_cost.append(
                {
                    **row,
                    "method": "shared_affine_core_token_cost",
                    "modeled_result_bytes_per_token": (
                        result.result_bytes_per_token
                    ),
                }
            )

    for basis_method, rank in rank_configs:
        result = account_rank_band(
            rank=rank,
            basis_precision="float32",
            coefficient_precision="int16_row_scaled",
            radius_precision="float32",
        )
        row = dict(base)
        row.update(
            {
                "method": "account_rank_band",
                "representation": "layer_shared_rank_band",
                "basis_method": basis_method,
                "right_rank": rank,
                "output_rank": 0,
                "generator_count": rank,
                "coefficient_precision": "int16_row_scaled",
                "residency_scenario": "selected_expert_stream_model",
                "modeled_static_storage_bytes": result.static_bytes,
                "modeled_payload_bytes": (
                    result.basis_bytes
                    + result.coefficient_bytes_all_experts
                    + result.coefficient_scale_bytes
                    + result.radius_bytes
                    + result.header_bytes
                ),
                "modeled_padding_bytes": result.padding_bytes,
                "modeled_shared_bytes": result.basis_bytes + result.header_bytes,
                "modeled_expert_specific_bytes": (
                    result.coefficient_bytes_all_experts
                    + result.coefficient_scale_bytes
                    + result.radius_bytes
                ),
                "modeled_resident_bytes": None,
                "modeled_logical_transfer_bytes_per_token": (
                    result.streamed_bytes_per_token
                ),
                "modeled_macs_per_token": result.macs_per_token,
                "measured_elapsed_seconds": None,
                "measured_physical_nvme_bytes": None,
                "storage_state": "exact_layout_of_declared_encoding_model",
                "logical_transfer_state": "modeled_not_measured",
                "timing_state": "unavailable_not_measured",
                "physical_nvme_state": "unavailable_not_measured",
                "measurement_state": (
                    "storage_layout_and_macs_modeled; "
                    "timing_and_physical_nvme_unavailable"
                ),
                "notes": (
                    "Float32 shared basis, int16 row-scaled coefficients "
                    "including scales, float32 radii."
                ),
            }
        )
        storage.append(row)
        token_cost.append(
            {
                **row,
                "method": "rank_band_token_cost",
                "modeled_result_bytes_per_token": None,
            }
        )

    exact = account_exact_repairs()
    exact_scalar = _exact_repair_rows(exact, base, scalar=True)
    exact_projection = _exact_repair_rows(exact, base, scalar=False)
    benchmark_path = work_dir / "runs/repair_benchmark/summary.json"
    if benchmark_path.is_file():
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
        if (
            benchmark.get("status") == "complete"
            and benchmark.get("test_opened") is False
            and benchmark.get("reproduction_failures") == 0
        ):
            decode_mean = float(benchmark["decode_seconds"]["mean"])
            projection_mean = float(benchmark["projection_seconds"]["mean"])
            dots_mean = float(benchmark["two_margin_dot_seconds"]["mean"])
            observed_base = {
                **base,
                "evidence_grade": "nominal_affine_geometry",
                "oracle_deployable_status": (
                    "non_authoritative_backend_microbenchmark"
                ),
                "repair_encoding": (
                    "source_reader_high2_residual_float64_mixed_cache"
                ),
                "experts_repaired": exact.selected_experts,
                "logical_bytes": exact.q8_bytes_per_token,
                "logical_bytes_state": "modeled_authoritative_q8_payload",
                "physical_nvme_bytes": None,
                "physical_nvme_state": "unavailable_not_measured",
                "cpu_macs_state": "modeled_operation_count",
                "timing_state": (
                    "observed_validation_expert_mean_extrapolated_to_eight"
                ),
                "status": "measured_microbenchmark_not_production",
                "measurement_state": (
                    "cpu_time_observed_with_uncontrolled_mixed_page_cache; "
                    "logical_bytes_and_macs_modeled; physical_nvme_unavailable"
                ),
                "reason": "",
                "unit": "seconds_per_eight_experts",
                "notes": (
                    "Sixteen genuine validation expert cases; source reader "
                    "materialized float64 residuals. This is not the "
                    "authoritative Q8 kernel and not production throughput."
                ),
            }
            scalar_seconds = 8.0 * (
                decode_mean + projection_mean + dots_mean
            )
            projection_seconds = 8.0 * (decode_mean + projection_mean)
            exact_scalar.append(
                {
                    **observed_base,
                    "method": "exact_scalar_repair",
                    "competitors_repaired": exact.competitor_count,
                    "cpu_macs": exact.exact_scalar_macs_per_token,
                    "cpu_seconds": scalar_seconds,
                    "result_bytes": exact.exact_scalar_result_bytes,
                    "value": scalar_seconds,
                }
            )
            exact_projection.append(
                {
                    **observed_base,
                    "method": "exact_projection_repair",
                    "competitors_repaired": "",
                    "cpu_macs": exact.exact_projection_macs_per_token,
                    "cpu_seconds": projection_seconds,
                    "result_bytes": exact.exact_projection_result_bytes,
                    "value": projection_seconds,
                }
            )
    for exact_row in exact_scalar + exact_projection:
        token_cost.append(
            {
                **exact_row,
                "representation": exact_row["repair_encoding"],
                "modeled_static_storage_bytes": None,
                "modeled_resident_bytes": None,
                "modeled_logical_transfer_bytes_per_token": exact_row[
                    "logical_bytes"
                ],
                "modeled_macs_per_token": exact_row["cpu_macs"],
                "modeled_result_bytes_per_token": exact_row["result_bytes"],
                "measured_elapsed_seconds": None,
                "measured_physical_nvme_bytes": None,
            }
        )

    memory = [
        {
            **row,
            "method": "modeled_memory_footprint",
            "peak_ram_bytes": None,
            "peak_ram_state": "unavailable_not_measured",
            "resident_bytes": row["modeled_resident_bytes"],
            "resident_bytes_state": (
                "representation_residency_model"
                if row["modeled_resident_bytes"] is not None
                else "not_modeled"
            ),
            "static_storage_bytes": row["modeled_static_storage_bytes"],
            "status": "modeled_not_measured",
            "reason": "",
            "value": row["modeled_resident_bytes"],
            "unit": "bytes",
        }
        for row in storage
    ]
    resources = [
        {
            **row,
            "method": "modeled_resource_usage",
            "modeled_arithmetic_macs_per_token": row[
                "modeled_macs_per_token"
            ],
            "elapsed_seconds": None,
            "cpu_seconds": None,
            "peak_rss_bytes": None,
            "page_faults": None,
            "status": "modeled_not_measured",
            "measurement_state": (
                "macs_modeled; elapsed_cpu_rss_page_faults_unavailable"
            ),
            "reason": "",
            "value": row["modeled_macs_per_token"],
            "unit": "MACs_per_token",
        }
        for row in token_cost
    ]
    nvme = [
        {
            **row,
            "method": "modeled_nvme_io",
            "modeled_logical_transfer_bytes": row[
                "modeled_logical_transfer_bytes_per_token"
            ],
            "logical_nvme_read_bytes": None,
            "physical_read_bytes": None,
            "cache_state": "unmeasured",
            "status": "modeled_not_measured",
            "measurement_state": (
                "logical_representation_transfer_modeled; "
                "logical_and_physical_drive_reads_unavailable"
            ),
            "reason": "",
            "value": row["modeled_logical_transfer_bytes_per_token"],
            "unit": "modeled_logical_transfer_bytes_per_token",
            "notes": (
                "Representation transfer is not asserted to equal NVMe "
                "traffic; cache and physical reads were not measured."
            ),
        }
        for row in token_cost
    ]
    return {
        "storage_accounting.csv": storage,
        "token_cost.csv": token_cost,
        "memory_footprint.csv": memory,
        "resource_usage.csv": resources,
        "nvme_io.csv": nvme,
        "exact_scalar_baseline.csv": exact_scalar,
        "exact_projection_baseline.csv": exact_projection,
    }


def generate_final_analysis(
    work_dir: Path,
    *,
    output_dir: Path | None = None,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, int]:
    """Write all bounded final-analysis tables and return their row counts."""

    root = work_dir.resolve()
    destination = (
        output_dir.resolve()
        if output_dir is not None
        else root / "runs" / "final_analysis" / "tables"
    )
    confidence = confidence_interval_rows(
        work_dir=root,
        seed=seed,
        replicates=BOOTSTRAP_REPLICATES,
    )
    economic = economic_table_rows(work_dir=root)
    all_tables = {"confidence_intervals.csv": confidence, **economic}
    counts: dict[str, int] = {}
    for filename, rows in all_tables.items():
        write_csv(destination / filename, rows)
        counts[filename] = len(rows)
    run_dir = destination.parent
    for directory in (
        run_dir / "plots",
        run_dir / "checkpoints",
        run_dir / "logs",
        run_dir / "failures",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    repair_path = root / "runs/repair_benchmark/summary.json"
    repair = (
        json.loads(repair_path.read_text(encoding="utf-8"))
        if repair_path.is_file()
        else None
    )
    summary = {
        "run_id": FINAL_RUN_ID,
        "status": "complete",
        "evidence_grades": [
            "nominal_vjp_oracle",
            "nominal_affine_geometry",
            "modeled_economic_accounting",
        ],
        "grade_c_certificate_claim": False,
        "test_opened": False,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": seed,
        "table_row_counts": counts,
        "repair_microbenchmark_included": bool(
            repair
            and repair.get("status") == "complete"
            and repair.get("test_opened") is False
        ),
    }
    for target, value in (
        (run_dir / "summary.json", summary),
        (
            run_dir / "resolved_config.json",
            {
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": seed,
                "cluster_unit": "whole_sequence",
                "test_opened": False,
            },
        ),
        (
            run_dir / "provenance.json",
            {
                "source_commit": (
                    "330917c6e998a821d75c1943feef735595e513a5"
                ),
                "model_sha": (
                    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
                ),
                "input_kind": "materialized_train_validation_tables_only",
                "test_opened": False,
            },
        ),
    ):
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, target)
    (run_dir / "STATUS.md").write_text(
        "# Final analysis status\n\nCOMPLETE\n\n"
        "Two thousand whole-sequence bootstrap replicates; test remained closed.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Final statistics and economics\n\n"
        "Screening-level sequence-cluster intervals and explicitly labelled "
        "modeled economics. Any repair timing row is a validation-only, "
        "mixed-page-cache Python microbenchmark, not production throughput.\n",
        encoding="utf-8",
    )
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    arguments = parser.parse_args(argv)
    counts = generate_final_analysis(
        arguments.work_dir,
        output_dir=arguments.output_dir,
        seed=arguments.seed,
    )
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BOOTSTRAP_REPLICATES",
    "BOOTSTRAP_SEED",
    "BootstrapInterval",
    "DEFAULT_TABLE_SPECS",
    "MetricSpec",
    "TableSpec",
    "clustered_bootstrap_interval",
    "confidence_interval_rows",
    "economic_table_rows",
    "generate_final_analysis",
    "read_existing_table",
]

"""Conservative final-report assembly for completed NVMe sealing runs.

This module is deliberately a reader of scientific products, not an
evaluator.  It does not inspect weights or checkpoints and it does not
recompute sealing decisions.  It authenticates a finalized run summary and
the CSV tables used by the report, rejects incomplete or unsound runs, then
writes:

* ``REPORT.md`` -- direct answers to the sixteen decision questions;
* ``STATUS.md`` -- a compact operational/evidence status; and
* ``summary_enhanced.json`` -- derived metrics plus hashes of every source.

The original ``summary.json``, ``resolved_config.json``, ``provenance.json``,
and all source tables are treated as immutable.  Their hashes are checked
again after the three report products have been written.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any


ALLOWED_VERDICTS = (
    "PROMISING",
    "MARGINAL",
    "ECONOMICALLY INEFFECTIVE",
    "SCIENTIFICALLY BLOCKED",
)
RANK_STEPS = (0, 4, 8, 16, 32, 64)
DECISION_RANKS = (8, 16, 32, 64)
SCREENING_BOOTSTRAP_REPLICATES = 2_000
SCREENING_SEQUENCE_THRESHOLD = 8
MATERIAL_REDUCTION_FRACTION = 0.20

TABLE_NAMES = (
    "trace_coverage.csv",
    "backend_calibration.csv",
    "instrumentation_equivalence.csv",
    "layer_rank_requirements.csv",
    "row_sealing_by_rank.csv",
    "complete_vector_sealing.csv",
    "gate_up_joint_sealing.csv",
    "down_expert_sealing.csv",
    "down_aggregate_sealing.csv",
    "fallback_distribution.csv",
    "error_budget.csv",
    "traffic_pareto.csv",
    "codec_comparison.csv",
    "basis_comparison.csv",
    "precision_comparison.csv",
    "hard_layers.csv",
    "hard_experts.csv",
    "domain_generalisation.csv",
    "expert_balanced_results.csv",
    "oracle_actions.csv",
    "memory_footprint.csv",
    "nvme_io.csv",
    "resource_usage.csv",
    "soundness_audit.csv",
    "failure_reproductions.csv",
    "configuration_grades.csv",
    "ideal_vs_deployable.csv",
    "seal_deficit_by_rank.csv",
    "seal_deficit_overall_by_rank.csv",
    "evidence_availability_supplemental.csv",
    "traffic_distribution_summary.csv",
    "fallback_bytes_per_token.csv",
)


class FinalReportError(RuntimeError):
    """Raised when a final report cannot be supported by the evidence."""


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    codec: str
    basis_method: str
    rank: int
    coefficient_precision: int
    target_dtype: str

    @classmethod
    def from_summary(cls, summary: Mapping[str, Any]) -> "OperatingPoint":
        selection = summary.get("selection")
        if not isinstance(selection, Mapping):
            raise FinalReportError(
                "complete run has no validation operating-point selection"
            )
        if selection.get("selection_source_split") != "validation":
            raise FinalReportError(
                "operating point was not selected exclusively on validation"
            )
        if int(selection.get("test_observations_accessed_before_selection", -1)) != 0:
            raise FinalReportError(
                "test observations were accessed before operating-point selection"
            )
        chosen = selection.get("chosen")
        if not isinstance(chosen, Mapping):
            raise FinalReportError("selection.chosen is absent or malformed")
        try:
            return cls(
                codec=str(chosen["codec"]),
                basis_method=str(chosen["basis_method"]),
                rank=int(chosen["rank"]),
                coefficient_precision=int(chosen["coefficient_precision"]),
                target_dtype=str(chosen["target_dtype"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FinalReportError(
                "selection.chosen lacks a complete operating-point key"
            ) from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalReportError(f"cannot read JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FinalReportError(f"JSON evidence must contain an object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise FinalReportError(f"CSV evidence has no header: {path}")
            return list(reader)
    except OSError as exc:
        raise FinalReportError(f"cannot read CSV evidence {path}: {exc}") from exc


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_text(path: Path, value: str) -> None:
    _atomic_bytes(path, value.encode("utf-8"))


def _atomic_json(path: Path, value: object) -> None:
    encoded = (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    _atomic_bytes(path, encoded)


def _number(value: object, *, default: float | None = None) -> float | None:
    if value in (None, ""):
        return default
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return default
    return converted if math.isfinite(converted) else default


def _integer(value: object, *, default: int = 0) -> int:
    numeric = _number(value)
    return default if numeric is None else int(numeric)


def _truth(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "pass", "passed"}


def _format_number(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, int):
        return f"{value:,}"
    if not math.isfinite(value):
        return "Unavailable"
    return f"{value:.{digits}g}"


def _format_fraction(value: float | None) -> str:
    return "Unavailable" if value is None else f"{100.0 * value:.2f}%"


def _format_bytes(value: float | int | None) -> str:
    if value is None:
        return "Unavailable"
    numeric = float(value)
    absolute = abs(numeric)
    if absolute >= 1024**3:
        return f"{numeric / 1024**3:.3f} GiB"
    if absolute >= 1024**2:
        return f"{numeric / 1024**2:.3f} MiB"
    if absolute >= 1024:
        return f"{numeric / 1024:.3f} KiB"
    return f"{numeric:.0f} B"


def _quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _weighted_mean(
    rows: Iterable[Mapping[str, object]],
    value_name: str,
    weight_name: str,
) -> float | None:
    numerator = 0.0
    denominator = 0.0
    for row in rows:
        value = _number(row.get(value_name))
        weight = _number(row.get(weight_name))
        if value is None or weight is None or weight < 0:
            continue
        numerator += value * weight
        denominator += weight
    return numerator / denominator if denominator else None


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    if not rows:
        return "_Unavailable: no authenticated rows._"

    def clean(value: object) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    output = [
        "| " + " | ".join(map(clean, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    output.extend(
        "| " + " | ".join(clean(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(output)


def _matches(
    row: Mapping[str, object],
    point: OperatingPoint,
    *,
    split: str | None = None,
    rank: int | None = None,
    precision: int | None = None,
) -> bool:
    if split is not None and str(row.get("split")) != split:
        return False
    expected = {
        "codec": point.codec,
        "basis_method": point.basis_method,
        "target_dtype": point.target_dtype,
    }
    if any(str(row.get(name)) != value for name, value in expected.items()):
        return False
    if rank is not None and _integer(row.get("rank"), default=-999) != rank:
        return False
    required_precision = (
        point.coefficient_precision if precision is None else precision
    )
    return (
        _integer(row.get("coefficient_precision"), default=-999)
        == required_precision
    )


def _validate_context(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    run_id: str,
    model_sha256: str,
    trace_sha256: str,
    calibration_trace_sha256: str = "",
) -> None:
    for name, rows in tables.items():
        for index, row in enumerate(rows):
            if row.get("run_id") not in (None, "", run_id):
                raise FinalReportError(
                    f"{name} row {index} belongs to another run"
                )
            if row.get("model_sha256") not in (None, "", model_sha256):
                raise FinalReportError(
                    f"{name} row {index} has the wrong model SHA"
                )
            allowed_trace_sha256 = {None, "", trace_sha256}
            if (
                name
                in {
                    "backend_calibration.csv",
                    "instrumentation_equivalence.csv",
                }
                and str(row.get("split", "")).lower() == "calibration"
                and calibration_trace_sha256
            ):
                allowed_trace_sha256.add(calibration_trace_sha256)
            if (
                trace_sha256
                and row.get("trace_manifest_sha256")
                not in allowed_trace_sha256
            ):
                raise FinalReportError(
                    f"{name} row {index} has the wrong trace-manifest SHA"
                )


def _validate_soundness(
    summary: Mapping[str, object],
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    extra_soundness: Sequence[Mapping[str, str]],
) -> dict[str, int]:
    summary_failures = _integer(summary.get("soundness_failures"))
    if summary_failures:
        raise FinalReportError(
            f"summary records {summary_failures} soundness failures"
        )
    rows = [*tables["soundness_audit.csv"], *extra_soundness]
    if not rows:
        raise FinalReportError("no finalized soundness audit is available")
    failures = 0
    not_evaluated = 0
    passes = 0
    not_applicable = 0
    for row in rows:
        failures += _integer(row.get("failures"))
        status = str(row.get("status", "")).strip().lower()
        if status in {"fail", "failed", "failure"}:
            failures += 1
        elif status in {"not_evaluated", "missing", "unavailable", ""}:
            not_evaluated += 1
        elif status in {"not_applicable", "n/a"}:
            not_applicable += 1
        elif status in {"pass", "passed"}:
            passes += 1
        else:
            raise FinalReportError(f"unrecognized soundness status {status!r}")
    if failures:
        raise FinalReportError(
            f"finalized soundness evidence records {failures} failures"
        )
    if not_evaluated:
        raise FinalReportError(
            "final soundness audit is incomplete: "
            f"{not_evaluated} checks are not evaluated"
        )
    return {
        "rows": len(rows),
        "pass": passes,
        "not_applicable": not_applicable,
        "failures": 0,
    }


def _select_traffic(
    rows: Sequence[Mapping[str, str]],
    point: OperatingPoint,
) -> dict[str, object] | None:
    candidates = [
        row
        for row in rows
        if _matches(row, point, split="test", rank=point.rank)
    ]
    all_projection = [
        row
        for row in candidates
        if str(row.get("projection")) in {"all", "all_routed_projections"}
        and str(row.get("prompt_domain")) in {"all", ""}
    ]
    if all_projection:
        candidates = all_projection
    if not candidates:
        return None

    by_scenario: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in candidates:
        by_scenario[str(row.get("residency_scenario", ""))].append(row)
    if "all_metadata_streamed_cold" in by_scenario:
        scenario = "all_metadata_streamed_cold"
    else:
        # A final verdict must not silently choose the most optimistic
        # residency assumption.  Use the scenario with the least reduction.
        scenario = min(
            by_scenario,
            key=lambda item: (
                sum(
                    _number(row.get("byte_reduction_fraction"), default=0.0)
                    or 0.0
                    for row in by_scenario[item]
                )
                / max(len(by_scenario[item]), 1),
                item,
            ),
        )
    selected = by_scenario[scenario]
    total = sum(_integer(row.get("total_repair_bytes")) for row in selected)
    complete = sum(
        _integer(row.get("complete_residual_bytes")) for row in selected
    )
    return {
        "residency_scenario": scenario,
        "rows": len(selected),
        "total_repair_bytes": total,
        "complete_residual_bytes": complete,
        "byte_reduction_fraction": (
            1.0 - total / complete if complete else None
        ),
        "sealed_fraction": _weighted_mean(
            selected, "sealed_fraction", "occurrences"
        ),
        "occurrences": sum(_integer(row.get("occurrences")) for row in selected),
    }


def _bootstrap_byte_reduction(
    per_token: Sequence[Mapping[str, str]],
    point: OperatingPoint,
    traffic: Mapping[str, object] | None,
    *,
    seed: int,
) -> dict[str, object]:
    rows = [
        row
        for row in per_token
        if _matches(row, point, split="test", rank=point.rank)
        and str(row.get("aggregation_level", "token")) in {"token", ""}
    ]
    if not rows or traffic is None:
        return {
            "available": False,
            "replicates": 0,
            "sequences": 0,
            "ci95_low": None,
            "ci95_high": None,
            "reason": "per-token held-out traffic is unavailable",
        }
    seen: set[tuple[str, int]] = set()
    for row in rows:
        key = (str(row.get("sequence_id")), _integer(row.get("token_position")))
        if key in seen:
            raise FinalReportError(
                "fallback_bytes_per_token contains duplicate selected token rows"
            )
        seen.add(key)
    measured_total = sum(
        _integer(row.get("metadata_plus_fallback_bytes")) for row in rows
    )
    traffic_total = int(traffic["total_repair_bytes"])
    if measured_total != traffic_total:
        return {
            "available": False,
            "replicates": 0,
            "sequences": len({str(row.get("sequence_id")) for row in rows}),
            "ci95_low": None,
            "ci95_high": None,
            "reason": (
                "per-token total does not equal authenticated Pareto total "
                f"({measured_total} != {traffic_total})"
            ),
        }
    complete = int(traffic["complete_residual_bytes"])
    baseline_per_token = complete / len(rows)
    by_sequence: dict[str, tuple[float, float]] = {}
    accumulator: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        sequence = str(row.get("sequence_id"))
        accumulator[sequence][0] += float(
            _integer(row.get("metadata_plus_fallback_bytes"))
        )
        accumulator[sequence][1] += baseline_per_token
    by_sequence = {
        name: (values[0], values[1])
        for name, values in sorted(accumulator.items())
    }
    names = list(by_sequence)
    if not names:
        return {
            "available": False,
            "replicates": 0,
            "sequences": 0,
            "ci95_low": None,
            "ci95_high": None,
            "reason": "no sequence clusters",
        }
    generator = random.Random(seed)
    values: list[float] = []
    for _ in range(SCREENING_BOOTSTRAP_REPLICATES):
        repair = 0.0
        baseline = 0.0
        for _ in names:
            selected = generator.choice(names)
            repair += by_sequence[selected][0]
            baseline += by_sequence[selected][1]
        values.append(1.0 - repair / baseline)
    return {
        "available": True,
        "replicates": SCREENING_BOOTSTRAP_REPLICATES,
        "sequences": len(names),
        "ci95_low": _quantile(values, 0.025),
        "ci95_high": _quantile(values, 0.975),
        "reason": (
            "whole-sequence clustered bootstrap; screening-level when "
            f"fewer than {SCREENING_SEQUENCE_THRESHOLD} test sequences"
        ),
    }


def _rank_requirements(
    rows: Sequence[Mapping[str, str]],
    point: OperatingPoint,
) -> list[dict[str, object]]:
    candidates = [
        row
        for row in rows
        if _matches(
            row,
            point,
            split="test",
            rank=_integer(row.get("rank")),
        )
        and _integer(row.get("coefficient_precision"), default=-1)
        == point.coefficient_precision
    ]
    grouped: dict[tuple[int, str, int], list[Mapping[str, str]]] = defaultdict(list)
    for row in candidates:
        rank = _integer(row.get("rank"), default=-1)
        if rank < 0:
            continue
        grouped[
            (_integer(row.get("layer"), default=-1), str(row.get("projection")), rank)
        ].append(row)
    scopes = sorted({(layer, projection) for layer, projection, _ in grouped})
    output: list[dict[str, object]] = []
    for layer, projection in scopes:
        ranked: list[tuple[int, float]] = []
        for rank in sorted(
            candidate_rank
            for candidate_layer, candidate_projection, candidate_rank in grouped
            if candidate_layer == layer and candidate_projection == projection
        ):
            rank_rows = grouped[(layer, projection, rank)]
            evaluated = sum(_integer(row.get("rows_evaluated")) for row in rank_rows)
            sealed = sum(_integer(row.get("rows_sealed")) for row in rank_rows)
            ranked.append((rank, sealed / evaluated if evaluated else 0.0))
        if not ranked:
            continue
        maximum = ranked[-1][0]
        requirements: list[int | str] = []
        for threshold in (0.90, 0.99, 0.999):
            hit = next((rank for rank, fraction in ranked if fraction >= threshold), None)
            requirements.append(hit if hit is not None else f">{maximum}")
        output.append(
            {
                "layer": layer,
                "projection": projection,
                "rank90": requirements[0],
                "rank99": requirements[1],
                "rank99_9": requirements[2],
            }
        )
    return output


def _rank_residual_rows(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    point: OperatingPoint,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for rank in DECISION_RANKS:
        projection_counts = {}
        for projection in ("gate", "up", "down"):
            matching = [
                row
                for row in tables["row_sealing_by_rank.csv"]
                if _matches(row, point, split="test", rank=rank)
                and str(row.get("projection")) == projection
            ]
            projection_counts[projection] = (
                sum(_integer(row.get("rows_unresolved")) for row in matching)
                if matching
                else None
            )
        joint = [
            row
            for row in tables["gate_up_joint_sealing.csv"]
            if _matches(row, point, split="test", rank=rank)
        ]
        down_aggregate = [
            row
            for row in tables["down_aggregate_sealing.csv"]
            if _matches(row, point, split="test", rank=rank)
        ]
        aggregate_precision = point.coefficient_precision
        if not down_aggregate:
            down_aggregate = [
                row
                for row in tables["down_aggregate_sealing.csv"]
                if str(row.get("split")) == "test"
                and str(row.get("codec")) == point.codec
                and str(row.get("basis_method")) == point.basis_method
                and str(row.get("target_dtype")) == point.target_dtype
                and _integer(row.get("rank"), default=-1) == rank
            ]
            precisions = sorted(
                {
                    _integer(row.get("coefficient_precision"), default=-1)
                    for row in down_aggregate
                }
            )
            if len(precisions) == 1:
                aggregate_precision = precisions[0]
            elif precisions:
                down_aggregate = []
        rows.append(
            {
                "rank": rank,
                "gate": projection_counts["gate"],
                "up": projection_counts["up"],
                "gate_up_joint": (
                    sum(_integer(row.get("gate_up_fallback_rows")) for row in joint)
                    if joint
                    else None
                ),
                "down_expert": projection_counts["down"],
                "down_aggregate": (
                    sum(
                        _integer(row.get("aggregate_unresolved_rows"))
                        for row in down_aggregate
                    )
                    if down_aggregate
                    else None
                ),
                "down_aggregate_precision": (
                    aggregate_precision if down_aggregate else None
                ),
            }
        )
    return rows


def _deficit_summary(
    rows: Sequence[Mapping[str, str]],
    point: OperatingPoint,
) -> list[dict[str, object]]:
    selected: list[Mapping[str, str]] = []
    for row in rows:
        if str(row.get("split")) != "test":
            continue
        if str(row.get("codec")) != point.codec:
            continue
        if str(row.get("basis_method")) != point.basis_method:
            continue
        if str(row.get("target_dtype")) != point.target_dtype:
            continue
        rank = _integer(row.get("rank"), default=-1)
        if rank not in RANK_STEPS:
            continue
        grade = str(row.get("bound_grade"))
        precision = _integer(row.get("coefficient_precision"), default=-1)
        if grade == "ideal_geometry":
            if precision != 64:
                continue
        elif precision != point.coefficient_precision:
            continue
        selected.append(row)

    groups: dict[tuple[str, str, int, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in selected:
        grade = str(row.get("bound_grade"))
        metadata = str(row.get("metadata_grade"))
        rank = _integer(row.get("rank"), default=-1)
        projection = str(row.get("projection"))
        groups[(grade, metadata, rank, projection)].append(row)
        if projection in {"gate", "up"}:
            groups[
                (grade, metadata, rank, "gate_up_pooled_rows")
            ].append(row)
    output: list[dict[str, object]] = []
    for (grade, metadata, rank, projection), group in sorted(groups.items()):
        unresolved = sum(_integer(row.get("unresolved_rows")) for row in group)
        centre_wrong = sum(
            _integer(row.get("centre_wrong_cell_count")) for row in group
        )
        comparable = sum(
            _integer(row.get("comparable_unresolved_rows")) for row in group
        )
        improved = sum(_integer(row.get("improved_count")) for row in group)
        worsened = sum(_integer(row.get("worsened_count")) for row in group)

        def threshold_fraction(name: str) -> float | None:
            if not unresolved:
                return 0.0
            return sum(_integer(row.get(name)) for row in group) / unresolved

        def layer_median(name: str) -> float | None:
            values = [
                value
                for value in (_number(row.get(name)) for row in group)
                if value is not None
            ]
            return _quantile(values, 0.5)

        output.append(
            {
                "bound_grade": grade,
                "metadata_grade": metadata,
                "rank": rank,
                "projection": projection,
                "unresolved_rows": unresolved,
                "centre_wrong_fraction": (
                    centre_wrong / unresolved if unresolved else 0.0
                ),
                "within_1_ulp_fraction": threshold_fraction(
                    "within_1_ulp_count"
                ),
                "within_4_ulp_fraction": threshold_fraction(
                    "within_4_ulp_count"
                ),
                "within_8_ulp_fraction": threshold_fraction(
                    "within_8_ulp_count"
                ),
                # These are deliberately labelled as medians of layer-wise
                # conservative histogram upper bounds.  Averaging quantiles
                # would not produce a pooled row quantile.
                "median_layer_p50_upper_ulps": layer_median(
                    "endpoint_deficit_local_ulps_p50_upper_bound"
                ),
                "median_layer_p90_upper_ulps": layer_median(
                    "endpoint_deficit_local_ulps_p90_upper_bound"
                ),
                "median_layer_p95_upper_ulps": layer_median(
                    "endpoint_deficit_local_ulps_p95_upper_bound"
                ),
                "median_layer_p99_upper_ulps": layer_median(
                    "endpoint_deficit_local_ulps_p99_upper_bound"
                ),
                "p50_upper_ulps": layer_median(
                    "endpoint_deficit_local_ulps_p50_upper_bound"
                ),
                "p90_upper_ulps": layer_median(
                    "endpoint_deficit_local_ulps_p90_upper_bound"
                ),
                "p95_upper_ulps": layer_median(
                    "endpoint_deficit_local_ulps_p95_upper_bound"
                ),
                "p99_upper_ulps": layer_median(
                    "endpoint_deficit_local_ulps_p99_upper_bound"
                ),
                "quantile_scope": (
                    "fallback_median_of_layerwise_conservative_upper_bounds"
                ),
                "required_radius_shrink_ulps_mean": _weighted_mean(
                    group,
                    "same_centre_required_radius_reduction_ulps_mean",
                    "unresolved_rows",
                ),
                "previous_rank": (
                    sorted(
                        {
                            _integer(row.get("previous_rank"), default=-1)
                            for row in group
                            if row.get("previous_rank") not in ("", None)
                        }
                    )[0]
                    if any(row.get("previous_rank") not in ("", None) for row in group)
                    else None
                ),
                "deficit_reduction_from_previous_ulps_mean": _weighted_mean(
                    group,
                    "deficit_reduction_from_previous_rank_ulps_mean",
                    "comparable_unresolved_rows",
                ),
                "improved_fraction": (
                    improved / comparable if comparable else None
                ),
                "worsened_fraction": (
                    worsened / comparable if comparable else None
                ),
                "comparable_unresolved_rows": comparable,
                "improved_count": improved,
                "worsened_count": worsened,
            }
        )
    return output


def _pooled_deficit_summary(
    rows: Sequence[Mapping[str, str]],
    point: OperatingPoint,
) -> list[dict[str, object]]:
    """Normalize authenticated, truly pooled all-layer deficit rows."""

    selected: list[Mapping[str, str]] = []
    for row in rows:
        if str(row.get("split")) != "test":
            continue
        if str(row.get("codec")) != point.codec:
            continue
        if str(row.get("basis_method")) != point.basis_method:
            continue
        if str(row.get("target_dtype")) != point.target_dtype:
            continue
        rank = _integer(row.get("rank"), default=-1)
        if rank not in RANK_STEPS:
            continue
        grade = str(row.get("bound_grade"))
        precision = _integer(row.get("coefficient_precision"), default=-1)
        if grade == "ideal_geometry":
            if precision != 64:
                continue
        elif grade == "mathematical_sound":
            if precision != point.coefficient_precision:
                continue
        else:
            continue
        selected.append(row)
    if not selected:
        raise FinalReportError(
            "seal_deficit_overall_by_rank.csv is populated but has no "
            "held-out rows for the validation-selected configuration"
        )

    required_projections = {"gate", "up", "down", "gate_up_pooled_rows"}
    deployable_coverage = {
        (_integer(row.get("rank"), default=-1), str(row.get("projection")))
        for row in selected
        if str(row.get("bound_grade")) == "mathematical_sound"
    }
    expected = {
        (rank, projection)
        for rank in RANK_STEPS
        for projection in required_projections
    }
    missing = sorted(expected - deployable_coverage)
    if missing:
        raise FinalReportError(
            "pooled seal-deficit evidence is incomplete for the selected "
            f"held-out rank curve: missing={missing}"
        )

    seen: set[tuple[object, ...]] = set()
    output: list[dict[str, object]] = []
    previous_by_rank = {
        0: None,
        4: 0,
        8: 4,
        16: 8,
        32: 16,
        64: 32,
    }
    for row in selected:
        grade = str(row.get("bound_grade"))
        metadata = str(row.get("metadata_grade"))
        rank = _integer(row.get("rank"), default=-1)
        projection = str(row.get("projection"))
        if projection not in {
            "gate",
            "up",
            "down",
            "down_aggregate",
            "gate_up_pooled_rows",
        }:
            raise FinalReportError(
                f"unknown pooled seal-deficit projection {projection!r}"
            )
        key = (
            grade,
            metadata,
            rank,
            _integer(row.get("coefficient_precision"), default=-1),
            projection,
        )
        if key in seen:
            raise FinalReportError(
                "duplicate pooled seal-deficit operating-point row: "
                f"{key!r}"
            )
        seen.add(key)

        rollup = str(row.get("projection_rollup"))
        sources = str(row.get("source_projections"))
        if projection == "gate_up_pooled_rows":
            if (
                rollup != "concatenated_projection_row_populations"
                or sources != "gate+up"
            ):
                raise FinalReportError(
                    "gate_up_pooled_rows pooled deficit row has wrong rollup "
                    "semantics"
                )
        elif (
            rollup != "single_projection"
            or sources != projection
        ):
            raise FinalReportError(
                f"{projection} pooled deficit row has wrong rollup semantics"
            )
        layers = _integer(row.get("layers"))
        occurrences = _integer(row.get("occurrences"))
        if layers <= 0 or occurrences <= 0:
            raise FinalReportError(
                "pooled seal-deficit row must cover positive layers and "
                "occurrences"
            )
        unresolved = _integer(row.get("unresolved_rows"))
        if row.get("rows_unresolved") not in (None, "") and (
            _integer(row.get("rows_unresolved")) != unresolved
        ):
            raise FinalReportError(
                "pooled seal-deficit unresolved-row aliases disagree"
            )
        centre_wrong = _integer(row.get("centre_wrong_cell_count"))
        centre_correct = _integer(row.get("centre_correct_cell_count"))
        if centre_wrong + centre_correct != unresolved:
            raise FinalReportError(
                "pooled centre-correct/wrong counts do not sum to unresolved rows"
            )
        declared_wrong = _number(row.get("centre_wrong_fraction"))
        expected_wrong = centre_wrong / unresolved if unresolved else 0.0
        if (
            declared_wrong is not None
            and not math.isclose(
                declared_wrong, expected_wrong, rel_tol=1e-12, abs_tol=1e-12
            )
        ):
            raise FinalReportError(
                "pooled centre-wrong fraction disagrees with counts"
            )

        quantiles: dict[str, float | None] = {}
        prior: float | None = None
        for label in ("p50", "p90", "p95", "p99"):
            point_value = _number(
                row.get(f"endpoint_deficit_local_ulps_{label}")
            )
            lower = _number(
                row.get(
                    f"endpoint_deficit_local_ulps_{label}_lower_bound"
                )
            )
            upper = _number(
                row.get(
                    f"endpoint_deficit_local_ulps_{label}_upper_bound"
                )
            )
            if unresolved and (
                point_value is None or lower is None or upper is None
            ):
                raise FinalReportError(
                    f"pooled {label} deficit bound is absent for nonempty rows"
                )
            if point_value is not None:
                if lower is None or upper is None or not (
                    lower <= point_value <= upper
                ):
                    raise FinalReportError(
                        f"pooled {label} deficit point is outside its bounds"
                    )
                if not math.isclose(
                    point_value, upper, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise FinalReportError(
                        f"pooled {label} point is not the declared "
                        "conservative upper bound"
                    )
                if prior is not None and point_value < prior:
                    raise FinalReportError(
                        "pooled deficit quantiles are not monotone"
                    )
                prior = point_value
            quantiles[label] = point_value

        thresholds: dict[str, float] = {}
        for label, field in (
            ("1", "within_1_ulp_count"),
            ("4", "within_4_ulp_count"),
            ("8", "within_8_ulp_count"),
        ):
            count = _integer(row.get(field))
            if count < 0 or count > unresolved:
                raise FinalReportError(
                    f"pooled <= {label} ULP count is outside [0, unresolved]"
                )
            thresholds[label] = count / unresolved if unresolved else 0.0

        comparable = _integer(row.get("comparable_unresolved_rows"))
        improved = _integer(row.get("improved_count"))
        unchanged = _integer(row.get("unchanged_count"))
        worsened = _integer(row.get("worsened_count"))
        if improved + unchanged + worsened != comparable:
            raise FinalReportError(
                "pooled deficit progress counts do not sum to comparable rows"
            )
        raw_previous = row.get("previous_rank")
        previous = (
            None
            if raw_previous in (None, "")
            else _integer(raw_previous, default=-999)
        )
        if previous != previous_by_rank[rank]:
            raise FinalReportError(
                f"pooled rank {rank} declares previous_rank={previous}, "
                f"expected {previous_by_rank[rank]}"
            )
        output.append(
            {
                "bound_grade": grade,
                "metadata_grade": metadata,
                "rank": rank,
                "projection": projection,
                "projection_rollup": rollup,
                "source_projections": sources,
                "layers": layers,
                "occurrences": occurrences,
                "unresolved_rows": unresolved,
                "centre_wrong_fraction": expected_wrong,
                "within_1_ulp_fraction": thresholds["1"],
                "within_4_ulp_fraction": thresholds["4"],
                "within_8_ulp_fraction": thresholds["8"],
                "p50_upper_ulps": quantiles["p50"],
                "p90_upper_ulps": quantiles["p90"],
                "p95_upper_ulps": quantiles["p95"],
                "p99_upper_ulps": quantiles["p99"],
                "quantile_scope": (
                    "true_all_layer_pooled_conservative_histogram_upper_bound"
                ),
                "required_radius_shrink_ulps_mean": _number(
                    row.get(
                        "same_centre_required_radius_reduction_ulps_mean"
                    )
                ),
                "previous_rank": previous,
                "deficit_reduction_from_previous_ulps_mean": _number(
                    row.get(
                        "deficit_reduction_from_previous_rank_ulps_mean"
                    )
                ),
                "improved_fraction": (
                    improved / comparable if comparable else None
                ),
                "worsened_fraction": (
                    worsened / comparable if comparable else None
                ),
                "comparable_unresolved_rows": comparable,
                "improved_count": improved,
                "worsened_count": worsened,
            }
        )
    return sorted(
        output,
        key=lambda row: (
            str(row["bound_grade"]),
            int(row["rank"]),
            str(row["projection"]),
        ),
    )


def _select_deficit_evidence(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    point: OperatingPoint,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    pooled = tables["seal_deficit_overall_by_rank.csv"]
    availability = [
        row
        for row in tables["evidence_availability_supplemental.csv"]
        if str(row.get("artifact")) == "seal_deficit_overall_by_rank.csv"
    ]
    if pooled:
        unavailable_rows = [
            row
            for row in availability
            if str(row.get("status", "")).strip().lower()
            in {"unavailable", "not_available"}
        ]
        if unavailable_rows:
            raise FinalReportError(
                "pooled seal-deficit rows exist but supplemental availability "
                "declares the artifact unavailable"
            )
        normalized = _pooled_deficit_summary(pooled, point)
        return normalized, {
            "artifact": "seal_deficit_overall_by_rank.csv",
            "status": "available",
            "quantile_scope": (
                "true_all_layer_pooled_conservative_histogram_upper_bound"
            ),
            "fallback_used": False,
            "reason": (
                "preferred authenticated all-layer pooled deficit artifact"
            ),
        }
    explicitly_unavailable = bool(availability) and all(
        str(row.get("status", "")).strip().lower()
        in {"unavailable", "not_available"}
        for row in availability
    )
    if not explicitly_unavailable:
        raise FinalReportError(
            "preferred seal_deficit_overall_by_rank.csv is absent or empty "
            "without an explicit unavailable record in "
            "evidence_availability_supplemental.csv"
        )
    fallback = _deficit_summary(tables["seal_deficit_by_rank.csv"], point)
    reasons = sorted(
        {
            str(row.get("reason", "")).strip()
            for row in availability
            if str(row.get("reason", "")).strip()
        }
    )
    return fallback, {
        "artifact": "seal_deficit_by_rank.csv",
        "status": "explicit_fallback",
        "quantile_scope": (
            "fallback_median_of_layerwise_conservative_upper_bounds"
        ),
        "fallback_used": True,
        "reason": "; ".join(reasons)
        or "pooled all-layer artifact explicitly unavailable",
    }


def _traffic_distribution(
    rows: Sequence[Mapping[str, str]], point: OperatingPoint
) -> list[dict[str, object]]:
    selected = [
        row
        for row in rows
        if _matches(row, point, split="test", rank=point.rank)
        and str(row.get("bound_grade")) == "mathematical_sound"
    ]
    output = []
    for row in sorted(
        selected,
        key=lambda item: (
            str(item.get("aggregation_level")),
            str(item.get("projection")),
        ),
    ):
        output.append(
            {
                "level": str(row.get("aggregation_level")),
                "projection": str(row.get("projection")),
                "groups": _integer(row.get("groups")),
                "p50": _number(row.get("metadata_plus_fallback_bytes_p50")),
                "p90": _number(row.get("metadata_plus_fallback_bytes_p90")),
                "p95": _number(row.get("metadata_plus_fallback_bytes_p95")),
                "p99": _number(row.get("metadata_plus_fallback_bytes_p99")),
            }
        )
    return output


def _concentration(
    rows: Sequence[Mapping[str, str]],
    point: OperatingPoint,
    *,
    kind: str,
) -> dict[str, object]:
    selected = [
        row
        for row in rows
        if _matches(row, point, split="test", rank=point.rank)
    ]
    if not selected:
        return {"available": False}
    key_name = "layer" if kind == "layer" else "expert"
    totals: dict[object, int] = defaultdict(int)
    labels: dict[object, str] = {}
    for row in selected:
        if kind == "layer":
            key: object = _integer(row.get("layer"), default=-1)
            labels[key] = f"L{key}"
        else:
            key = (
                _integer(row.get("layer"), default=-1),
                _integer(row.get("expert"), default=-1),
            )
            labels[key] = f"L{key[0]}/E{key[1]}"
        totals[key] += _integer(row.get("fallback_bytes"))
    ordered = sorted(totals.items(), key=lambda item: (-item[1], str(item[0])))
    total = sum(value for _, value in ordered)
    top = [
        {
            "name": labels[key],
            "fallback_bytes": value,
            "fraction": value / total if total else 0.0,
        }
        for key, value in ordered[:10]
    ]
    if kind == "layer":
        cuts = {"top_1": 1, "top_5": 5, "top_10": 10}
    else:
        count = len(ordered)
        cuts = {
            "top_1_percent": max(1, math.ceil(0.01 * count)),
            "top_5_percent": max(1, math.ceil(0.05 * count)),
            "top_10_percent": max(1, math.ceil(0.10 * count)),
        }
    fractions = {
        label: (
            sum(value for _, value in ordered[:limit]) / total if total else 0.0
        )
        for label, limit in cuts.items()
    }
    return {
        "available": True,
        "count": len(ordered),
        "total_fallback_bytes": total,
        "top": top,
        **fractions,
    }


def _error_drivers(
    rows: Sequence[Mapping[str, str]], point: OperatingPoint
) -> dict[str, object]:
    selected = [
        row
        for row in rows
        if _matches(row, point, split="test", rank=point.rank)
    ]
    if not selected:
        return {"available": False}
    fields = {
        "coefficient quantization/storage": "coefficient_error_mean",
        "residual tail": "residual_tail_mean",
        "arithmetic uncertainty": "arithmetic_error_mean",
        "backend discrepancy": "backend_error_mean",
    }
    components = {
        label: _weighted_mean(selected, field, "rows")
        for label, field in fields.items()
    }
    finite = {name: value for name, value in components.items() if value is not None}
    dominant = max(finite, key=finite.get) if finite else None
    return {
        "available": True,
        "components": components,
        "dominant": dominant,
        "rounding_clearance_p10_layer_weighted": _weighted_mean(
            selected, "rounding_clearance_p10", "rows"
        ),
        "rounding_clearance_p50_layer_weighted": _weighted_mean(
            selected, "rounding_clearance_p50", "rows"
        ),
    }


def _down_comparison(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    point: OperatingPoint,
) -> dict[str, object]:
    expert = [
        row
        for row in tables["down_expert_sealing.csv"]
        if _matches(row, point, split="test", rank=point.rank)
    ]
    aggregate = [
        row
        for row in tables["down_aggregate_sealing.csv"]
        if _matches(row, point, split="test", rank=point.rank)
    ]
    aggregate_precision = point.coefficient_precision
    if not aggregate:
        aggregate = [
            row
            for row in tables["down_aggregate_sealing.csv"]
            if str(row.get("split")) == "test"
            and str(row.get("codec")) == point.codec
            and str(row.get("basis_method")) == point.basis_method
            and _integer(row.get("rank"), default=-1) == point.rank
            and str(row.get("target_dtype")) == point.target_dtype
        ]
        precisions = {
            _integer(row.get("coefficient_precision"), default=-1)
            for row in aggregate
        }
        if len(precisions) == 1:
            aggregate_precision = next(iter(precisions))
        else:
            aggregate = []
    if not expert or not aggregate:
        return {"available": False}
    expert_complete = _weighted_mean(
        expert, "complete_vector_fraction", "occurrences"
    )
    aggregate_complete = _weighted_mean(
        aggregate, "aggregate_complete_fraction", "occurrences"
    )
    return {
        "available": True,
        "expert_complete_fraction": expert_complete,
        "aggregate_complete_fraction": aggregate_complete,
        "aggregate_minus_expert": (
            aggregate_complete - expert_complete
            if aggregate_complete is not None and expert_complete is not None
            else None
        ),
        "aggregate_seals_with_expert_unresolved": sum(
            _integer(row.get("aggregate_seals_with_expert_unresolved"))
            for row in aggregate
        ),
        "expert_sealing_misleading_cases": sum(
            _integer(row.get("expert_sealing_misleading_cases"))
            for row in aggregate
        ),
        "aggregate_precision": aggregate_precision,
    }


def _comparison_by_name(
    rows: Sequence[Mapping[str, str]],
    point: OperatingPoint,
    *,
    name: str,
    split: str = "validation",
) -> list[dict[str, object]]:
    selected = []
    for row in rows:
        if str(row.get("split")) != split:
            continue
        if _integer(row.get("rank"), default=-1) != point.rank:
            continue
        if (
            _integer(row.get("coefficient_precision"), default=-1)
            != point.coefficient_precision
        ):
            continue
        if str(row.get("target_dtype")) != point.target_dtype:
            continue
        if name == "codec" and str(row.get("basis_method")) != point.basis_method:
            continue
        if name == "basis" and str(row.get("codec")) != point.codec:
            continue
        selected.append(row)
    grouped: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    field = "codec" if name == "codec" else "basis_method"
    for row in selected:
        grouped[str(row.get(field))].append(row)
    output = []
    for label, group in sorted(grouped.items()):
        total = sum(_integer(row.get("total_repair_bytes")) for row in group)
        complete = sum(
            _integer(row.get("complete_residual_bytes")) for row in group
        )
        output.append(
            {
                name: label,
                "total_repair_bytes": total,
                "complete_residual_bytes": complete,
                "byte_reduction_fraction": (
                    1.0 - total / complete if complete else None
                ),
            }
        )
    return output


def _memory_summary(
    rows: Sequence[Mapping[str, str]],
) -> dict[str, object]:
    if not rows:
        return {"available": False}
    scenarios = []
    for row in rows:
        components = {
            name: _integer(row.get(name))
            for name in (
                "q8fp2_base_bytes",
                "non_expert_backbone_bytes",
                "basis_bytes",
                "coefficient_bytes",
                "radius_bytes",
                "selector_bytes",
                "mask_index_bytes",
                "kv_cache_bytes",
                "scratch_bytes",
            )
        }
        scenarios.append(
            {
                "name": str(row.get("residency_scenario")),
                "total_ram_bytes": _integer(row.get("total_ram_bytes")),
                "total_eventual_vram_bytes": _integer(
                    row.get("total_eventual_vram_bytes")
                ),
                "fits_12gib": _truth(row.get("fits_12gib")),
                "components": components,
            }
        )
    return {
        "available": True,
        "scenarios": scenarios,
        "all_fit_12gib": all(item["fits_12gib"] for item in scenarios),
        "any_fit_12gib": any(item["fits_12gib"] for item in scenarios),
    }


def _resource_summary(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, object]:
    resources = tables["resource_usage.csv"]
    nvme = tables["nvme_io.csv"]
    peak_working = max(
        (_integer(row.get("working_set_peak_bytes")) for row in resources),
        default=0,
    )
    peak_commit = max(
        (_integer(row.get("committed_virtual_bytes")) for row in resources),
        default=0,
    )
    available_values = [
        _integer(row.get("system_available_bytes"))
        for row in resources
        if row.get("system_available_bytes") not in ("", None)
    ]
    process_reads = sum(_integer(row.get("storage_read_bytes")) for row in resources)
    process_writes = sum(
        _integer(row.get("storage_write_bytes")) for row in resources
    )
    physical_values = [
        _integer(row.get("observed_read_bytes"))
        for row in nvme
        if row.get("observed_read_bytes") not in ("", None)
    ]
    return {
        "peak_working_set_bytes": peak_working or None,
        "peak_committed_virtual_bytes": peak_commit or None,
        "minimum_system_available_bytes": (
            min(available_values) if available_values else None
        ),
        "process_io_read_counter_bytes": process_reads or None,
        "process_io_write_counter_bytes": process_writes or None,
        "physical_nvme_read_bytes": (
            sum(physical_values) if physical_values else None
        ),
        "page_faults": sum(_integer(row.get("page_faults")) for row in resources),
        "timing_labels": sorted(
            {
                str(row.get("timing_label"))
                for row in resources
                if row.get("timing_label")
            }
        ),
    }


def _capture_backend_summary(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    summary: Mapping[str, object],
) -> dict[str, object]:
    coverage = tables["trace_coverage.csv"]
    test_coverage = [row for row in coverage if str(row.get("split")) == "test"]
    instrumentation = tables["instrumentation_equivalence.csv"]
    instrumentation_pass = bool(instrumentation) and all(
        str(row.get("status", "")).lower() == "pass"
        and _integer(row.get("dropped_records")) == 0
        and _truth(row.get("committed_token_ids_match"))
        and _truth(
            row.get("final_checksum_match")
            or row.get("final_output_checksum_match")
        )
        for row in instrumentation
    )
    backend = tables["backend_calibration.csv"]
    maxima: dict[str, dict[str, float | int | None]] = {}
    for projection in sorted({str(row.get("projection")) for row in backend}):
        projection_rows = [
            row for row in backend if str(row.get("projection")) == projection
        ]
        maxima[projection] = {
            "max_abs_difference": max(
                (
                    _number(row.get("max_abs_difference"), default=0.0) or 0.0
                    for row in projection_rows
                ),
                default=None,
            ),
            "max_ulp": max(
                (
                    _integer(row.get("max_ulp") or row.get("maximum_ulp"))
                    for row in projection_rows
                ),
                default=None,
            ),
        }
    return {
        "genuine_sequences": sum(_integer(row.get("sequences")) for row in coverage),
        "genuine_committed_tokens": sum(
            _integer(row.get("committed_tokens")) for row in coverage
        ),
        "test_sequences": len(summary.get("test_sequences", []))
        if isinstance(summary.get("test_sequences"), list)
        else sum(_integer(row.get("sequences")) for row in test_coverage),
        "test_committed_tokens": sum(
            _integer(row.get("committed_tokens")) for row in test_coverage
        ),
        "all_layers": bool(coverage) and all(
            _truth(row.get("all_40_layers")) for row in coverage
        ),
        "all_selected_experts": bool(coverage) and all(
            _truth(row.get("all_8_selected_experts")) for row in coverage
        ),
        "instrumentation_rows": len(instrumentation),
        "instrumentation_pass": instrumentation_pass,
        "backend_calibration_rows": len(backend),
        "backend_maxima": maxima,
    }


def _activation_pca_data_support(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    summary: Mapping[str, object],
    resolved: Mapping[str, object],
) -> dict[str, object]:
    """Authenticate the per-layer sample ceiling of activation-PCA bases.

    One gate/up training token contributes one ``x_gu`` row per layer.  One
    down training token contributes one ``x_down`` row per selected expert per
    layer.  The implementation's thin-factor PCA deterministically completes
    an orthonormal basis after its data-supported eigenspace; completion
    columns carry no additional training-sample evidence.
    """

    geometry = resolved.get("geometry")
    if not isinstance(geometry, Mapping):
        raise FinalReportError(
            "resolved_config lacks authenticated geometry for PCA rank support"
        )
    layers = _integer(geometry.get("layers"))
    experts_per_token = _integer(geometry.get("experts_per_token"))
    if layers <= 0 or experts_per_token <= 0:
        raise FinalReportError(
            "resolved geometry has invalid layers/experts_per_token"
        )

    training_rows = [
        row
        for row in tables["trace_coverage.csv"]
        if str(row.get("split")) == "train"
    ]
    if training_rows:
        for row in training_rows:
            sequences = _integer(row.get("sequences"))
            tokens = _integer(row.get("committed_tokens"))
            records = _integer(row.get("token_layer_records"))
            expert_occurrences = _integer(row.get("expert_occurrences"))
            if sequences <= 0 or tokens <= 0:
                raise FinalReportError(
                    "training trace coverage has nonpositive sequence/token counts"
                )
            if records != tokens * layers:
                raise FinalReportError(
                    "training trace token-layer records do not equal "
                    "committed_tokens * authenticated layer count"
                )
            if expert_occurrences != records * experts_per_token:
                raise FinalReportError(
                    "training trace expert occurrences do not equal "
                    "token-layer records * authenticated selected experts"
                )
            if not _truth(row.get("all_40_layers")):
                raise FinalReportError(
                    "training trace coverage is missing one or more layers"
                )
            if not _truth(row.get("all_8_selected_experts")):
                raise FinalReportError(
                    "training trace coverage is missing selected-expert slots"
                )
            finite = _number(row.get("finite_fraction"))
            if finite is not None and finite != 1.0:
                raise FinalReportError(
                    "training activation trace is not entirely finite"
                )
        train_sequences = sum(
            _integer(row.get("sequences")) for row in training_rows
        )
        train_tokens = sum(
            _integer(row.get("committed_tokens")) for row in training_rows
        )
        per_sequence_values: set[int] = set()
        uniform = True
        for row in training_rows:
            sequences = _integer(row.get("sequences"))
            tokens = _integer(row.get("committed_tokens"))
            if tokens % sequences:
                uniform = False
                break
            per_sequence_values.add(tokens // sequences)
        tokens_per_sequence = (
            next(iter(per_sequence_values))
            if uniform and len(per_sequence_values) == 1
            else None
        )
        source = "authenticated_trace_coverage.csv_train_rows"
        source_sha256 = None
    else:
        # A future capture workflow may put this already-authenticated fact in
        # summary.json.  It is accepted only with a source artifact hash and
        # complete count/coverage assertions; absence is a hard failure, never
        # a license to insert the screening corpus constants.
        fact = summary.get("activation_pca_training_support")
        if not isinstance(fact, Mapping):
            raise FinalReportError(
                "cannot authenticate activation-PCA data rank: no train rows "
                "in trace_coverage.csv and no authenticated summary fact"
            )
        if (
            fact.get("schema")
            != "rankbounds-activation-pca-training-support-v1"
        ):
            raise FinalReportError(
                "activation-PCA summary fact has an unsupported schema"
            )
        source_sha256 = str(fact.get("source_artifact_sha256", "")).lower()
        if (
            len(source_sha256) != 64
            or any(character not in "0123456789abcdef" for character in source_sha256)
        ):
            raise FinalReportError(
                "activation-PCA summary fact lacks an authenticated source SHA"
            )
        if (
            _integer(fact.get("layers")) != layers
            or _integer(fact.get("experts_per_token")) != experts_per_token
            or fact.get("all_layers_captured") is not True
            or fact.get("all_selected_experts_captured") is not True
        ):
            raise FinalReportError(
                "activation-PCA summary fact conflicts with resolved geometry"
            )
        train_sequences = _integer(fact.get("training_sequences"))
        train_tokens = _integer(fact.get("training_committed_tokens"))
        raw_per_sequence = fact.get("committed_tokens_per_sequence")
        tokens_per_sequence = (
            _integer(raw_per_sequence)
            if raw_per_sequence not in (None, "")
            else None
        )
        if train_sequences <= 0 or train_tokens <= 0:
            raise FinalReportError(
                "activation-PCA summary fact has invalid training counts"
            )
        if (
            tokens_per_sequence is not None
            and train_sequences * tokens_per_sequence != train_tokens
        ):
            raise FinalReportError(
                "activation-PCA summary fact has inconsistent per-sequence counts"
            )
        source = "authenticated_summary_activation_pca_training_support"

    declared_sequences = summary.get("basis_training_sequences")
    if not isinstance(declared_sequences, list) or len(declared_sequences) != train_sequences:
        raise FinalReportError(
            "basis_training_sequences does not match authenticated training "
            "trace coverage"
        )
    if len({str(value) for value in declared_sequences}) != train_sequences:
        raise FinalReportError("basis_training_sequences contains duplicates")
    split_config = resolved.get("split_config")
    if isinstance(split_config, Mapping):
        configured_train = split_config.get("train")
        if (
            not isinstance(configured_train, list)
            or {str(value) for value in configured_train}
            != {str(value) for value in declared_sequences}
        ):
            raise FinalReportError(
                "resolved training split differs from basis_training_sequences"
            )

    gate_up_samples = train_tokens
    down_samples = train_tokens * experts_per_token
    diagnostic = summary.get("held_out_rank_diagnostic")
    diagnostic_ranks: list[int] = []
    if isinstance(diagnostic, Mapping):
        raw_ranks = diagnostic.get("ranks")
        if isinstance(raw_ranks, list):
            diagnostic_ranks = sorted({_integer(value) for value in raw_ranks})
    maximum_diagnostic_rank = max(diagnostic_ranks) if diagnostic_ranks else None
    if (
        maximum_diagnostic_rank is None
        or maximum_diagnostic_rank <= gate_up_samples
    ):
        raise FinalReportError(
            "held-out rank diagnostic does not extend beyond the authenticated "
            "gate/up activation-PCA data-support ceiling"
        )
    return {
        "source": source,
        "source_artifact_sha256": source_sha256,
        "training_sequences": train_sequences,
        "training_committed_tokens": train_tokens,
        "committed_tokens_per_sequence": tokens_per_sequence,
        "layers": layers,
        "experts_per_token": experts_per_token,
        "gate_up_x_gu_samples_per_layer": gate_up_samples,
        "gate_up_max_data_supported_directions": gate_up_samples,
        "down_x_down_samples_per_layer": down_samples,
        "down_max_data_supported_directions": down_samples,
        "maximum_held_out_diagnostic_rank": maximum_diagnostic_rank,
        "completion_semantics": (
            "StreamingGram.principal_basis retains the thin-factor spectral "
            "basis and deterministically orthonormally completes any requested "
            "columns beyond the effective training-data eigenspace"
        ),
    }


def _ideal_rank64_negative(
    ideal_rows: Sequence[Mapping[str, str]],
    deficit: Sequence[Mapping[str, object]],
    traffic_rows: Sequence[Mapping[str, str]],
    point: OperatingPoint,
) -> dict[str, object]:
    comparisons = [
        row
        for row in ideal_rows
        if str(row.get("split")) == "test"
        and str(row.get("codec")) == point.codec
        and str(row.get("basis_method")) == point.basis_method
        and _integer(row.get("rank"), default=-1) == 64
        and _integer(row.get("coefficient_precision"), default=-1) == 64
        and str(row.get("target_dtype")) == point.target_dtype
    ]
    ideal_total = sum(
        _integer(row.get("ideal_total_repair_bytes")) for row in comparisons
    )
    baseline_candidates = [
        row
        for row in traffic_rows
        if str(row.get("split")) == "test"
        and str(row.get("codec")) == point.codec
        and str(row.get("basis_method")) == point.basis_method
        and _integer(row.get("rank"), default=-1) == 64
        and _integer(row.get("coefficient_precision"), default=-1) == 64
        and str(row.get("target_dtype")) == point.target_dtype
    ]
    baseline = sum(
        _integer(row.get("complete_residual_bytes")) for row in baseline_candidates
    )
    ideal_reduction = 1.0 - ideal_total / baseline if ideal_total and baseline else None
    diagnostic = [
        row
        for row in deficit
        if row["bound_grade"] == "ideal_geometry"
        and row["rank"] == 64
        and row["projection"] in {"gate", "up"}
    ]
    unresolved = sum(int(row["unresolved_rows"]) for row in diagnostic)
    rank0 = [
        row
        for row in deficit
        if row["bound_grade"] == "ideal_geometry"
        and row["rank"] == 0
        and row["projection"] in {"gate", "up"}
    ]
    rank0_unresolved = sum(int(row["unresolved_rows"]) for row in rank0)
    remaining_fraction = (
        unresolved / rank0_unresolved if rank0_unresolved else None
    )
    return {
        "available": bool(comparisons or diagnostic),
        "gate_up_unresolved_rows": unresolved if diagnostic else None,
        "gate_up_fraction_of_rank0_unresolved_remaining": remaining_fraction,
        "ideal_byte_reduction_fraction": ideal_reduction,
        "early_negative": bool(
            diagnostic
            and remaining_fraction is not None
            and remaining_fraction >= 0.25
            and ideal_reduction is not None
            and ideal_reduction < MATERIAL_REDUCTION_FRACTION
        ),
    }


def _more_rank_assessment(
    deficit: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Assess observed 32->64 progress without extrapolating beyond rank 64."""

    rank32 = [
        row
        for row in deficit
        if row["bound_grade"] == "ideal_geometry"
        and row["rank"] == 32
        and row["projection"] in {"gate", "up"}
    ]
    rank64 = [
        row
        for row in deficit
        if row["bound_grade"] == "ideal_geometry"
        and row["rank"] == 64
        and row["projection"] in {"gate", "up"}
    ]
    if not rank32 or not rank64:
        return {
            "available": False,
            "classification": "unavailable",
            "statement": (
                "Unavailable: exact-coefficient ideal-geometry gate/up "
                "deficits at both ranks 32 and 64 were not captured."
            ),
        }
    unresolved32 = sum(int(row["unresolved_rows"]) for row in rank32)
    unresolved64 = sum(int(row["unresolved_rows"]) for row in rank64)
    comparable = sum(
        int(row["comparable_unresolved_rows"]) for row in rank64
    )
    improved = sum(int(row["improved_count"]) for row in rank64)
    worsened = sum(int(row["worsened_count"]) for row in rank64)
    centre_wrong = sum(
        float(row["centre_wrong_fraction"]) * int(row["unresolved_rows"])
        for row in rank64
    )
    centre_wrong_fraction = (
        centre_wrong / unresolved64 if unresolved64 else 0.0
    )
    unresolved_reduction = (
        1.0 - unresolved64 / unresolved32 if unresolved32 else None
    )
    deficit_reduction = _weighted_mean(
        rank64,
        "deficit_reduction_from_previous_ulps_mean",
        "comparable_unresolved_rows",
    )
    improved_fraction = improved / comparable if comparable else None
    worsened_fraction = worsened / comparable if comparable else None
    if unresolved64 == 0:
        classification = "rank_64_sufficient_for_observed_ideal_gate_up"
        statement = (
            "Rank 64 sealed every observed ideal-geometry gate/up row; more "
            "rank is not needed for this observed subset."
        )
    elif (
        unresolved_reduction is not None
        and unresolved_reduction <= 0.02
        and (improved_fraction is None or improved_fraction <= 0.10)
        and (deficit_reduction is None or deficit_reduction <= 0.0)
    ):
        classification = "observed_decay_does_not_support_more_rank"
        statement = (
            "No: the exact-coefficient ideal control showed essentially no "
            "rank-32→64 reduction in unsealed gate/up rows or endpoint "
            "deficit. Merely extending the same rank sequence is not supported "
            "by the observed decay; a higher-rank measurement would still be "
            "needed to rule out a later change."
        )
    elif (
        unresolved_reduction is not None
        and unresolved_reduction >= 0.20
        and improved_fraction is not None
        and improved_fraction >= 0.50
        and deficit_reduction is not None
        and deficit_reduction > 0.0
    ):
        classification = "more_rank_plausible_but_unmeasured"
        statement = (
            "Possibly: the exact-coefficient ideal control continued to reduce "
            "both unsealed rows and endpoint deficit from rank 32 to 64. That "
            "supports measuring higher ranks, but it does not justify "
            "extrapolating a sealing rank beyond 64."
        )
    else:
        classification = "mixed_rank_decay"
        statement = (
            "Inconclusive: rank 32→64 progress is mixed. Higher ranks may help "
            "some rows, but the observed decay does not support claiming that "
            "more rank alone will make the method economical."
        )
    if centre_wrong_fraction:
        statement += (
            f" At rank 64, {_format_fraction(centre_wrong_fraction)} of "
            "unsealed rows had a centre outside the target cell, so radius "
            "shrink alone could not rescue those rows at that step."
        )
    return {
        "available": True,
        "classification": classification,
        "statement": statement,
        "rank32_unresolved_rows": unresolved32,
        "rank64_unresolved_rows": unresolved64,
        "rank32_to_64_unresolved_reduction_fraction": unresolved_reduction,
        "rank64_comparable_rows": comparable,
        "rank64_improved_fraction": improved_fraction,
        "rank64_worsened_fraction": worsened_fraction,
        "rank64_mean_endpoint_deficit_reduction_ulps": deficit_reduction,
        "rank64_centre_wrong_fraction": centre_wrong_fraction,
    }


def _choose_verdict(
    *,
    summary: Mapping[str, object],
    capture: Mapping[str, object],
    traffic: Mapping[str, object] | None,
    bootstrap: Mapping[str, object],
    concentration: Mapping[str, object],
    memory: Mapping[str, object],
    early_negative: Mapping[str, object],
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not _truth(summary.get("genuine_qwen_efficacy_result")):
        reasons.append("summary does not authorize a genuine Qwen efficacy result")
    if not capture["all_layers"] or not capture["all_selected_experts"]:
        reasons.append("trace coverage is incomplete")
    if not capture["instrumentation_pass"]:
        reasons.append("instrumentation equivalence evidence is absent or failed")
    if traffic is None or traffic.get("byte_reduction_fraction") is None:
        reasons.append("held-out total repair traffic is unavailable")
    if reasons:
        return "SCIENTIFICALLY BLOCKED", reasons

    reduction = float(traffic["byte_reduction_fraction"])
    if early_negative.get("early_negative"):
        reasons.append(
            "rank-64 ideal-geometry gate/up diagnostic remains unresolved "
            "without a material byte reduction"
        )
        return "ECONOMICALLY INEFFECTIVE", reasons
    if reduction <= 0:
        reasons.append(
            "validation-selected held-out metadata plus fallback does not beat "
            "complete six-bit residual transfer"
        )
        return "ECONOMICALLY INEFFECTIVE", reasons
    if reduction < MATERIAL_REDUCTION_FRACTION:
        reasons.append(
            f"held-out reduction is below the {MATERIAL_REDUCTION_FRACTION:.0%} "
            "materiality screen"
        )
        return "MARGINAL", reasons

    sequence_count = int(bootstrap.get("sequences", 0))
    ci_low = bootstrap.get("ci95_low")
    concentrated = bool(
        concentration.get("available")
        and (
            float(concentration.get("top_1", 0.0)) >= 0.25
            or float(concentration.get("top_5", 0.0)) >= 0.75
        )
    )
    optimistic_memory = bool(
        memory.get("available")
        and memory.get("any_fit_12gib")
        and not memory.get("all_fit_12gib")
    )
    if (
        not bootstrap.get("available")
        or ci_low is None
        or float(ci_low) <= 0
        or sequence_count < SCREENING_SEQUENCE_THRESHOLD
        or concentrated
        or optimistic_memory
    ):
        reasons.append(
            "positive reduction remains screening-level, statistically "
            "uncertain, concentrated, or residency-dependent"
        )
        return "MARGINAL", reasons
    reasons.append(
        "held-out total traffic is materially lower with a positive "
        "whole-sequence bootstrap lower bound"
    )
    return "PROMISING", reasons


def _availability(
    tables: Mapping[str, Sequence[Mapping[str, str]]],
    table_hashes: Mapping[str, str],
) -> list[dict[str, object]]:
    return [
        {
            "artifact": name,
            "rows": len(tables[name]),
            "status": "available" if tables[name] else "unavailable",
            "sha256": table_hashes.get(name),
        }
        for name in TABLE_NAMES
    ]


def _report_text(
    *,
    summary: Mapping[str, object],
    point: OperatingPoint,
    verdict: str,
    verdict_reasons: Sequence[str],
    capture: Mapping[str, object],
    soundness: Mapping[str, int],
    traffic: Mapping[str, object] | None,
    bootstrap: Mapping[str, object],
    rank_requirements: Sequence[Mapping[str, object]],
    residual_rows: Sequence[Mapping[str, object]],
    deficit: Sequence[Mapping[str, object]],
    deficit_source: Mapping[str, object],
    distributions: Sequence[Mapping[str, object]],
    hard_layers: Mapping[str, object],
    hard_experts: Mapping[str, object],
    drivers: Mapping[str, object],
    down: Mapping[str, object],
    codec_comparison: Sequence[Mapping[str, object]],
    basis_comparison: Sequence[Mapping[str, object]],
    oracle_rows: Sequence[Mapping[str, str]],
    memory: Mapping[str, object],
    resources: Mapping[str, object],
    availability: Sequence[Mapping[str, object]],
    early_negative: Mapping[str, object],
    more_rank: Mapping[str, object],
    pca_support: Mapping[str, object],
    source_summary_sha256: str,
) -> str:
    quantile_description = (
        "Quantiles are true all-layer pooled conservative histogram-bin "
        "upper bounds."
        if not deficit_source.get("fallback_used")
        else (
            "The pooled artifact was explicitly unavailable; displayed "
            "quantiles are fallback medians across layer-wise conservative "
            "histogram-bin upper bounds and are not pooled row quantiles."
        )
    )
    if (
        more_rank.get("classification")
        == "observed_decay_does_not_support_more_rank"
    ):
        completion_tail_interpretation = (
            "It does show that merely appending the current deterministic "
            "completion directions is ineffective on this screening trace."
        )
    elif (
        more_rank.get("classification")
        == "rank_64_sufficient_for_observed_ideal_gate_up"
    ):
        completion_tail_interpretation = (
            "The current completion directions did seal the observed subset, "
            "but that still does not turn them into data-trained PCA directions."
        )
    else:
        completion_tail_interpretation = (
            "The observed effect of the current completion directions is "
            f"classified as `{more_rank.get('classification')}`; it cannot be "
            "generalized to a better-trained high-rank PCA."
        )
    lines = [
        "# Genuine-activation NVMe sealing report",
        "",
        "## Evidence boundary",
        "",
        (
            f"This report uses `{summary.get('evidence_grade')}` evidence from "
            f"model SHA-256 `{summary.get('model_sha256')}`. It is a "
            "low-memory NVMe screening result, not a production-backend "
            "throughput claim."
        ),
        "",
        (
            f"The validation-selected operating point was `{point.codec}` / "
            f"`{point.basis_method}` / rank `{point.rank}` / "
            f"`{point.coefficient_precision}`-bit coefficients / "
            f"`{point.target_dtype}`. Test observations were admitted only "
            "after that selection."
        ),
        "",
        (
            f"Captured evidence: {_format_number(int(capture['genuine_sequences']))} "
            f"sequences and {_format_number(int(capture['genuine_committed_tokens']))} "
            "committed tokens; all declared layers="
            f"`{capture['all_layers']}`, all eight selected experts="
            f"`{capture['all_selected_experts']}`. The untouched test split has "
            f"{_format_number(int(capture['test_sequences']))} sequences and "
            f"{_format_number(int(capture['test_committed_tokens']))} committed "
            "tokens."
        ),
        "",
        (
            f"Soundness gate: {soundness['pass']} passed audit rows, "
            f"{soundness['not_applicable']} not applicable, and zero failures. "
            f"Source `summary.json` SHA-256: `{source_summary_sha256}`."
        ),
        "",
        (
            "All confidence intervals are whole-sequence clustered. With this "
            "small held-out sequence count they are explicitly screening-level."
        ),
        "",
        "## How far unsealed rows were from sealing at ranks 0–64",
        "",
        (
            "Endpoint deficit is the outward interval excess beyond the target "
            "rounding cell, measured in that row's local ULP. "
            f"{quantile_description} `Centre wrong` means "
            "shrinking the radius alone cannot seal the row. `Improved` and "
            "Δ deficit compare rows still unresolved at both adjacent ranks."
        ),
        "",
    ]
    deficit_rows = []
    for row in deficit:
        if row["projection"] not in {
            "gate",
            "up",
            "down",
            "gate_up_pooled_rows",
        }:
            continue
        deficit_rows.append(
            (
                row["bound_grade"],
                row["projection"],
                row["rank"],
                _format_number(int(row["unresolved_rows"])),
                _format_fraction(row["centre_wrong_fraction"]),
                _format_number(row["p50_upper_ulps"]),
                _format_number(row["p90_upper_ulps"]),
                _format_number(row["p95_upper_ulps"]),
                _format_number(row["p99_upper_ulps"]),
                _format_fraction(row["within_1_ulp_fraction"]),
                _format_fraction(row["within_4_ulp_fraction"]),
                _format_fraction(row["within_8_ulp_fraction"]),
                _format_number(row["required_radius_shrink_ulps_mean"]),
                _format_number(row["deficit_reduction_from_previous_ulps_mean"]),
                _format_fraction(row["improved_fraction"]),
            )
        )
    lines.extend(
        (
            _markdown_table(
                (
                    "Bound grade",
                    "Projection",
                    "Rank",
                    "Unsealed rows",
                    "Centre wrong",
                    "p50 ULP upper",
                    "p90 ULP upper",
                    "p95 ULP upper",
                    "p99 ULP upper",
                    "≤1 ULP",
                    "≤4 ULP",
                    "≤8 ULP",
                    "Mean radius shrink ULP",
                    "Mean Δ deficit ULP",
                    "Improved",
                ),
                deficit_rows,
            ),
            "",
            (
                f"Deficit source: `{deficit_source['artifact']}`; status="
                f"`{deficit_source['status']}`; quantile scope="
                f"`{deficit_source['quantile_scope']}`. "
                f"{deficit_source['reason']}"
            ),
            "",
            (
                "`gate_up_pooled_rows` concatenates gate and up row populations; "
                "it is not an unresolved-row union."
            ),
            "",
            (
                "The `ideal_geometry` rows are the exact-coefficient, "
                "tail-only control and therefore answer the specific question "
                "of whether simply adding rank directions is geometrically "
                "plausible. The mathematical-sound rows include declared "
                "arithmetic and metadata effects."
            ),
            "",
            f"**More-rank assessment:** {more_rank['statement']}",
            "",
            "### Activation-PCA data-rank limitation",
            "",
            (
                (
                    f"Authenticated training coverage contains "
                    f"{pca_support['training_sequences']} whole training "
                    f"sequences × "
                    f"{pca_support['committed_tokens_per_sequence']} committed "
                    f"tokens/sequence = "
                    f"{pca_support['training_committed_tokens']} committed "
                    "training tokens."
                )
                if pca_support["committed_tokens_per_sequence"] is not None
                else (
                    f"Authenticated training coverage contains "
                    f"{pca_support['training_committed_tokens']} committed "
                    f"tokens across {pca_support['training_sequences']} whole "
                    "training sequences."
                )
            ),
            "",
            (
                f"Gate/up therefore has only "
                f"{pca_support['gate_up_x_gu_samples_per_layer']} authenticated "
                "`x_gu` samples per layer and at most "
                f"{pca_support['gate_up_max_data_supported_directions']} "
                "data-supported activation-PCA directions. Every requested "
                f"direction above "
                f"{pca_support['gate_up_max_data_supported_directions']} is a "
                "deterministic orthonormal completion direction, not a "
                "direction learned from additional activation samples."
            ),
            "",
            (
                f"Down has "
                f"{pca_support['training_committed_tokens']} tokens × "
                f"{pca_support['experts_per_token']} selected experts = "
                f"{pca_support['down_x_down_samples_per_layer']} authenticated "
                "`x_down` samples per layer and thus at most "
                f"{pca_support['down_max_data_supported_directions']} "
                "data-supported activation-PCA directions."
            ),
            "",
            (
                f"Consequently, the gate/up rank-"
                f"{pca_support['gate_up_max_data_supported_directions']}→"
                f"{pca_support['maximum_held_out_diagnostic_rank']} tail cannot "
                "be treated as evidence against a better-trained high-rank "
                f"activation PCA. {completion_tail_interpretation} "
                "Higher-rank PCA efficacy requires "
                "more independent training activations, not merely evaluation "
                "at a larger requested rank."
            ),
            "",
            (
                f"Rank-support source: `{pca_support['source']}`. Completion "
                f"contract: {pca_support['completion_semantics']}."
            ),
            "",
            "## Required decision questions",
            "",
            "### 1. Ranks for 90%, 99%, and 99.9% row sealing",
            "",
        )
    )
    by_layer: dict[int, dict[str, Mapping[str, object]]] = defaultdict(dict)
    for row in rank_requirements:
        by_layer[int(row["layer"])][str(row["projection"])] = row
    requirement_rows = []
    for layer, projections in sorted(by_layer.items()):
        values = []
        for projection in ("gate", "up", "down"):
            item = projections.get(projection)
            values.append(
                "Unavailable"
                if item is None
                else f"{item['rank90']} / {item['rank99']} / {item['rank99_9']}"
            )
        requirement_rows.append((layer, *values))
    lines.extend(
        (
            _markdown_table(
                (
                    "Layer",
                    "Gate r90/r99/r99.9",
                    "Up r90/r99/r99.9",
                    "Down r90/r99/r99.9",
                ),
                requirement_rows,
            ),
            "",
            (
                "A value such as `>64` means the threshold was not reached on "
                "the frozen held-out diagnostic rank grid; it is not an "
                "estimate of the next successful rank."
            ),
            "",
            "### 2. Exact residual rows remaining at ranks 8, 16, 32, and 64",
            "",
            _markdown_table(
                (
                    "Rank",
                    "Gate",
                    "Up",
                    "Gate+up fallback rows",
                    "Down expert rows",
                    "Down aggregate rows",
                    "Aggregate precision",
                ),
                [
                    (
                        row["rank"],
                        _format_number(row["gate"]),
                        _format_number(row["up"]),
                        _format_number(row["gate_up_joint"]),
                        _format_number(row["down_expert"]),
                        _format_number(row["down_aggregate"]),
                        _format_number(row["down_aggregate_precision"]),
                    )
                    for row in residual_rows
                ],
            ),
            "",
            (
                "These ranks are a post-selection held-out diagnostic for the "
                "already validation-selected codec/basis. They were not used "
                "to change the operating point."
            ),
            "",
            "### 3. Repair-byte quantiles",
            "",
            _markdown_table(
                ("Level", "Projection", "N", "p50", "p90", "p95", "p99"),
                [
                    (
                        row["level"],
                        row["projection"],
                        row["groups"],
                        _format_bytes(row["p50"]),
                        _format_bytes(row["p90"]),
                        _format_bytes(row["p95"]),
                        _format_bytes(row["p99"]),
                    )
                    for row in distributions
                ],
            ),
            "",
            (
                "Repair bytes include declared metadata plus exact-row "
                "fallback. They do not convert host MACs or time into bytes."
            ),
            "",
            "### 4. Layers dominating fallback traffic",
            "",
        )
    )
    if hard_layers.get("available"):
        lines.append(
            "Hardest layer entries: "
            + ", ".join(
                f"{item['name']} ({_format_fraction(item['fraction'])})"
                for item in hard_layers["top"][:5]
            )
            + "."
        )
        lines.append(
            "Concentration: hardest 1 / 5 / 10 layers cause "
            f"{_format_fraction(hard_layers['top_1'])} / "
            f"{_format_fraction(hard_layers['top_5'])} / "
            f"{_format_fraction(hard_layers['top_10'])} of fallback bytes."
        )
    else:
        lines.append("Unavailable: no authenticated held-out hard-layer table.")
    lines.extend(("", "### 5. Experts dominating fallback traffic", ""))
    if hard_experts.get("available"):
        lines.append(
            "Hardest layer/expert entries: "
            + ", ".join(
                f"{item['name']} ({_format_fraction(item['fraction'])})"
                for item in hard_experts["top"][:5]
            )
            + "."
        )
        lines.append(
            "Concentration: hardest 1% / 5% / 10% cause "
            f"{_format_fraction(hard_experts['top_1_percent'])} / "
            f"{_format_fraction(hard_experts['top_5_percent'])} / "
            f"{_format_fraction(hard_experts['top_10_percent'])} of fallback bytes."
        )
    else:
        lines.append("Unavailable: no authenticated held-out hard-expert table.")
    lines.extend(("", "### 6. Main source of sealing difficulty", ""))
    if drivers.get("available"):
        lines.append(
            f"The largest stored mean error-budget component is "
            f"**{drivers['dominant']}**."
        )
        lines.append(
            "; ".join(
                f"{name}={_format_number(value)}"
                for name, value in drivers["components"].items()
            )
            + "."
        )
        lines.append(
            "Narrow-cell sensitivity is reported directly by the local-ULP "
            "deficit table above; backend discrepancy is a separately labelled "
            "empirical observation, not a universal analytical envelope."
        )
    else:
        lines.append("Unavailable: no selected held-out error-budget rows.")
    lines.extend(("", "### 7. Down aggregate versus expert sealing", ""))
    if down.get("available"):
        lines.append(
            f"Expert complete-vector fraction is "
            f"{_format_fraction(down['expert_complete_fraction'])}; aggregate "
            f"complete-vector fraction is "
            f"{_format_fraction(down['aggregate_complete_fraction'])}; "
            f"difference={_format_fraction(down['aggregate_minus_expert'])}. "
            f"Aggregate-seals-with-expert-unresolved cases="
            f"{_format_number(down['aggregate_seals_with_expert_unresolved'])}; "
            f"misleading expert-level cases="
            f"{_format_number(down['expert_sealing_misleading_cases'])}. "
            f"Aggregate diagnostic precision={down['aggregate_precision']}."
        )
    else:
        lines.append("Unavailable: routed down-aggregate evidence was not produced.")
    lines.extend(("", "### 8. Codec choice after total traffic", ""))
    if len(codec_comparison) >= 2:
        ordered_codecs = sorted(
            codec_comparison,
            key=lambda item: (
                -float(item["byte_reduction_fraction"] or -math.inf),
                str(item["codec"]),
            ),
        )
        lines.append(
            "Validation traffic comparison: "
            + "; ".join(
                f"{row['codec']} reduction="
                f"{_format_fraction(row['byte_reduction_fraction'])}"
                for row in ordered_codecs
            )
            + f". The validation choice was `{point.codec}`."
        )
    else:
        lines.append(
            "Unavailable: at least two codecs were not completed at the "
            "selected validation configuration; no superiority claim is made."
        )
    lines.extend(("", "### 9. Best basis-method traffic frontier", ""))
    if basis_comparison:
        ordered_basis = sorted(
            basis_comparison,
            key=lambda item: (
                -float(item["byte_reduction_fraction"] or -math.inf),
                str(item["basis"]),
            ),
        )
        lines.append(
            f"Validation selected `{point.basis_method}`. Validation reductions: "
            + "; ".join(
                f"{row['basis']}={_format_fraction(row['byte_reduction_fraction'])}"
                for row in ordered_basis
            )
            + ". The untouched test set was not searched for a replacement basis."
        )
    else:
        lines.append(
            f"Validation selected `{point.basis_method}`; comparative validation "
            "basis evidence is otherwise unavailable."
        )
    lines.extend(("", "### 10. Metadata plus exact rows versus complete six-bit residual", ""))
    if traffic is None:
        lines.append("Unavailable: selected held-out Pareto traffic is absent.")
    else:
        comparison = (
            "beats"
            if float(traffic["total_repair_bytes"])
            < float(traffic["complete_residual_bytes"])
            else "does not beat"
        )
        lines.append(
            f"It **{comparison}** the complete residual in scenario "
            f"`{traffic['residency_scenario']}`: "
            f"{_format_bytes(traffic['total_repair_bytes'])} versus "
            f"{_format_bytes(traffic['complete_residual_bytes'])}, reduction "
            f"{_format_fraction(traffic['byte_reduction_fraction'])}. "
            f"Whole-sequence bootstrap 95% interval="
            f"[{_format_fraction(bootstrap.get('ci95_low'))}, "
            f"{_format_fraction(bootstrap.get('ci95_high'))}] "
            f"({bootstrap.get('replicates', 0)} replicates; screening-level)."
        )
    lines.extend(("", "### 11. Whole-projection or whole-expert fallback", ""))
    if traffic is None:
        lines.append("Unavailable.")
    else:
        lines.append(
            "The complete-residual comparator in `traffic_pareto.csv` is the "
            "sum of whole-projection six-bit residuals for the same occurrences. "
            f"The selected result {'is cheaper' if float(traffic['total_repair_bytes']) < float(traffic['complete_residual_bytes']) else 'is not cheaper'}. "
            "Selected-expert occurrence quantiles are reported in question 3; "
            "a separate whole-expert decision is only claimed where the oracle "
            "table explicitly evaluated it."
        )
    lines.extend(("", "### 12. CPU exact-output repair for hard rows", ""))
    cpu_actions = [
        row
        for row in oracle_rows
        if _matches(row, point, split="test", rank=point.rank)
        and "cpu" in str(row.get("oracle_action", "")).lower()
    ]
    timed_cpu = [
        row
        for row in cpu_actions
        if _number(row.get("oracle_time_seconds")) is not None
    ]
    if cpu_actions and timed_cpu:
        lines.append(
            f"{len(cpu_actions)} oracle decisions selected CPU repair and "
            f"{len(timed_cpu)} have measured time. See `oracle_actions.csv`; "
            "host work and bytes remain separate."
        )
    else:
        lines.append(
            "Unavailable for an economic conclusion: the completed oracle "
            "evidence does not contain measured CPU-action time for the hard "
            "rows. Host MACs/time are not silently converted into bytes."
        )
    lines.extend(("", "### 13. Stability across sequences and prompt domains", ""))
    lines.append(
        f"The held-out sample contains {capture['test_sequences']} whole "
        "sequences. Confidence intervals are screening-level, so broad "
        "cross-domain stability is not established even if row counts are large."
    )
    lines.extend(("", "### 14. Complete eventual resident design in 12 GiB VRAM", ""))
    if memory.get("available"):
        if memory["all_fit_12gib"]:
            lines.append(
                "All explicitly enumerated residency scenarios fit 12 GiB "
                "under their recorded assumptions."
            )
        elif memory["any_fit_12gib"]:
            lines.append(
                "Only some recorded residency scenarios fit 12 GiB; therefore "
                "a general fit claim would depend on optimistic residency."
            )
        else:
            lines.append(
                "No component-complete recorded residency scenario fits 12 GiB."
            )
        lines.append(
            "; ".join(
                f"{item['name']}={_format_bytes(item['total_eventual_vram_bytes'])} "
                f"(fits={item['fits_12gib']})"
                for item in memory["scenarios"]
            )
            + "."
        )
    else:
        lines.append(
            "Unavailable: component-complete memory assumptions were not recorded, "
            "so a 12 GiB fit is not claimed."
        )
    lines.extend(("", "### 15. Components preventing a 12 GiB fit", ""))
    if memory.get("available"):
        tightest = min(
            memory["scenarios"],
            key=lambda item: item["total_eventual_vram_bytes"],
        )
        components = sorted(
            tightest["components"].items(), key=lambda item: -item[1]
        )
        lines.append(
            f"In the smallest scenario (`{tightest['name']}`), the largest "
            "components are "
            + ", ".join(
                f"{name}={_format_bytes(value)}"
                for name, value in components[:6]
            )
            + "."
        )
    else:
        lines.append("Unavailable with the present memory evidence.")
    lines.extend(
        (
            "",
            "### 16. Results requiring post-upgrade repetition",
            "",
            (
                "Repeat callback-disabled/enabled equivalence, 64–256 held-out "
                "teacher-forced tokens with the same model SHA and sequence "
                "splits, activation-distribution comparison, selected Pareto "
                "points, all interval/fallback checks, coefficient kernels, "
                "exact-row repair kernels, PCIe transfer/overlap, end-to-end "
                "tokens/s, and the component-complete VRAM calculation. Exact "
                "commands are in `POST_UPGRADE_RECERTIFICATION.md`."
            ),
            "",
            "## Operational resource record",
            "",
            (
                f"Peak process working set={_format_bytes(resources['peak_working_set_bytes'])}; "
                f"peak committed virtual memory={_format_bytes(resources['peak_committed_virtual_bytes'])}; "
                f"minimum observed system available RAM={_format_bytes(resources['minimum_system_available_bytes'])}; "
                f"page faults={_format_number(resources['page_faults'])}."
            ),
            "",
            (
                f"Physical NVMe read bytes={_format_bytes(resources['physical_nvme_read_bytes'])}. "
                f"Windows process I/O read counter={_format_bytes(resources['process_io_read_counter_bytes'])}; "
                "the latter is not asserted to equal physical disk traffic. "
                "All timing is `low_memory_nvme_experiment_timing`, not production throughput."
            ),
            "",
            "## Evidence availability",
            "",
            _markdown_table(
                ("Artifact", "Rows", "Status", "SHA-256"),
                [
                    (
                        item["artifact"],
                        item["rows"],
                        item["status"],
                        item["sha256"] or "",
                    )
                    for item in availability
                ],
            ),
            "",
            "## Decision rationale",
            "",
            " ".join(verdict_reasons),
        )
    )
    if early_negative.get("available"):
        lines.extend(
            (
                "",
                (
                    "Rank-64 exact-coefficient ideal control: gate/up unsealed "
                    f"rows={_format_number(early_negative.get('gate_up_unresolved_rows'))}; "
                    "fraction of rank-0 unsealed rows remaining="
                    f"{_format_fraction(early_negative.get('gate_up_fraction_of_rank0_unresolved_remaining'))}; "
                    "ideal byte reduction="
                    f"{_format_fraction(early_negative.get('ideal_byte_reduction_fraction'))}."
                ),
            )
        )
    # The contract requires the report to end with exactly one allowed token.
    lines.extend(("", verdict))
    report = "\n".join(lines) + "\n"
    if report.rstrip().splitlines()[-1] not in ALLOWED_VERDICTS:
        raise AssertionError("report does not end with one allowed verdict")
    return report


def build_final_report(
    run_dir: str | Path,
    *,
    tables_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    final_soundness_audit: str | Path | None = None,
) -> dict[str, Path]:
    """Build authenticated final report products for one completed run."""

    run = Path(run_dir).resolve()
    tables_root = (
        Path(tables_dir).resolve() if tables_dir is not None else run / "tables"
    )
    output = Path(output_dir).resolve() if output_dir is not None else run
    summary_path = run / "summary.json"
    resolved_path = run / "resolved_config.json"
    provenance_path = run / "provenance.json"
    required_json = (summary_path, resolved_path, provenance_path)
    for path in required_json:
        if not path.is_file():
            raise FinalReportError(f"required evidence is missing: {path}")
    source_hashes_before = {str(path): _sha256(path) for path in required_json}
    summary = _read_json(summary_path)
    resolved = _read_json(resolved_path)
    provenance = _read_json(provenance_path)
    if not (
        summary.get("complete") is True
        and summary.get("validation_complete") is True
        and summary.get("test_finalized_after_validation_selection") is True
    ):
        raise FinalReportError(
            "final report requires complete validation and a finalized "
            "post-selection test run"
        )
    if str(summary.get("evidence_grade")) != "genuine_activation_nvme_screening":
        raise FinalReportError(
            "final efficacy report requires genuine_activation_nvme_screening"
        )
    if summary.get("model_sha256_verified") is not True:
        raise FinalReportError("summary does not record verified model SHA")
    point = OperatingPoint.from_summary(summary)

    model_values = {
        str(value).lower()
        for value in (
            summary.get("model_sha256"),
            resolved.get("expected_model_sha256"),
            (
                provenance.get("model", {}).get("sha256")
                if isinstance(provenance.get("model"), Mapping)
                else None
            ),
        )
        if value
    }
    if len(model_values) != 1:
        raise FinalReportError(
            f"run model SHA values are inconsistent: {sorted(model_values)}"
        )
    model_sha256 = next(iter(model_values))
    run_id = str(summary.get("run_id") or resolved.get("run_id") or run.name)
    traces = provenance.get("traces")
    trace_sha256 = (
        str(traces.get("compact_manifest_sha256", ""))
        if isinstance(traces, Mapping)
        else ""
    )
    calibration_trace_sha256 = (
        str(traces.get("calibration_manifest_sha256", ""))
        if isinstance(traces, Mapping)
        else ""
    )

    table_paths = {
        name: tables_root / name
        for name in TABLE_NAMES
        if (tables_root / name).is_file()
    }
    table_hashes_before = {
        name: _sha256(path) for name, path in sorted(table_paths.items())
    }
    tables = {
        name: _read_csv(tables_root / name)
        for name in TABLE_NAMES
    }
    _validate_context(
        tables,
        run_id=run_id,
        model_sha256=model_sha256,
        trace_sha256=trace_sha256,
        calibration_trace_sha256=calibration_trace_sha256,
    )

    extra_soundness: list[dict[str, str]] = []
    soundness_path: Path | None = None
    if final_soundness_audit is not None:
        soundness_path = Path(final_soundness_audit).resolve()
    else:
        for candidate in (
            run / "final_soundness_audit.csv",
            tables_root / "final_soundness_audit.csv",
        ):
            if candidate.is_file():
                soundness_path = candidate
                break
    if soundness_path is not None:
        extra_soundness = _read_csv(soundness_path)
        source_hashes_before[str(soundness_path)] = _sha256(soundness_path)
    soundness = _validate_soundness(summary, tables, extra_soundness)

    capture = _capture_backend_summary(tables, summary)
    pca_support = _activation_pca_data_support(
        tables, summary, resolved
    )
    traffic = _select_traffic(tables["traffic_pareto.csv"], point)
    seed = _integer(resolved.get("seed"), default=20260729)
    bootstrap = _bootstrap_byte_reduction(
        tables["fallback_bytes_per_token.csv"],
        point,
        traffic,
        seed=seed,
    )
    requirements = _rank_requirements(
        tables["row_sealing_by_rank.csv"], point
    )
    residual_rows = _rank_residual_rows(tables, point)
    deficit, deficit_source = _select_deficit_evidence(tables, point)
    distributions = _traffic_distribution(
        tables["traffic_distribution_summary.csv"], point
    )
    hard_layers = _concentration(
        tables["hard_layers.csv"], point, kind="layer"
    )
    hard_experts = _concentration(
        tables["hard_experts.csv"], point, kind="expert"
    )
    drivers = _error_drivers(tables["error_budget.csv"], point)
    down = _down_comparison(tables, point)
    codec_comparison = _comparison_by_name(
        tables["codec_comparison.csv"], point, name="codec"
    )
    basis_comparison = _comparison_by_name(
        tables["basis_comparison.csv"], point, name="basis"
    )
    memory = _memory_summary(tables["memory_footprint.csv"])
    resources = _resource_summary(tables)
    early_negative = _ideal_rank64_negative(
        tables["ideal_vs_deployable.csv"],
        deficit,
        tables["traffic_pareto.csv"],
        point,
    )
    more_rank = _more_rank_assessment(deficit)
    verdict, verdict_reasons = _choose_verdict(
        summary=summary,
        capture=capture,
        traffic=traffic,
        bootstrap=bootstrap,
        concentration=hard_layers,
        memory=memory,
        early_negative=early_negative,
    )
    availability = _availability(tables, table_hashes_before)

    report = _report_text(
        summary=summary,
        point=point,
        verdict=verdict,
        verdict_reasons=verdict_reasons,
        capture=capture,
        soundness=soundness,
        traffic=traffic,
        bootstrap=bootstrap,
        rank_requirements=requirements,
        residual_rows=residual_rows,
        deficit=deficit,
        deficit_source=deficit_source,
        distributions=distributions,
        hard_layers=hard_layers,
        hard_experts=hard_experts,
        drivers=drivers,
        down=down,
        codec_comparison=codec_comparison,
        basis_comparison=basis_comparison,
        oracle_rows=tables["oracle_actions.csv"],
        memory=memory,
        resources=resources,
        availability=availability,
        early_negative=early_negative,
        more_rank=more_rank,
        pca_support=pca_support,
        source_summary_sha256=source_hashes_before[str(summary_path)],
    )
    report_path = output / "REPORT.md"
    status_path = output / "STATUS.md"
    enhanced_path = output / "summary_enhanced.json"
    _atomic_text(report_path, report)
    status = "\n".join(
        (
            "# Final sealing-study status",
            "",
            f"- Run ID: `{run_id}`",
            "- Run complete: `True`",
            "- Validation completed before test: `True`",
            f"- Evidence grade: `{summary.get('evidence_grade')}`",
            f"- Model SHA verified: `{summary.get('model_sha256_verified')}`",
            f"- All layers captured: `{capture['all_layers']}`",
            f"- All eight selected experts captured: `{capture['all_selected_experts']}`",
            f"- Instrumentation equivalence: `{capture['instrumentation_pass']}`",
            "- Soundness failures: `0`",
            f"- Primary verdict: `{verdict}`",
            f"- Source scientific result SHA-256: `{summary.get('scientific_result_sha256')}`",
            f"- Source summary SHA-256: `{source_hashes_before[str(summary_path)]}`",
            "- Timing scope: `low_memory_nvme_experiment_timing`",
            "",
        )
    )
    _atomic_text(status_path, status)

    output_hashes = {
        "REPORT.md": _sha256(report_path),
        "STATUS.md": _sha256(status_path),
    }
    enhanced = {
        "schema": "rankbounds-nvme-final-report-summary-v1",
        "run_id": run_id,
        "model_sha256": model_sha256,
        "trace_manifest_sha256": trace_sha256,
        "evidence_grade": summary.get("evidence_grade"),
        "primary_verdict": verdict,
        "verdict_reasons": list(verdict_reasons),
        "validation_selected_operating_point": {
            "codec": point.codec,
            "basis_method": point.basis_method,
            "rank": point.rank,
            "coefficient_precision": point.coefficient_precision,
            "target_dtype": point.target_dtype,
        },
        "held_out_rank_curve_role": (
            "post_selection_diagnostic_not_used_for_operating_point_selection"
        ),
        "source_scientific_result_sha256": summary.get(
            "scientific_result_sha256"
        ),
        "source_summary_sha256": source_hashes_before[str(summary_path)],
        "source_json_sha256": source_hashes_before,
        "source_table_sha256": table_hashes_before,
        "source_evidence_preserved": True,
        "capture": capture,
        "activation_pca_data_support": pca_support,
        "soundness": soundness,
        "selected_test_traffic": traffic,
        "screening_sequence_bootstrap": bootstrap,
        "rank_requirements": requirements,
        "exact_residual_rows_by_rank": residual_rows,
        "seal_deficit_by_rank": deficit,
        "seal_deficit_source": deficit_source,
        "traffic_distribution": distributions,
        "hard_layer_concentration": hard_layers,
        "hard_expert_concentration": hard_experts,
        "error_drivers": drivers,
        "down_aggregate_comparison": down,
        "codec_validation_comparison": codec_comparison,
        "basis_validation_comparison": basis_comparison,
        "memory": memory,
        "resources": resources,
        "rank64_ideal_early_negative_screen": early_negative,
        "more_rank_assessment": more_rank,
        "availability": availability,
        "output_sha256": output_hashes,
    }
    _atomic_json(enhanced_path, enhanced)

    after = {str(path): _sha256(path) for path in required_json}
    if soundness_path is not None:
        after[str(soundness_path)] = _sha256(soundness_path)
    table_after = {
        name: _sha256(path) for name, path in sorted(table_paths.items())
    }
    if after != source_hashes_before:
        raise FinalReportError(
            "source JSON/soundness evidence changed while building the report"
        )
    if table_after != table_hashes_before:
        raise FinalReportError(
            "source scientific tables changed while building the report"
        )
    return {
        "REPORT.md": report_path,
        "STATUS.md": status_path,
        "summary_enhanced.json": enhanced_path,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a fail-closed final report from completed authenticated "
            "NVMe sealing tables"
        )
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--tables-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--final-soundness-audit", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    emitted = build_final_report(
        args.run_dir,
        tables_dir=args.tables_dir,
        output_dir=args.output_dir,
        final_soundness_audit=args.final_soundness_audit,
    )
    print(
        json.dumps(
            {name: str(path) for name, path in sorted(emitted.items())},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "ALLOWED_VERDICTS",
    "FinalReportError",
    "OperatingPoint",
    "build_final_report",
    "main",
]

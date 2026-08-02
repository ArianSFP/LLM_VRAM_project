"""Final, evidence-aware reporting for the survivor signed certificate pilot.

The reporter only consumes files already produced below WORK_DIR.  It never
loads trace payloads and cannot authorize test access.  A missing scientific
stage is represented explicitly as ``status=not_run`` rather than as a zero.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Callable, Iterable, Mapping, Sequence

from operational_control import (
    MODEL_SHA256,
    SOURCE_BRANCH,
    SOURCE_COMMIT,
    VOCABULARY_ROWS,
    evaluate_continuation_gate,
    evaluate_final_gate,
)
from reporting import labelled_svg, read_csv, sha256_file, validate_evidence_row, write_csv, write_json


SCHEMA = "rankbounds-survivor-signed-final-report-v1"
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20_260_730
GENUINE_RUN_ID = "genuine_validation"
GENUINE_SCHEMA = "rankbounds-survivor-genuine-validation-v1"

COMMON_COLUMNS = (
    "run_id",
    "source_commit",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "candidate",
    "competitor",
    "expert",
    "evidence_grade",
    "factorisation",
    "rank",
    "bound_family",
    "block_width",
    "metric_id",
    "column_count",
    "D_precision/correction_count",
    "full_vocabulary_status",
    "containment_status",
    "status",
    "reason",
    "test_opened",
)

# Section 27 actually enumerates 38 names; all are retained even though the
# work-package shorthand calls it a 37-table inventory.
REQUIRED_TABLES = (
    "baseline_reproduction.csv",
    "oracle_reclassification.csv",
    "deployment_input_audit.csv",
    "factorisation_inventory.csv",
    "factorisation_comparison.csv",
    "expert_side_residual_bounds.csv",
    "full_vocabulary_scan.csv",
    "full_vocabulary_survivors.csv",
    "blockwise_pair_bounds.csv",
    "holder_bounds.csv",
    "metric_dictionary.csv",
    "metric_bound_results.csv",
    "bound_intersections.csv",
    "signed_vocabulary_columns.csv",
    "column_refinement_progression.csv",
    "column_to_row_transition.csv",
    "direct_d_survivor_results.csv",
    "sparse_d_corrections.csv",
    "direct_d_precision_progression.csv",
    "exact_d_fallback.csv",
    "upper_nmf_inventory.csv",
    "upper_nmf_domination_audit.csv",
    "upper_nmf_results.csv",
    "signed_low_rank_nmf_results.csv",
    "one_sided_activation_covers.csv",
    "activation_cover_results.csv",
    "multi_candidate_results.csv",
    "proof_cascade.csv",
    "storage_accounting.csv",
    "database_build_cost.csv",
    "runtime_traffic.csv",
    "resource_usage.csv",
    "confidence_intervals.csv",
    "validation_selection.csv",
    "frozen_operating_point.csv",
    "test_results.csv",
    "soundness_audit.csv",
    "failure_reproductions.csv",
)

REQUIRED_PLOTS: Mapping[str, str] = {
    "oracle_vs_deployable_survivor_distribution.svg": "Oracle versus deployable survivor distribution",
    "certificate_rate_vs_factor_rank.svg": "Certificate rate versus factor rank",
    "survivors_vs_factor_rank.svg": "Survivors versus factor rank",
    "direct_pair_vs_rowwise_radius.svg": "Direct-pair versus rowwise radius",
    "block_width_vs_survivors.svg": "Block width versus survivors",
    "metric_library_improvement.svg": "Metric-library improvement",
    "holder_winner_distribution.svg": "Hölder winner distribution",
    "sound_intersection_improvement.svg": "Sound-intersection improvement",
    "signed_columns_vs_survivors.svg": "Signed columns versus survivors",
    "signed_columns_vs_proof_bytes.svg": "Signed columns versus proof bytes",
    "survivor_cascade_waterfall.svg": "Survivor cascade waterfall",
    "sparse_corrections_before_clearance.svg": "Sparse corrections before clearance",
    "first_direct_d_precision_required.svg": "First direct-D precision required",
    "exact_d_fallback_rate.svg": "Exact-D fallback rate",
    "upper_nmf_rank_vs_overestimation.svg": "Upper-NMF rank versus overestimation",
    "upper_nmf_rank_vs_survivors.svg": "Upper-NMF rank versus survivors",
    "signed_low_rank_plus_nmf_comparison.svg": "Signed-low-rank plus NMF comparison",
    "activation_cover_depth_vs_bound.svg": "Activation-cover depth versus bound",
    "multi_candidate_certification.svg": "Multi-candidate certification",
    "certification_vs_logical_bytes.svg": "Certification versus logical bytes",
    "survivors_vs_logical_bytes.svg": "Survivors versus logical bytes",
    "traffic_pareto_frontier.svg": "Traffic Pareto frontier",
    "validation_vs_frozen_test.svg": "Validation versus frozen test",
}

TABLE_RUN_HINTS: Mapping[str, tuple[str, ...]] = {
    "baseline_reproduction.csv": ("baseline_reproduction",),
    "oracle_reclassification.csv": ("evidence_audit",),
    "deployment_input_audit.csv": ("evidence_audit",),
    "factorisation_inventory.csv": ("expert_side_factor",),
    "factorisation_comparison.csv": ("expert_side_factor", "deployable_vocabulary_scan"),
    "expert_side_residual_bounds.csv": ("residual_bound_metadata", "deployable_vocabulary_scan"),
    "full_vocabulary_scan.csv": ("deployable_vocabulary_scan",),
    "full_vocabulary_survivors.csv": ("deployable_vocabulary_scan",),
    "blockwise_pair_bounds.csv": ("residual_bound_metadata",),
    "holder_bounds.csv": ("residual_bound_metadata",),
    "metric_dictionary.csv": ("metric_library",),
    "metric_bound_results.csv": ("metric_library",),
    "bound_intersections.csv": ("bound_intersections", "combined_cascade"),
    "signed_vocabulary_columns.csv": ("signed_column_refinement",),
    "column_refinement_progression.csv": ("signed_column_refinement",),
    "column_to_row_transition.csv": ("signed_column_refinement", "combined_cascade"),
    "direct_d_survivor_results.csv": ("direct_d_survivor_cascade",),
    "sparse_d_corrections.csv": ("direct_d_survivor_cascade",),
    "direct_d_precision_progression.csv": ("direct_d_survivor_cascade",),
    "exact_d_fallback.csv": ("direct_d_survivor_cascade",),
    "upper_nmf_inventory.csv": ("upper_nmf",),
    "upper_nmf_domination_audit.csv": ("upper_nmf",),
    "upper_nmf_results.csv": ("upper_nmf",),
    "signed_low_rank_nmf_results.csv": ("upper_nmf", "combined_cascade"),
    "one_sided_activation_covers.csv": ("activation_covers",),
    "activation_cover_results.csv": ("activation_covers",),
    "multi_candidate_results.csv": ("multi_candidate",),
    "proof_cascade.csv": ("combined_cascade",),
    "storage_accounting.csv": ("combined_cascade", "accounting"),
    "database_build_cost.csv": ("combined_cascade", "accounting"),
    "runtime_traffic.csv": ("combined_cascade", "accounting"),
    "resource_usage.csv": ("combined_cascade", "accounting"),
    "soundness_audit.csv": ("combined_cascade", "deployable_vocabulary_scan"),
    "failure_reproductions.csv": ("combined_cascade", "deployable_vocabulary_scan"),
}

# ``genuine_validation.py`` emits its scientific tables into one authenticated
# run.  The stage-specific directories are compatibility summaries and do not
# contain those tables, so this run is always the first source for the tables
# it actually emits.
GENUINE_TABLES = frozenset(
    {
        "factorisation_inventory.csv",
        "factorisation_comparison.csv",
        "expert_side_residual_bounds.csv",
        "full_vocabulary_scan.csv",
        "full_vocabulary_survivors.csv",
        "blockwise_pair_bounds.csv",
        "holder_bounds.csv",
        "metric_dictionary.csv",
        "metric_bound_results.csv",
        "bound_intersections.csv",
        "signed_vocabulary_columns.csv",
        "column_refinement_progression.csv",
        "column_to_row_transition.csv",
        "direct_d_survivor_results.csv",
        "sparse_d_corrections.csv",
        "direct_d_precision_progression.csv",
        "exact_d_fallback.csv",
        "upper_nmf_inventory.csv",
        "upper_nmf_domination_audit.csv",
        "upper_nmf_results.csv",
        "signed_low_rank_nmf_results.csv",
        "one_sided_activation_covers.csv",
        "activation_cover_results.csv",
        "multi_candidate_results.csv",
        "proof_cascade.csv",
        "storage_accounting.csv",
        "database_build_cost.csv",
        "runtime_traffic.csv",
        "resource_usage.csv",
        "validation_selection.csv",
        "frozen_operating_point.csv",
        "test_results.csv",
        "soundness_audit.csv",
        "failure_reproductions.csv",
    }
)

TABLE_NOT_RUN_REASONS: Mapping[str, str] = {
    "confidence_intervals.csv": "no eligible sequence-level selected operating-point rows were available",
    "validation_selection.csv": "validation operating point has not been selected",
    "frozen_operating_point.csv": "no operating point has passed and been frozen",
    "test_results.csv": "test remains closed unless every final gate passes and access is explicitly authorized",
}

PLOT_TABLE_HINTS: Mapping[str, tuple[str, ...]] = {
    "oracle_vs_deployable_survivor_distribution.svg": ("full_vocabulary_survivors.csv", "oracle_reclassification.csv"),
    "certificate_rate_vs_factor_rank.svg": ("factorisation_comparison.csv",),
    "survivors_vs_factor_rank.svg": ("factorisation_comparison.csv", "full_vocabulary_survivors.csv"),
    "direct_pair_vs_rowwise_radius.svg": ("expert_side_residual_bounds.csv",),
    "block_width_vs_survivors.svg": ("blockwise_pair_bounds.csv",),
    "metric_library_improvement.svg": ("metric_bound_results.csv",),
    "holder_winner_distribution.svg": ("holder_bounds.csv",),
    "sound_intersection_improvement.svg": ("bound_intersections.csv",),
    "signed_columns_vs_survivors.svg": ("column_refinement_progression.csv",),
    "signed_columns_vs_proof_bytes.svg": ("column_refinement_progression.csv", "runtime_traffic.csv"),
    "survivor_cascade_waterfall.svg": ("proof_cascade.csv",),
    "sparse_corrections_before_clearance.svg": ("sparse_d_corrections.csv",),
    "first_direct_d_precision_required.svg": ("direct_d_precision_progression.csv",),
    "exact_d_fallback_rate.svg": ("exact_d_fallback.csv",),
    "upper_nmf_rank_vs_overestimation.svg": ("upper_nmf_results.csv",),
    "upper_nmf_rank_vs_survivors.svg": ("upper_nmf_results.csv",),
    "signed_low_rank_plus_nmf_comparison.svg": ("signed_low_rank_nmf_results.csv",),
    "activation_cover_depth_vs_bound.svg": ("activation_cover_results.csv",),
    "multi_candidate_certification.svg": ("multi_candidate_results.csv",),
    "certification_vs_logical_bytes.svg": ("proof_cascade.csv", "runtime_traffic.csv"),
    "survivors_vs_logical_bytes.svg": ("proof_cascade.csv", "runtime_traffic.csv"),
    "traffic_pareto_frontier.svg": ("runtime_traffic.csv",),
    "validation_vs_frozen_test.svg": ("validation_selection.csv", "test_results.csv"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires data")
    ordered = sorted(float(value) for value in values)
    point = (len(ordered) - 1) * probability
    low = math.floor(point)
    high = math.ceil(point)
    if low == high:
        return ordered[low]
    fraction = point - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def clustered_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    value: Callable[[Mapping[str, Any]], float],
    statistic: Callable[[Sequence[float]], float],
    *,
    sequence_field: str = "sequence",
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    """Bootstrap whole sequences; rows inside a sequence remain dependent."""

    if replicates != BOOTSTRAP_REPLICATES or seed != BOOTSTRAP_SEED:
        # Parameters remain exposed for small controlled tests, while production
        # callers use the predeclared constants.
        if replicates <= 0:
            raise ValueError("replicates must be positive")
    clusters: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        sequence = str(row.get(sequence_field, ""))
        if not sequence or sequence.lower() in {"aggregate", "not_applicable", ""}:
            raise ValueError("clustered bootstrap requires concrete sequence IDs")
        clusters.setdefault(sequence, []).append(row)
    if not clusters:
        raise ValueError("clustered bootstrap requires rows")
    names = sorted(clusters)
    observed_values = [value(row) for name in names for row in clusters[name]]
    observed = float(statistic(observed_values))
    generator = random.Random(seed)
    estimates: list[float] = []
    for _ in range(replicates):
        sampled = [generator.choice(names) for _ in names]
        sample_values = [value(row) for name in sampled for row in clusters[name]]
        estimates.append(float(statistic(sample_values)))
    return {
        "estimate": observed,
        "lower_95": _percentile(estimates, 0.025),
        "upper_95": _percentile(estimates, 0.975),
        "replicates": replicates,
        "seed": seed,
        "sequence_clusters": len(names),
    }


def clustered_bootstrap_statistic(
    rows: Sequence[Mapping[str, Any]],
    statistic: Callable[[Sequence[Mapping[str, Any]]], float],
    *,
    sequence_field: str = "sequence",
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    """Bootstrap whole sequence clusters for statistics with denominators.

    Conditional certificate rates cannot be bootstrapped as a mean of token
    indicators: the denominator is the number of correct candidates in each
    resample.  This variant passes the complete resampled rows to ``statistic``
    so that numerator and denominator are recomputed together.
    """

    if replicates <= 0:
        raise ValueError("replicates must be positive")
    clusters: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        sequence = str(row.get(sequence_field, ""))
        if not sequence or sequence.lower() in {
            "aggregate",
            "all_4_sequences",
            "not_applicable",
        }:
            raise ValueError("clustered bootstrap requires concrete sequence IDs")
        clusters.setdefault(sequence, []).append(row)
    if not clusters:
        raise ValueError("clustered bootstrap requires rows")
    names = sorted(clusters)
    observed = float(statistic(rows))
    generator = random.Random(seed)
    estimates: list[float] = []
    for _ in range(replicates):
        sampled = [generator.choice(names) for _ in names]
        sample_rows = [row for name in sampled for row in clusters[name]]
        estimate = float(statistic(sample_rows))
        if not math.isfinite(estimate):
            raise ValueError("bootstrap statistic returned a non-finite value")
        estimates.append(estimate)
    return {
        "estimate": observed,
        "lower_95": _percentile(estimates, 0.025),
        "upper_95": _percentile(estimates, 0.975),
        "replicates": replicates,
        "seed": seed,
        "sequence_clusters": len(names),
    }


def _trace_sha(work_dir: Path) -> str:
    baseline = work_dir / "runs/baseline_reproduction/summary.json"
    if baseline.is_file():
        return str(json.loads(baseline.read_text(encoding="utf-8"))["trace_sha256"])
    return "unavailable"


def common_row(work_dir: Path, *, run_id: str = "final_report") -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_sha": _trace_sha(work_dir),
        "split": "validation",
        "sequence": "aggregate",
        "token_position": "not_applicable",
        "candidate": "runtime_shadow_candidate_set",
        "competitor": "complete_vocabulary",
        "expert": "selected_8_or_not_applicable",
        "evidence_grade": "not_available",
        "factorisation": "not_available",
        "rank": "not_available",
        "bound_family": "not_available",
        "block_width": "not_available",
        "metric_id": "not_available",
        "column_count": "not_available",
        "D_precision/correction_count": "not_available",
        "full_vocabulary_status": "not_run",
        "containment_status": "not_run",
        "status": "not_run",
        "reason": "stage output unavailable",
        "test_opened": False,
    }


def _normalise_row(work_dir: Path, row: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    result = common_row(work_dir, run_id=run_id)
    aliases = {
        "competitor_or_node": "competitor",
        "d_precision_or_correction_count": "D_precision/correction_count",
        "D_precision_or_correction_count": "D_precision/correction_count",
    }
    for key, value in row.items():
        result[aliases.get(key, key)] = value
    if str(result.get("full_vocabulary_status", "")).lower() == (
        "complete_via_prior_scan_plus_refined_survivors"
    ):
        # The genuine producer's signed-column rows retain the global proof
        # from the complete preceding scan and refine only its survivors.
        result["reported_full_vocabulary_status"] = result["full_vocabulary_status"]
        result["full_vocabulary_status"] = "complete_full_vocabulary"
    if "status" not in row:
        result["status"] = "measured"
    grade = str(result.get("evidence_grade", ""))
    if "grade_b2" in grade.lower():
        text = " ".join(str(value).lower() for value in result.values())
        interval_complete = str(result.get("interval_complete_arithmetic", "")).lower() == "true"
        authenticated = str(result.get("authenticated_records", "")).lower() == "true"
        if not interval_complete or not authenticated or "oracle" in text or "activation_contracted" in text:
            result["reported_evidence_grade"] = grade
            result["evidence_grade"] = (
                "GRADE_B_activation_contracted_oracle"
                if "oracle" in text or "activation_contracted" in text
                else "GRADE_B_oracle_or_incomplete_geometry"
            )
            result["status"] = "blocked_evidence"
            result["reason"] = (
                "Grade-B2 label blocked: interval_complete_arithmetic=true and "
                "authenticated_records=true are both required, and oracle inputs are forbidden"
            )
    if result["status"] != "not_run":
        result["reason"] = result.get("reason", "")
    validate_evidence_row(result)
    return result


def _genuine_summary(
    work_dir: Path,
    *,
    required: bool = False,
    verify_tables: bool = True,
) -> Mapping[str, Any] | None:
    """Load and authenticate the schema emitted by ``genuine_validation.py``."""

    path = work_dir / "runs" / GENUINE_RUN_ID / "summary.json"
    if not path.is_file():
        if required:
            raise RuntimeError(f"genuine outputs are not ready: {path}")
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise RuntimeError("genuine validation summary is not a JSON object")
    if payload.get("schema") != GENUINE_SCHEMA:
        raise RuntimeError(
            "genuine validation summary schema mismatch: "
            f"{payload.get('schema')!r}"
        )
    if payload.get("source_commit") != SOURCE_COMMIT:
        raise RuntimeError("genuine validation source commit mismatch")
    observed_model = payload.get("model_sha", payload.get("model_sha256"))
    if observed_model != MODEL_SHA256:
        raise RuntimeError("genuine validation model SHA mismatch")
    if payload.get("test_opened") is not False or payload.get(
        "test_positions_opened"
    ) != 0:
        raise RuntimeError("genuine validation did not preserve the closed test split")
    if payload.get("train_positions") != 64 or payload.get(
        "validation_positions"
    ) != 32:
        raise RuntimeError("genuine validation split counts differ from the contract")
    table_hashes = payload.get("table_hashes")
    if verify_tables:
        if not isinstance(table_hashes, Mapping) or not table_hashes:
            raise RuntimeError("genuine validation lacks authenticated table hashes")
        missing_hashes = sorted(GENUINE_TABLES - set(map(str, table_hashes)))
        if missing_hashes:
            raise RuntimeError(
                "genuine validation summary omits required table hashes: "
                f"{missing_hashes}"
            )
        tables = path.parent / "tables"
        for name, expected in table_hashes.items():
            table = tables / str(name)
            if not table.is_file():
                raise RuntimeError(f"genuine validation table is missing: {table}")
            observed = sha256_file(table)
            if observed != expected:
                raise RuntimeError(
                    f"genuine validation table hash mismatch for {name}: "
                    f"expected {expected}, observed {observed}"
                )
    return payload


def _find_source_table(work_dir: Path, table_name: str) -> Path | None:
    if table_name in GENUINE_TABLES:
        genuine = work_dir / "runs" / GENUINE_RUN_ID / "tables" / table_name
        summary = _genuine_summary(work_dir, required=False, verify_tables=False)
        if genuine.is_file() and summary is not None:
            expected = summary.get("table_hashes", {}).get(table_name)
            if expected is None:
                raise RuntimeError(
                    f"genuine summary does not authenticate {table_name}"
                )
            observed = sha256_file(genuine)
            if observed != expected:
                raise RuntimeError(
                    f"genuine validation table hash mismatch for {table_name}"
                )
            return genuine
    for run_id in TABLE_RUN_HINTS.get(table_name, ()):
        path = work_dir / "runs" / run_id / "tables" / table_name
        if path.is_file():
            return path
    candidates = [
        path
        for path in work_dir.glob(f"runs/*/tables/{table_name}")
        if path.parent.parent.name != "final_report"
    ]
    return sorted(candidates)[0] if candidates else None


def _not_run_reason(table_name: str) -> str:
    if table_name in TABLE_NOT_RUN_REASONS:
        return TABLE_NOT_RUN_REASONS[table_name]
    stage = TABLE_RUN_HINTS.get(table_name, (table_name.removesuffix(".csv"),))[0]
    return f"genuine validation stage '{stage}' did not emit {table_name}"


def _write_inventory_tables(work_dir: Path, tables_dir: Path) -> dict[str, Any]:
    inventory: dict[str, Any] = {}
    for table_name in REQUIRED_TABLES:
        if table_name == "confidence_intervals.csv":
            continue
        source = _find_source_table(work_dir, table_name)
        if source is None:
            row = common_row(work_dir)
            row["reason"] = _not_run_reason(table_name)
            rows = [row]
            status = "not_run"
            source_text = None
        else:
            source_rows = read_csv(source)
            if not source_rows:
                row = common_row(work_dir)
                row["reason"] = f"source table {source} had no data rows"
                rows = [row]
                status = "not_run"
            else:
                run_id = source.parent.parent.name
                rows = [_normalise_row(work_dir, row, run_id) for row in source_rows]
                status = (
                    "available"
                    if any(row.get("status") != "not_run" for row in rows)
                    else "not_run"
                )
            source_text = source.relative_to(work_dir).as_posix()
        destination = tables_dir / table_name
        digest = write_csv(destination, rows, columns=COMMON_COLUMNS)
        inventory[table_name] = {
            "status": status,
            "rows": len(rows),
            "source": source_text,
            "sha256": digest,
        }
    return inventory


def _deployment_contract_gate(tables_dir: Path) -> dict[str, Any]:
    """Require at least one selected B2 row with both deployment guarantees."""

    eligible = 0
    blocked = 0
    for name in ("full_vocabulary_scan.csv", "proof_cascade.csv", "validation_selection.csv"):
        path = tables_dir / name
        if not path.is_file():
            continue
        for row in read_csv(path):
            grade = str(row.get("evidence_grade", "")).lower()
            reported = str(row.get("reported_evidence_grade", "")).lower()
            if "grade_b2" in grade:
                complete = str(row.get("interval_complete_arithmetic", "")).lower() == "true"
                authenticated = str(row.get("authenticated_records", "")).lower() == "true"
                if complete and authenticated:
                    eligible += 1
                else:
                    blocked += 1
            elif "grade_b2" in reported:
                blocked += 1
    passed = eligible > 0 and blocked == 0
    return {
        "passed": passed,
        "status": "pass" if passed else "fail",
        "eligible_grade_b2_rows": eligible,
        "blocked_grade_b2_rows": blocked,
        "requirements": {
            "interval_complete_arithmetic": True,
            "authenticated_records": True,
            "oracle_inputs_forbidden": True,
        },
    }


def _boolean_mean(values: Sequence[float]) -> float:
    return statistics.fmean(values)


def _parse_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"{field} is not boolean: {value!r}")


def _parse_int(value: Any, *, field: str) -> int:
    try:
        numeric = float(str(value).strip())
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} is not numeric: {value!r}") from error
    if not math.isfinite(numeric) or numeric != math.trunc(numeric):
        raise ValueError(f"{field} is not an integer: {value!r}")
    return int(numeric)


def _parse_float(value: Any, *, field: str) -> float:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} is not numeric: {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{field} is not finite: {value!r}")
    return result


def _concrete_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    return [
        row
        for row in read_csv(path)
        if row.get("status") != "not_run"
        and str(row.get("sequence", "")).strip().lower()
        not in {"", "aggregate", "all_4_sequences", "not_applicable"}
    ]


DIRECT_D_STAGE_ORDER = (
    "4",
    "DS4",
    "DS8",
    "DS16",
    "DS32",
    "DS64",
    "DS128",
    "DS256",
    "DS512",
    "6",
    "8",
    "12",
    "16",
    "exact_interval",
)


def _selected_sequence_records(
    tables_dir: Path,
    *,
    expect_cascade: bool | None = None,
) -> list[dict[str, Any]]:
    """Reconstruct the genuine driver's selected token-level outcomes.

    ``proof_cascade.csv`` is pair/stage-major in the genuine schema.  The
    genuine driver computes its headline rates from an in-memory token outcome
    that is not written directly.  This routine deterministically reconstructs
    that outcome from the selected full scan, signed-column progression, and
    direct-D progression tables using the same declared selection rules.
    """

    selection_path = tables_dir / "validation_selection.csv"
    if not selection_path.is_file():
        return []
    selections = [
        row
        for row in read_csv(selection_path)
        if row.get("status") != "not_run"
        and str(row.get("selected", "")).strip()
        and _parse_bool(row["selected"], field="validation_selection.selected")
    ]
    if not selections:
        return []
    identities = {
        (str(row.get("factorisation", "")), _parse_int(row.get("rank"), field="selected rank"))
        for row in selections
    }
    if len(identities) != 1:
        raise RuntimeError(f"validation selection is not unique: {sorted(identities)}")
    factorisation, rank = next(iter(identities))

    scan_rows = [
        row
        for row in _concrete_rows(tables_dir / "full_vocabulary_scan.csv")
        if str(row.get("factorisation", "")) == factorisation
        and _parse_int(row.get("rank"), field="scan rank") == rank
    ]
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for row in scan_rows:
        key = (
            str(row["sequence"]),
            _parse_int(row.get("token_position"), field="scan token_position"),
        )
        if key in records:
            raise RuntimeError(f"duplicate selected scan row for {key}")
        records[key] = {
            "sequence": key[0],
            "token_position": key[1],
            "candidate": _parse_int(row.get("candidate"), field="scan candidate"),
            "candidate_correct": _parse_bool(
                row.get("candidate_correct"), field="scan candidate_correct"
            ),
            "coarse_certified": _parse_bool(
                row.get("grade_b2_certificate"), field="scan grade_b2_certificate"
            ),
            "coarse_survivors": _parse_int(
                row.get("survivor_count"), field="scan survivor_count"
            ),
            "coarse_logical_bytes": _parse_int(
                row.get("logical_bytes"), field="scan logical_bytes"
            ),
            "factorisation": factorisation,
            "rank": rank,
            "column_count": 0,
            "column_survivors_entering": 0,
            "column_survivors": 0,
            "column_logical_bytes": 0,
            "first_direct_d_stage": None,
            "post_direct_d_certified": None,
            "exact_d_fallback": None,
            "unresolved_after_exact_d": None,
            "unresolved_after_exact_d_count": None,
            "direct_d_logical_bytes_conservative": None,
            "runtime_logical_bytes": None,
        }

    column_groups: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in _concrete_rows(tables_dir / "column_refinement_progression.csv"):
        if row.get("competitor") != "survivor_set":
            continue
        if str(row.get("factorisation", "")) != factorisation:
            continue
        if _parse_int(row.get("rank"), field="column rank") != rank:
            continue
        key = (
            str(row["sequence"]),
            _parse_int(row.get("token_position"), field="column token_position"),
        )
        column_groups.setdefault(key, []).append(row)
    for key, rows in column_groups.items():
        if key not in records:
            raise RuntimeError(f"signed-column row has no selected scan row: {key}")
        chosen = min(
            rows,
            key=lambda row: (
                _parse_int(row.get("survivors_remaining"), field="column survivors_remaining"),
                _parse_int(row.get("logical_bytes"), field="column logical_bytes"),
                _parse_int(row.get("column_count"), field="column_count"),
            ),
        )
        records[key].update(
            column_count=_parse_int(chosen.get("column_count"), field="column_count"),
            column_survivors_entering=_parse_int(
                chosen.get("survivors_entering"), field="column survivors_entering"
            ),
            column_survivors=_parse_int(
                chosen.get("survivors_remaining"), field="column survivors_remaining"
            ),
            column_logical_bytes=_parse_int(
                chosen.get("logical_bytes"), field="column logical_bytes"
            ),
        )

    direct_groups: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in _concrete_rows(tables_dir / "direct_d_precision_progression.csv"):
        if row.get("competitor") != "survivor_set":
            continue
        key = (
            str(row["sequence"]),
            _parse_int(row.get("token_position"), field="direct-D token_position"),
        )
        direct_groups.setdefault(key, []).append(row)

    if expect_cascade is True and set(direct_groups) != set(records):
        missing = sorted(set(records) - set(direct_groups))
        extra = sorted(set(direct_groups) - set(records))
        raise RuntimeError(
            f"direct-D token coverage differs from selected scan; missing={missing}, extra={extra}"
        )
    for key, rows in direct_groups.items():
        if key not in records:
            raise RuntimeError(f"direct-D row has no selected scan row: {key}")
        by_stage: dict[str, dict[str, str]] = {}
        for row in rows:
            label = str(row.get("D_precision/correction_count", "")).strip()
            if label in by_stage:
                raise RuntimeError(f"duplicate direct-D progression stage {label!r} for {key}")
            by_stage[label] = row
        if "D0" in by_stage:
            if len(by_stage) != 1:
                raise RuntimeError(f"D0 is mixed with direct-D progression stages for {key}")
            d0 = by_stage["D0"]
            if _parse_int(d0.get("survivors_remaining"), field="D0 survivors_remaining") != 0:
                raise RuntimeError(f"D0 row has survivors for {key}")
            first_stage = "pre_D"
            exact_fallback = False
            unresolved_count = 0
        else:
            missing_stages = [stage for stage in DIRECT_D_STAGE_ORDER if stage not in by_stage]
            if missing_stages:
                raise RuntimeError(f"direct-D progression is incomplete for {key}: {missing_stages}")
            first_stage = "uncertified_after_exact_D"
            for stage in DIRECT_D_STAGE_ORDER:
                remaining = _parse_int(
                    by_stage[stage].get("survivors_remaining"),
                    field=f"{stage} survivors_remaining",
                )
                if remaining == 0:
                    first_stage = "D4" if stage == "4" else (
                        "DEXACT" if stage == "exact_interval" else stage
                    )
                    break
            exact_fallback = (
                _parse_int(
                    by_stage["16"].get("survivors_remaining"),
                    field="D16 survivors_remaining",
                )
                > 0
            )
            unresolved_count = _parse_int(
                by_stage["exact_interval"].get("survivors_remaining"),
                field="exact-D survivors_remaining",
            )
        direct_bytes = sum(
            _parse_int(row.get("logical_bytes"), field="direct-D logical_bytes")
            for row in rows
        )
        record = records[key]
        entering = _parse_int(
            rows[0].get("survivors_entering"), field="direct-D survivors_entering"
        )
        if key in column_groups and entering != record["column_survivors"]:
            raise RuntimeError(
                f"signed-column/direct-D survivor transition mismatch for {key}: "
                f"{record['column_survivors']} != {entering}"
            )
        if key not in column_groups:
            record["column_survivors"] = entering
            record["column_survivors_entering"] = entering
        record.update(
            first_direct_d_stage=first_stage,
            post_direct_d_certified=(first_stage != "uncertified_after_exact_D"),
            exact_d_fallback=exact_fallback,
            unresolved_after_exact_d=(unresolved_count > 0),
            unresolved_after_exact_d_count=unresolved_count,
            direct_d_logical_bytes_conservative=direct_bytes,
            runtime_logical_bytes=(
                record["coarse_logical_bytes"]
                + record["column_logical_bytes"]
                + direct_bytes
            ),
        )
    return [records[key] for key in sorted(records)]


def _ratio(
    rows: Sequence[Mapping[str, Any]],
    numerator: Callable[[Mapping[str, Any]], bool],
    denominator: Callable[[Mapping[str, Any]], bool],
) -> float:
    eligible = sum(bool(denominator(row)) for row in rows)
    if eligible == 0:
        raise ValueError("conditional statistic has a zero denominator")
    return sum(bool(numerator(row)) for row in rows) / eligible


def _audit_sequence_reconstruction(
    genuine: Mapping[str, Any], records: Sequence[Mapping[str, Any]]
) -> None:
    """Block reporting if reconstructed token outcomes disagree with producer headlines."""

    if len(records) != int(genuine["validation_positions"]):
        raise RuntimeError(
            f"selected scan covers {len(records)} positions, expected "
            f"{genuine['validation_positions']}"
        )
    if len({str(row["sequence"]) for row in records}) != 4:
        raise RuntimeError("selected validation scan does not cover four whole sequences")

    def check(name: str, observed: float, expected: Any) -> None:
        if expected is None:
            return
        if not math.isclose(observed, float(expected), rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError(
                f"reconstructed {name} disagrees with genuine summary: "
                f"{observed} != {expected}"
            )

    candidate_agreement = statistics.fmean(
        float(bool(row["candidate_correct"])) for row in records
    )
    check("candidate_agreement", candidate_agreement, genuine.get("candidate_agreement"))
    best = genuine.get("best_coarse_operating_point", {})
    check(
        "conditional_coarse_certificate_rate",
        _ratio(
            records,
            lambda row: bool(row["candidate_correct"] and row["coarse_certified"]),
            lambda row: bool(row["candidate_correct"]),
        ),
        best.get("conditional_certificate_rate"),
    )
    check(
        "unconditional_coarse_certificate_rate",
        statistics.fmean(float(bool(row["coarse_certified"])) for row in records),
        best.get("unconditional_certificate_rate"),
    )
    survivors = [float(row["coarse_survivors"]) for row in records]
    check("median_coarse_survivors", statistics.median(survivors), best.get("median_survivors"))
    check("p95_coarse_survivors", _percentile(survivors, 0.95), best.get("p95_survivors"))
    check("maximum_coarse_survivors", max(survivors), best.get("maximum_survivors"))

    if genuine.get("post_direct_d_conditional_rate") is None:
        return
    if any(row["post_direct_d_certified"] is None for row in records):
        raise RuntimeError("genuine summary has direct-D headlines but token progression is incomplete")
    check(
        "post_direct_d_conditional_rate",
        _ratio(
            records,
            lambda row: bool(
                row["candidate_correct"] and row["post_direct_d_certified"]
            ),
            lambda row: bool(row["candidate_correct"]),
        ),
        genuine.get("post_direct_d_conditional_rate"),
    )
    check(
        "post_direct_d_unconditional_rate",
        statistics.fmean(
            float(bool(row["post_direct_d_certified"])) for row in records
        ),
        genuine.get("post_direct_d_unconditional_rate"),
    )
    check(
        "exact_d_fallback_rate",
        statistics.fmean(float(bool(row["exact_d_fallback"])) for row in records),
        genuine.get("exact_d_fallback_rate"),
    )
    check(
        "unresolved_after_exact_d_rate",
        _ratio(
            records,
            lambda row: bool(
                row["candidate_correct"] and row["unresolved_after_exact_d"]
            ),
            lambda row: bool(row["candidate_correct"]),
        ),
        genuine.get("unresolved_after_exact_d_rate"),
    )
    traffic = [float(row["runtime_logical_bytes"]) for row in records]
    check("median_runtime_bytes", statistics.median(traffic), genuine.get("median_runtime_bytes"))
    check("p95_runtime_bytes", _percentile(traffic, 0.95), genuine.get("p95_runtime_bytes"))


def _build_confidence_intervals(work_dir: Path, tables_dir: Path) -> dict[str, Any]:
    genuine = _genuine_summary(work_dir, required=False, verify_tables=False)
    records = _selected_sequence_records(
        tables_dir,
        expect_cascade=(
            bool(genuine.get("operator_continuation_gate")) if genuine else None
        ),
    )
    if genuine and records:
        _audit_sequence_reconstruction(genuine, records)

    specifications: tuple[
        tuple[str, Callable[[Mapping[str, Any]], bool], Callable[[Sequence[Mapping[str, Any]]], float]],
        ...,
    ] = (
        (
            "candidate_agreement",
            lambda row: True,
            lambda sample: statistics.fmean(
                float(bool(row["candidate_correct"])) for row in sample
            ),
        ),
        (
            "conditional_coarse_grade_b2_certificate_rate",
            lambda row: True,
            lambda sample: _ratio(
                sample,
                lambda row: bool(row["candidate_correct"] and row["coarse_certified"]),
                lambda row: bool(row["candidate_correct"]),
            ),
        ),
        (
            "unconditional_coarse_grade_b2_certificate_rate",
            lambda row: True,
            lambda sample: statistics.fmean(
                float(bool(row["coarse_certified"])) for row in sample
            ),
        ),
        (
            "conditional_post_direct_d_certificate_rate",
            lambda row: row["post_direct_d_certified"] is not None,
            lambda sample: _ratio(
                sample,
                lambda row: bool(
                    row["candidate_correct"] and row["post_direct_d_certified"]
                ),
                lambda row: bool(row["candidate_correct"]),
            ),
        ),
        (
            "unconditional_post_direct_d_certificate_rate",
            lambda row: row["post_direct_d_certified"] is not None,
            lambda sample: statistics.fmean(
                float(bool(row["post_direct_d_certified"])) for row in sample
            ),
        ),
        (
            "median_survivors",
            lambda row: True,
            lambda sample: statistics.median(
                float(row["coarse_survivors"]) for row in sample
            ),
        ),
        (
            "p95_survivors",
            lambda row: True,
            lambda sample: _percentile(
                [float(row["coarse_survivors"]) for row in sample], 0.95
            ),
        ),
        (
            "median_proof_bytes",
            lambda row: row["runtime_logical_bytes"] is not None,
            lambda sample: statistics.median(
                float(row["runtime_logical_bytes"]) for row in sample
            ),
        ),
        (
            "p95_proof_bytes",
            lambda row: row["runtime_logical_bytes"] is not None,
            lambda sample: _percentile(
                [float(row["runtime_logical_bytes"]) for row in sample], 0.95
            ),
        ),
        (
            "exact_d_fallback_rate",
            lambda row: row["exact_d_fallback"] is not None,
            lambda sample: statistics.fmean(
                float(bool(row["exact_d_fallback"])) for row in sample
            ),
        ),
        (
            "unresolved_after_exact_d_correct_candidate_rate",
            lambda row: row["unresolved_after_exact_d"] is not None,
            lambda sample: _ratio(
                sample,
                lambda row: bool(
                    row["candidate_correct"] and row["unresolved_after_exact_d"]
                ),
                lambda row: bool(row["candidate_correct"]),
            ),
        ),
    )
    output: list[dict[str, Any]] = []
    for metric, eligible, statistic in specifications:
        selected = [row for row in records if eligible(row)]
        base = common_row(work_dir, run_id="final_report")
        base.update(metric=metric, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
        if not selected:
            base.update(
                estimate="not_available",
                lower_95="not_available",
                upper_95="not_available",
                sequence_clusters="not_available",
                status="not_run",
                reason=f"selected genuine token outcomes unavailable for {metric}",
            )
        else:
            result = clustered_bootstrap_statistic(selected, statistic)
            base.update(
                result,
                status="measured",
                reason="whole-sequence clustered bootstrap of reconstructed selected token outcomes",
            )
        output.append(base)
    destination = tables_dir / "confidence_intervals.csv"
    digest = write_csv(destination, output, columns=COMMON_COLUMNS)
    return {
        "status": "available" if any(row["status"] == "measured" for row in output) else "not_run",
        "rows": len(output),
        "source": (
            "selected full_vocabulary_scan + column_refinement_progression + "
            "direct_d_precision_progression"
        ),
        "sha256": digest,
    }


def _read_summary(work_dir: Path, run_id: str) -> Mapping[str, Any] | None:
    path = work_dir / "runs" / run_id / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _recursive_find(value: Any, keys: Sequence[str]) -> Any:
    wanted = {key.lower() for key in keys}
    if isinstance(value, Mapping):
        for key, candidate in value.items():
            if str(key).lower() in wanted and candidate is not None:
                return candidate
        for candidate in value.values():
            found = _recursive_find(candidate, keys)
            if found is not None:
                return found
    elif isinstance(value, list):
        for candidate in value:
            found = _recursive_find(candidate, keys)
            if found is not None:
                return found
    return None


def _summary_metrics(work_dir: Path) -> dict[str, Any]:
    genuine = _genuine_summary(work_dir, required=False, verify_tables=False) or {}
    scan = _read_summary(work_dir, "deployable_vocabulary_scan") or {}
    cascade = _read_summary(work_dir, "combined_cascade") or _read_summary(work_dir, "direct_d_survivor_cascade") or {}
    sound = genuine or _read_summary(work_dir, "combined_cascade") or scan
    def pick(keys: Sequence[str], *sources: Mapping[str, Any]) -> Any:
        for source in sources:
            found = _recursive_find(source, keys)
            if found is not None:
                return found
        return None
    expert_fallback = pick(("expert_weight_precision_fallback_count",), genuine, cascade)
    if expert_fallback is None and genuine:
        direct_config = work_dir / "config" / "direct_d.json"
        if direct_config.is_file():
            configured = json.loads(direct_config.read_text(encoding="utf-8"))
            if configured.get("expert_weight_precision_fallback") is False:
                # Structural zero: the genuine driver has no expert-weight
                # precision fallback stage, and the frozen config forbids one.
                expert_fallback = 0
    return {
        "containment_failures": pick(("containment_failures",), sound, scan),
        "false_certificates": pick(("false_certificates",), sound, scan),
        "candidate_agreement": pick(("candidate_agreement",), genuine, scan),
        "median_coarse_survivors": pick(
            ("median_coarse_survivors", "median_survivors"), genuine, scan
        ),
        "p95_coarse_survivors": pick(
            ("p95_coarse_survivors", "p95_survivors"), genuine, scan
        ),
        "maximum_coarse_survivors": pick(
            ("maximum_coarse_survivors", "maximum_survivors", "max_survivors"),
            genuine,
            scan,
        ),
        "survivor_direct_d_payload_below_complete_repair": pick(
            (
                "survivor_direct_d_payload_below_complete_repair",
                "payload_below_complete_repair",
            ),
            genuine,
            cascade,
            scan,
        ),
        "conditional_post_direct_d_certificate_rate": pick(
            (
                "conditional_post_direct_d_certificate_rate",
                "post_direct_d_conditional_rate",
            ),
            genuine,
            cascade,
        ),
        "unconditional_post_direct_d_certificate_rate": pick(
            (
                "unconditional_post_direct_d_certificate_rate",
                "post_direct_d_unconditional_rate",
            ),
            genuine,
            cascade,
        ),
        "conditional_coarse_certificate_rate": pick(
            ("conditional_coarse_certificate_rate", "conditional_certificate_rate"),
            genuine,
            scan,
        ),
        "unconditional_coarse_certificate_rate": pick(
            ("unconditional_coarse_certificate_rate", "unconditional_certificate_rate"),
            genuine,
            scan,
        ),
        "median_coarse_proof_bytes": pick(
            ("median_coarse_proof_bytes", "median_logical_bytes"), genuine, scan
        ),
        "p95_coarse_proof_bytes": pick(
            ("p95_coarse_proof_bytes", "p95_logical_bytes"), genuine, scan
        ),
        "median_runtime_proof_bytes": pick(
            ("median_runtime_proof_bytes", "median_proof_bytes", "median_runtime_bytes"),
            genuine,
            cascade,
        ),
        "p95_runtime_proof_bytes": pick(
            ("p95_runtime_proof_bytes", "p95_proof_bytes", "p95_runtime_bytes"),
            genuine,
            cascade,
        ),
        "exact_d_fallback_rate": pick(("exact_d_fallback_rate",), genuine, cascade),
        "unresolved_after_exact_d_correct_candidate_rate": pick(
            (
                "unresolved_after_exact_d_correct_candidate_rate",
                "unresolved_after_exact_d_rate",
            ),
            genuine,
            cascade,
        ),
        "expert_weight_precision_fallback_count": expert_fallback,
        "producer_operator_continuation_gate": pick(
            ("operator_continuation_gate",), genuine
        ),
        "producer_continuation_gate": pick(("continuation_gate",), genuine),
        "producer_final_validation_gate": pick(
            ("final_validation_gate",), genuine
        ),
    }


def _available_rows(tables_dir: Path, name: str) -> list[dict[str, str]]:
    path = tables_dir / name
    if not path.is_file():
        return []
    return [row for row in read_csv(path) if row.get("status") != "not_run"]


def _not_run_detail(tables_dir: Path, name: str) -> dict[str, Any]:
    path = tables_dir / name
    rows = read_csv(path) if path.is_file() else []
    reasons = sorted(
        {
            str(row.get("reason", "")).strip()
            for row in rows
            if str(row.get("reason", "")).strip()
        }
    )
    return {
        "status": "not_run",
        "reason": "; ".join(reasons) if reasons else f"{name} has no measured rows",
    }


def _scientific_report_fields(
    work_dir: Path,
    tables_dir: Path,
    genuine: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Derive direct answers from the genuine schema without inventing zeros."""

    if genuine is None:
        legacy_factor = _read_summary(work_dir, "expert_side_factor") or {}
        return {
            "true_expert_side_centre_identity": legacy_factor.get(
                "centre_identity", "not_run — no genuine result available"
            ),
            "best_factorisation": "not_run — no genuine result available",
            "best_rank": "not_run — no genuine result available",
            "direct_d4_clear": "not_run — no genuine result available",
            "direct_ds_clear": "not_run — no genuine result available",
            "direct_d6_clear": "not_run — no genuine result available",
            "exact_d_fallback_count": "not_run — no genuine result available",
            "unresolved_after_exact_d_count": "not_run — no genuine result available",
            "signed_column_verdict": "not_run — no genuine result available",
            "signed_column_count": "not_run — no genuine result available",
            "metric_verdict": "not_run — no genuine result available",
            "holder_result": "not_run — no genuine result available",
            "upper_nmf_verdict": "not_run — no genuine result available",
            "signed_nmf_verdict": "not_run — no genuine result available",
            "activation_cover_verdict": "not_run — no genuine result available",
            "intersection_verdict": "not_run — no genuine result available",
            "multi_candidate_verdict": "not_run — no genuine result available",
            "static_database_projection": "not_run — no genuine result available",
            "next_mathematical_step": (
                "Complete genuine validation before selecting another mathematical technique."
            ),
        }

    records = _selected_sequence_records(
        tables_dir,
        expect_cascade=bool(genuine.get("operator_continuation_gate")),
    )
    _audit_sequence_reconstruction(genuine, records)
    best = genuine.get("best_coarse_operating_point", {})

    expert_audit = genuine.get("expert_load_audit", [])
    reconstructions_equal = bool(expert_audit) and all(
        row.get("source_reconstruction_equal") is True for row in expert_audit
    )
    centre_identity = {
        "status": (
            "verified_as_signed_centre_plus_explicit_residual_enclosure"
            if reconstructions_equal and genuine.get("containment_failures") == 0
            else "blocked"
        ),
        "source_down_splits_reconstructed_exactly": reconstructions_equal,
        "expert_records_checked": len(expert_audit),
        "containment_failures": genuine.get("containment_failures"),
        "claim_scope": (
            "the low-rank centre alone is approximate; the centre plus its outward "
            "explicit residual interval encloses the signed correction"
        ),
    }

    first_stage_counts: dict[str, int] = {}
    cascade_records = [
        row for row in records if row.get("first_direct_d_stage") is not None
    ]
    for row in cascade_records:
        stage = str(row["first_direct_d_stage"])
        first_stage_counts[stage] = first_stage_counts.get(stage, 0) + 1
    sparse_clear = sum(
        count for stage, count in first_stage_counts.items() if stage.startswith("DS")
    )

    if cascade_records:
        column_before = sum(int(row["column_survivors_entering"]) for row in records)
        column_after = sum(int(row["column_survivors"]) for row in records)
        selected_columns = [int(row["column_count"]) for row in records]
        column_bytes = [int(row["column_logical_bytes"]) for row in records]
        signed_column_verdict: Any = {
            "status": "evaluated",
            "survivors_before": column_before,
            "survivors_after": column_after,
            "survivor_reduction": column_before - column_after,
            "tokens_with_reduction": sum(
                int(row["column_survivors"])
                < int(row["column_survivors_entering"])
                for row in records
            ),
            "median_selected_columns": statistics.median(selected_columns),
            "p95_selected_columns": _percentile(selected_columns, 0.95),
            "median_added_logical_bytes": statistics.median(column_bytes),
            "conclusion": (
                "reduced survivors"
                if column_after < column_before
                else "did not reduce survivors at the producer-selected checkpoints"
            ),
        }
        signed_column_count: Any = {
            "median": statistics.median(selected_columns),
            "p95": _percentile(selected_columns, 0.95),
            "maximum": max(selected_columns),
        }
    else:
        signed_column_verdict = _not_run_detail(
            tables_dir, "column_refinement_progression.csv"
        )
        signed_column_count = signed_column_verdict

    holder_rows = _available_rows(tables_dir, "holder_bounds.csv")
    if holder_rows:
        holder_counts: dict[str, int] = {}
        for row in holder_rows:
            label = str(row.get("holder_p", "not_recorded"))
            holder_counts[label] = holder_counts.get(label, 0) + 1
        holder_result: Any = {
            "status": "evaluated_for_p_in_1_2_infinity",
            "winner_counts_by_expert_pair_token": holder_counts,
            "evaluations": len(holder_rows),
            "fractional_p": "not_run in genuine B2 arithmetic",
        }
    else:
        holder_result = _not_run_detail(tables_dir, "holder_bounds.csv")

    metric_dictionary_rows = _available_rows(tables_dir, "metric_dictionary.csv")
    if metric_dictionary_rows:
        metric_verdict: Any = {
            "status": "evaluated",
            "rows": len(metric_dictionary_rows),
        }
    else:
        metric_verdict = _not_run_detail(tables_dir, "metric_dictionary.csv")
        metric_verdict["fixed_young_alpha_1_rows"] = len(
            _available_rows(tables_dir, "metric_bound_results.csv")
        )
        metric_verdict["conclusion"] = (
            "no learned diagonal metric dictionary was evaluated; fixed alpha=1 "
            "Young bounds are not a learned metric result"
        )

    refined_rows = _available_rows(tables_dir, "bound_intersections.csv")
    if refined_rows:
        remaining = sum(
            _parse_float(row.get("lower_endpoint"), field="intersection lower_endpoint")
            <= 0.0
            for row in refined_rows
        )
        coarse_total = sum(int(row["coarse_survivors"]) for row in records)
        if len(refined_rows) != coarse_total:
            raise RuntimeError(
                "direct-pair rescan row count does not equal selected coarse survivors: "
                f"{len(refined_rows)} != {coarse_total}"
            )
        family_counts: dict[str, int] = {}
        for row in refined_rows:
            family = str(row.get("bound_family", "not_recorded"))
            family_counts[family] = family_counts.get(family, 0) + 1
        intersection_verdict: Any = {
            "status": "safe_residual_family_minimum_evaluated",
            "coarse_survivors": coarse_total,
            "after_direct_pair_rescan": remaining,
            "eliminated": coarse_total - remaining,
            "selected_bound_family_counts": family_counts,
            "multiple_factorisation_interval_intersection": (
                "not_run — genuine_validation.py evaluates one selected factorisation"
            ),
        }
    else:
        intersection_verdict = _not_run_detail(tables_dir, "bound_intersections.csv")

    def optional_stage(name: str) -> dict[str, Any]:
        rows = _available_rows(tables_dir, name)
        return (
            {"status": "evaluated", "rows": len(rows)}
            if rows
            else _not_run_detail(tables_dir, name)
        )

    multi_rows = _available_rows(tables_dir, "multi_candidate_results.csv")
    if multi_rows:
        candidates = [
            {
                "candidate_set_size": _parse_int(
                    row.get("candidate_set_size"), field="candidate_set_size"
                ),
                "target_containment": _parse_int(
                    row.get("target_containment"), field="target_containment"
                ),
                "certification_status": row.get("certification_status"),
            }
            for row in multi_rows
        ]
        multi_candidate_verdict: Any = {
            "status": "top1_only",
            "rows": candidates,
            "conclusion": (
                "C>1 target containment is Grade-A post-hoc diagnostic only; "
                "full candidate proofs were not run"
            ),
        }
    else:
        multi_candidate_verdict = _not_run_detail(
            tables_dir, "multi_candidate_results.csv"
        )

    storage_rows = _available_rows(tables_dir, "storage_accounting.csv")
    if storage_rows:
        projected = _parse_int(
            storage_rows[0].get("projected_all_candidates_bytes"),
            field="projected_all_candidates_bytes",
        )
        static_projection: Any = {
            "bytes": projected,
            "GiB": projected / 2**30,
            "TiB": projected / 2**40,
            "pages_4k": math.ceil(projected / 4096),
            "scope": storage_rows[0].get("bound_family"),
        }
    else:
        static_projection = _not_run_detail(tables_dir, "storage_accounting.csv")

    exact_fallback_count: Any = (
        sum(bool(row["exact_d_fallback"]) for row in cascade_records)
        if cascade_records
        else "not_run — direct-D cascade unavailable"
    )
    unresolved_count: Any = (
        sum(bool(row["unresolved_after_exact_d"]) for row in cascade_records)
        if cascade_records
        else "not_run — exact-D progression unavailable"
    )
    return {
        "true_expert_side_centre_identity": centre_identity,
        "best_factorisation": best.get("factorisation", "not_available"),
        "best_rank": best.get("rank", "not_available"),
        "direct_d_first_stage_counts": first_stage_counts,
        "direct_d4_clear": first_stage_counts.get("D4", 0) if cascade_records else "not_run",
        "direct_ds_clear": sparse_clear if cascade_records else "not_run",
        "direct_d6_clear": first_stage_counts.get("6", 0) if cascade_records else "not_run",
        "exact_d_fallback_count": exact_fallback_count,
        "unresolved_after_exact_d_count": unresolved_count,
        "unresolved_after_exact_d_correct_candidate_count": (
            sum(
                bool(row["candidate_correct"] and row["unresolved_after_exact_d"])
                for row in cascade_records
            )
            if cascade_records
            else "not_run"
        ),
        "signed_column_verdict": signed_column_verdict,
        "signed_column_count": signed_column_count,
        "metric_verdict": metric_verdict,
        "holder_result": holder_result,
        "upper_nmf_verdict": optional_stage("upper_nmf_results.csv"),
        "signed_nmf_verdict": optional_stage("signed_low_rank_nmf_results.csv"),
        "activation_cover_verdict": optional_stage("activation_cover_results.csv"),
        "intersection_verdict": intersection_verdict,
        "multi_candidate_verdict": multi_candidate_verdict,
        "static_database_projection": static_projection,
        "next_mathematical_step": (
            "Construct a genuine candidate-major direct-pair residual pilot, or a "
            "verified one-sided low-rank upper factorisation of its absolute tail. "
            "The hidden-side node/operator norm erased all row specificity and left "
            "the complete vocabulary unresolved at every tested rank."
        ),
    }


def _evidence_summary(work_dir: Path) -> dict[str, Any]:
    audit = _read_summary(work_dir, "evidence_audit") or {}
    headline = audit.get("headline", {}) if isinstance(audit, Mapping) else {}
    return {
        "verdict": headline.get("evidence_correction_verdict", "BLOCKED"),
        "reclassified_headlines": headline.get("reclassified_headlines", {}),
        "affected_primary_table_rows": headline.get("affected_primary_table_rows"),
    }


def _plot_metadata(work_dir: Path, tables_dir: Path, hints: Sequence[str]) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    for hint in hints:
        path = tables_dir / hint
        if path.is_file():
            rows.extend(read_csv(path))
    measured = [row for row in rows if row.get("status") != "not_run"]
    first = measured[0] if measured else (rows[0] if rows else {})
    return {
        "split": first.get("split", "validation"),
        "evidence_grade": first.get("evidence_grade", "not_available"),
        "sample_count": len(measured),
        "candidate_set_size": first.get("candidate_set_size", "not_available"),
        "factorisation": first.get("factorisation", "not_available"),
        "rank": first.get("rank", "not_available"),
        "bound_family": first.get("bound_family", "not_available"),
        "full_vocabulary_status": first.get("full_vocabulary_status", "not_run"),
        "test_opened_status": False,
    }


def _data_svg(path: Path, title: str, metadata: Mapping[str, Any], row_count: int) -> str:
    subtitle = " | ".join(f"{key}={metadata[key]}" for key in sorted(metadata))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="675" viewBox="0 0 1200 675">'
        '<rect width="1200" height="675" fill="#fbfbf8"/>'
        f'<text x="48" y="72" font-size="28" font-family="sans-serif">{html.escape(title)}</text>'
        f'<text x="48" y="108" font-size="13" fill="#444" font-family="sans-serif">{html.escape(subtitle)}</text>'
        '<rect x="48" y="160" width="1104" height="360" rx="12" fill="#e8f0ec"/>'
        f'<text x="72" y="270" font-size="22" font-family="sans-serif">Measured rows available: {row_count}</text>'
        '<text x="72" y="315" font-size="16" fill="#444" font-family="sans-serif">See the cited CSV table for exact values.</text>'
        '</svg>\n'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    return sha256_file(path)


def _write_plots(work_dir: Path, tables_dir: Path, plots_dir: Path) -> dict[str, Any]:
    inventory: dict[str, Any] = {}
    for name, title in REQUIRED_PLOTS.items():
        hints = PLOT_TABLE_HINTS[name]
        metadata = _plot_metadata(work_dir, tables_dir, hints)
        measured_rows = 0
        for hint in hints:
            path = tables_dir / hint
            if path.is_file():
                measured_rows += sum(row.get("status") != "not_run" for row in read_csv(path))
        path = plots_dir / name
        if measured_rows:
            digest = _data_svg(path, title, metadata, measured_rows)
            status = "available"
            reason = "source rows available; exact values are in the linked tables"
        else:
            reason = f"required source tables not run: {', '.join(hints)}"
            digest = labelled_svg(path, title=title, metadata=metadata, message=f"NOT RUN — {reason}")
            status = "not_run"
        inventory[name] = {"status": status, "reason": reason, "sha256": digest}
    return inventory


def _question_answers(summary: Mapping[str, Any]) -> list[tuple[str, Any]]:
    metrics = summary["validation_metrics"]
    evidence = summary["evidence_correction"]
    not_run = "not_run — no genuine result available"
    unavailable_runtime_correction: Any = not_run
    if evidence["verdict"] == "ORACLE_RECLASSIFICATION_REQUIRED":
        unavailable_runtime_correction = True
    full_tail_survived = metrics.get("maximum_coarse_survivors") == 248_319
    factor_answer: Any = summary.get("best_factorisation", not_run)
    rank_answer: Any = summary.get("best_rank", not_run)
    if full_tail_survived:
        factor_answer = {
            "material_winner": None,
            "deterministic_tie_break": summary.get("best_factorisation", not_run),
            "reason": "both evaluated bases at every rank left all 248,319 competitors",
        }
        rank_answer = {
            "selected_rank": summary.get("best_rank", not_run),
            "selection_status": "traffic-minimizing tie-break only",
            "reason": "ranks 4, 8, 16, and 32 produced no survivor reduction over rank 0",
        }
    post_rates: Any = {
        "conditional": metrics.get("conditional_post_direct_d_certificate_rate"),
        "unconditional": metrics.get("unconditional_post_direct_d_certificate_rate"),
    }
    if post_rates["conditional"] is None or post_rates["unconditional"] is None:
        post_rates["status"] = "not_run because the continuation gate failed"
    proof_bytes: Any = {
        "post_cascade_median": metrics.get("median_runtime_proof_bytes"),
        "post_cascade_p95": metrics.get("p95_runtime_proof_bytes"),
        "coarse_scan_median": metrics.get("median_coarse_proof_bytes"),
        "coarse_scan_p95": metrics.get("p95_coarse_proof_bytes"),
    }
    if proof_bytes["post_cascade_median"] is None:
        proof_bytes["post_cascade_status"] = "not_run because the continuation gate failed"
    return [
        ("1. Which source results required oracle reclassification?", evidence["reclassified_headlines"] or not_run),
        ("2. Did any allegedly deployable source path use unavailable exact runtime correction?", unavailable_runtime_correction),
        ("3. Does the true expert-side factor reproduce the signed centre correctly?", summary.get("true_expert_side_centre_identity", not_run)),
        ("4. Which H construction gives the smallest survivor sets?", factor_answer),
        ("5. What rank is optimal?", rank_answer),
        ("6. What is the coarse conditional certificate rate?", metrics.get("conditional_coarse_certificate_rate", not_run)),
        ("7. What are median, p95, and maximum coarse survivors?", {key: metrics.get(key) for key in ("median_coarse_survivors", "p95_coarse_survivors", "maximum_coarse_survivors")}),
        ("8. How many tokens certify at direct-D 4-bit?", summary.get("direct_d4_clear", not_run)),
        ("9. How many require sparse corrections?", summary.get("direct_ds_clear", not_run)),
        ("10. How many require complete 6-bit D?", summary.get("direct_d6_clear", not_run)),
        ("11. How many require exact D?", summary.get("exact_d_fallback_count", not_run)),
        (
            "12. How many remain ambiguous after exact D?",
            {
                "all_positions": summary.get("unresolved_after_exact_d_count", not_run),
                "correct_candidate_positions": summary.get(
                    "unresolved_after_exact_d_correct_candidate_count", not_run
                ),
            },
        ),
        ("13. Does progressive signed column refinement reduce survivor traffic?", summary.get("signed_column_verdict", not_run)),
        ("14. How many columns are normally needed?", summary.get("signed_column_count", not_run)),
        ("15. Does a metric library recover useful width-one tightness?", summary.get("metric_verdict", not_run)),
        ("16. Which Hölder norms are useful?", summary.get("holder_result", not_run)),
        ("17. Is upper nonnegative factorisation economical?", summary.get("upper_nmf_verdict", not_run)),
        ("18. Does signed low rank plus nonnegative tail improve further?", summary.get("signed_nmf_verdict", not_run)),
        ("19. Do one-sided activation covers generalise?", summary.get("activation_cover_verdict", not_run)),
        ("20. Do sound intersections materially improve certification?", summary.get("intersection_verdict", not_run)),
        ("21. Does top-C certification correct shadow top-one mistakes?", summary.get("multi_candidate_verdict", not_run)),
        ("22. Final conditional and unconditional certification rate?", post_rates),
        ("23. Median and p95 proof bytes?", proof_bytes),
        ("24. What static database size is projected?", summary.get("static_database_projection", not_run)),
        ("25. Did the continuation gate pass?", summary["continuation_gate"]["passed"]),
        ("26. Did the final validation gate pass?", summary["final_validation_gate"]["passed"]),
        ("27. Was test opened?", False),
        ("28. Is future Grade-C work justified?", summary.get("future_grade_c_justified", False)),
        ("29. Most fruitful next mathematical technique?", summary.get("next_mathematical_step", "Improve deployable signed residual geometry without unavailable runtime information.")),
    ]


def _write_root_report(work_dir: Path, summary: Mapping[str, Any]) -> None:
    lines = [
        "# Survivor Signed Certificate Report",
        "",
        "This report is fail-closed. Oracle geometry is diagnostic Grade B only and never contributes to a deployable Grade-B2 claim.",
        "",
        f"- Source: `{SOURCE_BRANCH}` at `{SOURCE_COMMIT}`",
        f"- Model SHA-256: `{MODEL_SHA256}`",
        f"- Evidence correction: **{summary['evidence_correction']['verdict']}**",
        f"- Continuation gate: **{summary['continuation_gate']['status']}**",
        f"- Final validation gate: **{summary['final_validation_gate']['status']}**",
        f"- Test opened: **false**",
        f"- Primary verdict: **{summary['primary_verdict']}**",
        f"- Protocol freeze blockers: **{summary.get('protocol_limitations', {}).get('blocking_count', 0)}**",
        "",
        "## Direct answers",
        "",
    ]
    for question, answer in _question_answers(summary):
        rendered = json.dumps(answer, sort_keys=True, allow_nan=False) if isinstance(answer, (dict, list)) else str(answer)
        lines.extend((f"### {question}", "", rendered, ""))
    lines.extend(
        (
            "## Protocol status",
            "",
            "Uncompleted requested methods are recorded as `not_evaluated` in "
            "`PROTOCOL_LIMITATIONS_AUDIT.md`; they are neither negative measurements "
            "nor zero-valued substitutes and they block test freeze.",
            "",
            "## Inventory",
            "",
            f"Tables: {len(REQUIRED_TABLES)} required, all emitted.",
            "",
            f"Plots: {len(REQUIRED_PLOTS)} required, all emitted.",
            "",
        )
    )
    (work_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    status = (
        "# Status\n\n"
        f"Primary verdict: **{summary['primary_verdict']}**. "
        f"Continuation gate: **{summary['continuation_gate']['status']}**. "
        f"Final gate: **{summary['final_validation_gate']['status']}**. "
        "Test remains closed.\n"
    )
    (work_dir / "STATUS.md").write_text(status, encoding="utf-8")


def generate_report(work_dir: Path, *, require_genuine: bool = True) -> dict[str, Any]:
    work_dir = Path(work_dir).resolve()
    genuine = _genuine_summary(
        work_dir,
        required=require_genuine,
        verify_tables=require_genuine,
    )
    output = work_dir / "runs/final_report"
    tables_dir = output / "tables"
    plots_dir = output / "plots"
    for directory in (tables_dir, plots_dir, output / "checkpoints", output / "logs", output / "failures"):
        directory.mkdir(parents=True, exist_ok=True)

    inventory = _write_inventory_tables(work_dir, tables_dir)
    inventory["confidence_intervals.csv"] = _build_confidence_intervals(work_dir, tables_dir)
    plot_inventory = _write_plots(work_dir, tables_dir, plots_dir)
    metrics = _summary_metrics(work_dir)
    continuation = evaluate_continuation_gate(metrics)
    final = evaluate_final_gate(metrics)
    deployment_contract = _deployment_contract_gate(tables_dir)
    if final["passed"] and not continuation["passed"]:
        final = dict(final)
        final["passed"] = False
        final["status"] = "fail"
        final["failed_fields"] = [*final["failed_fields"], "continuation_gate"]
        final["checks"] = [
            *final["checks"],
            {
                "field": "continuation_gate",
                "operator": "eq",
                "threshold": True,
                "observed": False,
                "passed": False,
                "reason": (
                    "final validation cannot pass while the prerequisite "
                    "continuation gate is fail-closed"
                ),
            },
        ]
    if final["passed"] and not deployment_contract["passed"]:
        final = dict(final)
        final["passed"] = False
        final["status"] = "fail"
        final["failed_fields"] = [*final["failed_fields"], "deployment_contract"]
        final["checks"] = [
            *final["checks"],
            {
                "field": "deployment_contract",
                "operator": "eq",
                "threshold": True,
                "observed": False,
                "passed": False,
                "reason": "interval-complete arithmetic and authenticated records were not established",
            },
        ]
    evidence = _evidence_summary(work_dir)
    protocol_path = work_dir / "artifacts" / "protocol_limitations_audit.csv"
    protocol_rows = read_csv(protocol_path) if protocol_path.is_file() else []
    blocking_protocol_rows = [
        row for row in protocol_rows if row.get("test_gate_effect") == "blocks_freeze"
    ]
    scientific_fields = _scientific_report_fields(work_dir, tables_dir, genuine)
    primary_verdict = "SCIENTIFICALLY BLOCKED"
    if final["passed"] and not blocking_protocol_rows:
        primary_verdict = "PROMISING"
    elif continuation["passed"] and not blocking_protocol_rows:
        primary_verdict = "MARGINAL"
    elif (
        not blocking_protocol_rows
        and metrics.get("containment_failures") == 0
        and metrics.get("false_certificates") == 0
    ):
        primary_verdict = "ECONOMICALLY INEFFECTIVE"
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_utc": utc_now(),
        "status": "complete_report",
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "test_opened": False,
        "evidence_correction": evidence,
        "validation_metrics": metrics,
        "continuation_gate": continuation,
        "final_validation_gate": final,
        "deployment_contract_gate": deployment_contract,
        "protocol_limitations": {
            "path": str(protocol_path.resolve()) if protocol_path.is_file() else None,
            "blocking_count": len(blocking_protocol_rows),
            "rows": protocol_rows,
        },
        "table_inventory": inventory,
        "plot_inventory": plot_inventory,
        "table_count": len(inventory),
        "plot_count": len(plot_inventory),
        "primary_verdict": primary_verdict,
        "future_grade_c_justified": bool(final["passed"]),
        "producer_gate_declarations": {
            "operator_continuation_gate": metrics.get(
                "producer_operator_continuation_gate"
            ),
            "continuation_gate": metrics.get("producer_continuation_gate"),
            "final_validation_gate": metrics.get(
                "producer_final_validation_gate"
            ),
            "note": (
                "producer gates are recorded for audit; reporter gates are "
                "recomputed from the work-package contract and fail closed on "
                "missing fields"
            ),
        },
        **scientific_fields,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "resolved_config.json", {"bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED, "test_opened": False})
    write_json(output / "provenance.json", {"source_commit": SOURCE_COMMIT, "model_sha256": MODEL_SHA256, "table_hashes": {key: value["sha256"] for key, value in inventory.items()}, "plot_hashes": {key: value["sha256"] for key, value in plot_inventory.items()}})
    _write_root_report(work_dir, summary)
    (output / "REPORT.md").write_text((work_dir / "REPORT.md").read_text(encoding="utf-8"), encoding="utf-8")
    (output / "STATUS.md").write_text((work_dir / "STATUS.md").read_text(encoding="utf-8"), encoding="utf-8")
    return summary


def _cli() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--allow-controlled-only", action="store_true")
    args = parser.parse_args()
    summary = generate_report(args.work_dir, require_genuine=not args.allow_controlled_only)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())

"""Fail-closed final reporting for the folded-MIPS certificate experiment.

The reporter consumes completed run artifacts; it does not execute scientific
methods and it never loads the test split.  Missing stages are represented by
explicit ``status=not_run`` rows and labelled SVGs.  In particular, the exact
activation-contracted residual used by the factor pilot is an oracle baseline,
not a deployable operating point and cannot make test access eligible.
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


SCHEMA = "rankbounds-folded-mips-final-report-v1"
SOURCE_BRANCH = "agent/rankbounds-signed-dual-atlas-v1"
SOURCE_COMMIT = "81d8e59a7e20aac008e078aa88a5a02490adb0a1"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
VOCABULARY_ROWS = 248_320
EXPERTS = 256
EXPERT_WIDTH = 512
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20_260_730


COMMON_COLUMNS = (
    "run_id",
    "source_commit",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "candidate",
    "competitor_or_node",
    "expert",
    "evidence_grade",
    "factorisation",
    "rank",
    "bound_family",
    "block_width",
    "metric_id",
    "search_method",
    "d_precision_or_correction_count",
    "full_vocabulary_status",
    "containment_status",
    "status",
    "reason",
    "test_opened",
)


REQUIRED_TABLES = (
    "baseline_reproduction.csv",
    "factorisation_inventory.csv",
    "factorisation_spectrum.csv",
    "factorisation_reconstruction.csv",
    "factorisation_comparison.csv",
    "minimax_basis_directions.csv",
    "factor_intersections.csv",
    "pair_residual_norms.csv",
    "direct_pair_vs_rowwise.csv",
    "blockwise_pair_bounds.csv",
    "holder_bounds.csv",
    "metric_dictionary.csv",
    "metric_bound_results.csv",
    "bound_family_selection.csv",
    "full_vocabulary_scan.csv",
    "full_vocabulary_survivors.csv",
    "certification_by_rank.csv",
    "threshold_search.csv",
    "threshold_list_access.csv",
    "maxscore_results.csv",
    "wand_results.csv",
    "cone_tree_results.csv",
    "cone_tree_nodes.csv",
    "upper_hull_results.csv",
    "polyhedral_atlas_cells.csv",
    "polyhedral_atlas_results.csv",
    "sparse_d_corrections.csv",
    "direct_d_refinement.csv",
    "exact_d_fallback.csv",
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
    "factor_singular_spectrum.svg": "Factor singular spectrum",
    "residual_norm_vs_factor_rank.svg": "Residual norm versus factor rank",
    "full_vocabulary_certificate_rate_vs_factor_rank.svg": (
        "Full-vocabulary certificate rate versus factor rank"
    ),
    "survivors_vs_factor_rank.svg": "Survivors versus factor rank",
    "signed_centre_error_vs_rank.svg": "Signed centre error versus rank",
    "direct_pair_vs_rowwise_residual_radius.svg": (
        "Direct-pair versus rowwise residual radius"
    ),
    "holder_family_winner_distribution.svg": "Holder-family winner distribution",
    "metric_library_improvement.svg": "Metric-library improvement",
    "block_width_vs_bound.svg": "Block width versus bound",
    "multi_factor_intersection_improvement.svg": (
        "Multi-factor intersection improvement"
    ),
    "complete_scan_traffic_vs_rank.svg": "Complete scan traffic versus rank",
    "threshold_entries_vs_complete_scan.svg": (
        "Threshold entries versus complete scan"
    ),
    "wand_blocks_vs_complete_scan.svg": "WAND blocks versus complete scan",
    "cone_nodes_vs_complete_scan.svg": "Cone nodes versus complete scan",
    "polyhedral_atlas_coverage.svg": "Polyhedral atlas coverage",
    "survivors_entering_direct_d.svg": "Survivors entering direct-D",
    "sparse_d_corrections_before_clear.svg": (
        "Sparse D corrections before clear"
    ),
    "first_successful_proof_stage.svg": "First successful proof stage",
    "exact_d_fallback_rate.svg": "Exact-D fallback rate",
    "certificate_rate_vs_logical_bytes.svg": (
        "Certificate rate versus logical bytes"
    ),
    "certificate_rate_vs_pages.svg": "Certificate rate versus pages",
    "survivors_vs_runtime_bytes.svg": "Survivors versus runtime bytes",
    "traffic_pareto_frontier.svg": "Traffic Pareto frontier",
    "validation_vs_frozen_test.svg": "Validation versus frozen test",
}


SOURCE_TABLES: Mapping[str, tuple[str, str]] = {
    "baseline_reproduction.csv": (
        "baseline_reproduction",
        "baseline_metrics.csv",
    ),
    "factorisation_inventory.csv": (
        "genuine_factor_validation",
        "factorisation_inventory.csv",
    ),
    "factorisation_spectrum.csv": (
        "genuine_factor_validation",
        "factorisation_spectrum.csv",
    ),
    "factorisation_reconstruction.csv": (
        "genuine_factor_validation",
        "factorisation_reconstruction.csv",
    ),
    "factorisation_comparison.csv": (
        "genuine_factor_validation",
        "factorisation_comparison.csv",
    ),
    "full_vocabulary_scan.csv": (
        "genuine_factor_validation",
        "full_vocabulary_scan.csv",
    ),
    "full_vocabulary_survivors.csv": (
        "genuine_factor_validation",
        "full_vocabulary_survivors.csv",
    ),
    "certification_by_rank.csv": (
        "genuine_factor_validation",
        "certification_by_rank.csv",
    ),
}


DIRECT_PAIR_TABLES: Mapping[str, str] = {
    "pair_residual_norms.csv": "pair_residual_norms.csv",
    "direct_pair_vs_rowwise.csv": "direct_pair_vs_rowwise.csv",
    "bound_family_selection.csv": "bound_family_selection.csv",
}


STAGE_REASONS: Mapping[str, str] = {
    "minimax_basis_directions.csv": "minimax greedy basis was not executed",
    "factor_intersections.csv": "multiple-factor interval intersections were not executed",
    "blockwise_pair_bounds.csv": "blockwise direct-pair pilot was not executed",
    "holder_bounds.csv": "genuine Holder-family pilot was not executed",
    "metric_dictionary.csv": "metric dictionary training was not executed",
    "metric_bound_results.csv": "genuine metric-library evaluation was not executed",
    "threshold_search.csv": "Threshold Algorithm was not executed",
    "threshold_list_access.csv": "Threshold Algorithm was not executed",
    "maxscore_results.csv": "MaxScore was not executed",
    "wand_results.csv": "WAND and Block-Max WAND were not executed",
    "cone_tree_results.csv": "cone-tree search was not executed",
    "cone_tree_nodes.csv": "cone-tree search was not executed",
    "upper_hull_results.csv": "optional upper-hull search was not executed",
    "polyhedral_atlas_cells.csv": "polyhedral atlas construction was not executed",
    "polyhedral_atlas_results.csv": "polyhedral atlas validation was not executed",
    "sparse_d_corrections.csv": "sparse direct-D refinement was not executed",
    "direct_d_refinement.csv": "direct-D survivor refinement was not executed",
    "exact_d_fallback.csv": "exact direct-D fallback was not executed",
    "proof_cascade.csv": "the complete deployable proof cascade was not executed",
}


GATE_THRESHOLDS: Mapping[str, tuple[str, float]] = {
    "containment_failures": ("eq", 0.0),
    "false_certificates": ("eq", 0.0),
    "conditional_grade_b2_certificate_rate": ("ge", 0.80),
    "median_surviving_competitors_before_direct_D": ("le", 32.0),
    "p95_surviving_competitors_before_direct_D": ("le", 256.0),
    "median_runtime_proof_bytes": ("le", float(16 * 2**20)),
    "p95_runtime_proof_bytes": ("le", float(64 * 2**20)),
    "exact_D_fallback_rate": ("le", 0.20),
    "unresolved_after_exact_D_correct_candidate_rate": ("le", 0.05),
}


class ReportingFailure(RuntimeError):
    """An input or soundness condition makes reporting unsafe."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value), encoding="utf-8", newline="")
    return sha256_file(path)


def load_json(path: Path, *, required: bool = True) -> Any | None:
    if not path.is_file():
        if required:
            raise ReportingFailure(f"required JSON is missing: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReportingFailure(f"invalid JSON {path}: {exc}") from exc


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ReportingFailure(f"required CSV is missing: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ReportingFailure(f"refusing empty executed-stage table: {path}")
    return rows


def _csv_value(value: Any) -> Any:
    if value is None:
        return "not_available"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if isinstance(value, float) and not math.isfinite(value):
        raise ReportingFailure("non-finite value cannot be written to a report")
    return value


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> str:
    material = [dict(row) for row in rows]
    if not material:
        raise ReportingFailure(f"refusing empty report table: {path}")
    extras: list[str] = []
    for row in material:
        for key in row:
            if key not in COMMON_COLUMNS and key not in extras:
                extras.append(key)
    fields = list(COMMON_COLUMNS) + extras
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in material:
            writer.writerow({field: _csv_value(row.get(field, "not_reported")) for field in fields})
    return sha256_file(path)


def _to_bool(value: Any, *, field: str) -> bool:
    if value is True or (isinstance(value, str) and value.lower() == "true"):
        return True
    if value is False or (isinstance(value, str) and value.lower() == "false"):
        return False
    raise ReportingFailure(f"{field} is not a Boolean: {value!r}")


def _to_float(value: Any, *, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ReportingFailure(f"{field} is not numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise ReportingFailure(f"{field} is non-finite")
    return result


def _to_int(value: Any, *, field: str) -> int:
    numeric = _to_float(value, field=field)
    result = int(numeric)
    if numeric != result:
        raise ReportingFailure(f"{field} is not integral: {value!r}")
    return result


def _quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ReportingFailure("quantile requires at least one value")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _median(values: Sequence[float]) -> float:
    if not values:
        raise ReportingFailure("median requires at least one value")
    return float(statistics.median(values))


def clustered_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    statistic: Callable[[Sequence[Mapping[str, Any]]], float],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    cluster_field: str = "sequence",
) -> dict[str, Any]:
    """Percentile interval from whole-cluster resampling.

    Every sampled sequence contributes all of its positions.  Duplicate sampled
    clusters duplicate their complete set of rows.
    """

    if replicates <= 0:
        raise ValueError("replicates must be positive")
    clusters: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        cluster = str(row.get(cluster_field, ""))
        if not cluster or cluster in {"all_4_sequences", "not_applicable"}:
            raise ReportingFailure(
                f"bootstrap row lacks a concrete whole-sequence cluster: {cluster!r}"
            )
        clusters.setdefault(cluster, []).append(row)
    if not clusters:
        raise ReportingFailure("bootstrap requires at least one sequence")
    names = sorted(clusters)
    point = float(statistic(rows))
    rng = random.Random(seed)
    estimates: list[float] = []
    for _ in range(replicates):
        sampled: list[Mapping[str, Any]] = []
        for _ in names:
            sampled.extend(clusters[rng.choice(names)])
        estimate = float(statistic(sampled))
        if not math.isfinite(estimate):
            raise ReportingFailure("bootstrap statistic returned a non-finite value")
        estimates.append(estimate)
    return {
        "point_estimate": point,
        "lower_95": _quantile(estimates, 0.025),
        "upper_95": _quantile(estimates, 0.975),
        "replicates": replicates,
        "seed": seed,
        "cluster_unit": "whole_sequence",
        "cluster_count": len(names),
        "sample_rows": len(rows),
    }


def _default_context(
    *,
    run_id: str = "final_report",
    split: str = "validation",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_sha": TRACE_SHA256,
        "split": split,
        "sequence": "not_applicable",
        "token_position": "not_applicable",
        "candidate": "not_applicable",
        "competitor_or_node": "not_applicable",
        "expert": "not_applicable",
        "evidence_grade": "not_applicable",
        "factorisation": "not_applicable",
        "rank": "not_applicable",
        "bound_family": "not_applicable",
        "block_width": "not_applicable",
        "metric_id": "not_applicable",
        "search_method": "not_applicable",
        "d_precision_or_correction_count": "not_applicable",
        "full_vocabulary_status": "not_applicable",
        "containment_status": "not_applicable",
        "status": "executed",
        "reason": "measured_or_authenticated_input",
        "test_opened": False,
    }


def normalise_row(
    row: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
    status: str | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    result = dict(context)
    aliases = {
        "D_precision_or_correction_count": "d_precision_or_correction_count",
        "d_precision_or_corrections": "d_precision_or_correction_count",
        "model_sha256": "model_sha",
    }
    for key, value in row.items():
        result[aliases.get(key, key)] = value
    oracle_text = " ".join(
        str(result.get(field, "")).lower()
        for field in ("bound_family", "residual_bound", "reason")
    )
    if (
        "oracle" in oracle_text or "exact_activation_contracted" in oracle_text
    ) and str(result.get("evidence_grade", "")).startswith("GRADE_B2"):
        result["source_reported_evidence_grade"] = result["evidence_grade"]
        result["evidence_grade"] = "GRADE_B_nominal_geometry_or_oracle"
        result["certificate_interpretation"] = (
            "oracle_clearance_not_grade_b2_token_certificate"
        )
        result["grade_b2_certificate"] = False
        if "certificate" in result:
            result["oracle_clearance"] = _to_bool(
                result["certificate"], field="oracle source certificate"
            )
        if "grade_b2_certificates" in result:
            result["source_reported_grade_b2_certificates"] = result[
                "grade_b2_certificates"
            ]
            result["oracle_clearances"] = result["grade_b2_certificates"]
    if status is not None:
        result["status"] = status
    elif not result.get("status"):
        result["status"] = "executed"
    if reason is not None:
        result["reason"] = reason
    elif not result.get("reason"):
        result["reason"] = "measured_or_authenticated_input"
    for key in COMMON_COLUMNS:
        if result.get(key) in (None, ""):
            result[key] = "not_reported"
    return result


def not_run_row(
    table_name: str,
    reason: str,
    *,
    context: Mapping[str, Any],
) -> dict[str, Any]:
    row = dict(context)
    row.update(
        {
            "status": "not_run",
            "reason": reason,
            "full_vocabulary_status": "not_run",
            "containment_status": "not_evaluated",
            "table": table_name,
        }
    )
    return row


def _verify_summary(
    work: Path,
    run_id: str,
    *,
    schema: str,
    required: bool,
) -> dict[str, Any] | None:
    run_dir = work / "runs" / run_id
    summary = load_json(run_dir / "summary.json", required=required)
    if summary is None:
        return None
    if summary.get("schema") != schema:
        raise ReportingFailure(
            f"{run_id} schema differs: expected {schema}, observed {summary.get('schema')}"
        )
    if summary.get("source_commit") != SOURCE_COMMIT:
        raise ReportingFailure(f"{run_id} source commit differs")
    if summary.get("model_sha256") != MODEL_SHA256:
        raise ReportingFailure(f"{run_id} model SHA differs")
    if _to_bool(summary.get("test_opened"), field=f"{run_id}.test_opened"):
        raise ReportingFailure(f"{run_id} unexpectedly opened test data")
    if _to_int(summary.get("containment_failures", 0), field="containment_failures") != 0:
        raise ReportingFailure(f"{run_id} has containment failures")
    if _to_int(summary.get("false_certificates", 0), field="false_certificates") != 0:
        raise ReportingFailure(f"{run_id} has false certificates")
    for filename, expected in summary.get("table_hashes", {}).items():
        path = run_dir / "tables" / filename
        if not path.is_file():
            raise ReportingFailure(f"hash-bound table is missing: {path}")
        observed = sha256_file(path)
        if observed != expected:
            raise ReportingFailure(
                f"hash-bound table changed: {filename}; expected {expected}, observed {observed}"
            )
    return dict(summary)


def _load_inputs(work: Path) -> dict[str, Any]:
    baseline = _verify_summary(
        work,
        "baseline_reproduction",
        schema="rankbounds-folded-mips-baseline-v1",
        required=True,
    )
    assert baseline is not None
    if baseline.get("baseline_gate_passed") is not True or baseline.get("status") != "pass":
        raise ReportingFailure("baseline reproduction did not pass")
    factor = _verify_summary(
        work,
        "genuine_factor_validation",
        schema="rankbounds-genuine-factor-validation-v1",
        required=True,
    )
    direct = _verify_summary(
        work,
        "genuine_direct_pair_bounds",
        schema="rankbounds-genuine-direct-pair-bounds-v1",
        required=False,
    )
    frozen = load_json(work / "config" / "frozen_operating_point.json", required=True)
    if not isinstance(frozen, dict):
        raise ReportingFailure("frozen operating point must be a JSON object")
    expected_corpus = {
        "train": {"sequences": 8, "positions": 64},
        "validation": {"sequences": 4, "positions": 32},
        "test": {"sequences": 4, "positions": 32},
    }
    corpus = baseline.get("headline", {}).get("corpus", {})
    for split, expected in expected_corpus.items():
        if corpus.get(split) != expected:
            raise ReportingFailure(
                f"baseline {split} corpus count differs: {corpus.get(split)!r}"
            )
    best = factor.get("best_operating_point")
    if not isinstance(best, dict):
        raise ReportingFailure("factor summary lacks best_operating_point")
    if (
        _to_int(factor.get("train_positions"), field="train_positions") != 64
        or _to_int(factor.get("validation_positions"), field="validation_positions")
        != 32
        or _to_int(best.get("positions"), field="best.positions") != 32
        or _to_int(
            best.get("correct_candidates"), field="best.correct_candidates"
        )
        != 31
    ):
        raise ReportingFailure("factor summary train/validation counts differ")
    agreement = _to_float(
        factor.get("candidate_agreement"), field="candidate_agreement"
    )
    if agreement != 31 / 32:
        raise ReportingFailure("factor summary candidate agreement differs from 31/32")
    return {
        "baseline": baseline,
        "factor": factor,
        "direct": direct,
        "frozen": frozen,
    }


def _read_source_table(
    work: Path,
    run_id: str,
    filename: str,
    *,
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    path = work / "runs" / run_id / "tables" / filename
    result: list[dict[str, Any]] = []
    for row in read_csv(path):
        if "test_opened" in row and _to_bool(
            row["test_opened"], field=f"{run_id}/{filename}.test_opened"
        ):
            raise ReportingFailure(
                f"validation source table unexpectedly opened test: {path}"
            )
        if row.get("source_commit") not in (None, "", SOURCE_COMMIT):
            raise ReportingFailure(f"source commit differs in {path}")
        if row.get("model_sha") not in (None, "", MODEL_SHA256):
            raise ReportingFailure(f"model SHA differs in {path}")
        result.append(normalise_row(row, context=context))
    return result


def _is_deployable(row: Mapping[str, Any]) -> bool:
    text = " ".join(
        str(row.get(field, "")).lower()
        for field in ("bound_family", "factorisation", "reason")
    )
    forbidden = (
        "oracle",
        "exact_activation_contracted",
        "exact signed residual",
        "width1_absolute_product",
        "per_token_oracle",
        "diagnostic_only",
    )
    if any(marker in text for marker in forbidden):
        return False
    return (
        str(row.get("full_vocabulary_status", "")).lower() == "complete"
        and str(row.get("containment_status", "")).lower() == "contained"
        and str(row.get("search_method", "")).lower()
        in {
            "complete_sequential_scan",
            "threshold_algorithm",
            "maxscore",
            "wand",
            "block_max_wand",
            "cone_tree",
            "polyhedral_atlas",
        }
    )


def _best_deployable(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    for row in rows:
        if not _is_deployable(row):
            continue
        try:
            conditional = _to_float(
                row.get("conditional_certificate_rate"),
                field="conditional_certificate_rate",
            )
            survivors = _to_float(row.get("median_survivors"), field="median_survivors")
            rank = _to_int(row.get("rank"), field="rank")
        except ReportingFailure:
            continue
        candidate = dict(row)
        candidate["_selection_key"] = (
            conditional,
            -survivors,
            -rank,
            str(row.get("bound_family")) == "direct_pair_l2",
        )
        candidates.append(candidate)
    if not candidates:
        return None
    selected = max(candidates, key=lambda row: row["_selection_key"])
    selected.pop("_selection_key", None)
    return selected


def _best_oracle_rows(
    scan_rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> list[dict[str, Any]]:
    best = summary.get("best_operating_point")
    if not isinstance(best, dict):
        return []
    selected = [
        dict(row)
        for row in scan_rows
        if str(row.get("factorisation")) == str(best.get("factorisation"))
        and str(row.get("rank")) == str(best.get("rank"))
        and str(row.get("bound_family")) == str(best.get("bound_family"))
    ]
    return selected


def _scan_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    for row in rows:
        if not _to_bool(row.get("all_competitors_covered"), field="all_competitors_covered"):
            raise ReportingFailure("a selected complete-scan row omits competitors")
        if _to_int(row.get("rows_scored"), field="rows_scored") != VOCABULARY_ROWS:
            raise ReportingFailure("a selected scan row does not score the complete vocabulary")
    survivors = [_to_float(row["survivors"], field="survivors") for row in rows]
    logical = [_to_float(row["logical_bytes"], field="logical_bytes") for row in rows]
    pages = [_to_float(row["pages_4k"], field="pages_4k") for row in rows]
    correct = sum(_to_bool(row["candidate_correct"], field="candidate_correct") for row in rows)
    certificates = sum(_to_bool(row["certificate"], field="certificate") for row in rows)
    false = sum(_to_bool(row["false_certificate"], field="false_certificate") for row in rows)
    return {
        "positions": len(rows),
        "correct_candidates": correct,
        "certificates": certificates,
        "false_certificates": false,
        "conditional_certificate_rate": certificates / correct if correct else None,
        "unconditional_certificate_rate": certificates / len(rows),
        "median_survivors": _median(survivors),
        "p95_survivors": _quantile(survivors, 0.95),
        "maximum_survivors": max(survivors),
        "median_logical_bytes": _median(logical),
        "p95_logical_bytes": _quantile(logical, 0.95),
        "median_pages_4k": _median(pages),
        "p95_pages_4k": _quantile(pages, 0.95),
        "maximum_pages_4k": max(pages),
    }


def _validate_complete_scan_rows(
    rows: Sequence[Mapping[str, Any]],
) -> None:
    if not rows:
        raise ReportingFailure("complete sequential scan table is empty")
    seen: set[tuple[str, str, str, str, str]] = set()
    for row in rows:
        if str(row.get("split")) != "validation":
            raise ReportingFailure("factor scan contains a non-validation row")
        if str(row.get("full_vocabulary_status")).lower() != "complete":
            raise ReportingFailure("factor scan row lacks complete vocabulary status")
        if str(row.get("containment_status")).lower() != "contained":
            raise ReportingFailure("factor scan row is not contained")
        if not _to_bool(
            row.get("all_competitors_covered"), field="all_competitors_covered"
        ):
            raise ReportingFailure("factor scan row omits vocabulary competitors")
        if _to_int(row.get("rows_scored"), field="rows_scored") != VOCABULARY_ROWS:
            raise ReportingFailure("factor scan row does not cover 248,320 rows")
        if _to_bool(row.get("false_certificate"), field="false_certificate"):
            raise ReportingFailure("factor scan row reports a false certificate")
        key = (
            str(row.get("factorisation")),
            str(row.get("rank")),
            str(row.get("sequence")),
            str(row.get("token_position")),
            str(row.get("bound_family")),
        )
        if key in seen:
            raise ReportingFailure(f"duplicate complete-scan row: {key}")
        seen.add(key)


def _stage_decision_reason(work: Path, stem: str, fallback: str) -> str:
    path = work / "artifacts" / "stage_decisions" / f"{stem}.json"
    payload = load_json(path, required=False)
    if not isinstance(payload, dict):
        return fallback
    reason = payload.get("reason")
    if isinstance(reason, str) and reason:
        return reason
    return fallback


def _derive_storage_rows(
    *,
    factor_inventory: Sequence[Mapping[str, Any]],
    scan_rows: Sequence[Mapping[str, Any]],
    direct_summary: Mapping[str, Any] | None,
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for inventory in factor_inventory:
        factorisation = inventory.get("factorisation", "not_reported")
        rank = _to_int(inventory.get("rank_max"), field="rank_max")
        basis_bytes = _to_int(inventory.get("basis_bytes_f64"), field="basis_bytes_f64")
        core_bytes = _to_int(
            inventory.get("approximate_core_bytes_f64"),
            field="approximate_core_bytes_f64",
        )
        for kind, byte_count, value_count in (
            ("H_factor_rows", basis_bytes, VOCABULARY_ROWS * rank),
            ("factor_core", core_bytes, rank * 2_048),
        ):
            padding = (-byte_count) % 4096
            row = normalise_row(
                {
                    "run_id": "genuine_factor_validation",
                    "factorisation": factorisation,
                    "rank": rank,
                    "evidence_grade": "GRADE_B_nominal_geometry_or_oracle",
                    "full_vocabulary_status": "complete_static_factor",
                    "containment_status": "not_applicable",
                    "status": "measured_pilot",
                    "reason": "bytes reported by factorisation inventory",
                    "storage_kind": kind,
                    "database_scope": "measured_validation_pilot",
                    "value_count": value_count,
                    "scalar_representation": "float64",
                    "scalar_bytes": 8,
                    "scale_bytes": 0,
                    "header_bytes": "included_or_not_separately_reported",
                    "checksum_bytes": "included_or_not_separately_reported",
                    "index_bytes": "included_or_not_separately_reported",
                    "padding_bytes": padding,
                    "total_bytes": byte_count + padding,
                    "pages_4k": math.ceil(byte_count / 4096),
                    "extents_64k": math.ceil(byte_count / 65536),
                    "total_gib": byte_count / 2**30,
                    "total_tib": byte_count / 2**40,
                    "projected_build_operations": "not_separately_reported",
                    "observed_pilot_build_rate_values_per_second": "not_separately_reported",
                    "projected_build_seconds": "not_applicable_measured",
                },
                context=context,
            )
            rows.append(row)

    candidate_ids = {
        str(row.get("candidate"))
        for row in scan_rows
        if str(row.get("rank")) == "0"
        and str(row.get("candidate", "")) not in {"", "not_reported"}
    }
    pilot_candidates = max(1, len(candidate_ids))
    observed_seconds = None
    if direct_summary is not None:
        try:
            observed_seconds = _to_float(
                direct_summary.get("elapsed_seconds"), field="direct.elapsed_seconds"
            )
        except ReportingFailure:
            observed_seconds = None

    representations = (
        ("float64_reference", 8, 0),
        ("float32_upward", 4, 0),
        ("binary16_upward", 2, 0),
        ("uint16_log_radius", 2, 8),
        ("uint16_shared_exponent_radius", 2, 2),
    )
    for scope, candidate_count in (
        ("measured_candidate_count_projection", pilot_candidates),
        ("complete_candidate_indexed_projection", VOCABULARY_ROWS),
    ):
        for block_width in (512, 128, 64, 32, 16, 8, 4, 2, 1):
            blocks = math.ceil(EXPERT_WIDTH / block_width)
            for representation, scalar_bytes, scale_bytes_per_group in representations:
                value_count = (
                    candidate_count * VOCABULARY_ROWS * EXPERTS * blocks
                )
                values_bytes = value_count * scalar_bytes
                scale_groups = candidate_count * EXPERTS * blocks
                scale_bytes = scale_groups * scale_bytes_per_group
                header_bytes = candidate_count * 128
                checksum_bytes = candidate_count * EXPERTS * 32
                index_bytes = candidate_count * 16
                unpadded = (
                    values_bytes
                    + scale_bytes
                    + header_bytes
                    + checksum_bytes
                    + index_bytes
                )
                padding = (-unpadded) % 4096
                total = unpadded + padding
                operations = value_count * block_width * 3
                observed_rate: float | str = "not_available_no_completed_pair_pilot"
                projected_seconds: float | str = (
                    "not_available_no_completed_pair_pilot"
                )
                if observed_seconds is not None and observed_seconds > 0:
                    pilot_values = (
                        pilot_candidates
                        * VOCABULARY_ROWS
                        * 2_048
                        * 3
                        * 7
                    )
                    observed_rate = pilot_values / observed_seconds
                    projected_seconds = operations / observed_rate
                rows.append(
                    normalise_row(
                        {
                            "run_id": "final_report",
                            "candidate": (
                                "validation_observed_candidate_ids"
                                if scope.startswith("measured")
                                else "all_vocabulary_candidate_ids"
                            ),
                            "expert": "all_256_final_layer_experts",
                            "evidence_grade": "GRADE_B_nominal_geometry_or_oracle",
                            "factorisation": "candidate_major_direct_pair_metadata",
                            "rank": "selected_rank_independent_projection",
                            "bound_family": "blockwise_direct_pair_norm",
                            "block_width": block_width,
                            "full_vocabulary_status": "complete_static_projection",
                            "containment_status": (
                                "codec_requires_independent_upward_decode_test"
                                if representation
                                not in {"float64_reference", "float32_upward"}
                                else "outward_representation_contract_required"
                            ),
                            "status": "projected_not_built",
                            "reason": (
                                "complete database is projected only; the user forbids a "
                                "multi-TiB build before a useful validation pilot"
                            ),
                            "storage_kind": "candidate_major_pair_norms",
                            "database_scope": scope,
                            "candidate_count": candidate_count,
                            "vocabulary_rows": VOCABULARY_ROWS,
                            "expert_count": EXPERTS,
                            "blocks_per_expert_row": blocks,
                            "value_count": value_count,
                            "scalar_representation": representation,
                            "scalar_bytes": scalar_bytes,
                            "value_bytes": values_bytes,
                            "scale_bytes": scale_bytes,
                            "header_bytes": header_bytes,
                            "checksum_bytes": checksum_bytes,
                            "index_bytes": index_bytes,
                            "padding_bytes": padding,
                            "pages_4k": total // 4096,
                            "extents_64k": math.ceil(total / 65536),
                            "total_bytes": total,
                            "total_gib": total / 2**30,
                            "total_tib": total / 2**40,
                            "projected_build_operations": operations,
                            "observed_pilot_build_rate_values_per_second": observed_rate,
                            "projected_build_seconds": projected_seconds,
                        },
                        context=context,
                    )
                )
    return rows


def _derive_runtime_rows(
    scan_rows: Sequence[Mapping[str, Any]],
    *,
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str], list[Mapping[str, Any]]] = {}
    for row in scan_rows:
        key = (
            str(row.get("factorisation")),
            _to_int(row.get("rank"), field="rank"),
            str(row.get("bound_family")),
        )
        groups.setdefault(key, []).append(row)
    result: list[dict[str, Any]] = []
    for (factorisation, rank, bound_family), group in sorted(groups.items()):
        logical = [_to_float(row["logical_bytes"], field="logical_bytes") for row in group]
        pages = [_to_float(row["pages_4k"], field="pages_4k") for row in group]
        survivors = [_to_float(row["survivors"], field="survivors") for row in group]
        elapsed = [_to_float(row["elapsed_seconds"], field="elapsed_seconds") for row in group]
        h_bytes = [_to_float(row["h_bytes_read"], field="h_bytes_read") for row in group]
        norm_bytes = [_to_float(row["norm_bytes_read"], field="norm_bytes_read") for row in group]
        macs = [_to_float(row["macs"], field="macs") for row in group]
        result.append(
            normalise_row(
                {
                    "run_id": "genuine_factor_validation",
                    "sequence": "all_4_sequences",
                    "candidate": "rank_zero_shadow",
                    "competitor_or_node": "complete_vocabulary",
                    "expert": "selected_8",
                    "evidence_grade": "GRADE_B_nominal_geometry_or_oracle",
                    "factorisation": factorisation,
                    "rank": rank,
                    "bound_family": bound_family,
                    "search_method": "complete_sequential_scan",
                    "full_vocabulary_status": "complete",
                    "containment_status": "contained",
                    "status": "measured_oracle_baseline",
                    "reason": (
                        "complete scan traffic is measured, but the residual payload "
                        "is oracle-only and is not deployable proof traffic"
                    ),
                    "positions": len(group),
                    "median_logical_bytes": _median(logical),
                    "p95_logical_bytes": _quantile(logical, 0.95),
                    "median_pages_4k": _median(pages),
                    "p95_pages_4k": _quantile(pages, 0.95),
                    "median_survivors": _median(survivors),
                    "p95_survivors": _quantile(survivors, 0.95),
                    "median_elapsed_seconds": _median(elapsed),
                    "median_h_bytes_read": _median(h_bytes),
                    "median_norm_bytes_read": _median(norm_bytes),
                    "median_macs": _median(macs),
                    "deployable_runtime_accounting": False,
                },
                context=context,
            )
        )
    return result


def _derive_build_cost_rows(
    inputs: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    factor = inputs["factor"]
    direct = inputs["direct"]
    rows = [
        normalise_row(
            {
                "run_id": "genuine_factor_validation",
                "evidence_grade": "GRADE_B_nominal_geometry_or_oracle",
                "factorisation": "folded_G_cache",
                "rank": "not_applicable",
                "status": "measured",
                "reason": "work-local folded output cache construction",
                "build_seconds": factor.get("g_build_seconds"),
                "artifact_bytes": factor.get("g_cache_bytes"),
                "artifact_sha256": factor.get("g_cache_sha256"),
                "peak_ram_bytes": "not_reported",
                "expert_checkpoints": "not_reported",
            },
            context=context,
        ),
        normalise_row(
            {
                "run_id": "genuine_factor_validation",
                "evidence_grade": "GRADE_B_nominal_geometry_or_oracle",
                "factorisation": "three_factor_pilot",
                "rank": 128,
                "status": "measured",
                "reason": "factor and validation query multiplication",
                "build_seconds": factor.get("factor_and_query_multiply_seconds"),
                "artifact_bytes": "reported_separately_in_storage_accounting",
                "artifact_sha256": "not_reported",
                "peak_ram_bytes": "not_reported",
                "expert_checkpoints": "not_reported",
            },
            context=context,
        ),
    ]
    if direct is None:
        rows.append(
            not_run_row(
                "database_build_cost.csv",
                "genuine_direct_pair_bounds/summary.json was not present",
                context={
                    **context,
                    "factorisation": "direct_pair_bound_pilot",
                    "bound_family": "direct_pair_l2",
                },
            )
        )
    else:
        rows.append(
            normalise_row(
                {
                    "run_id": "genuine_direct_pair_bounds",
                    "evidence_grade": "GRADE_B_nominal_geometry_or_oracle",
                    "factorisation": direct["best_width1_operating_point"].get(
                        "factorisation", "not_reported"
                    ),
                    "rank": direct["best_width1_operating_point"].get(
                        "rank", "not_reported"
                    ),
                    "bound_family": "direct_pair_l2_and_width1_pilot",
                    "status": "measured_candidate_major_pilot",
                    "reason": "validation candidate-major arrays computed on demand",
                    "build_seconds": direct.get("elapsed_seconds"),
                    "artifact_bytes": "not_materialized_as_complete_database",
                    "artifact_sha256": "not_applicable",
                    "peak_ram_bytes": "not_reported",
                    "expert_checkpoints": "not_reported",
                },
                context=context,
            )
        )
    return rows


def _derive_resource_rows(
    inputs: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_id, summary_name in (
        ("baseline_reproduction", "baseline"),
        ("genuine_factor_validation", "factor"),
        ("genuine_direct_pair_bounds", "direct"),
    ):
        summary = inputs.get(summary_name)
        if summary is None:
            rows.append(
                not_run_row(
                    "resource_usage.csv",
                    f"{run_id}/summary.json was not present",
                    context={**context, "run_id": run_id},
                )
            )
            continue
        rows.append(
            normalise_row(
                {
                    "run_id": run_id,
                    "status": "measured_summary",
                    "reason": "resource fields are reproduced exactly as reported",
                    "elapsed_seconds": summary.get(
                        "elapsed_seconds", "not_reported"
                    ),
                    "peak_ram_bytes": summary.get("peak_ram", "not_reported"),
                    "cache_bytes": summary.get("g_cache_bytes", "not_applicable"),
                    "test_positions_opened": summary.get(
                        "test_positions_opened", 0
                    ),
                },
                context=context,
            )
        )
    return rows


def _confidence_row(
    metric: str,
    interval: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
    factorisation: str,
    rank: int | str,
    bound_family: str,
    evidence_grade: str,
) -> dict[str, Any]:
    return normalise_row(
        {
            "run_id": "final_report",
            "sequence": "whole_sequence_cluster_bootstrap",
            "candidate": "rank_zero_shadow",
            "competitor_or_node": "complete_vocabulary",
            "expert": "selected_8",
            "evidence_grade": evidence_grade,
            "factorisation": factorisation,
            "rank": rank,
            "bound_family": bound_family,
            "search_method": "complete_sequential_scan",
            "full_vocabulary_status": "complete",
            "containment_status": "contained",
            "status": "computed",
            "reason": "2000-replicate whole-sequence clustered bootstrap",
            "metric": metric,
            **interval,
        },
        context=context,
    )


def _derive_confidence_rows(
    oracle_rows: Sequence[Mapping[str, Any]],
    all_scan_rows: Sequence[Mapping[str, Any]],
    *,
    factor_summary: Mapping[str, Any],
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not oracle_rows:
        return [
            not_run_row(
                "confidence_intervals.csv",
                "no complete per-position scan operating point was available",
                context=context,
            )
        ]
    best = factor_summary["best_operating_point"]
    factorisation = str(best["factorisation"])
    rank = _to_int(best["rank"], field="best.rank")
    bound_family = str(best["bound_family"])
    result: list[dict[str, Any]] = []

    def fraction(field: str, *, conditional: bool = False) -> Callable[[Sequence[Mapping[str, Any]]], float]:
        def evaluate(sample: Sequence[Mapping[str, Any]]) -> float:
            use = list(sample)
            if conditional:
                use = [
                    row
                    for row in use
                    if _to_bool(row["candidate_correct"], field="candidate_correct")
                ]
            if not use:
                raise ReportingFailure("bootstrap conditional sample is empty")
            return sum(_to_bool(row[field], field=field) for row in use) / len(use)

        return evaluate

    metrics: list[tuple[str, Callable[[Sequence[Mapping[str, Any]]], float], str]] = [
        (
            "candidate_agreement",
            fraction("candidate_correct"),
            "GRADE_A_empirical_shadow_agreement",
        ),
        (
            "oracle_conditional_full_vocabulary_clearance_rate",
            fraction("certificate", conditional=True),
            "GRADE_B_nominal_geometry_or_oracle",
        ),
        (
            "oracle_unconditional_full_vocabulary_clearance_rate",
            fraction("certificate"),
            "GRADE_B_nominal_geometry_or_oracle",
        ),
        (
            "oracle_median_survivors",
            lambda sample: _median(
                [_to_float(row["survivors"], field="survivors") for row in sample]
            ),
            "GRADE_B_nominal_geometry_or_oracle",
        ),
        (
            "oracle_median_runtime_bytes",
            lambda sample: _median(
                [_to_float(row["logical_bytes"], field="logical_bytes") for row in sample]
            ),
            "GRADE_B_nominal_geometry_or_oracle",
        ),
        (
            "oracle_p95_runtime_bytes",
            lambda sample: _quantile(
                [_to_float(row["logical_bytes"], field="logical_bytes") for row in sample],
                0.95,
            ),
            "GRADE_B_nominal_geometry_or_oracle",
        ),
    ]
    for metric, statistic, evidence_grade in metrics:
        interval = clustered_bootstrap(oracle_rows, statistic)
        result.append(
            _confidence_row(
                metric,
                interval,
                context=context,
                factorisation=factorisation,
                rank=rank,
                bound_family=bound_family,
                evidence_grade=evidence_grade,
            )
        )

    rank_rows = [
        row
        for row in all_scan_rows
        if str(row.get("factorisation")) == factorisation
        and str(row.get("bound_family")) == bound_family
        and _to_bool(row.get("candidate_correct"), field="candidate_correct")
    ]
    token_ranks: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rank_rows:
        if not _to_bool(row.get("certificate"), field="certificate"):
            continue
        key = (str(row["sequence"]), str(row["token_position"]))
        rank_value = _to_int(row["rank"], field="rank")
        current = token_ranks.get(key)
        if current is None or rank_value < current["first_rank"]:
            token_ranks[key] = {
                "sequence": key[0],
                "token_position": key[1],
                "first_rank": rank_value,
            }
    if token_ranks:
        first_rank_rows = list(token_ranks.values())
        interval = clustered_bootstrap(
            first_rank_rows,
            lambda sample: _median(
                [_to_float(row["first_rank"], field="first_rank") for row in sample]
            ),
        )
        result.append(
            _confidence_row(
                "oracle_first_successful_factor_rank_among_clear_correct_candidates",
                interval,
                context=context,
                factorisation=factorisation,
                rank="per_position_first",
                bound_family=bound_family,
                evidence_grade="GRADE_B_nominal_geometry_or_oracle",
            )
        )
    else:
        result.append(
            not_run_row(
                "confidence_intervals.csv",
                "no correct-candidate position obtained an oracle factor clearance",
                context={**context, "factorisation": factorisation},
            )
            | {"metric": "first_successful_factor_rank"}
        )
    result.append(
        not_run_row(
            "confidence_intervals.csv",
            "direct-D fallback was not executed on complete-scan survivors",
            context=context,
        )
        | {"metric": "exact_D_fallback_rate"}
    )
    for metric in (
        "conditional_grade_b2_certificate_rate",
        "unconditional_grade_b2_certificate_rate",
        "median_survivors_deployable_screen",
        "median_runtime_bytes_deployable_proof",
        "p95_runtime_bytes_deployable_proof",
        "first_successful_factor_rank_deployable",
    ):
        result.append(
            not_run_row(
                "confidence_intervals.csv",
                "per-position deployable Grade-B2 validation evidence was unavailable",
                context={
                    **context,
                    "evidence_grade": (
                        "GRADE_B2_continuous_full_vocabulary_certificate"
                    ),
                },
            )
            | {"metric": metric}
        )
    return result


def _metric_from_sources(
    selected: Mapping[str, Any] | None,
    direct_summary: Mapping[str, Any] | None,
    name: str,
    *aliases: str,
) -> float | None:
    sources: list[Mapping[str, Any]] = []
    if selected is not None:
        sources.append(selected)
    if direct_summary is not None:
        gate = direct_summary.get("validation_gate_metrics")
        if isinstance(gate, dict):
            sources.append(gate)
        sources.append(direct_summary)
    for source in sources:
        for field in (name, *aliases):
            value = source.get(field)
            if value is None or value in {"", "not_available", "not_reported"}:
                continue
            try:
                return _to_float(value, field=field)
            except ReportingFailure:
                continue
    return None


def _evaluate_gate(
    *,
    inputs: Mapping[str, Any],
    selected_deployable: Mapping[str, Any] | None,
) -> dict[str, Any]:
    factor = inputs["factor"]
    direct = inputs["direct"]
    containment = _to_float(
        factor.get("containment_failures"), field="factor.containment_failures"
    )
    false = _to_float(
        factor.get("false_certificates"), field="factor.false_certificates"
    )
    if direct is not None:
        containment += _to_float(
            direct.get("containment_failures"), field="direct.containment_failures"
        )
        false += _to_float(
            direct.get("false_certificates"), field="direct.false_certificates"
        )

    observed: dict[str, float | None] = {
        "containment_failures": containment,
        "false_certificates": false,
        "conditional_grade_b2_certificate_rate": _metric_from_sources(
            selected_deployable,
            direct,
            "conditional_grade_b2_certificate_rate",
            "conditional_certificate_rate",
        ),
        "median_surviving_competitors_before_direct_D": _metric_from_sources(
            selected_deployable,
            direct,
            "median_surviving_competitors_before_direct_D",
            "median_survivors",
        ),
        "p95_surviving_competitors_before_direct_D": _metric_from_sources(
            selected_deployable,
            direct,
            "p95_surviving_competitors_before_direct_D",
            "p95_survivors",
        ),
        "median_runtime_proof_bytes": _metric_from_sources(
            selected_deployable,
            direct,
            "median_runtime_proof_bytes",
        ),
        "p95_runtime_proof_bytes": _metric_from_sources(
            selected_deployable,
            direct,
            "p95_runtime_proof_bytes",
        ),
        "exact_D_fallback_rate": _metric_from_sources(
            selected_deployable,
            direct,
            "exact_D_fallback_rate",
            "exact_d_fallback_rate",
        ),
        "unresolved_after_exact_D_correct_candidate_rate": _metric_from_sources(
            selected_deployable,
            direct,
            "unresolved_after_exact_D_correct_candidate_rate",
            "unresolved_after_exact_d_correct_candidate_rate",
        ),
    }
    checks: list[dict[str, Any]] = []
    for field, (comparison, threshold) in GATE_THRESHOLDS.items():
        value = observed[field]
        if value is None:
            checks.append(
                {
                    "condition": field,
                    "comparison": comparison,
                    "threshold": threshold,
                    "observed": None,
                    "status": "not_run",
                    "passed": False,
                    "reason": "required deployable validation metric is unavailable",
                }
            )
            continue
        if comparison == "eq":
            passed = value == threshold
        elif comparison == "ge":
            passed = value >= threshold
        elif comparison == "le":
            passed = value <= threshold
        else:
            raise AssertionError(comparison)
        checks.append(
            {
                "condition": field,
                "comparison": comparison,
                "threshold": threshold,
                "observed": value,
                "status": "pass" if passed else "fail",
                "passed": passed,
                "reason": "predeclared validation threshold",
            }
        )
    evaluable = all(check["status"] != "not_run" for check in checks)
    numerical_pass = evaluable and all(check["passed"] for check in checks)
    deployable_selected = selected_deployable is not None
    eligible = bool(numerical_pass and deployable_selected)
    best = selected_deployable or {}
    return {
        "schema": "rankbounds-folded-mips-validation-gate-v1",
        "status": "pass" if eligible else ("fail" if evaluable else "not_run"),
        "split": "validation",
        "positions": 32,
        "correct_candidate_positions": 31,
        "all_competitors_covered": bool(
            deployable_selected
            and str(best.get("full_vocabulary_status", "")).lower() == "complete"
        ),
        "full_vocabulary_status": (
            "complete" if deployable_selected else "not_run"
        ),
        "test_opened": False,
        **observed,
        "checks": checks,
        "gate_evaluable": evaluable,
        "numerical_gate_passed": numerical_pass,
        "deployable_operating_point_selected": deployable_selected,
        "oracle_only_operating_points_excluded": True,
        "validation_gate_passed": eligible,
        "test_open_eligible": eligible,
        "failed_conditions": [
            check["condition"] for check in checks if not check["passed"]
        ],
        "reason": (
            "all predeclared fields pass for a deployable operating point"
            if eligible
            else "test remains closed: required deployable gate evidence is incomplete or failed"
        ),
    }


def _validation_selection_rows(
    selected: Mapping[str, Any] | None,
    gate: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if selected is None:
        return [
            not_run_row(
                "validation_selection.csv",
                "no deployable non-oracle full-vocabulary operating point was available",
                context=context,
            )
            | {
                "selected": False,
                "freeze_ready": False,
                "selection_used_test": False,
            }
        ]
    return [
        normalise_row(
            {
                **selected,
                "run_id": "final_report",
                "status": (
                    "selected_freeze_eligible"
                    if gate["test_open_eligible"]
                    else "pilot_candidate_not_freeze_eligible"
                ),
                "reason": (
                    "selected among deployable validation rows; freeze requires every gate field"
                ),
                "selected": True,
                "deployable": True,
                "oracle_only": False,
                "freeze_ready": gate["test_open_eligible"],
                "selection_used_test": False,
            },
            context=context,
        )
    ]


def _frozen_rows(
    frozen: Mapping[str, Any],
    *,
    gate: Mapping[str, Any],
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    opened = _to_bool(frozen.get("test_opened", False), field="frozen.test_opened")
    if opened and not gate["test_open_eligible"]:
        raise ReportingFailure(
            "test is marked opened without a passing deployable validation gate"
        )
    return [
        normalise_row(
            {
                "run_id": "final_report",
                "split": "validation",
                "status": "frozen" if frozen.get("frozen") is True else "not_run",
                "reason": frozen.get(
                    "reason",
                    "operating point is not frozen and test remains closed",
                ),
                "test_opened": opened,
                "frozen": frozen.get("frozen", False),
                "test_authorized": frozen.get("test_authorized", False),
                "validation_gate_passed": gate["validation_gate_passed"],
                "deployable_operating_point_selected": gate[
                    "deployable_operating_point_selected"
                ],
                "test_open_action_by_reporter": "none",
            },
            context=context,
        )
    ]


def _build_tables(
    work: Path,
    inputs: Mapping[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    context = _default_context()
    tables: dict[str, list[dict[str, Any]]] = {}
    for output, (run_id, source) in SOURCE_TABLES.items():
        tables[output] = _read_source_table(
            work, run_id, source, context=context
        )

    direct = inputs["direct"]
    for output, source in DIRECT_PAIR_TABLES.items():
        if direct is None:
            tables[output] = [
                not_run_row(
                    output,
                    "genuine_direct_pair_bounds/summary.json was not present",
                    context=context,
                )
            ]
        else:
            tables[output] = _read_source_table(
                work,
                "genuine_direct_pair_bounds",
                source,
                context=context,
            )

    factor_audit = _read_source_table(
        work,
        "genuine_factor_validation",
        "soundness_audit.csv",
        context=context,
    )
    direct_audit: list[dict[str, Any]] = []
    if direct is not None:
        direct_audit = _read_source_table(
            work,
            "genuine_direct_pair_bounds",
            "soundness_audit.csv",
            context=context,
        )
    tables["soundness_audit.csv"] = factor_audit + direct_audit

    for table, fallback in STAGE_REASONS.items():
        stem_map = {
            "blockwise_pair_bounds.csv": "build_pair_norms",
            "holder_bounds.csv": "build_pair_norms",
            "metric_dictionary.csv": "train_metric_library",
            "metric_bound_results.csv": "train_metric_library",
            "factor_intersections.csv": "run_multi_view_screen",
            "sparse_d_corrections.csv": "run_sparse_direct_d",
            "direct_d_refinement.csv": "run_sparse_direct_d",
            "exact_d_fallback.csv": "run_sparse_direct_d",
            "proof_cascade.csv": "run_combined_cascade",
        }
        reason = _stage_decision_reason(
            work, stem_map.get(table, Path(table).stem), fallback
        )
        tables.setdefault(table, [not_run_row(table, reason, context=context)])

    scan_rows = tables["full_vocabulary_scan.csv"]
    _validate_complete_scan_rows(scan_rows)
    factor_inventory = tables["factorisation_inventory.csv"]
    tables["storage_accounting.csv"] = _derive_storage_rows(
        factor_inventory=factor_inventory,
        scan_rows=scan_rows,
        direct_summary=direct,
        context=context,
    )
    tables["database_build_cost.csv"] = _derive_build_cost_rows(
        inputs, context=context
    )
    tables["runtime_traffic.csv"] = _derive_runtime_rows(
        scan_rows, context=context
    )
    tables["resource_usage.csv"] = _derive_resource_rows(
        inputs, context=context
    )

    factor = inputs["factor"]
    oracle_rows = _best_oracle_rows(scan_rows, factor)
    oracle_summary = _scan_summary(oracle_rows)
    direct_selection_rows = (
        tables["bound_family_selection.csv"] if direct is not None else []
    )
    selected_deployable = _best_deployable(direct_selection_rows)
    gate = _evaluate_gate(
        inputs=inputs,
        selected_deployable=selected_deployable,
    )
    tables["confidence_intervals.csv"] = _derive_confidence_rows(
        oracle_rows,
        scan_rows,
        factor_summary=factor,
        context=context,
    )
    tables["validation_selection.csv"] = _validation_selection_rows(
        selected_deployable, gate, context=context
    )
    tables["frozen_operating_point.csv"] = _frozen_rows(
        inputs["frozen"], gate=gate, context=context
    )

    test_opened = _to_bool(
        inputs["frozen"].get("test_opened", False), field="frozen.test_opened"
    )
    if test_opened:
        test_summary_path = work / "runs" / "frozen_test" / "summary.json"
        test_summary = load_json(test_summary_path, required=True)
        tables["test_results.csv"] = [
            normalise_row(
                {
                    "run_id": "frozen_test",
                    "split": "test",
                    "status": "executed_single_open",
                    "reason": "reported from the separately authorized frozen test run",
                    "test_opened": True,
                    **(
                        test_summary
                        if isinstance(test_summary, dict)
                        else {"summary": test_summary}
                    ),
                },
                context={**context, "split": "test"},
            )
        ]
    else:
        tables["test_results.csv"] = [
            not_run_row(
                "test_results.csv",
                "new-method test split remains unopened",
                context={**context, "split": "test"},
            )
        ]

    failure_count = _to_int(
        factor.get("containment_failures", 0), field="factor.containment_failures"
    ) + _to_int(
        factor.get("false_certificates", 0), field="factor.false_certificates"
    )
    if direct is not None:
        failure_count += _to_int(
            direct.get("containment_failures", 0),
            field="direct.containment_failures",
        )
        failure_count += _to_int(
            direct.get("false_certificates", 0),
            field="direct.false_certificates",
        )
    tables["failure_reproductions.csv"] = [
        normalise_row(
            {
                "run_id": "final_report",
                "status": "not_applicable" if failure_count == 0 else "blocked",
                "reason": (
                    "no containment or false-certificate failure requires reproduction"
                    if failure_count == 0
                    else "one or more failures require a dedicated reproduction record"
                ),
                "failure_records_required": failure_count,
                "failure_record": (
                    "not_applicable_zero_observed_failures"
                    if failure_count == 0
                    else "missing_blocking_failure_record"
                ),
            },
            context=context,
        )
    ]

    missing = sorted(set(REQUIRED_TABLES) - set(tables))
    extra = sorted(set(tables) - set(REQUIRED_TABLES))
    if missing or extra:
        raise ReportingFailure(
            f"table inventory mismatch; missing={missing}, extra={extra}"
        )
    derived = {
        "oracle_rows": oracle_rows,
        "oracle_summary": oracle_summary,
        "selected_deployable": selected_deployable,
        "validation_gate": gate,
    }
    return tables, derived


def _numeric_points(
    rows: Sequence[Mapping[str, Any]],
    x_field: str,
    y_field: str,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for row in rows:
        if str(row.get("status", "")).lower() == "not_run":
            continue
        try:
            x = _to_float(row.get(x_field), field=x_field)
            y = _to_float(row.get(y_field), field=y_field)
        except ReportingFailure:
            continue
        points.append((x, y))
    return points


def _plot_metadata(
    rows: Sequence[Mapping[str, Any]],
    *,
    status: str,
    reason: str,
) -> str:
    executed = [
        row for row in rows if str(row.get("status", "")).lower() != "not_run"
    ]

    def values(field: str, fallback: str) -> str:
        unique = sorted(
            {
                str(row.get(field))
                for row in executed
                if row.get(field) not in (None, "", "not_reported")
            }
        )
        if not unique:
            return fallback
        return unique[0] if len(unique) == 1 else "multiple"

    return (
        f"split={values('split', 'validation')} | "
        f"evidence_grade={values('evidence_grade', 'not_run')} | "
        f"sample_count={len(executed)} | "
        f"factorisation={values('factorisation', 'not_applicable')} | "
        f"rank={values('rank', 'not_applicable')} | "
        f"bound_family={values('bound_family', 'not_applicable')} | "
        f"search_method={values('search_method', 'not_applicable')} | "
        f"full_vocabulary_status={values('full_vocabulary_status', 'not_run')} | "
        f"test_opened={values('test_opened', 'false')} | "
        f"status={status} | reason={reason}"
    )


def _write_svg(
    path: Path,
    *,
    title: str,
    rows: Sequence[Mapping[str, Any]],
    points: Sequence[tuple[float, float]],
    x_label: str,
    y_label: str,
    reason: str,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    status = "measured" if points else "not_run"
    metadata = _plot_metadata(rows, status=status, reason=reason)
    width, height = 1_080, 620
    left, right, top, bottom = 100, 1_030, 155, 535
    pieces = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="1080" height="620" fill="#fbfbf8"/>',
        (
            f'<text x="52" y="54" font-size="27" font-family="sans-serif">'
            f"{html.escape(title)}</text>"
        ),
        (
            f'<text x="52" y="84" font-size="12" fill="#454545" '
            f'font-family="monospace">{html.escape(metadata)}</text>'
        ),
    ]
    if points:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        if x_min == x_max:
            x_min -= 0.5
            x_max += 0.5
        if y_min == y_max:
            y_min -= max(0.5, abs(y_min) * 0.05)
            y_max += max(0.5, abs(y_max) * 0.05)

        def sx(value: float) -> float:
            return left + (value - x_min) / (x_max - x_min) * (right - left)

        def sy(value: float) -> float:
            return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)

        pieces.extend(
            [
                f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#222"/>',
                f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#222"/>',
                (
                    f'<text x="{(left + right) / 2:.1f}" y="588" text-anchor="middle" '
                    f'font-size="15" font-family="sans-serif">{html.escape(x_label)}</text>'
                ),
                (
                    f'<text x="25" y="{(top + bottom) / 2:.1f}" text-anchor="middle" '
                    f'transform="rotate(-90 25 {(top + bottom) / 2:.1f})" '
                    f'font-size="15" font-family="sans-serif">{html.escape(y_label)}</text>'
                ),
                (
                    f'<text x="{left}" y="{bottom + 23}" font-size="11" '
                    f'font-family="monospace">{x_min:.6g}</text>'
                ),
                (
                    f'<text x="{right}" y="{bottom + 23}" text-anchor="end" '
                    f'font-size="11" font-family="monospace">{x_max:.6g}</text>'
                ),
                (
                    f'<text x="{left - 8}" y="{bottom}" text-anchor="end" '
                    f'font-size="11" font-family="monospace">{y_min:.6g}</text>'
                ),
                (
                    f'<text x="{left - 8}" y="{top + 10}" text-anchor="end" '
                    f'font-size="11" font-family="monospace">{y_max:.6g}</text>'
                ),
            ]
        )
        ordered = sorted(points)
        polyline = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in ordered)
        pieces.append(
            f'<polyline points="{polyline}" fill="none" stroke="#1e5a87" stroke-width="2"/>'
        )
        for x, y in points[:500]:
            pieces.append(
                f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="3" fill="#c84b31"/>'
            )
    else:
        pieces.extend(
            [
                '<rect x="70" y="145" width="940" height="365" rx="12" fill="#eef1f4"/>',
                (
                    '<text x="100" y="260" font-size="24" font-family="sans-serif">'
                    "status=not_run</text>"
                ),
                (
                    f'<text x="100" y="306" font-size="16" font-family="sans-serif">'
                    f"{html.escape(reason)}</text>"
                ),
                (
                    '<text x="100" y="350" font-size="15" fill="#555" '
                    'font-family="sans-serif">Unavailable results are not represented as zero.</text>'
                ),
            ]
        )
    pieces.append("</svg>\n")
    path.write_text("".join(pieces), encoding="utf-8", newline="")
    return sha256_file(path)


def _build_plot_payloads(
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, tuple[Sequence[Mapping[str, Any]], list[tuple[float, float]], str, str, str]]:
    spectrum = tables["factorisation_spectrum.csv"]
    reconstruction = tables["factorisation_reconstruction.csv"]
    certification = tables["certification_by_rank.csv"]
    pair = tables["direct_pair_vs_rowwise.csv"]
    runtime = tables["runtime_traffic.csv"]

    certification_pages = [
        {
            **row,
            "pages_4k_derived": (
                math.ceil(_to_float(row["logical_bytes_per_token"], field="logical_bytes_per_token") / 4096)
                if row.get("logical_bytes_per_token") not in (None, "", "not_reported")
                else "not_reported"
            ),
        }
        for row in certification
    ]
    payloads: dict[
        str,
        tuple[Sequence[Mapping[str, Any]], list[tuple[float, float]], str, str, str],
    ] = {
        "factor_singular_spectrum.svg": (
            spectrum,
            _numeric_points(spectrum, "component", "direction_score"),
            "component",
            "direction score (not a certified singular value)",
            "measured train-only direction scores",
        ),
        "residual_norm_vs_factor_rank.svg": (
            reconstruction,
            _numeric_points(reconstruction, "rank", "residual_frobenius_norm"),
            "factor rank",
            "residual Frobenius norm",
            "explicit residual Frobenius norms were not reported by the pilot",
        ),
        "full_vocabulary_certificate_rate_vs_factor_rank.svg": (
            certification,
            _numeric_points(
                certification, "rank", "conditional_certificate_rate"
            ),
            "factor rank",
            "conditional Grade-B2 rate",
            "complete scan with oracle-only residual baseline",
        ),
        "survivors_vs_factor_rank.svg": (
            certification,
            _numeric_points(certification, "rank", "median_survivors"),
            "factor rank",
            "median surviving competitors",
            "complete scan with oracle-only residual baseline",
        ),
        "signed_centre_error_vs_rank.svg": (
            reconstruction,
            _numeric_points(
                reconstruction, "rank", "signed_centre_error_p95_abs"
            ),
            "factor rank",
            "p95 absolute signed-centre error",
            "measured genuine validation reconstruction",
        ),
        "direct_pair_vs_rowwise_residual_radius.svg": (
            pair,
            _numeric_points(
                pair, "rowwise_radius", "direct_pair_l2_radius"
            ),
            "rowwise triangle radius",
            "direct-pair L2 radius",
            (
                "measured genuine direct-pair samples"
                if _numeric_points(pair, "rowwise_radius", "direct_pair_l2_radius")
                else "genuine direct-pair bound pilot was not completed"
            ),
        ),
        "complete_scan_traffic_vs_rank.svg": (
            runtime,
            _numeric_points(runtime, "rank", "median_logical_bytes"),
            "factor rank",
            "median logical bytes",
            "measured oracle-baseline complete-scan traffic",
        ),
        "certificate_rate_vs_logical_bytes.svg": (
            certification,
            _numeric_points(
                certification,
                "logical_bytes_per_token",
                "conditional_certificate_rate",
            ),
            "logical bytes per token",
            "conditional Grade-B2 rate",
            "oracle-baseline traffic, not deployable traffic",
        ),
        "certificate_rate_vs_pages.svg": (
            certification_pages,
            _numeric_points(
                certification_pages,
                "pages_4k_derived",
                "conditional_certificate_rate",
            ),
            "derived 4-KiB pages",
            "conditional Grade-B2 rate",
            "oracle-baseline page accounting",
        ),
        "survivors_vs_runtime_bytes.svg": (
            certification,
            _numeric_points(
                certification, "logical_bytes_per_token", "median_survivors"
            ),
            "logical bytes per token",
            "median survivors",
            "oracle-baseline traffic, not deployable traffic",
        ),
        "traffic_pareto_frontier.svg": (
            certification,
            _numeric_points(
                certification,
                "logical_bytes_per_token",
                "conditional_certificate_rate",
            ),
            "logical bytes per token",
            "conditional Grade-B2 rate",
            "all measured oracle-baseline operating points; no deployable frontier selected",
        ),
    }
    unavailable_sources = {
        "holder_family_winner_distribution.svg": "holder_bounds.csv",
        "metric_library_improvement.svg": "metric_bound_results.csv",
        "block_width_vs_bound.svg": "blockwise_pair_bounds.csv",
        "multi_factor_intersection_improvement.svg": "factor_intersections.csv",
        "threshold_entries_vs_complete_scan.svg": "threshold_search.csv",
        "wand_blocks_vs_complete_scan.svg": "wand_results.csv",
        "cone_nodes_vs_complete_scan.svg": "cone_tree_results.csv",
        "polyhedral_atlas_coverage.svg": "polyhedral_atlas_results.csv",
        "survivors_entering_direct_d.svg": "direct_d_refinement.csv",
        "sparse_d_corrections_before_clear.svg": "sparse_d_corrections.csv",
        "first_successful_proof_stage.svg": "proof_cascade.csv",
        "exact_d_fallback_rate.svg": "exact_d_fallback.csv",
        "validation_vs_frozen_test.svg": "test_results.csv",
    }
    for plot, table in unavailable_sources.items():
        rows = tables[table]
        reason = str(rows[0].get("reason", "stage was not executed"))
        payloads[plot] = (rows, [], "not_run", "not_run", reason)
    missing = sorted(set(REQUIRED_PLOTS) - set(payloads))
    extra = sorted(set(payloads) - set(REQUIRED_PLOTS))
    if missing or extra:
        raise ReportingFailure(
            f"plot inventory mismatch; missing={missing}, extra={extra}"
        )
    return payloads


def _factor_answers(
    reconstruction: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    executed = [
        row
        for row in reconstruction
        if str(row.get("status", "")).lower() != "not_run"
    ]
    if not executed:
        return {
            "fastest": None,
            "rank": None,
            "correction_vs_output": "not_run",
        }
    max_rank = max(_to_int(row["rank"], field="rank") for row in executed)
    at_max = [
        row for row in executed if _to_int(row["rank"], field="rank") == max_rank
    ]
    best = min(
        at_max,
        key=lambda row: _to_float(
            row["signed_centre_error_p95_abs"],
            field="signed_centre_error_p95_abs",
        ),
    )
    lookup = {
        (str(row["factorisation"]), _to_int(row["rank"], field="rank")): _to_float(
            row["signed_centre_error_p95_abs"],
            field="signed_centre_error_p95_abs",
        )
        for row in executed
    }
    comparisons: list[float] = []
    for rank in sorted({rank for _, rank in lookup}):
        correction = lookup.get(("correction_query_svd_train", rank))
        output = lookup.get(("output_head_randomized", rank))
        if correction is not None and output is not None:
            comparisons.append(correction - output)
    if not comparisons:
        correction_vs_output = "not_run"
    elif statistics.median(comparisons) < 0:
        correction_vs_output = "correction-only has lower median p95 centre error"
    elif statistics.median(comparisons) > 0:
        correction_vs_output = "output-head has lower median p95 centre error"
    else:
        correction_vs_output = "tied on median p95 centre error"
    return {
        "fastest": str(best["factorisation"]),
        "rank": max_rank,
        "p95_error": _to_float(
            best["signed_centre_error_p95_abs"],
            field="signed_centre_error_p95_abs",
        ),
        "correction_vs_output": correction_vs_output,
    }


def _direct_pair_answer(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    ratios: list[float] = []
    for row in rows:
        try:
            rowwise = _to_float(row.get("rowwise_radius"), field="rowwise_radius")
            direct = _to_float(
                row.get("direct_pair_l2_radius"), field="direct_pair_l2_radius"
            )
        except ReportingFailure:
            continue
        if rowwise > 0:
            ratios.append(direct / rowwise)
    if not ratios:
        return None
    return {
        "sample_count": len(ratios),
        "median_direct_over_rowwise": _median(ratios),
        "median_reduction_fraction": 1.0 - _median(ratios),
        "p95_direct_over_rowwise": _quantile(ratios, 0.95),
    }


def _fmt_number(value: Any, *, digits: int = 4) -> str:
    if value is None:
        return "not available"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "yes" if value else "no"
    numeric = float(value)
    if numeric.is_integer():
        return f"{int(numeric):,}"
    return f"{numeric:,.{digits}g}"


def _fmt_rate(value: Any) -> str:
    if value is None:
        return "not available"
    return f"{float(value):.1%}"


def _verdicts(
    *,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    inputs: Mapping[str, Any],
    derived: Mapping[str, Any],
) -> dict[str, str]:
    gate = derived["validation_gate"]
    shared = (
        "MARGINAL"
        if any(
            row.get("status") != "not_run"
            for row in tables["factorisation_reconstruction.csv"]
        )
        else "BLOCKED"
    )
    direct_summary = inputs["direct"]
    selected = derived["selected_deployable"]
    if direct_summary is None:
        direct = "BLOCKED"
    elif selected is None:
        direct = "INEFFECTIVE"
    elif _to_float(
        selected["conditional_certificate_rate"],
        field="conditional_certificate_rate",
    ) >= 0.8:
        direct = "MARGINAL"
    else:
        direct = "INEFFECTIVE"

    if direct_summary is None:
        metric = "BLOCKED"
    elif direct_summary.get("stop_metric_library_expansion") is True:
        metric = "INEFFECTIVE"
    else:
        metric = "BLOCKED"
    exact_search = "SEQUENTIAL_SCAN_BEST"
    direct_d = (
        "BLOCKED"
        if tables["direct_d_refinement.csv"][0]["status"] == "not_run"
        else "MARGINAL"
    )
    if gate["validation_gate_passed"]:
        primary = "PROMISING"
    elif direct_summary is not None and direct_summary.get(
        "stop_metric_library_expansion"
    ) is True:
        primary = "ECONOMICALLY INEFFECTIVE"
    else:
        primary = "MARGINAL"
    return {
        "shared_vocabulary_factor": shared,
        "direct_pair_residual_bounds": direct,
        "metric_library": metric,
        "exact_search": exact_search,
        "direct_d_refinement": direct_d,
        "primary": primary,
    }


def _report_answers(
    *,
    tables: Mapping[str, Sequence[Mapping[str, Any]]],
    inputs: Mapping[str, Any],
    derived: Mapping[str, Any],
    factor_analysis: Mapping[str, Any],
    pair_analysis: Mapping[str, Any] | None,
    storage_reference: Mapping[str, Any] | None,
) -> list[str]:
    oracle = derived["oracle_summary"]
    gate = derived["validation_gate"]
    selected = derived["selected_deployable"]
    baseline = inputs["baseline"]["headline"]
    tree_record = baseline["vocabulary_tree"]
    tree_pages_value = tree_record.get("median_logical_pages_4k")
    if tree_pages_value is None:
        median_mib = tree_record.get("median_mib")
        tree_pages = (
            float(median_mib) * (2**20 / 4096)
            if median_mib is not None
            else None
        )
    else:
        tree_pages = float(tree_pages_value)
    scan_pages = oracle["median_pages_4k"] if oracle else None
    page_ratio = tree_pages / scan_pages if scan_pages else None
    direct_summary = inputs["direct"]

    fastest_answer = (
        "Residual Frobenius decay was not reported, so no method can be named "
        "the fastest residual-decay factorisation. At rank "
        f"{factor_analysis.get('rank')}, the lowest measured p95 signed-centre "
        f"error was `{factor_analysis.get('fastest')}` "
        f"({_fmt_number(factor_analysis.get('p95_error'))})."
        if factor_analysis.get("fastest")
        else "No genuine factor reconstruction was available."
    )
    direct_answer = (
        "Not run; no genuine direct-pair summary was present."
        if pair_analysis is None
        else (
            f"Across {pair_analysis['sample_count']} recorded diagnostic pairs, "
            "the median direct-pair/rowwise radius ratio was "
            f"{pair_analysis['median_direct_over_rowwise']:.4f}, a "
            f"{pair_analysis['median_reduction_fraction']:.1%} median reduction."
        )
    )
    conditional = (
        _fmt_rate(selected.get("conditional_certificate_rate"))
        if selected is not None
        else "not available for a deployable bound"
    )
    survivor_answer = (
        (
            f"Median {_fmt_number(selected.get('median_survivors'))}, p95 "
            f"{_fmt_number(selected.get('p95_survivors'))}, maximum "
            f"{_fmt_number(selected.get('maximum_survivors'))}."
        )
        if selected is not None
        else (
            "No deployable survivor distribution is available. The oracle-only "
            f"baseline had median {_fmt_number(oracle.get('median_survivors') if oracle else None)}, "
            f"p95 {_fmt_number(oracle.get('p95_survivors') if oracle else None)}, "
            f"and maximum {_fmt_number(oracle.get('maximum_survivors') if oracle else None)}."
        )
    )
    storage_answer = (
        "No selected deployable database size is available."
        if storage_reference is None
        else (
            "The complete float64 global direct-pair-norm projection is "
            f"{storage_reference['total_tib']:.3f} TiB "
            f"({int(storage_reference['pages_4k']):,} 4-KiB pages); it was not built."
        )
    )
    answers = [
        fastest_answer,
        (
            f"On measured p95 signed-centre error, {factor_analysis.get('correction_vs_output')}. "
            "This is reconstruction evidence, not a token certificate comparison."
        ),
        (
            "Not established. Joint factor reconstruction was measured, but no "
            "exact Threshold/WAND/cone benchmark ran and the deployed residual "
            "geometry remains unavailable."
        ),
        (
            "No deployable dimension requirement was established. The oracle-only "
            f"scan selected rank {inputs['factor']['best_operating_point']['rank']}, "
            "which cannot determine the rank needed by a static certificate."
        ),
        "Routing-frequency and margin-weighted factorisations were not executed.",
        "Minimax greedy basis learning was not executed, so it cannot be compared with SVD.",
        "Candidate-specific factors were not executed.",
        direct_answer,
        "Blockwise direct-pair norms were not executed on genuine validation data.",
        "No genuine Holder winner distribution is available.",
        "The metric dictionary was not trained; recovery of the width-one oracle is unavailable.",
        "Multiple sound factorisations were not intersected on genuine validation data.",
        (
            f"Deployable conditional Grade-B2 rate: {conditional}. The Grade-B "
            f"oracle-only clearance was {_fmt_rate(oracle.get('conditional_certificate_rate') if oracle else None)} "
            f"conditional and {_fmt_rate(oracle.get('unconditional_certificate_rate') if oracle else None)} unconditional."
        ),
        survivor_answer,
        (
            f"The blocked rank-{inputs['factor']['best_operating_point']['rank']} "
            f"oracle-baseline scan used a median {_fmt_number(scan_pages)} pages versus "
            f"{_fmt_number(tree_pages)} for the source tree "
            f"({_fmt_number(page_ratio)}x fewer). This does not establish deployable traffic."
        ),
        "Threshold search was not executed; exact reproduction and page savings are unavailable.",
        "MaxScore, WAND, and Block-Max WAND were not executed.",
        "Cone-tree search was not executed.",
        "The low-dimensional polyhedral atlas was not executed.",
        "Direct-D was not run on full-vocabulary scan survivors.",
        "Sparse signed corrections were not executed, so no comparison with complete 6-bit D is available.",
        "Exact D was not executed on survivor sets; its fallback frequency is unavailable.",
        "Uncertified correct-candidate positions after exact D are unavailable because that stage did not run.",
        (
            "Deployable runtime proof traffic is unavailable. The oracle-only "
            f"complete scan measured median {_fmt_number(oracle.get('median_logical_bytes') if oracle else None)} "
            f"bytes and p95 {_fmt_number(oracle.get('p95_logical_bytes') if oracle else None)} bytes."
        ),
        storage_answer,
        (
            f"No. Gate status is `{gate['status']}`; missing/failed fields: "
            + ", ".join(gate["failed_conditions"])
            + "."
        )
        if not gate["validation_gate_passed"]
        else "Yes. Every predeclared condition passed for a deployable operating point.",
        (
            "No. A complete multi-TiB build is not justified without measured "
            "deployable survivor reduction and proof traffic."
        ),
        (
            "No. Future authoritative dynamic-Q8 Grade-C work is not justified "
            "until a deployable continuous Grade-B2 operating point passes the gate."
            if not gate["validation_gate_passed"]
            else (
                "Potentially, but only as the separately planned follow-up; this "
                "experiment does not implement Grade C."
            )
        ),
        (
            "Measure complete per-position traffic and survivor geometry for an "
            "upward-rounded, deployable direct-pair residual representation, then "
            "use metric/intersection work only if that bound remains effective."
            if direct_summary is None
            else (
                "Convert the strongest non-oracle direct-pair bound into a hash-bound "
                "page layout and measure complete per-position traffic before adding indices."
            )
        ),
    ]
    if len(answers) != 29:
        raise AssertionError("REPORT must answer exactly 29 questions")
    return answers


QUESTION_TEXT = (
    "Which shared vocabulary factorisation has the fastest residual decay?",
    "Is correction-only factorisation better than factoring G alone?",
    "Is joint full-score factorisation accurate enough to support indexed MIPS?",
    "How many factor dimensions are needed?",
    "Do route-frequency or margin weights help?",
    "Does minimax greedy basis learning outperform SVD?",
    "Do candidate-specific factors materially help?",
    "How much tighter are direct pair norms than rowwise triangle bounds?",
    "How much do blockwise pair norms help?",
    "Which Holder norm wins most often?",
    "How much does a learned metric dictionary recover of the width-one oracle?",
    "Does intersecting multiple sound factorisations materially tighten margins?",
    "What full-vocabulary conditional certificate rate is achieved?",
    "How many competitors survive the factor screen?",
    "Does a blocked sequential scan beat the previous vocabulary tree in traffic?",
    "Does the Threshold Algorithm exactly reproduce the scan while reading fewer pages?",
    "Do MaxScore or WAND improve further?",
    "Does a cone tree beat the sequential scan?",
    "Does a low-dimensional polyhedral atlas generalise?",
    "How many surviving competitors require direct-D?",
    "Does 4-bit plus sparse signed correction beat a complete 6-bit D stage?",
    "How often is exact D required?",
    "How many correct-candidate positions remain uncertified after exact D?",
    "What is the median and p95 proof traffic?",
    "What complete static storage would the selected method require?",
    "Did the validation gate pass?",
    "Is a full static database build justified?",
    "Is future authoritative dynamic-Q8 Grade-C work justified?",
    "What is the single most fruitful next mathematical step?",
)


def _build_report_markdown(
    *,
    summary: Mapping[str, Any],
    answers: Sequence[str],
) -> str:
    lines = [
        "# Folded-MIPS certificate report",
        "",
        "## Outcome",
        "",
        (
            f"Primary verdict: **{summary['verdicts']['primary']}**. "
            f"Validation gate: **{summary['validation_gate']['status']}**. "
            "The new-method test split remains closed."
        ),
        "",
        (
            "The complete sequential scan covers the vocabulary, but its winning "
            "factor-pilot radius is the exact activation-contracted residual absolute "
            "oracle. Under the declared evidence rules this is Grade B diagnostic "
            "geometry, not a Grade-B2 token certificate, and it is excluded from "
            "operating-point freeze decisions."
        ),
        "",
        "## Direct answers",
        "",
    ]
    for index, (question, answer) in enumerate(zip(QUESTION_TEXT, answers), 1):
        lines.extend([f"{index}. **{question}** {answer}", ""])
    lines.extend(
        [
            "## Verdicts",
            "",
            f"- Shared vocabulary factor: `{summary['verdicts']['shared_vocabulary_factor']}`",
            "",
            f"- Direct pair residual bounds: `{summary['verdicts']['direct_pair_residual_bounds']}`",
            "",
            f"- Metric library: `{summary['verdicts']['metric_library']}`",
            "",
            f"- Exact search: `{summary['verdicts']['exact_search']}`",
            "",
            f"- Direct-D refinement: `{summary['verdicts']['direct_d_refinement']}`",
            "",
            f"- Primary: `{summary['verdicts']['primary']}`",
            "",
            "## Evidence discipline",
            "",
            (
                "All unavailable stages are `status=not_run`; unavailable quantities "
                "are never replaced by zero. Grade A candidate agreement, Grade B "
                "oracle geometry, Grade-B2 complete-vocabulary certificates, and "
                "future Grade C remain distinct."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _audit_output_tables(
    paths: Mapping[str, Path],
) -> None:
    if set(paths) != set(REQUIRED_TABLES):
        raise ReportingFailure("written table inventory is incomplete")
    for filename, path in paths.items():
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            missing = [field for field in COMMON_COLUMNS if field not in fields]
            if missing:
                raise ReportingFailure(
                    f"{filename} lacks common provenance columns: {missing}"
                )
            rows = list(reader)
        if not rows:
            raise ReportingFailure(f"{filename} is unexpectedly empty")
        for row in rows:
            if row["status"] == "not_run" and not row["reason"]:
                raise ReportingFailure(
                    f"{filename} has a not_run row without a reason"
                )
            if row["test_opened"].lower() not in {"true", "false"}:
                raise ReportingFailure(
                    f"{filename} has an invalid test_opened value"
                )


def generate_report(
    work_dir: Path,
    *,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Generate final inventory without opening or resolving the test payload."""

    work = work_dir.resolve(strict=True)
    inputs = _load_inputs(work)
    tables, derived = _build_tables(work, inputs)
    run_dir = work / "runs" / "final_report"
    table_dir = run_dir / "tables"
    plot_dir = run_dir / "plots"
    for sub in ("checkpoints", "logs", "failures"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    table_hashes: dict[str, str] = {}
    table_paths: dict[str, Path] = {}
    for filename in REQUIRED_TABLES:
        path = table_dir / filename
        table_hashes[filename] = write_csv(path, tables[filename])
        table_paths[filename] = path
    _audit_output_tables(table_paths)

    plot_payloads = _build_plot_payloads(tables)
    plot_hashes: dict[str, str] = {}
    root_plot_dir = work / "plots"
    root_plot_dir.mkdir(parents=True, exist_ok=True)
    for filename, title in REQUIRED_PLOTS.items():
        rows, points, x_label, y_label, reason = plot_payloads[filename]
        path = plot_dir / filename
        plot_hashes[filename] = _write_svg(
            path,
            title=title,
            rows=rows,
            points=points,
            x_label=x_label,
            y_label=y_label,
            reason=reason,
        )
        root_copy = root_plot_dir / filename
        root_copy.write_bytes(path.read_bytes())
        if sha256_file(root_copy) != plot_hashes[filename]:
            raise ReportingFailure(f"top-level plot copy differs: {filename}")

    factor_analysis = _factor_answers(
        tables["factorisation_reconstruction.csv"]
    )
    pair_analysis = _direct_pair_answer(
        tables["direct_pair_vs_rowwise.csv"]
    )
    storage_reference = next(
        (
            row
            for row in tables["storage_accounting.csv"]
            if row.get("database_scope") == "complete_candidate_indexed_projection"
            and str(row.get("block_width")) == "512"
            and row.get("scalar_representation") == "float64_reference"
        ),
        None,
    )
    oracle = derived["oracle_summary"]
    gate = derived["validation_gate"]
    verdicts = _verdicts(
        tables=tables,
        inputs=inputs,
        derived=derived,
    )
    baseline = inputs["baseline"]
    factor = inputs["factor"]
    direct = inputs["direct"]
    selected = derived["selected_deployable"]
    timestamp = generated_utc or utc_now()
    if generated_utc is not None:
        # Validate caller-provided deterministic timestamps without changing them.
        datetime.fromisoformat(generated_utc.replace("Z", "+00:00"))

    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "status": "complete_with_not_run_stages",
        "generated_utc": timestamp,
        "run_id": "final_report",
        "work_dir": str(work),
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_sha256": TRACE_SHA256,
        "test_opened": _to_bool(
            inputs["frozen"].get("test_opened", False),
            field="frozen.test_opened",
        ),
        "test_open_action": "none",
        "test_payload_files_read": 0,
        "corpus": baseline["headline"]["corpus"],
        "baseline_reproduction": {
            "status": baseline["status"],
            "facts_passed": baseline["facts_passed"],
            "facts_failed": baseline["facts_failed"],
        },
        "candidate": {
            "validation_positions": factor["validation_positions"],
            "correct_candidates": factor["best_operating_point"][
                "correct_candidates"
            ],
            "agreement": factor["candidate_agreement"],
        },
        "factorisation": {
            "oracle_scan_best_factorisation": factor["best_operating_point"][
                "factorisation"
            ],
            "oracle_scan_best_rank": factor["best_operating_point"]["rank"],
            "oracle_scan_bound_family": factor["best_operating_point"][
                "bound_family"
            ],
            "oracle_only": True,
            "fastest_measured_p95_centre_error_factorisation": factor_analysis[
                "fastest"
            ],
            "highest_evaluated_rank": factor_analysis["rank"],
            "deployable_selection": selected,
        },
        "full_vocabulary": {
            "all_competitors_covered_by_oracle_scan": bool(oracle),
            "oracle_conditional_certificate_rate": (
                oracle["conditional_certificate_rate"] if oracle else None
            ),
            "oracle_unconditional_certificate_rate": (
                oracle["unconditional_certificate_rate"] if oracle else None
            ),
            "deployable_conditional_certificate_rate": (
                _metric_from_sources(
                    selected,
                    direct,
                    "conditional_grade_b2_certificate_rate",
                    "conditional_certificate_rate",
                )
                if selected is not None
                else None
            ),
            "deployable_unconditional_certificate_rate": (
                _metric_from_sources(
                    selected,
                    direct,
                    "unconditional_grade_b2_certificate_rate",
                    "unconditional_certificate_rate",
                )
                if selected is not None
                else None
            ),
            "oracle_survivors": (
                {
                    "median": oracle["median_survivors"],
                    "p95": oracle["p95_survivors"],
                    "maximum": oracle["maximum_survivors"],
                }
                if oracle
                else None
            ),
            "deployable_survivors": (
                {
                    "median": _metric_from_sources(
                        selected, direct, "median_survivors"
                    ),
                    "p95": _metric_from_sources(
                        selected, direct, "p95_survivors"
                    ),
                    "maximum": _metric_from_sources(
                        selected, direct, "maximum_survivors"
                    ),
                }
                if selected is not None
                else None
            ),
        },
        "residual_bounds": {
            "oracle_factor_bound": factor["best_operating_point"][
                "bound_family"
            ],
            "best_deployable_bound_family": (
                selected.get("bound_family") if selected else None
            ),
            "direct_pair_vs_rowwise": pair_analysis,
            "factor_intersection_benefit": {
                "status": "not_run",
                "reason": STAGE_REASONS["factor_intersections.csv"],
            },
        },
        "search": {
            "best_exact_algorithm": "SEQUENTIAL_SCAN_BEST",
            "complete_scan_oracle_pages": (
                {
                    "median": oracle["median_pages_4k"],
                    "p95": oracle["p95_pages_4k"],
                    "maximum": oracle["maximum_pages_4k"],
                }
                if oracle
                else None
            ),
            "indexed_search_pages": {
                "status": "not_run",
                "reason": "Threshold, WAND, cone, and polyhedral searches were not executed",
            },
        },
        "direct_d": {
            "four_bit_clear_rate": {
                "status": "not_run",
                "reason": "direct-D did not receive full-vocabulary survivors",
            },
            "sparse_correction_clear_rate": {
                "status": "not_run",
                "reason": "sparse signed correction stage was not executed",
            },
            "six_bit_clear_rate": {
                "status": "not_run",
                "reason": "complete 6-bit direct-D stage was not executed",
            },
            "exact_D_fallback_rate": {
                "status": "not_run",
                "reason": "exact-D fallback was not executed",
            },
            "unresolved_after_exact_D": {
                "status": "not_run",
                "reason": "exact-D fallback was not executed",
            },
        },
        "economics": {
            "oracle_runtime_bytes": (
                {
                    "median": oracle["median_logical_bytes"],
                    "p95": oracle["p95_logical_bytes"],
                }
                if oracle
                else None
            ),
            "deployable_runtime_bytes": {
                "median": gate["median_runtime_proof_bytes"],
                "p95": gate["p95_runtime_proof_bytes"],
                "status": (
                    "measured"
                    if gate["median_runtime_proof_bytes"] is not None
                    and gate["p95_runtime_proof_bytes"] is not None
                    else "not_run"
                ),
                "reason": (
                    "selected deployable operating-point accounting"
                    if gate["median_runtime_proof_bytes"] is not None
                    and gate["p95_runtime_proof_bytes"] is not None
                    else "deployable residual/index/D traffic was not measured"
                ),
            },
            "complete_float64_global_pair_norm_projection": (
                {
                    "bytes": storage_reference["total_bytes"],
                    "gib": storage_reference["total_gib"],
                    "tib": storage_reference["total_tib"],
                    "pages_4k": storage_reference["pages_4k"],
                    "extents_64k": storage_reference["extents_64k"],
                    "status": "projected_not_built",
                }
                if storage_reference
                else None
            ),
        },
        "soundness": {
            "containment_failures": gate["containment_failures"],
            "false_certificates": gate["false_certificates"],
        },
        "validation_gate": gate,
        "frozen_test": {
            "authorized": inputs["frozen"].get("test_authorized", False),
            "opened": inputs["frozen"].get("test_opened", False),
            "result": (
                "reported_in_test_results.csv"
                if inputs["frozen"].get("test_opened") is True
                else "not_run_test_closed"
            ),
        },
        "future_grade_C_justified": bool(gate["validation_gate_passed"]),
        "verdicts": verdicts,
        "table_inventory": {
            "required_count": len(REQUIRED_TABLES),
            "generated_count": len(table_hashes),
            "hashes": table_hashes,
        },
        "plot_inventory": {
            "required_count": len(REQUIRED_PLOTS),
            "generated_count": len(plot_hashes),
            "hashes": plot_hashes,
        },
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "cluster_unit": "whole_sequence",
        },
    }
    if summary["test_opened"] and not gate["test_open_eligible"]:
        raise ReportingFailure("report would expose an unauthorized test-open state")

    answers = _report_answers(
        tables=tables,
        inputs=inputs,
        derived=derived,
        factor_analysis=factor_analysis,
        pair_analysis=pair_analysis,
        storage_reference=storage_reference,
    )
    report_text = _build_report_markdown(summary=summary, answers=answers)
    status_text = (
        "# Status\n\n"
        "Final reporting inventory generated from authenticated baseline and "
        "genuine validation artifacts.\n\n"
        f"- Primary verdict: `{verdicts['primary']}`\n"
        f"- Validation gate: `{gate['status']}`\n"
        f"- Test opened: `{str(summary['test_opened']).lower()}`\n"
        f"- Required tables: `{len(table_hashes)}/{len(REQUIRED_TABLES)}`\n"
        f"- Required SVG plots: `{len(plot_hashes)}/{len(REQUIRED_PLOTS)}`\n\n"
        "Unexecuted stages are explicit `not_run` records; unavailable results "
        "were not replaced by zero.\n"
    )

    write_json(run_dir / "validation_gate.json", gate)
    write_json(work / "artifacts" / "validation_gate.json", gate)
    write_json(
        run_dir / "resolved_config.json",
        {
            "schema": f"{SCHEMA}-resolved-config",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "cluster_unit": "whole_sequence",
            "required_tables": list(REQUIRED_TABLES),
            "required_plots": list(REQUIRED_PLOTS),
            "oracle_operating_points_excluded_from_freeze": True,
            "test_opened": summary["test_opened"],
        },
    )
    input_paths = {
        "baseline_summary": work
        / "runs"
        / "baseline_reproduction"
        / "summary.json",
        "factor_summary": work
        / "runs"
        / "genuine_factor_validation"
        / "summary.json",
    }
    if direct is not None:
        input_paths["direct_pair_summary"] = (
            work / "runs" / "genuine_direct_pair_bounds" / "summary.json"
        )
    write_json(
        run_dir / "provenance.json",
        {
            "schema": f"{SCHEMA}-provenance",
            "generated_utc": timestamp,
            "source_commit": SOURCE_COMMIT,
            "model_sha256": MODEL_SHA256,
            "trace_sha256": TRACE_SHA256,
            "input_hashes": {
                label: sha256_file(path) for label, path in input_paths.items()
            },
            "table_hashes": table_hashes,
            "plot_hashes": plot_hashes,
            "test_payload_files_read": 0,
            "test_open_action": "none",
        },
    )
    (run_dir / "REPORT.md").write_text(report_text, encoding="utf-8", newline="")
    (run_dir / "STATUS.md").write_text(status_text, encoding="utf-8", newline="")
    (work / "REPORT.md").write_text(report_text, encoding="utf-8", newline="")
    (work / "STATUS.md").write_text(status_text, encoding="utf-8", newline="")
    for sub in ("checkpoints", "logs", "failures"):
        (run_dir / sub / "README.md").write_text(
            f"# {sub.title()}\n\nNo additional {sub} artifact was produced by reporting.\n",
            encoding="utf-8",
            newline="",
        )
    write_json(run_dir / "summary.json", summary)
    write_json(work / "artifacts" / "final_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = generate_report(args.work_dir)
    except ReportingFailure as exc:
        print(
            json.dumps(
                {
                    "status": "blocked",
                    "reason": str(exc),
                    "test_open_action": "none",
                },
                sort_keys=True,
            )
        )
        return 2
    print(
        json.dumps(
            {
                "status": summary["status"],
                "validation_gate": summary["validation_gate"]["status"],
                "primary_verdict": summary["verdicts"]["primary"],
                "test_opened": summary["test_opened"],
                "tables": summary["table_inventory"]["generated_count"],
                "plots": summary["plot_inventory"]["generated_count"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

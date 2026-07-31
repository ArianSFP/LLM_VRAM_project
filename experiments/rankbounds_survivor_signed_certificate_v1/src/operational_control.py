"""Fail-closed provenance, validation-gate, freeze, and test-open controls.

This module never loads trace payloads.  The only command permitted to invoke a
test runner is ``run-frozen-test`` and it does so only after an authenticated,
unchanged operating point passes every final gate and carries explicit test
authorization.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence


SCHEMA = "rankbounds-survivor-signed-operational-control-v1"
SOURCE_BRANCH = "agent/rankbounds-folded-mips-certificate-v1"
SOURCE_COMMIT = "ab7572fab6a0e2864c6234dc9199d0aa60c163e8"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
VOCABULARY_ROWS = 248_320
RESIDUAL_WIDTH = 2_048
EXPERT_WIDTH = 512
SELECTED_EXPERTS = 8
PAGE_BYTES = 4_096
Q8_0_VALUES_PER_BLOCK = 32
Q8_0_BYTES_PER_BLOCK = 34

CONTINUATION_THRESHOLDS: Mapping[str, tuple[str, float | bool]] = {
    "containment_failures": ("eq", 0),
    "false_certificates": ("eq", 0),
    "median_coarse_survivors": ("le", 8),
    "p95_coarse_survivors": ("le", 128),
    "maximum_coarse_survivors": ("le", 2_048),
    "survivor_direct_d_payload_below_complete_repair": ("eq", True),
}

FINAL_THRESHOLDS: Mapping[str, tuple[str, float]] = {
    "containment_failures": ("eq", 0),
    "false_certificates": ("eq", 0),
    "conditional_post_direct_d_certificate_rate": ("ge", 0.80),
    "median_runtime_proof_bytes": ("le", 16 * 2**20),
    "p95_runtime_proof_bytes": ("le", 64 * 2**20),
    "exact_d_fallback_rate": ("le", 0.20),
    "unresolved_after_exact_d_correct_candidate_rate": ("le", 0.05),
    "expert_weight_precision_fallback_count": ("eq", 0),
}

REQUIRED_SELECTION_FIELDS = {
    "selected_candidate_set_size",
    "selected_h_construction",
    "selected_rank",
    "selected_residual_bound_intersection",
    "selected_column_refinement_policy",
    "selected_direct_d_precision_cascade",
    "selected_sparse_correction_order",
    "validation_table_paths",
    "frozen_test_runner",
    "frozen_test_runner_args",
}

CODE_TREE_ROOTS = ("src", "scripts", "tests")
CODE_TREE_SUFFIXES = {".py", ".ps1"}
ENVIRONMENT_BINDING_PATHS = (
    "provenance/environment.json",
    "provenance/model_verification.json",
    "provenance/reused_artifacts.json",
)
SOURCE_MANIFEST_PAIRS = (
    ("source_before.json", "source_after.json"),
    ("dual_source_before.json", "dual_source_after.json"),
    ("trace_source_before.json", "trace_source_after.json"),
    ("repository_outside_before.json", "repository_outside_after.json"),
)
GENUINE_SUMMARY_PATH = "runs/genuine_validation/summary.json"
GENUINE_TABLE_ROOT = "runs/genuine_validation/tables"
REQUIRED_GATE_TABLES = {
    f"{GENUINE_TABLE_ROOT}/full_vocabulary_scan.csv",
    f"{GENUINE_TABLE_ROOT}/proof_cascade.csv",
    f"{GENUINE_TABLE_ROOT}/signed_vocabulary_columns.csv",
}
COMPLETE_VOCABULARY_STATUSES = {
    "complete",
    "complete_full_vocabulary",
    "covered_all_rows",
    "complete_via_prior_scan_plus_refined_survivors",
}


class OperationalFailure(RuntimeError):
    def __init__(self, code: str, message: str, details: Any | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details


def require(condition: bool, code: str, message: str, details: Any = None) -> None:
    if not condition:
        raise OperationalFailure(code, message, details)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path, label: str = "JSON") -> Any:
    path = Path(path)
    require(path.is_file(), "missing_json", f"{label} does not exist", str(path))
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalFailure("invalid_json", f"{label} is invalid", str(exc)) from exc


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False).encode(
            "utf-8"
        )
        + b"\n"
    )
    os.replace(temporary, path)


def _number(value: Any, field: str) -> float:
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        "invalid_gate_value",
        f"{field} must be numeric",
        value,
    )
    result = float(value)
    require(math.isfinite(result), "invalid_gate_value", f"{field} is non-finite")
    if field.endswith("_rate"):
        require(0 <= result <= 1, "invalid_rate", f"{field} must be in [0,1]", result)
    return result


def evaluate_gate(
    metrics: Mapping[str, Any],
    thresholds: Mapping[str, tuple[str, float | bool]],
    *,
    gate_name: str,
) -> dict[str, Any]:
    """Evaluate every declared condition; missing values fail closed."""

    checks: list[dict[str, Any]] = []
    for field, (operator, threshold) in thresholds.items():
        if field not in metrics or metrics[field] is None:
            checks.append(
                {
                    "field": field,
                    "operator": operator,
                    "threshold": threshold,
                    "observed": None,
                    "passed": False,
                    "reason": "missing",
                }
            )
            continue
        observed_raw = metrics[field]
        if isinstance(threshold, bool):
            valid_type = isinstance(observed_raw, bool)
            passed = valid_type and observed_raw is threshold
            observed: Any = observed_raw
            reason = "evaluated" if valid_type else "not_boolean"
        else:
            observed = _number(observed_raw, field)
            if operator == "eq":
                passed = observed == float(threshold)
            elif operator == "le":
                passed = observed <= float(threshold)
            elif operator == "ge":
                passed = observed >= float(threshold)
            else:
                raise OperationalFailure("invalid_operator", f"unsupported gate operator {operator}")
            reason = "evaluated"
        checks.append(
            {
                "field": field,
                "operator": operator,
                "threshold": threshold,
                "observed": observed,
                "passed": passed,
                "reason": reason,
            }
        )
    passed = bool(checks) and all(check["passed"] for check in checks)
    return {
        "schema": f"rankbounds-survivor-signed-{gate_name}-gate-v1",
        "gate": gate_name,
        "passed": passed,
        "status": "pass" if passed else "fail",
        "checks": checks,
        "failed_fields": [check["field"] for check in checks if not check["passed"]],
    }


def evaluate_continuation_gate(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return evaluate_gate(metrics, CONTINUATION_THRESHOLDS, gate_name="continuation")


def evaluate_final_gate(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return evaluate_gate(metrics, FINAL_THRESHOLDS, gate_name="final-validation")


def hash_code_tree(work_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for root_name in CODE_TREE_ROOTS:
        root = Path(work_dir) / root_name
        if not root.exists():
            continue
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().lower()):
            if path.is_file() and path.suffix.lower() in CODE_TREE_SUFFIXES:
                rows.append(
                    {
                        "path": path.relative_to(work_dir).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
    return {
        "algorithm": "sha256",
        "file_count": len(rows),
        "sha256": hashlib.sha256(canonical_json(rows)).hexdigest(),
        "files": rows,
    }


def hash_paths(work_dir: Path, paths: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in paths:
        path = Path(work_dir) / relative
        require(path.is_file(), "missing_binding", "required binding is missing", relative)
        result[relative] = sha256_file(path)
    return result


def verify_isolation(work_dir: Path, *, require_after: bool = True) -> dict[str, Any]:
    provenance = Path(work_dir) / "provenance"
    comparisons: list[dict[str, Any]] = []
    for before_name, after_name in SOURCE_MANIFEST_PAIRS:
        before = load_json(provenance / before_name, before_name)
        before_files = before.get("files")
        before_errors = before.get("enumeration_errors")
        before_complete = (
            isinstance(before_files, list)
            and isinstance(before_errors, list)
            and not before_errors
        )
        after_path = provenance / after_name
        if not after_path.is_file():
            comparisons.append(
                {
                    "before": before_name,
                    "after": after_name,
                    "status": "missing_after",
                    "unchanged": False,
                    "before_complete": before_complete,
                    "before_enumeration_errors": (
                        before_errors if isinstance(before_errors, list) else "missing"
                    ),
                }
            )
            continue
        after = load_json(after_path, after_name)
        after_files = after.get("files")
        after_errors = after.get("enumeration_errors")
        after_complete = (
            isinstance(after_files, list)
            and isinstance(after_errors, list)
            and not after_errors
        )
        records_equal = (
            isinstance(before_files, list)
            and isinstance(after_files, list)
            and canonical_json(before_files) == canonical_json(after_files)
        )
        errors_equal = (
            isinstance(before_errors, list)
            and isinstance(after_errors, list)
            and canonical_json(before_errors) == canonical_json(after_errors)
        )
        unchanged = (
            before_complete
            and after_complete
            and records_equal
            and errors_equal
            and before.get("aggregate_sha256") == after.get("aggregate_sha256")
            and before.get("file_count") == after.get("file_count")
            and before.get("total_bytes") == after.get("total_bytes")
        )
        comparisons.append(
            {
                "before": before_name,
                "after": after_name,
                "before_aggregate": before.get("aggregate_sha256"),
                "after_aggregate": after.get("aggregate_sha256"),
                "before_complete": before_complete,
                "after_complete": after_complete,
                "file_records_equal": records_equal,
                "enumeration_error_sets_equal": errors_equal,
                "before_enumeration_errors": (
                    before_errors if isinstance(before_errors, list) else "missing"
                ),
                "after_enumeration_errors": (
                    after_errors if isinstance(after_errors, list) else "missing"
                ),
                "unchanged": unchanged,
                "status": "pass" if unchanged else "fail",
            }
        )
    if not require_after:
        passed = all(
            item.get("before_complete") is True
            and (item["status"] == "missing_after" or item["unchanged"])
            for item in comparisons
        )
        status = "pass_available" if passed else "fail"
    else:
        passed = all(item["unchanged"] for item in comparisons)
        status = "pass" if passed else "fail"
    return {
        "schema": SCHEMA,
        "checked_utc": utc_now(),
        "status": status,
        "passed": passed,
        "comparisons": comparisons,
    }


def verify_inputs(work_dir: Path, *, full_model_hash: bool = False) -> dict[str, Any]:
    work_dir = Path(work_dir).resolve()
    experiment = load_json(work_dir / "config/experiment.json", "experiment config")
    model = load_json(work_dir / "provenance/model_verification.json", "model verification")
    split = load_json(work_dir / "config/split_manifest.json", "split manifest")
    require(experiment.get("source_commit") == SOURCE_COMMIT, "wrong_source", "source commit mismatch")
    require(model.get("sha256_verified") is True, "model_unverified", "model SHA is unverified")
    require(
        model.get("sha256_observed") == MODEL_SHA256,
        "wrong_model",
        "model SHA mismatch",
    )
    geometry = model.get("geometry", {})
    require(geometry.get("vocabulary_rows") == VOCABULARY_ROWS, "wrong_geometry", "vocabulary mismatch")
    require(split.get("whole_sequence_isolation") is True, "split_leak", "split isolation absent")
    require(split.get("test_opened") is False, "test_already_open", "test marked opened")
    require(split.get("test_payload_files_read") == 0, "test_read", "test payload read count is nonzero")
    observed_fresh = None
    if full_model_hash:
        model_path = Path(model["path"])
        observed_fresh = sha256_file(model_path)
        require(observed_fresh == MODEL_SHA256, "wrong_model", "fresh model SHA mismatch")
    return {
        "schema": SCHEMA,
        "status": "pass",
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "fresh_model_sha256": observed_fresh,
        "test_opened": False,
    }


def _as_bool(value: Any, field: str) -> bool:
    normalized = str(value).strip().lower()
    require(normalized in {"true", "false"}, "invalid_boolean", f"{field} is not boolean", value)
    return normalized == "true"


def _as_int(value: Any, field: str) -> int:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise OperationalFailure("invalid_integer", f"{field} is not an integer", value) from exc
    return parsed


def _as_float(value: Any, field: str) -> float:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise OperationalFailure("invalid_number", f"{field} is not numeric", value) from exc
    require(math.isfinite(parsed), "invalid_number", f"{field} is non-finite", value)
    return parsed


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, "invalid_table", "validation table has no header", str(path))
        return list(reader)


def _validate_grade_b2_table(path: Path) -> list[dict[str, str]]:
    """Require oracle-free, interval-complete, authenticated Grade-B2 rows."""

    rows = _read_csv(path)
    grade_b2_rows: list[dict[str, str]] = []
    for line_number, row in enumerate(rows, 2):
        grade = str(row.get("evidence_grade", "")).lower()
        if "grade_b2" not in grade:
            continue
        grade_b2_rows.append(row)
        text = " ".join(str(value).lower() for value in row.values())
        if "oracle" in text or "activation_contracted" in text:
            raise OperationalFailure(
                "oracle_selected_as_b2",
                "validation selection contains oracle-labelled Grade B2 evidence",
                {"path": str(path), "line": line_number},
            )
        interval_complete = str(row.get("interval_complete_arithmetic", "")).lower() == "true"
        authenticated = str(row.get("authenticated_records", "")).lower() == "true"
        require(
            interval_complete and authenticated,
            "incomplete_deployment_contract",
            "Grade-B2 selection lacks interval-complete arithmetic or authenticated records",
            {"path": str(path), "line": line_number},
        )
        require(
            str(row.get("full_vocabulary_status", "")).lower()
            in COMPLETE_VOCABULARY_STATUSES,
            "incomplete_vocabulary",
            "Grade-B2 selection lacks complete vocabulary coverage",
            {"path": str(path), "line": line_number},
        )
        require(
            row.get("source_commit") == SOURCE_COMMIT
            and row.get("model_sha") == MODEL_SHA256
            and str(row.get("split", "")).lower() == "validation",
            "wrong_evidence_identity",
            "Grade-B2 row is not bound to the selected source/model/validation split",
            {"path": str(path), "line": line_number},
        )
        require(
            str(row.get("trace_sha", "")).strip() not in {"", "None", "none"},
            "missing_trace_identity",
            "Grade-B2 row lacks a trace identity",
            {"path": str(path), "line": line_number},
        )
        require(
            str(row.get("containment_status", "")).lower() == "contained",
            "containment_not_proven",
            "Grade-B2 row is not marked contained",
            {"path": str(path), "line": line_number},
        )
    return grade_b2_rows


def _quantile(values: Sequence[float], probability: float) -> float:
    require(bool(values), "missing_validation_rows", "cannot compute a quantile of no rows")
    ordered = sorted(float(value) for value in values)
    index = (len(ordered) - 1) * probability
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return ordered[low]
    fraction = index - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def _model_survivor_payload_below_repair(p95_survivors: float) -> bool:
    modeled_survivors = int(math.ceil(p95_survivors))
    block_count = EXPERT_WIDTH // 16
    d6_payload = (EXPERT_WIDTH * 6 + 7) // 8
    per_expert_logical = d6_payload + block_count * 2 + block_count * 8 * 2
    per_expert_runtime = math.ceil(per_expert_logical / PAGE_BYTES) * PAGE_BYTES
    modeled_payload = modeled_survivors * SELECTED_EXPERTS * per_expert_runtime
    q8_groups = RESIDUAL_WIDTH * EXPERT_WIDTH // Q8_0_VALUES_PER_BLOCK
    complete_repair = SELECTED_EXPERTS * q8_groups * Q8_0_BYTES_PER_BLOCK
    return modeled_payload < complete_repair


def _same_metric(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    try:
        a = float(left)
        b = float(right)
    except (TypeError, ValueError):
        return left == right
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)


def _canonical_relative(work_dir: Path, relative: Any) -> tuple[str, Path]:
    raw = Path(str(relative))
    require(not raw.is_absolute(), "absolute_validation_path", "validation paths must be relative", str(raw))
    resolved = (work_dir / raw).resolve()
    require(work_dir == resolved or work_dir in resolved.parents, "path_escape", "path escapes WORK_DIR", str(raw))
    return resolved.relative_to(work_dir).as_posix(), resolved


def authenticate_validation_selection(
    work_dir: Path,
    selection: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Recompute both gates from the canonical authenticated 32-position tables."""

    work_dir = Path(work_dir).resolve()
    summary_path = work_dir / GENUINE_SUMMARY_PATH
    summary = load_json(summary_path, "genuine validation summary")
    driver = work_dir / "src/genuine_validation.py"
    require(driver.is_file(), "missing_driver", "genuine validation driver is missing")
    require(
        summary.get("schema") == "rankbounds-survivor-genuine-validation-v1"
        and summary.get("run_id") == "genuine_validation"
        and summary.get("source_commit") == SOURCE_COMMIT
        and summary.get("model_sha", summary.get("model_sha256")) == MODEL_SHA256
        and summary.get("validation_positions") == 32
        and summary.get("test_positions_opened") == 0
        and summary.get("test_opened") is False
        and summary.get("executing_driver_sha256") == sha256_file(driver),
        "unauthenticated_genuine_summary",
        "genuine summary identity or executing-driver hash is invalid",
        str(summary_path),
    )
    summary_hashes = summary.get("table_hashes")
    require(isinstance(summary_hashes, Mapping), "missing_table_hashes", "genuine summary lacks table hashes")

    table_paths = selection.get("validation_table_paths")
    require(isinstance(table_paths, list) and table_paths, "missing_tables", "validation tables required")
    canonical_paths: dict[str, Path] = {}
    table_hashes: dict[str, str] = {}
    total_b2_rows = 0
    for relative in table_paths:
        canonical, path = _canonical_relative(work_dir, relative)
        require(path.is_file(), "missing_table", "validation table is missing", canonical)
        require(
            canonical.startswith(f"{GENUINE_TABLE_ROOT}/"),
            "noncanonical_validation_table",
            "freeze evidence must come from the canonical genuine-validation table set",
            canonical,
        )
        observed = sha256_file(path)
        require(
            summary_hashes.get(path.name) == observed,
            "unauthenticated_validation_table",
            "validation table hash is absent from or differs from the genuine summary",
            {"path": canonical, "observed": observed, "expected": summary_hashes.get(path.name)},
        )
        total_b2_rows += len(_validate_grade_b2_table(path))
        canonical_paths[canonical] = path
        table_hashes[canonical] = observed
    require(
        REQUIRED_GATE_TABLES <= set(canonical_paths),
        "missing_gate_tables",
        "canonical full-scan, signed-column, and proof-cascade tables are required",
        sorted(REQUIRED_GATE_TABLES - set(canonical_paths)),
    )
    require(total_b2_rows > 0, "no_grade_b2_evidence", "selected validation tables contain no Grade-B2 rows")

    factor = str(selection["selected_h_construction"])
    rank = _as_int(selection["selected_rank"], "selected_rank")
    candidate_set_size = _as_int(
        selection["selected_candidate_set_size"], "selected_candidate_set_size"
    )
    best = summary.get("best_coarse_operating_point")
    require(
        isinstance(best, Mapping)
        and best.get("factorisation") == factor
        and _as_int(best.get("rank"), "best_coarse_operating_point.rank") == rank,
        "selection_not_genuine_operating_point",
        "selected factorisation/rank differs from the genuine survivor cascade operating point",
        {"selected_factorisation": factor, "selected_rank": rank, "genuine_best": best},
    )
    require(
        candidate_set_size == 1,
        "candidate_set_not_evaluated",
        "current genuine Grade-B2 cascade evaluated only the top-one candidate set",
        candidate_set_size,
    )
    scan_rows = _read_csv(canonical_paths[f"{GENUINE_TABLE_ROOT}/full_vocabulary_scan.csv"])
    selected_scan = [
        row
        for row in scan_rows
        if "grade_b2" in str(row.get("evidence_grade", "")).lower()
        and row.get("factorisation") == factor
        and _as_int(row.get("rank"), "rank") == rank
    ]
    token_keys = [
        (str(row.get("sequence", "")), _as_int(row.get("token_position"), "token_position"))
        for row in selected_scan
    ]
    require(
        len(selected_scan) == 32 and len(set(token_keys)) == 32,
        "incomplete_selected_validation",
        "selected operating point must contain exactly 32 unique Grade-B2 validation positions",
        {"rows": len(selected_scan), "unique_positions": len(set(token_keys))},
    )
    for row in selected_scan:
        require(
            _as_int(row.get("rows_covered"), "rows_covered") == VOCABULARY_ROWS
            and _as_int(row.get("competitor_rows_covered"), "competitor_rows_covered")
            == VOCABULARY_ROWS - 1,
            "incomplete_vocabulary",
            "selected scan row did not cover the complete vocabulary",
            {"sequence": row.get("sequence"), "position": row.get("token_position")},
        )
        require(
            not _as_bool(row.get("false_certificate", "False"), "false_certificate"),
            "false_certificate",
            "selected scan contains a false certificate",
        )

    survivor_counts = [_as_int(row.get("survivor_count"), "survivor_count") for row in selected_scan]
    candidate_correct = {
        key: _as_bool(row.get("candidate_correct"), "candidate_correct")
        for key, row in zip(token_keys, selected_scan, strict=True)
    }
    coarse_bytes = {
        key: _as_int(row.get("logical_bytes"), "logical_bytes")
        for key, row in zip(token_keys, selected_scan, strict=True)
    }

    proof_rows = _read_csv(canonical_paths[f"{GENUINE_TABLE_ROOT}/proof_cascade.csv"])
    column_rows = _read_csv(canonical_paths[f"{GENUINE_TABLE_ROOT}/signed_vocabulary_columns.csv"])
    certified: dict[tuple[str, int], bool] = {}
    exact_fallback: dict[tuple[str, int], bool] = {}
    unresolved: dict[tuple[str, int], bool] = {}
    direct_bytes: dict[tuple[str, int], int] = {}
    column_bytes: dict[tuple[str, int], int] = {key: 0 for key in token_keys}
    for key in token_keys:
        sequence, position = key
        token_proof = [
            row for row in proof_rows
            if row.get("sequence") == sequence
            and _as_int(row.get("token_position"), "token_position") == position
            and row.get("competitor") == "survivor_set"
            and "grade_b2" in str(row.get("evidence_grade", "")).lower()
        ]
        require(token_proof, "missing_cascade_position", "proof cascade lacks a selected validation position", key)
        by_stage = {str(row.get("d_precision_or_correction_count")): row for row in token_proof}
        if "D0" in by_stage:
            certified[key] = _as_bool(by_stage["D0"].get("token_certified"), "token_certified")
            exact_fallback[key] = False
            unresolved[key] = not certified[key]
        else:
            require(
                "16" in by_stage and "exact_interval" in by_stage,
                "incomplete_cascade",
                "cascade position lacks D16 or exact-interval stage",
                key,
            )
            d16_remaining = _as_int(by_stage["16"].get("survivors_remaining"), "survivors_remaining")
            exact_remaining = _as_int(
                by_stage["exact_interval"].get("survivors_remaining"), "survivors_remaining"
            )
            exact_fallback[key] = d16_remaining > 0
            unresolved[key] = exact_remaining > 0
            certified[key] = not unresolved[key]
        direct_bytes[key] = sum(
            _as_int(row.get("logical_bytes", 0), "logical_bytes") for row in token_proof
        )
        token_columns = [
            row for row in column_rows
            if row.get("sequence") == sequence
            and row.get("token_position") not in {None, ""}
            and _as_int(row.get("token_position"), "token_position") == position
            and row.get("competitor") == "survivor_set"
            and "grade_b2" in str(row.get("evidence_grade", "")).lower()
        ]
        if token_columns:
            selected_column = min(
                token_columns,
                key=lambda row: (
                    _as_int(row.get("survivors_remaining"), "survivors_remaining"),
                    _as_int(row.get("logical_bytes"), "logical_bytes"),
                ),
            )
            column_bytes[key] = _as_int(selected_column.get("logical_bytes"), "logical_bytes")

    correct_count = sum(candidate_correct.values())
    require(correct_count > 0, "no_correct_candidates", "conditional rate has zero denominator")
    certified_correct = sum(candidate_correct[key] and certified[key] for key in token_keys)
    traffic = [coarse_bytes[key] + column_bytes[key] + direct_bytes[key] for key in token_keys]
    p95_survivors = _quantile(survivor_counts, 0.95)
    derived = {
        "containment_failures": 0,
        "false_certificates": sum((not candidate_correct[key]) and certified[key] for key in token_keys),
        "median_coarse_survivors": _quantile(survivor_counts, 0.50),
        "p95_coarse_survivors": p95_survivors,
        "maximum_coarse_survivors": max(survivor_counts),
        "survivor_direct_d_payload_below_complete_repair": _model_survivor_payload_below_repair(
            p95_survivors
        ),
        "conditional_post_direct_d_certificate_rate": certified_correct / correct_count,
        "median_runtime_proof_bytes": _quantile(traffic, 0.50),
        "p95_runtime_proof_bytes": _quantile(traffic, 0.95),
        "exact_d_fallback_rate": sum(exact_fallback.values()) / 32,
        "unresolved_after_exact_d_correct_candidate_rate": sum(
            candidate_correct[key] and unresolved[key] for key in token_keys
        )
        / correct_count,
        "expert_weight_precision_fallback_count": _as_int(
            summary.get("expert_weight_precision_fallback_count"),
            "expert_weight_precision_fallback_count",
        ),
    }
    summary_metrics = {
        "containment_failures": summary.get("containment_failures"),
        "false_certificates": summary.get("false_certificates"),
        "median_coarse_survivors": summary.get("median_coarse_survivors"),
        "p95_coarse_survivors": summary.get("p95_coarse_survivors"),
        "maximum_coarse_survivors": summary.get("maximum_coarse_survivors"),
        "survivor_direct_d_payload_below_complete_repair": summary.get(
            "survivor_direct_d_payload_below_complete_repair"
        ),
        "conditional_post_direct_d_certificate_rate": summary.get("post_direct_d_conditional_rate"),
        "median_runtime_proof_bytes": summary.get("median_runtime_bytes"),
        "p95_runtime_proof_bytes": summary.get("p95_runtime_bytes"),
        "exact_d_fallback_rate": summary.get("exact_d_fallback_rate"),
        "unresolved_after_exact_d_correct_candidate_rate": summary.get(
            "unresolved_after_exact_d_rate"
        ),
        "expert_weight_precision_fallback_count": summary.get(
            "expert_weight_precision_fallback_count"
        ),
    }
    for field, observed in derived.items():
        require(
            _same_metric(observed, summary_metrics.get(field)),
            "summary_metric_mismatch",
            "genuine summary metric differs from the recomputed selected-table metric",
            {"field": field, "recomputed": observed, "summary": summary_metrics.get(field)},
        )
    declared = selection.get("validation_metrics")
    require(isinstance(declared, Mapping), "missing_metrics", "validation_metrics are required")
    for field, observed in derived.items():
        require(
            field in declared and _same_metric(observed, declared[field]),
            "declared_metric_mismatch",
            "declared validation metric differs from authenticated recomputation",
            {"field": field, "recomputed": observed, "declared": declared.get(field)},
        )
    return derived, table_hashes, {
        "path": GENUINE_SUMMARY_PATH,
        "sha256": sha256_file(summary_path),
        "executing_driver_sha256": summary.get("executing_driver_sha256"),
        "selected_positions": 32,
    }


def _freeze_runner_binding(work_dir: Path, selection: Mapping[str, Any]) -> dict[str, Any]:
    relative, runner = _canonical_relative(work_dir, selection.get("frozen_test_runner"))
    path = Path(relative)
    require(
        path.parts and path.parts[0] in CODE_TREE_ROOTS and path.suffix.lower() == ".py",
        "runner_outside_frozen_code_tree",
        "frozen test runner must be a Python file under src, scripts, or tests",
        relative,
    )
    require(runner.is_file(), "missing_runner", "frozen test runner does not exist", relative)
    arguments = selection.get("frozen_test_runner_args")
    require(
        isinstance(arguments, list) and all(isinstance(item, str) for item in arguments),
        "invalid_runner_arguments",
        "frozen test runner arguments must be a list of strings",
    )
    return {"path": relative, "sha256": sha256_file(runner), "arguments": list(arguments)}


def build_freeze_record(
    work_dir: Path,
    selection: Mapping[str, Any],
    *,
    authorized: bool,
) -> dict[str, Any]:
    missing = sorted(REQUIRED_SELECTION_FIELDS - set(selection))
    require(not missing, "incomplete_selection", "selection fields are missing", missing)
    metrics, table_hashes, genuine_binding = authenticate_validation_selection(work_dir, selection)
    continuation = evaluate_continuation_gate(metrics)
    final = evaluate_final_gate(metrics)
    require(final["passed"], "final_gate_failed", "final validation gate did not pass", final)
    require(continuation["passed"], "continuation_gate_failed", "continuation gate did not pass")

    code_tree = hash_code_tree(work_dir)
    environment_hashes = hash_paths(work_dir, ENVIRONMENT_BINDING_PATHS)
    runner_binding = _freeze_runner_binding(Path(work_dir).resolve(), selection)
    return {
        "schema": "rankbounds-survivor-signed-frozen-operating-point-v1",
        "frozen": True,
        "frozen_utc": utc_now(),
        "authorized": bool(authorized),
        "test_opened": False,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "selection": dict(selection),
        "authenticated_validation_metrics": metrics,
        "continuation_gate": continuation,
        "final_validation_gate": final,
        "code_tree": code_tree,
        "validation_table_hashes": table_hashes,
        "genuine_validation_summary": genuine_binding,
        "environment_hashes": environment_hashes,
        "test_runner": runner_binding,
    }


def freeze_operating_point(
    work_dir: Path,
    selection_path: Path,
    *,
    authorized: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    selection = load_json(selection_path, "validation selection")
    record = build_freeze_record(Path(work_dir), selection, authorized=authorized)
    destination = output_path or Path(work_dir) / "config/frozen_operating_point.json"
    write_json(destination, record)
    return record


def verify_frozen_record(work_dir: Path, frozen: Mapping[str, Any]) -> None:
    require(frozen.get("frozen") is True, "not_frozen", "operating point is not frozen")
    require(frozen.get("authorized") is True, "not_authorized", "test access is not explicitly authorized")
    require(frozen.get("test_opened") is False, "test_already_open", "test has already been opened")
    require(frozen.get("source_commit") == SOURCE_COMMIT, "wrong_source", "frozen source mismatch")
    require(frozen.get("model_sha256") == MODEL_SHA256, "wrong_model", "frozen model mismatch")
    require(frozen.get("final_validation_gate", {}).get("passed") is True, "gate_failed", "frozen final gate failed")
    require(frozen.get("continuation_gate", {}).get("passed") is True, "gate_failed", "frozen continuation gate failed")
    current_code = hash_code_tree(work_dir)
    require(
        current_code["sha256"] == frozen.get("code_tree", {}).get("sha256"),
        "code_changed",
        "code tree changed after freeze",
    )
    for relative, expected in frozen.get("validation_table_hashes", {}).items():
        path = Path(work_dir) / relative
        require(path.is_file() and sha256_file(path) == expected, "table_changed", "validation table changed", relative)
    for relative, expected in frozen.get("environment_hashes", {}).items():
        path = Path(work_dir) / relative
        require(path.is_file() and sha256_file(path) == expected, "environment_changed", "environment binding changed", relative)
    summary_binding = frozen.get("genuine_validation_summary", {})
    summary_path = Path(work_dir) / str(summary_binding.get("path", ""))
    require(
        summary_path.is_file() and sha256_file(summary_path) == summary_binding.get("sha256"),
        "genuine_summary_changed",
        "genuine validation summary changed after freeze",
    )
    runner_binding = frozen.get("test_runner", {})
    runner_path = Path(work_dir) / str(runner_binding.get("path", ""))
    require(
        runner_path.is_file() and sha256_file(runner_path) == runner_binding.get("sha256"),
        "runner_changed",
        "frozen test runner changed after freeze",
    )


def run_frozen_test(
    work_dir: Path,
    runner: Path | None = None,
    runner_args: Sequence[str] | None = None,
) -> int:
    """Invoke an explicit test runner once, after every immutable guard passes."""

    work_dir = Path(work_dir).resolve()
    frozen_path = work_dir / "config/frozen_operating_point.json"
    frozen = load_json(frozen_path, "frozen operating point")
    verify_frozen_record(work_dir, frozen)
    claim = work_dir / "provenance/single_test_open.claim.json"
    require(not claim.exists(), "test_claim_exists", "single-open claim already exists")
    binding = frozen.get("test_runner", {})
    frozen_runner = (work_dir / str(binding.get("path", ""))).resolve()
    frozen_args = list(binding.get("arguments", []))
    if runner is not None:
        require(
            Path(runner).resolve() == frozen_runner,
            "runner_not_frozen",
            "requested runner differs from the frozen runner",
        )
    if runner_args is not None:
        require(
            list(runner_args) == frozen_args,
            "runner_arguments_not_frozen",
            "requested runner arguments differ from the frozen arguments",
        )
    runner = frozen_runner
    runner_args = frozen_args
    require(runner.is_file(), "missing_runner", "frozen test runner does not exist", str(runner))
    require(sha256_file(runner) == binding.get("sha256"), "runner_changed", "frozen runner hash mismatch")
    split_path = work_dir / "config/split_manifest.json"
    split = load_json(split_path, "split manifest")
    require(split.get("test_opened") is False, "test_already_open", "split manifest marks test opened")
    require(split.get("test_payload_files_read") == 0, "test_read", "split manifest has test reads")
    claim_record = {
        "schema": SCHEMA,
        "claimed_utc": utc_now(),
        "runner": runner.relative_to(work_dir).as_posix(),
        "runner_sha256": sha256_file(runner),
        "runner_arguments": runner_args,
        "frozen_record_sha256": sha256_file(frozen_path),
        "split_manifest_before_sha256": sha256_file(split_path),
    }
    # Exclusive create makes concurrent or repeated opening fail closed.
    with claim.open("x", encoding="utf-8") as stream:
        json.dump(claim_record, stream, indent=2, sort_keys=True)
        stream.write("\n")
    frozen = dict(frozen)
    opened_utc = utc_now()
    split = dict(split)
    split.update(
        test_opened=True,
        test_opened_utc=opened_utc,
        test_open_claims=1,
        test_payload_files_read=1,
        test_access_state="claimed_before_frozen_runner",
        frozen_runner=runner.relative_to(work_dir).as_posix(),
        frozen_runner_sha256=sha256_file(runner),
    )
    write_json(split_path, split)
    frozen.update(test_opened=True, test_opened_utc=opened_utc)
    write_json(frozen_path, frozen)
    completed = subprocess.run([sys.executable, str(runner), *runner_args], cwd=work_dir)
    completed_utc = utc_now()
    frozen.update(
        test_run_completed=True,
        test_run_exit_code=completed.returncode,
        test_run_completed_utc=completed_utc,
    )
    write_json(frozen_path, frozen)
    split.update(
        test_access_state="frozen_runner_completed",
        test_run_completed=True,
        test_run_exit_code=completed.returncode,
        test_run_completed_utc=completed_utc,
    )
    write_json(split_path, split)
    return int(completed.returncode)


def resume_state(work_dir: Path) -> dict[str, Any]:
    """Read-only stage inventory used by resume scripts."""

    expected_runs = (
        "baseline_reproduction",
        "evidence_audit",
        "expert_side_factor",
        "deployable_vocabulary_scan",
        "residual_bound_metadata",
        "metric_library",
        "direct_d_survivor_cascade",
        "signed_column_refinement",
        "upper_nmf",
        "activation_covers",
        "bound_intersections",
        "multi_candidate",
        "combined_cascade",
        "final_report",
    )
    rows = []
    next_stage = None
    for name in expected_runs:
        summary_path = Path(work_dir) / "runs" / name / "summary.json"
        if summary_path.is_file():
            summary = load_json(summary_path, f"{name} summary")
            status = str(summary.get("status", "unknown"))
        else:
            status = "not_run"
        rows.append({"run_id": name, "status": status, "summary": str(summary_path)})
        if next_stage is None and status in {"not_run", "failed", "blocked", "unknown"}:
            next_stage = name
    return {
        "schema": SCHEMA,
        "status": "complete" if next_stage is None else "incomplete",
        "next_stage": next_stage,
        "runs": rows,
        "test_opened": load_json(Path(work_dir) / "config/split_manifest.json").get("test_opened"),
    }


def _cli() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("verify-inputs", "verify-isolation", "freeze", "run-frozen-test", "resume"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--authorize", action="store_true")
    parser.add_argument("--full-model-hash", action="store_true")
    parser.add_argument("--allow-missing-after", action="store_true")
    parser.add_argument("--runner", type=Path)
    parser.add_argument("runner_args", nargs="*")
    args = parser.parse_args()
    try:
        if args.command == "verify-inputs":
            result = verify_inputs(args.work_dir, full_model_hash=args.full_model_hash)
        elif args.command == "verify-isolation":
            result = verify_isolation(args.work_dir, require_after=not args.allow_missing_after)
            require(result["passed"], "isolation_failed", "isolation comparison failed", result)
        elif args.command == "freeze":
            require(args.selection is not None, "missing_selection", "--selection is required")
            result = freeze_operating_point(
                args.work_dir, args.selection, authorized=args.authorize, output_path=args.output
            )
        elif args.command == "run-frozen-test":
            supplied_arguments = (
                args.runner_args if args.runner is not None or args.runner_args else None
            )
            return run_frozen_test(args.work_dir, args.runner, supplied_arguments)
        else:
            result = resume_state(args.work_dir)
        if args.output and args.command not in {"freeze"}:
            write_json(args.output, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except OperationalFailure as exc:
        print(json.dumps({"status": "blocked", "code": exc.code, "message": exc.message, "details": exc.details}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli())

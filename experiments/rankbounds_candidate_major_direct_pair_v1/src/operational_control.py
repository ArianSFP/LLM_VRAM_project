"""Fail-closed isolation, validation-freeze, and one-time test controls.

The module reads validation metadata and tables only.  It never reads trace
payloads itself.  The test split can be opened only by ``run-frozen-test``
after a complete, authenticated validation selection has passed every gate.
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
from typing import Any, Iterable, Mapping, Sequence


SCHEMA = "rankbounds-candidate-major-operational-control-v1"
SOURCE_BRANCH = "agent/rankbounds-survivor-signed-certificate-v1"
SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
EXPERIMENT_BRANCH = "agent/rankbounds-candidate-major-direct-pair-v1"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
FOLDED_G_SHA256 = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"
VOCABULARY_ROWS = 248_320
SELECTED_EXPERTS = 8
PAGE_BYTES = 4_096

CONTINUATION_THRESHOLDS: Mapping[str, tuple[str, float | bool]] = {
    "containment_failures": ("eq", 0),
    "false_certificates": ("eq", 0),
    "at_least_one_width_meets_all_geometry_and_D6_traffic_limits": ("eq", True),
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
    "coarse_validation_run_id",
    "survivor_cascade_run_id",
    "selected_candidate_source",
    "selected_candidate_count",
    "selected_block_width",
    "selected_norm_encoding",
    "selected_residual_bounds",
    "selected_direct_d_cascade",
    "selected_sparse_order",
    "static_database_format",
    "validation_table_paths",
    "validation_metrics",
    "frozen_test_runner",
    "frozen_test_runner_args",
}

CODE_TREE_ROOTS = ("src", "scripts", "tests")
CODE_TREE_SUFFIXES = {".py", ".ps1"}
ENVIRONMENT_BINDING_PATHS = (
    "provenance/environment.json",
    "provenance/model_verification.json",
    "provenance/reused_artifacts.json",
    "provenance/implementation_freeze.json",
    "config/experiment.json",
    "config/blockwise.json",
    "config/direct_pair.json",
    "config/direct_d.json",
    "config/metrics.json",
)
SOURCE_MANIFEST_PAIRS = (
    ("source_before.json", "source_after.json"),
    ("dual_source_before.json", "dual_source_after.json"),
    ("trace_source_before.json", "trace_source_after.json"),
    ("repository_outside_before.json", "repository_outside_after.json"),
)
DEFAULT_COARSE_VALIDATION_RUN_ID = "validation"
DEFAULT_SURVIVOR_CASCADE_RUN_ID = "validation_survivor_direct_d"
FROZEN_TEST_RUNNER_PATH = "src/frozen_test_runner.py"
COARSE_GATE_TABLE_NAMES = {
    "full_vocabulary_scan.csv",
    "validation_selection.csv",
}
CASCADE_GATE_TABLE_NAMES = {
    "direct_d_survivor_results.csv",
    "direct_d_precision_progression.csv",
    "sparse_d_corrections.csv",
    "exact_d_fallback.csv",
    "proof_cascade.csv",
    "runtime_traffic.csv",
    "soundness_audit.csv",
}
REQUIRED_GATE_TABLE_NAMES = COARSE_GATE_TABLE_NAMES | CASCADE_GATE_TABLE_NAMES
COMPLETE_VOCABULARY_STATUSES = {
    "complete_0_through_248319_exactly_once",
    "complete_via_prior_scan_plus_refined_survivors",
    "coarse_complete_then_all_survivors_refined",
}
APPROVED_INACCESSIBLE_CACHE_COMPONENTS = {
    ".pytest_cache",
    "pytest_cache",
    "pytest_cache_audit",
    "pytest_plot_artifacts",
    "pytest_run_layout",
    "pytest-of-arian",
}


class OperationalFailure(RuntimeError):
    """A fail-closed operational rejection with a stable machine code."""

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
    require(math.isfinite(result), "invalid_gate_value", f"{field} is non-finite", value)
    if field.endswith("_rate"):
        require(0.0 <= result <= 1.0, "invalid_rate", f"{field} must be in [0,1]", result)
    return result


def evaluate_gate(
    metrics: Mapping[str, Any],
    thresholds: Mapping[str, tuple[str, float | bool]],
    *,
    gate_name: str,
) -> dict[str, Any]:
    """Evaluate all declared conditions; unavailable values fail as missing."""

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
        raw = metrics[field]
        if isinstance(threshold, bool):
            valid = isinstance(raw, bool)
            observed: Any = raw
            passed = valid and raw is threshold
            reason = "evaluated" if valid else "not_boolean"
        else:
            observed = _number(raw, field)
            if operator == "eq":
                passed = observed == float(threshold)
            elif operator == "le":
                passed = observed <= float(threshold)
            elif operator == "ge":
                passed = observed >= float(threshold)
            else:
                raise OperationalFailure("invalid_operator", f"unsupported operator {operator}")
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
        "schema": f"rankbounds-candidate-major-{gate_name}-gate-v1",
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
    work_dir = Path(work_dir).resolve()
    rows: list[dict[str, Any]] = []
    for root_name in CODE_TREE_ROOTS:
        root = work_dir / root_name
        if not root.exists():
            continue
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold()):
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


def _manifest_records(payload: Mapping[str, Any], label: str) -> list[tuple[str, int, str]]:
    files = payload.get("files")
    require(isinstance(files, list), "invalid_manifest", f"{label} files are missing")
    rows: list[tuple[str, int, str]] = []
    for row in files:
        require(isinstance(row, Mapping), "invalid_manifest", f"{label} has a non-object file row")
        relative = str(row.get("relative_path", "")).replace("\\", "/")
        size = row.get("bytes")
        digest = str(row.get("sha256", ""))
        require(relative != "" and isinstance(size, int) and size >= 0, "invalid_manifest", f"{label} file row is invalid", row)
        require(len(digest) == 64, "invalid_manifest", f"{label} file digest is invalid", row)
        rows.append((relative.casefold(), size, digest.lower()))
    rows.sort()
    require(len(rows) == len(set(row[0] for row in rows)), "duplicate_manifest_path", f"{label} repeats a path")
    return rows


def _normal_error_path(raw: Any) -> str:
    return os.path.normcase(os.path.abspath(os.path.normpath(str(raw))))


def _manifest_errors(
    payload: Mapping[str, Any], label: str, work_dir: Path
) -> tuple[list[tuple[str, str]], bool, list[dict[str, Any]]]:
    errors = payload.get("enumeration_errors")
    require(isinstance(errors, list), "invalid_manifest", f"{label} enumeration_errors are missing")
    repo = work_dir.parents[1].resolve()
    normalized: list[tuple[str, str]] = []
    policy_rows: list[dict[str, Any]] = []
    approved = True
    for row in errors:
        require(isinstance(row, Mapping), "invalid_manifest", f"{label} has a non-object error row")
        raw_path = row.get("path", row.get("target"))
        error_type = str(row.get("type", row.get("category", "")))
        require(raw_path not in {None, ""} and error_type != "", "invalid_manifest", f"{label} error row is invalid", row)
        normalized_path = _normal_error_path(raw_path)
        path = Path(normalized_path)
        try:
            inside_repo = path == repo or repo in path.parents
            inside_work = path == work_dir or work_dir in path.parents
        except (OSError, ValueError):
            inside_repo = False
            inside_work = True
        # Approve cache components only within the repository-relative error
        # path.  Host/test-harness ancestors (for example ``pytest-of-arian``)
        # must not whitelist an unrelated repository path.
        try:
            relative_parts = path.relative_to(repo).parts if inside_repo else ()
        except (OSError, ValueError):
            relative_parts = ()
        components = {part.casefold() for part in relative_parts}
        cache_approved = bool(components & APPROVED_INACCESSIBLE_CACHE_COMPONENTS)
        type_approved = error_type.casefold() == "permissionerror"
        row_approved = inside_repo and not inside_work and cache_approved and type_approved
        approved = approved and row_approved
        normalized.append((normalized_path.casefold(), error_type.casefold()))
        policy_rows.append(
            {
                "path": normalized_path,
                "type": error_type,
                "inside_repository": inside_repo,
                "outside_work_dir": not inside_work,
                "approved_cache_path": cache_approved,
                "approved": row_approved,
            }
        )
    normalized.sort()
    require(len(normalized) == len(set(normalized)), "duplicate_enumeration_error", f"{label} repeats an enumeration error")
    return normalized, approved, policy_rows


def _tracked_paths(status: Any) -> list[str]:
    paths: list[str] = []
    for raw_line in str(status or "").splitlines():
        if not raw_line.strip():
            continue
        require(len(raw_line) >= 4, "invalid_git_status", "tracked status row is malformed", raw_line)
        text = raw_line[3:].strip()
        if " -> " in text:
            text = text.rsplit(" -> ", 1)[1]
        if text.startswith('"') and text.endswith('"'):
            text = text[1:-1]
        paths.append(text.replace("\\", "/"))
    return paths


def _outside_work_paths(paths: Iterable[str], work_relative: str) -> list[str]:
    return sorted(
        {
            path
            for path in paths
            if path != work_relative.rstrip("/") and not path.startswith(work_relative)
        },
        key=str.casefold,
    )


def _verify_integrity_incidents(work_dir: Path) -> dict[str, Any]:
    """Authenticate the ledger for transient writes outside WORK_DIR.

    Content equality in the before/after repository manifests is the final
    scientific proof.  This ledger additionally makes every observed
    procedural write explicit and checks that its path is absent at review
    time.  A path must be repository-relative so it cannot silently name a
    target outside the repository being audited.
    """

    ledger_path = work_dir / "provenance" / "integrity_incidents.json"
    require(
        ledger_path.is_file(),
        "missing_integrity_ledger",
        "integrity incident ledger is required",
        str(ledger_path),
    )
    payload = load_json(ledger_path, "integrity incident ledger")
    require(
        isinstance(payload, Mapping)
        and payload.get("schema") == "rankbounds-candidate-major-integrity-incidents-v1"
        and isinstance(payload.get("incidents"), list),
        "invalid_integrity_ledger",
        "integrity incident ledger has an invalid schema",
    )
    repo = work_dir.parents[1].resolve()
    rows: list[dict[str, Any]] = []
    passed = True
    for index, incident in enumerate(payload["incidents"]):
        require(
            isinstance(incident, Mapping),
            "invalid_integrity_incident",
            "integrity incident must be an object",
            index,
        )
        raw = incident.get("repository_relative_path", incident.get("path"))
        relative = Path(str(raw or "").replace("\\", "/"))
        relative_ok = bool(raw) and not relative.is_absolute() and ".." not in relative.parts
        resolved = (repo / relative).resolve() if relative_ok else repo
        outside_work = relative_ok and resolved != work_dir and work_dir not in resolved.parents
        inside_repo = relative_ok and (resolved == repo or repo in resolved.parents)
        removed = not resolved.exists() if relative_ok and inside_repo else False
        row_passed = (
            relative_ok
            and inside_repo
            and outside_work
            and incident.get("status") == "removed"
            and incident.get("scientific_impact") == "none"
            and bool(str(incident.get("remediation", "")).strip())
            and removed
        )
        passed = passed and row_passed
        rows.append(
            {
                "index": index,
                "repository_relative_path": relative.as_posix() if relative_ok else str(raw),
                "inside_repository": inside_repo,
                "outside_work_dir": outside_work,
                "recorded_removed": incident.get("status") == "removed",
                "absent_at_verification": removed,
                "scientific_impact_none": incident.get("scientific_impact") == "none",
                "passed": row_passed,
            }
        )
    return {
        "passed": passed,
        "incident_count": len(rows),
        "ledger_sha256": sha256_file(ledger_path),
        "checks": rows,
        "final_content_equality_required": True,
    }


def _verify_checkpoint(work_dir: Path, *, require_after: bool) -> dict[str, Any]:
    provenance = work_dir / "provenance"
    names = ["source_checkpoint_before.json"]
    after = provenance / "source_checkpoint_after.json"
    if after.is_file():
        names.append("source_checkpoint_after.json")
    rows: list[dict[str, Any]] = []
    work_relative = work_dir.relative_to(work_dir.parents[1]).as_posix().rstrip("/") + "/"
    passed = True
    outside_untracked_by_name: dict[str, list[str]] = {}
    for name in names:
        payload = load_json(provenance / name, name)
        tracked = _tracked_paths(payload.get("tracked_status"))
        outside = _outside_work_paths(tracked, work_relative)
        untracked = _tracked_paths(payload.get("untracked_status"))
        outside_untracked = _outside_work_paths(untracked, work_relative)
        committed = [
            line.replace("\\", "/")
            for line in str(payload.get("committed_paths_since_source", "")).splitlines()
            if line.strip()
        ]
        committed_touched = sorted(
            {
                line.replace("\\", "/")
                for line in str(
                    payload.get("committed_paths_touched_since_source", "")
                ).splitlines()
                if line.strip()
            },
            key=str.casefold,
        )
        committed_outside = _outside_work_paths(committed, work_relative)
        committed_touched_outside = _outside_work_paths(committed_touched, work_relative)
        outside_untracked_by_name[name] = outside_untracked
        valid = (
            payload.get("source_branch") == SOURCE_BRANCH
            and payload.get("source_commit") == SOURCE_COMMIT
            and payload.get("expected_source_commit") == SOURCE_COMMIT
            and payload.get("source_commit_matches") is True
            and payload.get("current_branch") == EXPERIMENT_BRANCH
            and not outside
            and not committed_outside
            and not committed_touched_outside
        )
        passed = passed and valid
        rows.append(
            {
                "checkpoint": name,
                "source_ref_matches": payload.get("source_commit") == SOURCE_COMMIT,
                "tracked_paths": tracked,
                "tracked_paths_outside_work_dir": outside,
                "untracked_paths": untracked,
                "preexisting_untracked_paths_outside_work_dir": outside_untracked,
                "committed_paths_since_source": committed,
                "committed_paths_outside_work_dir": committed_outside,
                "committed_paths_touched_since_source": committed_touched,
                "committed_paths_touched_outside_work_dir": committed_touched_outside,
                "passed": valid,
            }
        )
    if require_after and not after.is_file():
        passed = False
        rows.append({"checkpoint": "source_checkpoint_after.json", "passed": False, "status": "missing"})
    if after.is_file():
        before_untracked = outside_untracked_by_name.get("source_checkpoint_before.json", [])
        after_untracked = outside_untracked_by_name.get("source_checkpoint_after.json", [])
        unchanged_preexisting_untracked = before_untracked == after_untracked
        passed = passed and unchanged_preexisting_untracked
        rows.append(
            {
                "checkpoint": "outside_untracked_comparison",
                "before": before_untracked,
                "after": after_untracked,
                "unchanged_preexisting_only": unchanged_preexisting_untracked,
                "passed": unchanged_preexisting_untracked,
            }
        )
    return {"passed": passed, "checks": rows}


def verify_isolation(work_dir: Path, *, require_after: bool = True) -> dict[str, Any]:
    """Compare accessible content and unchanged approved cache-access failures.

    File timestamps and exception messages are deliberately not identity data.
    A stable ``PermissionError`` set is accepted only for the explicitly listed
    pytest-cache paths.  New, missing, moved, or differently typed errors fail.
    """

    work_dir = Path(work_dir).resolve()
    provenance = work_dir / "provenance"
    comparisons: list[dict[str, Any]] = []
    for before_name, after_name in SOURCE_MANIFEST_PAIRS:
        before = load_json(provenance / before_name, before_name)
        before_records = _manifest_records(before, before_name)
        before_errors, before_policy, before_policy_rows = _manifest_errors(
            before, before_name, work_dir
        )
        before_valid = before_policy
        after_path = provenance / after_name
        if not after_path.is_file():
            comparisons.append(
                {
                    "before": before_name,
                    "after": after_name,
                    "status": "missing_after",
                    "unchanged": False,
                    "before_manifest_valid": before_valid,
                    "before_enumeration_error_policy": before_policy_rows,
                }
            )
            continue
        after = load_json(after_path, after_name)
        after_records = _manifest_records(after, after_name)
        after_errors, after_policy, after_policy_rows = _manifest_errors(
            after, after_name, work_dir
        )
        records_equal = before_records == after_records
        errors_equal = before_errors == after_errors
        aggregates_equal = (
            before.get("aggregate_sha256") == after.get("aggregate_sha256")
            and before.get("file_count") == after.get("file_count") == len(before_records)
            and before.get("total_bytes") == after.get("total_bytes")
            == sum(row[1] for row in before_records)
        )
        unchanged = before_policy and after_policy and records_equal and errors_equal and aggregates_equal
        comparisons.append(
            {
                "before": before_name,
                "after": after_name,
                "before_aggregate": before.get("aggregate_sha256"),
                "after_aggregate": after.get("aggregate_sha256"),
                "file_records_equal_ignoring_timestamps": records_equal,
                "enumeration_error_path_type_sets_equal": errors_equal,
                "aggregate_count_and_bytes_equal": aggregates_equal,
                "before_enumeration_error_policy": before_policy_rows,
                "after_enumeration_error_policy": after_policy_rows,
                "approved_unchanged_inaccessible_cache_paths": bool(before_errors) and errors_equal and before_policy and after_policy,
                "unchanged": unchanged,
                "status": "pass" if unchanged else "fail",
            }
        )
    checkpoint = _verify_checkpoint(work_dir, require_after=require_after)
    incidents = _verify_integrity_incidents(work_dir)
    available_ok = all(
        item.get("before_manifest_valid") is True
        if item["status"] == "missing_after"
        else item.get("unchanged") is True
        for item in comparisons
    )
    missing_after = [item["after"] for item in comparisons if item["status"] == "missing_after"]
    if require_after:
        passed = available_ok and not missing_after and checkpoint["passed"] and incidents["passed"]
        status = "pass" if passed else "fail"
    else:
        passed = available_ok and checkpoint["passed"] and incidents["passed"]
        status = "pass_available" if passed and not missing_after else (
            "pass_pending_after" if passed else "fail"
        )
        # Correct the label: no missing files means every available comparison passed.
        if passed and missing_after:
            status = "pass_pending_after"
    return {
        "schema": SCHEMA,
        "checked_utc": utc_now(),
        "status": status,
        "passed": passed,
        "final_verification": bool(passed and require_after),
        "missing_after_manifests": missing_after,
        "comparisons": comparisons,
        "source_checkpoint": checkpoint,
        "integrity_incidents": incidents,
    }


def _as_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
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


def _first(row: Mapping[str, Any], fields: Sequence[str], label: str) -> Any:
    for field in fields:
        if field in row and str(row[field]).strip() != "":
            return row[field]
    raise OperationalFailure("missing_table_field", f"{label} is unavailable", list(fields))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, "invalid_table", "table has no header", str(path))
        return list(reader)


def _canonical_relative(work_dir: Path, relative: Any) -> tuple[str, Path]:
    raw = Path(str(relative))
    require(not raw.is_absolute(), "absolute_validation_path", "validation paths must be relative", str(raw))
    resolved = (work_dir / raw).resolve()
    require(work_dir == resolved or work_dir in resolved.parents, "path_escape", "path escapes WORK_DIR", str(raw))
    return resolved.relative_to(work_dir).as_posix(), resolved


def _run_id(value: Any, field: str) -> str:
    result = str(value)
    require(
        bool(result) and all(character.isalnum() or character in "_.-" for character in result),
        "invalid_run_id",
        f"{field} contains unsafe path characters",
        value,
    )
    require(result[0].isalnum(), "invalid_run_id", f"{field} must start alphanumerically", value)
    return result


def _token_key(row: Mapping[str, Any]) -> tuple[str, int]:
    return str(row.get("sequence", "")), _as_int(row.get("token_position"), "token_position")


def _validate_deployable_row(row: Mapping[str, Any], path: Path, line: int) -> None:
    text = " ".join(str(value).casefold() for value in row.values())
    require("grade_b2" in str(row.get("evidence_grade", "")).casefold(), "wrong_evidence_grade", "selected evidence is not Grade B2", {"path": str(path), "line": line})
    require("oracle" not in text and "activation_contracted" not in text, "oracle_selected_as_b2", "oracle-labelled evidence cannot be selected as Grade B2", {"path": str(path), "line": line})
    require(row.get("source_commit") == SOURCE_COMMIT and row.get("model_sha") == MODEL_SHA256, "wrong_evidence_identity", "row source/model identity is wrong", {"path": str(path), "line": line})
    require(str(row.get("split", "")).casefold() == "validation", "wrong_evidence_split", "selected row is not validation evidence", {"path": str(path), "line": line})
    require(str(row.get("trace_sha", "")).strip().casefold() not in {"", "none"}, "missing_trace_identity", "selected token row has no trace hash", {"path": str(path), "line": line})
    require(str(row.get("complete_vocabulary_status", "")).casefold() in COMPLETE_VOCABULARY_STATUSES, "incomplete_vocabulary", "selected row lacks complete vocabulary coverage", {"path": str(path), "line": line})
    require(str(row.get("containment_status", "")).casefold() == "contained", "containment_not_proven", "selected row is not contained", {"path": str(path), "line": line})
    require(not _as_bool(row.get("test_opened", "False"), "test_opened"), "test_evidence_open", "validation row says test was opened", {"path": str(path), "line": line})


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


def _same_metric(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    try:
        a = float(left)
        b = float(right)
    except (TypeError, ValueError):
        return left == right
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-9)


def _stage_order(row: Mapping[str, Any]) -> int:
    stage = str(row.get("direct_D_stage", row.get("stage", ""))).upper().replace("-", "_")
    if stage in {"D0", "COARSE", "FACTOR_SCREEN"}:
        return 0
    if stage == "D4":
        return 10
    if stage.startswith("DS") or "SPARSE" in stage:
        return 20 + _as_int(row.get("correction_count", 0), "correction_count")
    if stage == "D6":
        return 100
    if stage in {"DEXACT", "EXACT_D", "EXACT_INTERVAL", "EXACT"}:
        return 1000
    return -1


def _direct_bytes(rows: Sequence[Mapping[str, Any]]) -> int:
    cumulative = [
        _as_int(
            _first(
                row,
                ("cumulative_logical_bytes", "cumulative_bytes"),
                "cumulative proof bytes",
            ),
            "cumulative_logical_bytes",
        )
        for row in rows
        if any(
            str(row.get(field, "")).strip() != ""
            for field in ("cumulative_logical_bytes", "cumulative_bytes")
        )
    ]
    if cumulative:
        return max(cumulative)
    incremental = [
        _as_int(
            _first(
                row,
                ("incremental_logical_bytes", "incremental_bytes"),
                "incremental proof bytes",
            ),
            "incremental_logical_bytes",
        )
        for row in rows
        if any(
            str(row.get(field, "")).strip() != ""
            for field in ("incremental_logical_bytes", "incremental_bytes")
        )
    ]
    if incremental:
        return sum(incremental)
    return sum(
        _as_int(row.get("logical_bytes", 0), "logical_bytes")
        for row in rows
        if str(row.get("logical_bytes", "0")).strip() != ""
    )


def _continuation_width_exists(scan_rows: Sequence[Mapping[str, Any]]) -> bool:
    groups: dict[tuple[int, str], list[int]] = {}
    for row in scan_rows:
        try:
            width = _as_int(row.get("block_width"), "block_width")
            survivors = _as_int(row.get("survivors"), "survivors")
        except OperationalFailure:
            continue
        encoding = str(row.get("norm_encoding", ""))
        groups.setdefault((width, encoding), []).append(survivors)
    for values in groups.values():
        if len(values) != 32:
            continue
        p50 = _quantile(values, 0.50)
        p95 = _quantile(values, 0.95)
        maximum = max(values)
        # Declared candidate-major model: one 4-KiB D6 page per selected expert/survivor.
        modeled_d6 = math.ceil(p95) * SELECTED_EXPERTS * PAGE_BYTES
        if p50 <= 8 and p95 <= 256 and maximum <= 2_048 and modeled_d6 < 8_912_896:
            return True
    return False


def authenticate_validation_selection(
    work_dir: Path, selection: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Recompute gates from separately authenticated coarse and D-cascade runs.

    The coarse scanner and survivor cascade deliberately write different run
    directories.  Treating the coarse run's ``not_run`` D placeholders as the
    cascade would be both incomplete evidence and a traffic-accounting error.
    """

    work_dir = Path(work_dir).resolve()
    coarse_run_id = _run_id(selection["coarse_validation_run_id"], "coarse_validation_run_id")
    cascade_run_id = _run_id(selection["survivor_cascade_run_id"], "survivor_cascade_run_id")
    require(coarse_run_id != cascade_run_id, "run_identity_collision", "coarse and cascade runs must be distinct")
    coarse_summary_path = work_dir / "runs" / coarse_run_id / "summary.json"
    cascade_summary_path = work_dir / "runs" / cascade_run_id / "summary.json"
    summary = load_json(coarse_summary_path, "coarse validation summary")
    cascade_summary = load_json(cascade_summary_path, "survivor-cascade validation summary")
    require(
        summary.get("schema") == "rankbounds-candidate-major-genuine-stage-v1"
        and summary.get("stage") == "validation"
        and summary.get("status") == "complete"
        and summary.get("source_commit") == SOURCE_COMMIT
        and summary.get("model_sha256") == MODEL_SHA256
        and summary.get("folded_g_sha256") == FOLDED_G_SHA256
        and summary.get("positions") == 32
        and summary.get("test_opened") is False,
        "unauthenticated_validation_summary",
        "coarse validation summary identity, completion state, or test state is invalid",
        str(coarse_summary_path),
    )
    require(
        cascade_summary.get("schema") == "rankbounds-candidate-major-survivor-cascade-v1"
        and cascade_summary.get("status") == "complete"
        and cascade_summary.get("run_id") == cascade_run_id
        and cascade_summary.get("coarse_run_id") == coarse_run_id
        and cascade_summary.get("coarse_summary_sha256") == sha256_file(coarse_summary_path)
        and cascade_summary.get("source_commit") == SOURCE_COMMIT
        and cascade_summary.get("model_sha256") == MODEL_SHA256
        and cascade_summary.get("folded_g_sha256") == FOLDED_G_SHA256
        and cascade_summary.get("positions") == 32
        and cascade_summary.get("containment_failures") == 0
        and cascade_summary.get("false_certificates") == 0
        and cascade_summary.get("test_opened") is False,
        "unauthenticated_cascade_summary",
        "survivor cascade identity, soundness, completion state, or test state is invalid",
        str(cascade_summary_path),
    )
    coarse_hashes = summary.get("table_hashes")
    cascade_hashes = cascade_summary.get("table_hashes")
    require(isinstance(coarse_hashes, Mapping), "missing_table_hashes", "coarse summary lacks table hashes")
    require(isinstance(cascade_hashes, Mapping), "missing_table_hashes", "cascade summary lacks table hashes")
    cascade_checkpoint = load_json(
        work_dir / "runs" / cascade_run_id / "checkpoints" / "run_complete.json",
        "survivor-cascade completion checkpoint",
    )
    require(
        cascade_checkpoint.get("status") == "complete"
        and cascade_checkpoint.get("summary_sha256") == sha256_file(cascade_summary_path)
        and cascade_checkpoint.get("test_opened") is False,
        "unauthenticated_cascade_checkpoint",
        "survivor-cascade checkpoint does not bind its completed closed-test summary",
    )
    coarse_config_path = work_dir / "runs" / coarse_run_id / "resolved_config.json"
    cascade_config_path = work_dir / "runs" / cascade_run_id / "resolved_config.json"
    coarse_config = load_json(coarse_config_path, "coarse resolved configuration")
    cascade_config = load_json(cascade_config_path, "survivor-cascade resolved configuration")
    require(
        coarse_config.get("schema") == "rankbounds-candidate-major-genuine-run-config-v1"
        and coarse_config.get("stage") == "validation"
        and coarse_config.get("source_commit") == SOURCE_COMMIT
        and coarse_config.get("test_opened") is False,
        "unauthenticated_coarse_config",
        "coarse resolved configuration identity or test state is invalid",
    )
    require(
        cascade_config.get("schema") == "rankbounds-candidate-major-survivor-cascade-config-v1"
        and cascade_config.get("run_id") == cascade_run_id
        and cascade_config.get("coarse_run_id") == coarse_run_id
        and cascade_config.get("coarse_summary_sha256") == sha256_file(coarse_summary_path)
        and cascade_config.get("source_commit") == SOURCE_COMMIT
        and cascade_config.get("model_sha256") == MODEL_SHA256
        and cascade_config.get("folded_g_sha256") == FOLDED_G_SHA256
        and cascade_config.get("test_opened") is False,
        "unauthenticated_cascade_config",
        "survivor-cascade resolved configuration identity or test state is invalid",
    )

    expected_paths = {
        name: f"runs/{coarse_run_id}/tables/{name}" for name in COARSE_GATE_TABLE_NAMES
    }
    expected_paths.update(
        {name: f"runs/{cascade_run_id}/tables/{name}" for name in CASCADE_GATE_TABLE_NAMES}
    )
    requested = selection.get("validation_table_paths")
    require(isinstance(requested, list) and requested, "missing_tables", "validation tables are required")
    canonical_requested = [_canonical_relative(work_dir, value)[0] for value in requested]
    require(
        len(canonical_requested) == len(set(canonical_requested)),
        "duplicate_table_path",
        "validation table paths repeat",
    )
    require(
        set(canonical_requested) == set(expected_paths.values()),
        "noncanonical_validation_tables",
        "freeze evidence must be exactly the authenticated coarse and cascade gate tables",
        {"expected": sorted(expected_paths.values()), "observed": sorted(canonical_requested)},
    )
    tables: dict[str, Path] = {}
    table_hashes: dict[str, str] = {}
    for name, canonical in expected_paths.items():
        _, path = _canonical_relative(work_dir, canonical)
        require(path.is_file(), "missing_table", "validation table is missing", canonical)
        observed = sha256_file(path)
        expected = (coarse_hashes if name in COARSE_GATE_TABLE_NAMES else cascade_hashes).get(name)
        require(
            expected == observed,
            "unauthenticated_validation_table",
            "table hash differs from its producing run summary",
            {"path": canonical, "expected": expected, "observed": observed},
        )
        tables[name] = path
        table_hashes[canonical] = observed

    width = _as_int(selection["selected_block_width"], "selected_block_width")
    encoding = str(selection["selected_norm_encoding"])
    candidate_source = str(selection["selected_candidate_source"])
    candidate_count = _as_int(selection["selected_candidate_count"], "selected_candidate_count")
    selected_bounds = selection["selected_residual_bounds"]
    require(
        isinstance(selected_bounds, list)
        and selected_bounds
        and all(isinstance(item, str) and item for item in selected_bounds),
        "invalid_residual_selection",
        "selected_residual_bounds must be a nonempty list of bound-family names",
    )
    require(candidate_count == 1, "unsupported_candidate_count", "this freeze path authenticates the completed top-one cascade only", candidate_count)
    require(candidate_source in {"rank_zero_shadow_candidate", "rank_zero_shadow_top1"}, "invalid_candidate_source", "only the frozen rank-zero shadow top-one source is supported", candidate_source)
    require(
        _as_int(summary.get("best_block_width"), "summary.best_block_width") == width,
        "selected_width_mismatch",
        "selected width differs from the predeclared economic selection in the coarse summary",
    )
    require(
        selection["selected_direct_d_cascade"] == cascade_config.get("stages")
        and selection["selected_sparse_order"] == cascade_config.get("sparse_order"),
        "cascade_selection_mismatch",
        "selected direct-D schedule or sparse order differs from the completed cascade",
    )
    require(
        selection["static_database_format"]
        == "candidate_major_float32_upward_block_norms_plus_nested_direct_D_dual_v1",
        "database_format_mismatch",
        "frozen static database format is not the audited candidate-major/nested-D format",
    )

    scan_path = tables["full_vocabulary_scan.csv"]
    all_scan = _read_csv(scan_path)
    selected_scan = [
        row
        for row in all_scan
        if "grade_b2" in str(row.get("evidence_grade", "")).casefold()
        and str(row.get("split", "")).casefold() == "validation"
        and _as_int(row.get("block_width"), "block_width") == width
        and str(row.get("norm_encoding", "")) == encoding
    ]
    keys = [_token_key(row) for row in selected_scan]
    require(len(selected_scan) == 32 and len(set(keys)) == 32, "incomplete_selected_validation", "selected scan must contain exactly 32 unique validation positions", {"rows": len(selected_scan), "unique": len(set(keys))})
    for line, row in enumerate(selected_scan, 2):
        _validate_deployable_row(row, scan_path, line)
        require(not _as_bool(row.get("false_certificate", "False"), "false_certificate"), "false_certificate", "selected scan declares a false certificate", _token_key(row))
        require(_as_int(row.get("containment_failures", 0), "containment_failures") == 0, "containment_failure", "selected scan declares a containment failure", _token_key(row))
    observed_bounds = {str(row.get("bound_family", "")) for row in selected_scan}
    require(
        observed_bounds <= set(selected_bounds),
        "residual_selection_mismatch",
        "selected residual-bound names do not cover the scan's bound families",
        {"declared": selected_bounds, "observed": sorted(observed_bounds)},
    )

    selection_rows = _read_csv(tables["validation_selection.csv"])
    matching = [
        row for row in selection_rows
        if _as_int(row.get("block_width"), "block_width") == width
        and str(row.get("norm_encoding", "")) == encoding
    ]
    require(len(matching) == 1, "selection_not_in_table", "validation_selection.csv must identify exactly the requested width/encoding", {"matching_rows": len(matching)})
    require(
        _as_bool(matching[0].get("continuation_gate_passed", "False"), "continuation_gate_passed"),
        "selection_failed_continuation",
        "validation selection row did not pass the continuation gate",
    )
    if "selected_candidate_source" in matching[0]:
        require(matching[0]["selected_candidate_source"] == candidate_source, "candidate_source_mismatch", "selected candidate source differs from validation table")

    scan_by_key = {_token_key(row): row for row in selected_scan}
    proof_path = tables["proof_cascade.csv"]
    proof_rows = _read_csv(proof_path)
    token_proofs: dict[tuple[str, int], list[dict[str, str]]] = {key: [] for key in keys}
    for line, row in enumerate(proof_rows, 2):
        if "grade_b2" not in str(row.get("evidence_grade", "")).casefold():
            continue
        key = _token_key(row)
        if key not in token_proofs:
            continue
        _validate_deployable_row(row, proof_path, line)
        scan_row = scan_by_key[key]
        require(
            str(row.get("candidate")) == str(scan_row.get("candidate"))
            and row.get("trace_sha") == scan_row.get("trace_sha"),
            "cascade_identity_mismatch",
            "proof-cascade row does not belong to the selected scan row",
            key,
        )
        text = " ".join(str(value).casefold() for value in row.values())
        require("expert_weight_precision" not in text and "higher_precision_expert" not in text, "expert_precision_fallback", "expert-weight precision refinement is forbidden", key)
        require(
            not _as_bool(row.get("false_certificate", "False"), "false_certificate")
            and _as_int(row.get("containment_failures", 0), "containment_failures") == 0,
            "cascade_soundness_failure",
            "proof-cascade row declares a false certificate or containment failure",
            key,
        )
        token_proofs[key].append(row)

    result_path = tables["direct_d_survivor_results.csv"]
    result_rows = _read_csv(result_path)
    selected_results: dict[tuple[str, int], dict[str, str]] = {}
    for line, row in enumerate(result_rows, 2):
        if "grade_b2" not in str(row.get("evidence_grade", "")).casefold():
            continue
        key = _token_key(row)
        if key not in token_proofs:
            continue
        _validate_deployable_row(row, result_path, line)
        require(key not in selected_results, "duplicate_cascade_result", "survivor result duplicates a validation token", key)
        scan_row = scan_by_key[key]
        require(
            str(row.get("candidate")) == str(scan_row.get("candidate"))
            and row.get("trace_sha") == scan_row.get("trace_sha"),
            "cascade_identity_mismatch",
            "survivor result does not belong to the selected scan row",
            key,
        )
        require(
            _as_bool(row.get("candidate_correct"), "candidate_correct")
            == _as_bool(scan_row.get("candidate_correct"), "candidate_correct"),
            "candidate_correctness_mismatch",
            "coarse and cascade post-hoc candidate correctness differ",
            key,
        )
        require(
            not _as_bool(row.get("false_certificate", "False"), "false_certificate")
            and _as_int(row.get("containment_failures", 0), "containment_failures") == 0,
            "cascade_soundness_failure",
            "survivor result declares a false certificate or containment failure",
            key,
        )
        selected_results[key] = row
    require(
        set(selected_results) == set(keys),
        "incomplete_cascade_results",
        "survivor result table must cover exactly all selected validation positions",
        {"expected": len(keys), "observed": len(selected_results)},
    )

    certified: dict[tuple[str, int], bool] = {}
    exact_fallback: dict[tuple[str, int], bool] = {}
    unresolved: dict[tuple[str, int], bool] = {}
    total_bytes: dict[tuple[str, int], int] = {}
    for key, rows in token_proofs.items():
        require(rows, "missing_cascade_position", "proof cascade lacks a selected validation position", key)
        ordered = sorted(rows, key=_stage_order)
        require(_stage_order(ordered[-1]) >= 0, "unknown_final_stage", "proof cascade has no recognized final stage", key)
        remaining_sequence = [
            _as_int(_first(row, ("survivors_remaining", "survivors"), "stage survivors"), "survivors_remaining")
            for row in ordered
        ]
        require(
            all(right <= left for left, right in zip(remaining_sequence, remaining_sequence[1:])),
            "survivor_growth",
            "survivor count grew during the direct-D cascade",
            key,
        )
        final = ordered[-1]
        remaining = _as_int(_first(final, ("survivors_remaining", "survivors"), "final survivors"), "survivors_remaining")
        result = selected_results[key]
        result_remaining = _as_int(result.get("survivors_after_exact"), "survivors_after_exact")
        result_certified = _as_bool(result.get("certified"), "certified")
        require(
            remaining == result_remaining and result_certified == (remaining == 0),
            "cascade_state_inconsistent",
            "proof progression and token result disagree",
            key,
        )
        certified[key] = remaining == 0
        unresolved[key] = remaining > 0
        exact_rows = [row for row in ordered if _stage_order(row) == 1000]
        exact_fallback[key] = _as_bool(result.get("exact_D_fallback"), "exact_D_fallback")
        require(exact_fallback[key] == bool(exact_rows), "exact_fallback_mismatch", "result exact-D flag differs from proof progression", key)
        require(not unresolved[key] or exact_rows, "incomplete_exact_fallback", "unresolved position stopped before exact D", key)
        proof_bytes = _direct_bytes(ordered)
        result_bytes = _as_int(result.get("total_logical_bytes"), "total_logical_bytes")
        require(proof_bytes == result_bytes, "traffic_mismatch", "proof progression and survivor result total bytes differ", key)
        require(result_bytes >= _as_int(scan_by_key[key].get("logical_bytes"), "logical_bytes"), "traffic_underflow", "total proof traffic is less than the complete coarse scan", key)
        total_bytes[key] = result_bytes

    audit_path = tables["soundness_audit.csv"]
    audit_rows = _read_csv(audit_path)
    selected_audit: list[dict[str, str]] = []
    for line, row in enumerate(audit_rows, 2):
        if "grade_b2" not in str(row.get("evidence_grade", "")).casefold():
            continue
        if str(row.get("status", "")).casefold() == "no_rows":
            continue
        _validate_deployable_row(row, audit_path, line)
        selected_audit.append(row)
    audit_failures = 0
    for row in selected_audit:
        status = str(row.get("containment_status", "")).casefold()
        if status != "contained":
            audit_failures += 1
        if str(row.get("containment_failures", "")).strip() != "":
            audit_failures += max(0, _as_int(row["containment_failures"], "containment_failures"))
        if str(row.get("failure_count", "")).strip() != "":
            audit_failures += max(0, _as_int(row["failure_count"], "failure_count"))

    survivor_counts = [_as_int(row.get("survivors"), "survivors") for row in selected_scan]
    candidate_correct = {key: _as_bool(scan_by_key[key].get("candidate_correct"), "candidate_correct") for key in keys}
    correct_count = sum(candidate_correct.values())
    require(correct_count > 0, "no_correct_candidates", "conditional certificate rate has zero denominator")
    traffic = [total_bytes[key] for key in keys]
    containment_failures = audit_failures + sum(
        _as_int(row.get("containment_failures", 0), "containment_failures") for row in selected_scan
    )
    explicit_false = sum(_as_bool(row.get("false_certificate", "False"), "false_certificate") for row in selected_scan)
    false_certificates = max(explicit_false, sum((not candidate_correct[key]) and certified[key] for key in keys))
    continuation_exists = _continuation_width_exists(all_scan)
    require(summary.get("continuation_gate_passed") is continuation_exists, "summary_continuation_mismatch", "summary continuation result differs from recomputed scan geometry", {"summary": summary.get("continuation_gate_passed"), "recomputed": continuation_exists})
    derived = {
        "containment_failures": containment_failures,
        "false_certificates": false_certificates,
        "at_least_one_width_meets_all_geometry_and_D6_traffic_limits": continuation_exists,
        "conditional_post_direct_d_certificate_rate": sum(candidate_correct[key] and certified[key] for key in keys) / correct_count,
        "unconditional_post_direct_d_certificate_rate": sum(certified.values()) / 32,
        "median_pre_direct_d_survivors": _quantile(survivor_counts, 0.50),
        "p95_pre_direct_d_survivors": _quantile(survivor_counts, 0.95),
        "maximum_pre_direct_d_survivors": max(survivor_counts),
        "median_runtime_proof_bytes": _quantile(traffic, 0.50),
        "p95_runtime_proof_bytes": _quantile(traffic, 0.95),
        "exact_d_fallback_rate": sum(exact_fallback.values()) / 32,
        "unresolved_after_exact_d_correct_candidate_rate": sum(candidate_correct[key] and unresolved[key] for key in keys) / correct_count,
        "expert_weight_precision_fallback_count": 0,
    }
    declared = selection.get("validation_metrics")
    require(isinstance(declared, Mapping), "missing_metrics", "validation_metrics are required")
    for field, observed in derived.items():
        require(field in declared and _same_metric(observed, declared[field]), "declared_metric_mismatch", "declared validation metric differs from table recomputation", {"field": field, "recomputed": observed, "declared": declared.get(field)})
    require(
        _same_metric(cascade_summary.get("conditional_certificate_rate"), derived["conditional_post_direct_d_certificate_rate"])
        and _same_metric(cascade_summary.get("unconditional_certificate_rate"), derived["unconditional_post_direct_d_certificate_rate"])
        and _same_metric(cascade_summary.get("exact_D_fallback_rate"), derived["exact_d_fallback_rate"])
        and _same_metric(cascade_summary.get("unresolved_after_exact_D_correct_candidate_rate"), derived["unresolved_after_exact_d_correct_candidate_rate"])
        and _same_metric(cascade_summary.get("median_runtime_logical_bytes"), derived["median_runtime_proof_bytes"])
        and _same_metric(cascade_summary.get("p95_runtime_logical_bytes"), derived["p95_runtime_proof_bytes"]),
        "cascade_summary_metric_mismatch",
        "survivor-cascade summary differs from recomputed token results",
    )
    table_hashes[coarse_config_path.relative_to(work_dir).as_posix()] = sha256_file(coarse_config_path)
    table_hashes[cascade_config_path.relative_to(work_dir).as_posix()] = sha256_file(cascade_config_path)
    return derived, table_hashes, {
        "path": coarse_summary_path.relative_to(work_dir).as_posix(),
        "sha256": sha256_file(coarse_summary_path),
        "cascade_path": cascade_summary_path.relative_to(work_dir).as_posix(),
        "cascade_sha256": sha256_file(cascade_summary_path),
        "coarse_run_id": coarse_run_id,
        "cascade_run_id": cascade_run_id,
        "selected_positions": 32,
        "selected_block_width": width,
        "selected_norm_encoding": encoding,
    }


def _freeze_runner_binding(work_dir: Path, selection: Mapping[str, Any]) -> dict[str, Any]:
    relative, runner = _canonical_relative(work_dir, selection.get("frozen_test_runner"))
    relative_path = Path(relative)
    require(
        relative == FROZEN_TEST_RUNNER_PATH
        and relative_path.parts
        and relative_path.parts[0] in CODE_TREE_ROOTS
        and relative_path.suffix.casefold() == ".py",
        "untrusted_frozen_runner",
        "test runner must be the fixed WORK_DIR frozen-test implementation",
        relative,
    )
    require(runner.is_file(), "missing_runner", "frozen test runner does not exist", relative)
    arguments = selection.get("frozen_test_runner_args")
    require(isinstance(arguments, list) and all(isinstance(item, str) for item in arguments), "invalid_runner_arguments", "frozen runner arguments must be a list of strings")
    require(
        arguments == ["--execute-frozen-test", "--work-dir", "."],
        "invalid_runner_arguments",
        "frozen runner arguments must select the fixed one-shot execution mode",
        arguments,
    )
    completed = subprocess.run(
        [sys.executable, "-B", str(runner), "--preflight", "--work-dir", str(work_dir)],
        cwd=work_dir,
        check=False,
        capture_output=True,
        text=True,
    )
    require(
        completed.returncode == 0,
        "frozen_runner_preflight_failed",
        "frozen test runner is not executable without opening test data",
        {"return_code": completed.returncode, "stderr": completed.stderr[-2000:]},
    )
    return {"path": relative, "sha256": sha256_file(runner), "arguments": list(arguments)}


def _isolation_binding(work_dir: Path) -> dict[str, Any]:
    result = verify_isolation(work_dir, require_after=True)
    require(result["passed"], "isolation_failed", "final isolation comparison did not pass", result)
    paths = [f"provenance/{name}" for pair in SOURCE_MANIFEST_PAIRS for name in pair]
    paths.append("provenance/source_checkpoint_after.json")
    return {"verification": result, "manifest_hashes": hash_paths(work_dir, paths)}


def build_freeze_record(work_dir: Path, selection: Mapping[str, Any], *, authorized: bool) -> dict[str, Any]:
    work_dir = Path(work_dir).resolve()
    missing = sorted(REQUIRED_SELECTION_FIELDS - set(selection))
    require(not missing, "incomplete_selection", "selection fields are missing", missing)
    metrics, table_hashes, summary_binding = authenticate_validation_selection(work_dir, selection)
    continuation = evaluate_continuation_gate(metrics)
    final = evaluate_final_gate(metrics)
    require(continuation["passed"], "continuation_gate_failed", "candidate-major continuation gate did not pass", continuation)
    require(final["passed"], "final_gate_failed", "final validation gate did not pass", final)
    return {
        "schema": "rankbounds-candidate-major-frozen-operating-point-v1",
        "frozen": True,
        "frozen_utc": utc_now(),
        "authorized": bool(authorized),
        "test_opened": False,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "folded_g_sha256": FOLDED_G_SHA256,
        "selection": dict(selection),
        "authenticated_validation_metrics": metrics,
        "continuation_gate": continuation,
        "final_validation_gate": final,
        "code_tree": hash_code_tree(work_dir),
        "validation_table_hashes": table_hashes,
        "validation_summary": summary_binding,
        "environment_hashes": hash_paths(work_dir, ENVIRONMENT_BINDING_PATHS),
        "isolation": _isolation_binding(work_dir),
        "test_runner": _freeze_runner_binding(work_dir, selection),
    }


def _access_state(work_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    split = load_json(work_dir / "config/split_manifest.json", "split manifest")
    access = load_json(work_dir / "config/test_access.json", "test access config")
    ledger = load_json(work_dir / "provenance/test_access_ledger.json", "test access ledger")
    require(
        split.get("train") == {"sequences": 8, "positions": 64}
        and split.get("validation") == {"sequences": 4, "positions": 32}
        and split.get("test") == {"sequences": 4, "positions": 32}
        and split.get("whole_sequence_overlap") == 0,
        "split_contract_mismatch",
        "whole-sequence train/validation/test contract is not the authenticated 8/4/4 split",
    )
    authorized = [split.get("test_authorized"), access.get("test_authorized"), ledger.get("authorized")]
    opened = [split.get("test_opened"), access.get("test_opened"), ledger.get("opened")]
    reads = [split.get("test_payload_reads"), access.get("test_payload_files_read"), ledger.get("payload_reads")]
    require(all(isinstance(value, bool) for value in authorized + opened), "invalid_test_access_state", "authorization/open flags must be booleans")
    require(all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in reads), "invalid_test_access_state", "payload read counters must be nonnegative integers")
    require(len(set(authorized)) == len(set(opened)) == len(set(reads)) == 1, "test_access_state_mismatch", "split, access config, and ledger disagree", {"authorized": authorized, "opened": opened, "reads": reads})
    require(isinstance(ledger.get("events"), list), "invalid_test_access_ledger", "ledger events must be a list")
    return split, access, ledger, {"authorized": authorized[0], "opened": opened[0], "payload_reads": reads[0]}


def _write_access_state(
    work_dir: Path,
    split: dict[str, Any],
    access: dict[str, Any],
    ledger: dict[str, Any],
) -> None:
    write_json(work_dir / "config/split_manifest.json", split)
    write_json(work_dir / "config/test_access.json", access)
    write_json(work_dir / "provenance/test_access_ledger.json", ledger)


def freeze_operating_point(
    work_dir: Path,
    selection_path: Path,
    *,
    authorized: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    work_dir = Path(work_dir).resolve()
    split, access, ledger, state = _access_state(work_dir)
    require(not state["opened"] and state["payload_reads"] == 0, "test_already_open", "test access is no longer pristine", state)
    require(not state["authorized"] and not ledger["events"], "authorization_already_recorded", "test authorization has already been recorded")
    selection = load_json(selection_path, "validation selection")
    record = build_freeze_record(work_dir, selection, authorized=authorized)
    destination = output_path or work_dir / "config/frozen_operating_point.json"
    write_json(destination, record)
    if authorized:
        event = {
            "event": "test_authorized_at_freeze",
            "utc": utc_now(),
            "frozen_record_sha256": sha256_file(destination),
            "validation_summary_sha256": record["validation_summary"]["sha256"],
        }
        split.update(test_authorized=True)
        access.update(test_authorized=True)
        ledger.update(authorized=True)
        ledger["events"] = [*ledger["events"], event]
        _write_access_state(work_dir, split, access, ledger)
    return record


def verify_frozen_record(work_dir: Path, frozen: Mapping[str, Any]) -> None:
    work_dir = Path(work_dir).resolve()
    require(frozen.get("schema") == "rankbounds-candidate-major-frozen-operating-point-v1" and frozen.get("frozen") is True, "not_frozen", "operating point is not a candidate-major freeze")
    require(frozen.get("authorized") is True, "not_authorized", "test access is not explicitly authorized")
    require(frozen.get("test_opened") is False, "test_already_open", "frozen record marks test opened")
    require(frozen.get("source_branch") == SOURCE_BRANCH and frozen.get("source_commit") == SOURCE_COMMIT, "wrong_source", "frozen source mismatch")
    require(frozen.get("model_sha256") == MODEL_SHA256 and frozen.get("folded_g_sha256") == FOLDED_G_SHA256, "wrong_model", "frozen model or folded G mismatch")
    require(frozen.get("continuation_gate", {}).get("passed") is True and frozen.get("final_validation_gate", {}).get("passed") is True, "gate_failed", "frozen validation gates did not pass")
    current_code = hash_code_tree(work_dir)
    require(current_code["sha256"] == frozen.get("code_tree", {}).get("sha256"), "code_changed", "code tree changed after freeze")
    for relative, expected in frozen.get("validation_table_hashes", {}).items():
        path = work_dir / relative
        require(path.is_file() and sha256_file(path) == expected, "table_changed", "validation table changed after freeze", relative)
    for relative, expected in frozen.get("environment_hashes", {}).items():
        path = work_dir / relative
        require(path.is_file() and sha256_file(path) == expected, "environment_changed", "environment/config binding changed after freeze", relative)
    summary = frozen.get("validation_summary", {})
    summary_path = work_dir / str(summary.get("path", ""))
    require(summary_path.is_file() and sha256_file(summary_path) == summary.get("sha256"), "validation_summary_changed", "validation summary changed after freeze")
    cascade_summary_path = work_dir / str(summary.get("cascade_path", ""))
    require(
        cascade_summary_path.is_file()
        and sha256_file(cascade_summary_path) == summary.get("cascade_sha256"),
        "validation_summary_changed",
        "survivor-cascade validation summary changed after freeze",
    )
    runner = frozen.get("test_runner", {})
    runner_path = work_dir / str(runner.get("path", ""))
    require(runner_path.is_file() and sha256_file(runner_path) == runner.get("sha256"), "runner_changed", "frozen runner changed after freeze")
    isolation = _isolation_binding(work_dir)
    require(isolation["manifest_hashes"] == frozen.get("isolation", {}).get("manifest_hashes"), "isolation_binding_changed", "isolation manifests changed after freeze")
    metrics, hashes, binding = authenticate_validation_selection(work_dir, frozen.get("selection", {}))
    require(
        metrics == frozen.get("authenticated_validation_metrics")
        and hashes == frozen.get("validation_table_hashes")
        and binding["sha256"] == summary.get("sha256")
        and binding["cascade_sha256"] == summary.get("cascade_sha256"),
        "frozen_evidence_changed",
        "authenticated validation evidence differs from freeze",
    )
    _, _, ledger, state = _access_state(work_dir)
    require(state == {"authorized": True, "opened": False, "payload_reads": 0}, "test_access_not_pristine", "test access state is not authorized-and-closed", state)
    require(sum(str(event.get("event")) == "test_authorized_at_freeze" for event in ledger["events"]) == 1, "invalid_authorization_ledger", "ledger must contain exactly one freeze authorization event")
    require(not (work_dir / "provenance/single_test_open.claim.json").exists(), "test_claim_exists", "single-open claim already exists")


def run_frozen_test(work_dir: Path) -> int:
    """Claim and invoke exactly the frozen runner once."""

    work_dir = Path(work_dir).resolve()
    frozen_path = work_dir / "config/frozen_operating_point.json"
    frozen = load_json(frozen_path, "frozen operating point")
    verify_frozen_record(work_dir, frozen)
    binding = frozen["test_runner"]
    runner = (work_dir / binding["path"]).resolve()
    arguments = list(binding["arguments"])
    preflight = subprocess.run(
        [sys.executable, "-B", str(runner), "--preflight", "--work-dir", str(work_dir)],
        cwd=work_dir,
        check=False,
        capture_output=True,
        text=True,
    )
    require(
        preflight.returncode == 0,
        "frozen_runner_preflight_failed",
        "frozen runner failed immediately before the one-time test claim",
        {"return_code": preflight.returncode, "stderr": preflight.stderr[-2000:]},
    )
    claim_path = work_dir / "provenance/single_test_open.claim.json"
    split, access, ledger, _ = _access_state(work_dir)
    opened_utc = utc_now()
    claim = {
        "schema": SCHEMA,
        "event": "test_open_claimed",
        "claimed_utc": opened_utc,
        "runner": runner.relative_to(work_dir).as_posix(),
        "runner_sha256": sha256_file(runner),
        "runner_arguments": arguments,
        "frozen_record_sha256": sha256_file(frozen_path),
    }
    with claim_path.open("x", encoding="utf-8") as stream:
        json.dump(claim, stream, indent=2, sort_keys=True)
        stream.write("\n")
    split.update(test_opened=True, test_payload_reads=1, test_opened_utc=opened_utc, test_access_state="claimed_before_frozen_runner")
    access.update(test_opened=True, test_payload_files_read=1, test_opened_utc=opened_utc, test_access_state="claimed_before_frozen_runner")
    ledger.update(opened=True, payload_reads=1)
    ledger["events"] = [*ledger["events"], claim]
    _write_access_state(work_dir, split, access, ledger)
    frozen = dict(frozen)
    frozen.update(test_opened=True, test_opened_utc=opened_utc)
    write_json(frozen_path, frozen)
    return_code = 1
    error: str | None = None
    try:
        completed = subprocess.run([sys.executable, "-B", str(runner), *arguments], cwd=work_dir, check=False)
        return_code = int(completed.returncode)
    except BaseException as exc:  # access remains consumed even if process creation fails
        error = f"{type(exc).__name__}: {exc}"
    completed_utc = utc_now()
    split.update(test_access_state="frozen_runner_completed", test_run_completed=True, test_run_exit_code=return_code, test_run_completed_utc=completed_utc)
    access.update(test_access_state="frozen_runner_completed", test_run_completed=True, test_run_exit_code=return_code, test_run_completed_utc=completed_utc)
    ledger["events"] = [*ledger["events"], {"event": "frozen_runner_completed", "utc": completed_utc, "exit_code": return_code, "error": error}]
    _write_access_state(work_dir, split, access, ledger)
    frozen.update(test_run_completed=True, test_run_exit_code=return_code, test_run_completed_utc=completed_utc, test_run_error=error)
    write_json(frozen_path, frozen)
    if error is not None:
        raise OperationalFailure("runner_invocation_failed", "frozen runner could not be invoked", error)
    return return_code


def resume_state(work_dir: Path) -> dict[str, Any]:
    """Return a read-only inventory without touching validation or test payloads."""

    work_dir = Path(work_dir).resolve()
    expected = ("baseline_reproduction", "pilot_a", "pilot_b", "validation")
    rows: list[dict[str, Any]] = []
    next_stage: str | None = None
    for name in expected:
        run_dir = work_dir / "runs" / name
        summary_path = run_dir / "summary.json"
        progress_path = run_dir / "progress.json"
        if summary_path.is_file():
            status = str(load_json(summary_path, f"{name} summary").get("status", "unknown"))
            state_path = summary_path
        elif progress_path.is_file():
            progress = load_json(progress_path, f"{name} progress")
            status = str(progress.get("status", progress.get("stage", "in_progress")))
            state_path = progress_path
        elif run_dir.exists():
            status = "in_progress"
            state_path = run_dir
        else:
            status = "not_run"
            state_path = summary_path
        rows.append({"run_id": name, "status": status, "state_path": str(state_path)})
        if next_stage is None and status not in {"complete", "passed", "pass"}:
            next_stage = name
    frozen_path = work_dir / "config/frozen_operating_point.json"
    frozen = load_json(frozen_path, "frozen operating point") if frozen_path.is_file() else {"frozen": False}
    _, _, _, access = _access_state(work_dir)
    after_present = all((work_dir / "provenance" / after).is_file() for _, after in SOURCE_MANIFEST_PAIRS)
    return {
        "schema": SCHEMA,
        "status": "complete" if next_stage is None else "incomplete",
        "next_stage": next_stage,
        "runs": rows,
        "after_manifests_present": after_present,
        "operating_point_frozen": frozen.get("frozen") is True,
        "test_access": access,
    }


def _cli() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("verify-isolation", "freeze", "run-frozen-test", "resume"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--authorize", action="store_true")
    parser.add_argument("--allow-missing-after", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "verify-isolation":
            result = verify_isolation(args.work_dir, require_after=not args.allow_missing_after)
            require(result["passed"], "isolation_failed", "isolation comparison failed", result)
        elif args.command == "freeze":
            require(args.selection is not None, "missing_selection", "--selection is required")
            result = freeze_operating_point(args.work_dir, args.selection, authorized=args.authorize, output_path=args.output)
        elif args.command == "run-frozen-test":
            return run_frozen_test(args.work_dir)
        else:
            result = resume_state(args.work_dir)
        if args.output and args.command != "freeze":
            write_json(args.output, result)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except OperationalFailure as exc:
        print(json.dumps({"status": "blocked", "code": exc.code, "message": exc.message, "details": exc.details}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli())

"""Fail-closed validation gates, freeze binding, and one-shot test control.

This module deliberately reads only experiment metadata and validation result
tables.  It never discovers or opens trace payloads.  The sole operation that
may invoke a frozen test reader is ``run-frozen-test``; that operation first
authenticates an explicitly authorized, unchanged operating point, atomically
consumes the one-shot claim, and marks test access opened before invoking the
bound runner.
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


SCHEMA = "rankbounds-adaptive-survivor-operational-control-v1"
SOURCE_BRANCH = "agent/rankbounds-candidate-major-direct-pair-v1"
SOURCE_COMMIT = "2258680e8fe888429012ff5741b54bef45ef2144"
EXPERIMENT_BRANCH = "agent/rankbounds-adaptive-survivor-refinement-v1"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
VOCABULARY_ROWS = 248_320
VALIDATION_SEQUENCES = 4
VALIDATION_POSITIONS = 32
MIB = 2**20

RESEARCH_THRESHOLDS: Mapping[str, tuple[str, float]] = {
    "containment_failures": ("eq", 0),
    "false_certificates": ("eq", 0),
    "conditional_certification_rate": ("ge", 0.80),
    "median_total_proof_bytes": ("le", 16 * MIB),
    "p95_total_proof_bytes": ("le", 64 * MIB),
    "exact_d_fallback_rate": ("le", 0.20),
    "unresolved_after_exact_d_correct_candidate_rate": ("le", 0.05),
    "expert_weight_precision_escalation_count": ("eq", 0),
}

METRIC_ALIASES: Mapping[str, tuple[str, ...]] = {
    "containment_failures": ("containment_failures",),
    "false_certificates": ("false_certificates",),
    "conditional_certification_rate": (
        "conditional_certification_rate",
        "conditional_final_rate",
        "conditional_post_direct_d_certificate_rate",
    ),
    "unconditional_certification_rate": (
        "unconditional_certification_rate",
        "unconditional_final_rate",
        "unconditional_post_direct_d_certificate_rate",
    ),
    "median_total_proof_bytes": (
        "median_total_proof_bytes",
        "median_runtime_proof_bytes",
        "median_runtime_logical_bytes",
    ),
    "p95_total_proof_bytes": (
        "p95_total_proof_bytes",
        "p95_runtime_proof_bytes",
        "p95_runtime_logical_bytes",
    ),
    "exact_d_fallback_rate": ("exact_d_fallback_rate", "exact_D_fallback_rate"),
    "unresolved_after_exact_d_correct_candidate_rate": (
        "unresolved_after_exact_d_correct_candidate_rate",
        "unresolved_after_exact_D_correct_candidate_rate",
    ),
    "expert_weight_precision_escalation_count": (
        "expert_weight_precision_escalation_count",
        "expert_weight_precision_fallback_count",
    ),
    "complete_q8_final_down_bytes": (
        "complete_q8_final_down_bytes",
        "complete_selected_final_down_q8_bytes",
    ),
    "complete_six_bit_residual_bytes": (
        "complete_six_bit_residual_bytes",
        "complete_selected_final_down_six_bit_residual_bytes",
    ),
}

REQUIRED_SELECTION_FIELDS = {
    "source_commit",
    "model_sha",
    "trace_hashes",
    "selected_coarse_width",
    "hierarchical_refinement_path",
    "norm_encoding",
    "page_layout",
    "direct_d_precision_path",
    "action_policy_hash",
    "upper_factor_configuration",
    "validation_summary_path",
    "validation_summary_sha256",
    "validation_table_paths",
    "validation_table_hashes",
    "validation_metrics",
    "frozen_test_runner",
    "frozen_test_runner_args",
}

REQUIRED_VALIDATION_TABLE_NAMES = {
    "fixed_width_cascade.csv",
    "hierarchical_refinement.csv",
    "action_paths.csv",
    "norm_encoding_results.csv",
    "page_layouts.csv",
    "proof_cascade.csv",
    "runtime_traffic.csv",
    "validation_selection.csv",
    "soundness_audit.csv",
}

CODE_TREE_ROOTS = ("src", "scripts", "tests")
CODE_TREE_SUFFIXES = {".py", ".ps1"}
ENVIRONMENT_BINDING_PATHS = (
    "provenance/environment.json",
    "provenance/model_verification.json",
    "provenance/reused_artifacts.json",
    "provenance/implementation_freeze.json",
    "config/experiment.json",
    "config/fixed_widths.json",
    "config/hierarchical_paths.json",
    "config/direct_d.json",
    "config/norm_encodings.json",
    "config/page_layouts.json",
    "config/action_policy.json",
    "config/upper_factor.json",
)
SOURCE_MANIFEST_PAIRS = (
    ("source_before.json", "source_after.json"),
    ("survivor_source_before.json", "survivor_source_after.json"),
    ("dual_source_before.json", "dual_source_after.json"),
    ("trace_source_before.json", "trace_source_after.json"),
    ("repository_outside_before.json", "repository_outside_after.json"),
)
APPROVED_INACCESSIBLE_CACHE_COMPONENTS = {
    ".pytest_cache",
    "pytest_cache",
    "__pycache__",
    "tool-cache",
    "tool_cache",
}
APPROVED_INACCESSIBLE_CACHE_PREFIXES = (
    ".pytest_cache",
    "pytest_cache",
    "pytest_",
    "pytest-of-",
    "tool-cache",
    "tool_cache",
)
COMPLETE_VOCABULARY_STATUSES = {
    "complete",
    "complete_vocabulary",
    "complete_full_vocabulary",
    "complete_0_through_248319_exactly_once",
    "complete_0_through_248319_once",
    "complete_via_prior_scan_plus_refined_survivors",
    "coarse_complete_then_all_survivors_refined",
    "all_248320_rows_including_candidate_zero",
    "all_248320_rows_x_8_experts",
}


class OperationalFailure(RuntimeError):
    """A stable, machine-readable fail-closed rejection."""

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
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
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
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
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
    observed = float(value)
    require(math.isfinite(observed), "invalid_gate_value", f"{field} is non-finite")
    if field.endswith("_rate"):
        require(0.0 <= observed <= 1.0, "invalid_rate", f"{field} must be in [0,1]")
    return observed


def _same_metric(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    try:
        a, b = float(left), float(right)
    except (TypeError, ValueError):
        return left == right
    return math.isfinite(a) and math.isfinite(b) and math.isclose(
        a, b, rel_tol=1e-12, abs_tol=1e-9
    )


def normalize_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize accepted report aliases and reject contradictory duplicates."""

    result: dict[str, Any] = {}
    for canonical, aliases in METRIC_ALIASES.items():
        found = [(name, metrics[name]) for name in aliases if name in metrics]
        if not found:
            continue
        first_name, first = found[0]
        for name, value in found[1:]:
            require(
                _same_metric(first, value),
                "conflicting_metric_aliases",
                f"{canonical} aliases disagree",
                {first_name: first, name: value},
            )
        result[canonical] = first
    return result


def evaluate_gate(
    metrics: Mapping[str, Any],
    thresholds: Mapping[str, tuple[str, float]],
    *,
    gate_name: str,
) -> dict[str, Any]:
    normalized = normalize_metrics(metrics)
    checks: list[dict[str, Any]] = []
    for field, (operator, threshold) in thresholds.items():
        if field not in normalized or normalized[field] is None:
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
        observed = _number(normalized[field], field)
        if operator == "eq":
            passed = observed == float(threshold)
        elif operator == "le":
            passed = observed <= float(threshold)
        elif operator == "ge":
            passed = observed >= float(threshold)
        elif operator == "lt":
            passed = observed < float(threshold)
        else:
            raise OperationalFailure("invalid_operator", f"unsupported operator {operator}")
        checks.append(
            {
                "field": field,
                "operator": operator,
                "threshold": threshold,
                "observed": observed,
                "passed": passed,
                "reason": "evaluated",
            }
        )
    passed = bool(checks) and all(item["passed"] for item in checks)
    return {
        "schema": f"rankbounds-adaptive-survivor-{gate_name}-gate-v1",
        "gate": gate_name,
        "passed": passed,
        "status": "pass" if passed else "fail",
        "checks": checks,
        "failed_fields": [item["field"] for item in checks if not item["passed"]],
    }


def evaluate_research_gate(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return evaluate_gate(metrics, RESEARCH_THRESHOLDS, gate_name="research")


def evaluate_strong_economic_gate(metrics: Mapping[str, Any]) -> dict[str, Any]:
    normalized = normalize_metrics(metrics)
    median = normalized.get("median_total_proof_bytes")
    q8 = normalized.get("complete_q8_final_down_bytes")
    six = normalized.get("complete_six_bit_residual_bytes")

    def check(name: str, threshold_name: str, threshold: Any, controls: bool) -> dict[str, Any]:
        if median is None or threshold is None:
            return {
                "field": name,
                "operator": "lt",
                "threshold_field": threshold_name,
                "observed": median,
                "threshold": threshold,
                "passed": False,
                "reason": "missing",
                "controls_strong_gate": controls,
            }
        observed_value = _number(median, "median_total_proof_bytes")
        threshold_value = _number(threshold, threshold_name)
        return {
            "field": name,
            "operator": "lt",
            "threshold_field": threshold_name,
            "observed": observed_value,
            "threshold": threshold_value,
            "passed": observed_value < threshold_value,
            "reason": "evaluated",
            "controls_strong_gate": controls,
        }

    q8_check = check("below_complete_q8", "complete_q8_final_down_bytes", q8, True)
    six_check = check(
        "below_complete_six_bit_residual",
        "complete_six_bit_residual_bytes",
        six,
        False,
    )
    return {
        "schema": "rankbounds-adaptive-survivor-strong-economic-gate-v1",
        "gate": "strong-economic",
        "passed": q8_check["passed"],
        "status": "pass" if q8_check["passed"] else "fail",
        "checks": [q8_check, six_check],
        "below_complete_q8": q8_check["passed"],
        "below_complete_six_bit_residual": six_check["passed"],
        "note": "The research gate controls test access; this strong gate controls the economic verdict.",
    }


def hash_code_tree(work_dir: Path) -> dict[str, Any]:
    work_dir = Path(work_dir).resolve()
    rows: list[dict[str, Any]] = []
    for root_name in CODE_TREE_ROOTS:
        root = work_dir / root_name
        if not root.exists():
            continue
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold()):
            if path.is_file() and path.suffix.casefold() in CODE_TREE_SUFFIXES:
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


def _canonical_relative(work_dir: Path, raw: Any) -> tuple[str, Path]:
    require(isinstance(raw, str) and raw.strip(), "invalid_path", "path is empty", raw)
    relative = Path(raw.replace("\\", "/"))
    require(not relative.is_absolute() and ".." not in relative.parts, "path_escape", "path escapes WORK_DIR", raw)
    resolved = (work_dir / relative).resolve()
    require(resolved == work_dir or work_dir in resolved.parents, "path_escape", "path escapes WORK_DIR", raw)
    return relative.as_posix(), resolved


def hash_paths(work_dir: Path, paths: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in paths:
        relative, path = _canonical_relative(Path(work_dir).resolve(), raw)
        require(path.is_file(), "missing_binding", "required binding is missing", relative)
        result[relative] = sha256_file(path)
    return result


def _manifest_records(payload: Mapping[str, Any], label: str) -> list[tuple[str, int, str]]:
    files = payload.get("files")
    require(isinstance(files, list), "invalid_manifest", f"{label} files are missing")
    records: list[tuple[str, int, str]] = []
    for row in files:
        require(isinstance(row, Mapping), "invalid_manifest", f"{label} has a non-object file row")
        relative = str(row.get("relative_path", "")).replace("\\", "/").casefold()
        size = row.get("bytes")
        digest = str(row.get("sha256", "")).casefold()
        require(relative and isinstance(size, int) and size >= 0, "invalid_manifest", f"{label} file row is invalid", row)
        require(len(digest) == 64 and all(char in "0123456789abcdef" for char in digest), "invalid_manifest", f"{label} digest is invalid", row)
        records.append((relative, size, digest))
    records.sort()
    require(len(records) == len({item[0] for item in records}), "duplicate_manifest_path", f"{label} repeats a path")
    return records


def _error_identity(row: Mapping[str, Any]) -> tuple[str, str]:
    raw = row.get("path", row.get("target", ""))
    kind = str(row.get("type", row.get("category", ""))).casefold()
    return os.path.normcase(os.path.abspath(os.path.normpath(str(raw)))).casefold(), kind


def _approved_error(row: Mapping[str, Any], work_dir: Path) -> bool:
    path_text, kind = _error_identity(row)
    path = Path(path_text)
    repo = work_dir.parents[1].resolve()
    try:
        relative_parts = path.relative_to(repo).parts
        inside_work = path == work_dir or work_dir in path.parents
    except (OSError, ValueError):
        return False
    components = {part.casefold() for part in relative_parts}
    cache_component = any(
        component in APPROVED_INACCESSIBLE_CACHE_COMPONENTS
        or component.startswith(APPROVED_INACCESSIBLE_CACHE_PREFIXES)
        for component in components
    )
    permission = "permission" in kind or "unauthorized" in kind
    return permission and not inside_work and cache_component


def _git_status_paths(raw: Any) -> list[str]:
    result: list[str] = []
    for line in str(raw or "").splitlines():
        if not line.strip():
            continue
        require(len(line) >= 4, "invalid_git_status", "status row is malformed", line)
        text = line[3:].strip()
        if " -> " in text:
            text = text.rsplit(" -> ", 1)[1]
        result.append(text.strip('"').replace("\\", "/"))
    return result


def _outside_work(paths: Iterable[str], work_relative: str) -> list[str]:
    prefix = work_relative.rstrip("/") + "/"
    return sorted(
        {item for item in paths if item != work_relative.rstrip("/") and not item.startswith(prefix)},
        key=str.casefold,
    )


def _checkpoint_verification(work_dir: Path, require_after: bool) -> dict[str, Any]:
    provenance = work_dir / "provenance"
    names = ["source_checkpoint_before.json"]
    if (provenance / "source_checkpoint_after.json").is_file():
        names.append("source_checkpoint_after.json")
    elif require_after:
        return {"passed": False, "checks": [{"checkpoint": "source_checkpoint_after.json", "passed": False, "reason": "missing"}]}
    repo = work_dir.parents[1]
    work_relative = work_dir.relative_to(repo).as_posix()
    rows: list[dict[str, Any]] = []
    outside_untracked: dict[str, list[str]] = {}
    passed = True
    for name in names:
        payload = load_json(provenance / name, name)
        tracked = _git_status_paths(payload.get("tracked_status"))
        untracked = _git_status_paths(payload.get("untracked_status"))
        committed = [line.replace("\\", "/") for line in str(payload.get("committed_paths_since_source", "")).splitlines() if line.strip()]
        tracked_outside = _outside_work(tracked, work_relative)
        committed_outside = _outside_work(committed, work_relative)
        outside_untracked[name] = _outside_work(untracked, work_relative)
        valid = (
            payload.get("source_branch") == SOURCE_BRANCH
            and payload.get("source_commit") == SOURCE_COMMIT
            and payload.get("expected_source_commit") == SOURCE_COMMIT
            and payload.get("source_commit_matches") is True
            and payload.get("current_branch") == EXPERIMENT_BRANCH
            and not tracked_outside
            and not committed_outside
        )
        passed = passed and valid
        rows.append(
            {
                "checkpoint": name,
                "tracked_paths_outside_work_dir": tracked_outside,
                "committed_paths_outside_work_dir": committed_outside,
                "preexisting_untracked_paths_outside_work_dir": outside_untracked[name],
                "passed": valid,
            }
        )
    if len(names) == 2:
        stable = outside_untracked[names[0]] == outside_untracked[names[1]]
        passed = passed and stable
        rows.append({"checkpoint": "outside_untracked_comparison", "passed": stable, "before": outside_untracked[names[0]], "after": outside_untracked[names[1]]})
    return {"passed": passed, "checks": rows}


def _integrity_incidents(work_dir: Path) -> dict[str, Any]:
    path = work_dir / "provenance/integrity_incidents.json"
    payload = load_json(path, "integrity incident ledger")
    require(isinstance(payload, Mapping) and isinstance(payload.get("incidents"), list), "invalid_integrity_ledger", "integrity incident ledger is invalid")
    repo = work_dir.parents[1]
    rows: list[dict[str, Any]] = []
    passed = True
    for index, incident in enumerate(payload["incidents"]):
        require(isinstance(incident, Mapping), "invalid_integrity_incident", "incident is not an object", index)
        raw = str(incident.get("repository_relative_path", ""))
        relative = Path(raw.replace("\\", "/"))
        valid_relative = bool(raw) and not relative.is_absolute() and ".." not in relative.parts
        resolved = (repo / relative).resolve() if valid_relative else repo
        outside_work = valid_relative and resolved != work_dir and work_dir not in resolved.parents
        absent = valid_relative and not resolved.exists()
        row_passed = (
            valid_relative
            and outside_work
            and incident.get("status") == "removed"
            and incident.get("scientific_impact") == "none"
            and bool(str(incident.get("remediation", "")).strip())
            and absent
        )
        passed = passed and row_passed
        rows.append({"index": index, "path": raw, "outside_work_dir": outside_work, "absent": absent, "passed": row_passed})
    return {"passed": passed, "incident_count": len(rows), "ledger_sha256": sha256_file(path), "checks": rows}


def verify_isolation(work_dir: Path, *, require_after: bool = True) -> dict[str, Any]:
    """Compare scientific content, allowing only unchanged inaccessible caches."""

    work_dir = Path(work_dir).resolve()
    provenance = work_dir / "provenance"
    comparisons: list[dict[str, Any]] = []
    for before_name, after_name in SOURCE_MANIFEST_PAIRS:
        before = load_json(provenance / before_name, before_name)
        after_path = provenance / after_name
        if not after_path.is_file():
            comparisons.append({"before": before_name, "after": after_name, "passed": not require_after, "status": "pending" if not require_after else "missing_after"})
            continue
        after = load_json(after_path, after_name)
        before_records = _manifest_records(before, before_name)
        after_records = _manifest_records(after, after_name)
        before_errors = before.get("enumeration_errors")
        after_errors = after.get("enumeration_errors")
        require(isinstance(before_errors, list) and isinstance(after_errors, list), "invalid_manifest", "manifest error lists are missing")
        before_error_ids = sorted(_error_identity(row) for row in before_errors)
        after_error_ids = sorted(_error_identity(row) for row in after_errors)
        stable_errors = before_error_ids == after_error_ids
        errors_approved = all(_approved_error(row, work_dir) for row in before_errors + after_errors)
        unchanged = before_records == after_records and stable_errors and (not before_errors or errors_approved)
        comparisons.append(
            {
                "before": before_name,
                "after": after_name,
                "file_records_equal": before_records == after_records,
                "enumeration_error_sets_equal": stable_errors,
                "enumeration_errors_approved": errors_approved,
                "passed": unchanged,
                "status": "pass" if unchanged else "fail",
            }
        )
    checkpoint = _checkpoint_verification(work_dir, require_after)
    incidents = _integrity_incidents(work_dir)
    passed = all(item["passed"] for item in comparisons) and checkpoint["passed"] and incidents["passed"]
    return {
        "schema": SCHEMA,
        "checked_utc": utc_now(),
        "passed": passed,
        "status": "pass" if passed else ("pending" if not require_after else "fail"),
        "comparisons": comparisons,
        "source_checkpoint": checkpoint,
        "integrity_incidents": incidents,
    }


def verify_inputs(work_dir: Path, *, full_model_hash: bool = False) -> dict[str, Any]:
    """Verify declared metadata without discovering or reading test payloads."""

    work_dir = Path(work_dir).resolve()
    experiment = load_json(work_dir / "config/experiment.json", "experiment config")
    split = load_json(work_dir / "config/split_manifest.json", "split manifest")
    model = load_json(work_dir / "provenance/model_verification.json", "model verification")
    require(experiment.get("source_branch") == SOURCE_BRANCH and experiment.get("source_commit") == SOURCE_COMMIT, "wrong_source", "experiment source checkpoint mismatch")
    require(experiment.get("model_sha256") == MODEL_SHA256, "wrong_model", "experiment model SHA mismatch")
    require(split.get("whole_sequence_isolation") is True, "split_leak", "whole-sequence isolation is not authenticated")
    require(split.get("train") == {"sequences": 8, "positions": 64}, "split_contract", "training split mismatch")
    require(split.get("validation") == {"sequences": 4, "positions": 32}, "split_contract", "validation split mismatch")
    test = split.get("test")
    require(isinstance(test, Mapping) and test.get("sequences") == 4 and test.get("positions") == 32, "split_contract", "test aggregate split metadata mismatch")
    require(test.get("opened") is False and test.get("payload_reads") == 0, "test_already_open", "test access is not pristine")
    observed = model.get("sha256_observed", model.get("observed_sha256", model.get("sha256")))
    verified = model.get("sha256_verified", model.get("matches_expected", model.get("verified")))
    require(observed == MODEL_SHA256 and verified is True, "wrong_model", "model verification is absent or mismatched")
    fresh = None
    if full_model_hash:
        model_path = Path(str(model.get("path", "")))
        require(model_path.is_file(), "missing_model", "model path is unavailable")
        fresh = sha256_file(model_path)
        require(fresh == MODEL_SHA256, "wrong_model", "fresh model digest mismatch")
    return {
        "schema": SCHEMA,
        "status": "pass",
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "fresh_model_sha256": fresh,
        "test_opened": False,
        "test_payload_reads": 0,
        "payload_discovery_performed": False,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, "invalid_table", "CSV has no header", str(path))
        return list(reader)


def _digest_mapping(value: Any, label: str) -> dict[str, str]:
    require(isinstance(value, Mapping) and value, "missing_hashes", f"{label} must be a non-empty object")
    result: dict[str, str] = {}
    for name, digest in value.items():
        normalized = str(digest).casefold()
        require(len(normalized) == 64 and all(char in "0123456789abcdef" for char in normalized), "invalid_hash", f"{label} contains an invalid SHA-256", {name: digest})
        result[str(name)] = normalized
    return result


def _validate_table_content(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), "empty_validation_table", "validation table is empty", str(path))
    for line, row in enumerate(rows, 2):
        split = str(row.get("split", "validation")).strip().casefold()
        require(split in {"validation", "aggregate", "all_validation"}, "nonvalidation_evidence", "freeze table contains non-validation evidence", {"path": str(path), "line": line, "split": split})
        require(str(row.get("test_opened", row.get("test_opened_status", "false"))).strip().casefold() in {"false", "0", ""}, "test_data_in_selection", "validation table reports test opened", {"path": str(path), "line": line})
        require(row.get("source_commit") == SOURCE_COMMIT, "wrong_evidence_identity", "validation table source commit mismatch", {"path": str(path), "line": line})
        require(row.get("model_sha", row.get("model_sha256")) == MODEL_SHA256, "wrong_evidence_identity", "validation table model SHA mismatch", {"path": str(path), "line": line})
        require(str(row.get("trace_sha", "")).strip() not in {"", "none", "None"}, "missing_trace_identity", "validation table row lacks trace identity", {"path": str(path), "line": line})
        combined = " ".join(str(value).casefold() for value in row.values())
        require("grade_b2" in str(row.get("evidence_grade", "")).casefold(), "wrong_evidence_grade", "selected validation table row is not Grade B2", {"path": str(path), "line": line})
        require("oracle" not in combined and "correction_hidden" not in combined and "full_hidden" not in combined, "oracle_selected_as_b2", "Grade-B2 row contains unavailable/oracle input", {"path": str(path), "line": line})
        status = str(row.get("complete_vocabulary_status", row.get("full_vocabulary_status", ""))).strip().casefold()
        require(status in COMPLETE_VOCABULARY_STATUSES, "incomplete_vocabulary", "table row lacks complete vocabulary status", {"path": str(path), "line": line, "status": status})


def authenticate_validation_selection(
    work_dir: Path, selection: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    work_dir = Path(work_dir).resolve()
    missing = sorted(REQUIRED_SELECTION_FIELDS - set(selection))
    require(not missing, "incomplete_selection", "selection fields are missing", missing)
    require(selection.get("source_commit") == SOURCE_COMMIT, "wrong_source", "selection source commit mismatch")
    require(selection.get("model_sha") == MODEL_SHA256, "wrong_model", "selection model SHA mismatch")
    trace_hashes = _digest_mapping(selection.get("trace_hashes"), "trace hashes")
    action_policy_hash = str(selection.get("action_policy_hash", "")).casefold()
    require(len(action_policy_hash) == 64 and all(char in "0123456789abcdef" for char in action_policy_hash), "invalid_hash", "action policy hash is invalid")
    require(action_policy_hash == sha256_file(work_dir / "config/action_policy.json"), "action_policy_hash_mismatch", "selected action policy hash differs from its frozen config")

    summary_relative, summary_path = _canonical_relative(work_dir, selection["validation_summary_path"])
    require(summary_path.is_file(), "missing_validation_summary", "validation summary does not exist", summary_relative)
    summary_digest = sha256_file(summary_path)
    require(summary_digest == str(selection["validation_summary_sha256"]).casefold(), "validation_summary_hash_mismatch", "validation summary SHA mismatch")
    summary = load_json(summary_path, "validation summary")
    require(isinstance(summary, Mapping), "invalid_validation_summary", "validation summary is not an object")
    require(summary.get("source_commit") == SOURCE_COMMIT and summary.get("model_sha", summary.get("model_sha256")) == MODEL_SHA256, "wrong_evidence_identity", "validation summary source/model mismatch")
    require(str(summary.get("split", "")).casefold() == "validation", "wrong_split", "validation summary is not validation evidence")
    require(summary.get("validation_sequences", summary.get("sequences")) == VALIDATION_SEQUENCES and summary.get("validation_positions", summary.get("positions")) == VALIDATION_POSITIONS, "incomplete_validation", "validation summary is not the complete 4-sequence/32-position split")
    require(summary.get("test_opened") is False, "test_data_in_selection", "validation summary reports test opened")
    require("grade_b2" in str(summary.get("evidence_grade", "")).casefold(), "wrong_evidence_grade", "validation summary is not Grade B2")
    complete = summary.get("complete_vocabulary") is True or str(summary.get("complete_vocabulary_status", "")).casefold() in COMPLETE_VOCABULARY_STATUSES
    require(complete, "incomplete_vocabulary", "validation summary lacks complete vocabulary coverage")
    require(summary.get("deployment_input_audit_passed") is True and summary.get("unavailable_runtime_inputs_used") is False, "unavailable_runtime_input", "deployment input audit is absent or failed")
    require(summary.get("trace_hashes") == trace_hashes, "trace_hash_mismatch", "validation summary trace binding differs from selection")
    operating_point = summary.get("selected_operating_point")
    require(isinstance(operating_point, Mapping), "missing_selected_output", "validation summary lacks the selected operating point")
    for field in (
        "selected_coarse_width",
        "hierarchical_refinement_path",
        "norm_encoding",
        "page_layout",
        "direct_d_precision_path",
        "action_policy_hash",
        "upper_factor_configuration",
    ):
        require(field in operating_point and canonical_json(operating_point[field]) == canonical_json(selection[field]), "selection_output_mismatch", "selection differs from the authenticated validation output", {"field": field, "summary": operating_point.get(field), "selection": selection.get(field)})

    metrics_raw = summary.get("validation_metrics", summary.get("metrics"))
    require(isinstance(metrics_raw, Mapping), "missing_metrics", "validation summary lacks metrics")
    summary_metrics = normalize_metrics(metrics_raw)
    declared_metrics = normalize_metrics(selection.get("validation_metrics", {}))
    for field in set(RESEARCH_THRESHOLDS) | {"unconditional_certification_rate", "complete_q8_final_down_bytes", "complete_six_bit_residual_bytes"}:
        require(field in summary_metrics and field in declared_metrics, "missing_metric", "required validation metric is missing", field)
        require(_same_metric(summary_metrics[field], declared_metrics[field]), "declared_metric_mismatch", "declared validation metric differs from authenticated summary", {"field": field, "summary": summary_metrics[field], "selection": declared_metrics[field]})

    paths = selection.get("validation_table_paths")
    require(isinstance(paths, list) and paths and all(isinstance(item, str) for item in paths), "missing_validation_tables", "validation_table_paths must be a non-empty list")
    expected_names = {Path(item).name for item in paths}
    require(REQUIRED_VALIDATION_TABLE_NAMES <= expected_names, "incomplete_validation_tables", "required validation result tables are missing", sorted(REQUIRED_VALIDATION_TABLE_NAMES - expected_names))
    actual_hashes: dict[str, str] = {}
    for raw in paths:
        relative, path = _canonical_relative(work_dir, raw)
        require(path.is_file(), "missing_validation_table", "validation result table is missing", relative)
        rows = _read_csv(path)
        _validate_table_content(path, rows)
        actual_hashes[relative] = sha256_file(path)
    declared_hashes = _digest_mapping(selection.get("validation_table_hashes"), "validation table hashes")
    require(actual_hashes == declared_hashes, "validation_table_hash_mismatch", "declared validation result hashes are incomplete or differ", {"actual": actual_hashes, "declared": declared_hashes})

    soundness_paths = [path for path in paths if Path(path).name == "soundness_audit.csv"]
    sound_rows = _read_csv(work_dir / soundness_paths[0])
    for line, row in enumerate(sound_rows, 2):
        containment = str(row.get("containment_status", "contained")).casefold()
        failure = str(row.get("failure", row.get("failed", "false"))).casefold()
        require(containment in {"contained", "pass", "passed", "true"} and failure in {"false", "0", "", "none"}, "soundness_audit_failed", "soundness table contains a failed row", {"line": line, "row": row})

    return summary_metrics, actual_hashes, {
        "path": summary_relative,
        "sha256": summary_digest,
        "trace_hashes": trace_hashes,
        "validation_sequences": VALIDATION_SEQUENCES,
        "validation_positions": VALIDATION_POSITIONS,
    }


def _isolation_binding(work_dir: Path) -> dict[str, Any]:
    verification = verify_isolation(work_dir, require_after=True)
    require(verification["passed"], "isolation_failed", "final isolation comparison did not pass", verification)
    paths = [f"provenance/{name}" for pair in SOURCE_MANIFEST_PAIRS for name in pair]
    paths.extend(("provenance/source_checkpoint_before.json", "provenance/source_checkpoint_after.json", "provenance/integrity_incidents.json"))
    return {"verification": verification, "manifest_hashes": hash_paths(work_dir, paths)}


def _runner_binding(work_dir: Path, selection: Mapping[str, Any]) -> dict[str, Any]:
    relative, runner = _canonical_relative(work_dir, selection.get("frozen_test_runner"))
    require(relative == "src/frozen_test_runner.py", "untrusted_frozen_runner", "frozen runner must be the pinned WORK_DIR implementation", relative)
    require(runner.is_file(), "missing_runner", "frozen test runner is missing", relative)
    args = selection.get("frozen_test_runner_args")
    require(isinstance(args, list) and all(isinstance(item, str) for item in args), "invalid_runner_arguments", "runner arguments must be a list of strings")
    require(args == ["--execute-frozen-test", "--work-dir", "."], "invalid_runner_arguments", "runner arguments must select the fixed one-shot mode", args)
    preflight = subprocess.run(
        [sys.executable, "-B", str(runner), "--preflight", "--work-dir", str(work_dir)],
        cwd=work_dir,
        check=False,
        capture_output=True,
        text=True,
        env=_child_environment(work_dir),
    )
    require(preflight.returncode == 0, "frozen_runner_preflight_failed", "runner preflight failed without permission to open test", {"return_code": preflight.returncode, "stderr": preflight.stderr[-2000:]})
    return {"path": relative, "sha256": sha256_file(runner), "arguments": list(args)}


def _child_environment(work_dir: Path) -> dict[str, str]:
    environment = dict(os.environ)
    temporary = work_dir / "tmp/test_execution"
    temporary.mkdir(parents=True, exist_ok=True)
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(temporary / "pycache"),
            "PYTHONHASHSEED": "0",
            "TEMP": str(temporary),
            "TMP": str(temporary),
        }
    )
    return environment


def build_freeze_record(work_dir: Path, selection: Mapping[str, Any], *, authorized: bool) -> dict[str, Any]:
    work_dir = Path(work_dir).resolve()
    metrics, table_hashes, summary_binding = authenticate_validation_selection(work_dir, selection)
    research_gate = evaluate_research_gate(metrics)
    strong_gate = evaluate_strong_economic_gate(metrics)
    require(research_gate["passed"], "research_gate_failed", "research validation gate did not pass", research_gate)
    return {
        "schema": "rankbounds-adaptive-survivor-frozen-operating-point-v1",
        "frozen": True,
        "frozen_utc": utc_now(),
        "authorized": bool(authorized),
        "test_opened": False,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "selection": dict(selection),
        "authenticated_validation_metrics": metrics,
        "research_gate": research_gate,
        "strong_economic_gate": strong_gate,
        "code_tree": hash_code_tree(work_dir),
        "validation_table_hashes": table_hashes,
        "validation_summary": summary_binding,
        "environment_hashes": hash_paths(work_dir, ENVIRONMENT_BINDING_PATHS),
        "isolation": _isolation_binding(work_dir),
        "test_runner": _runner_binding(work_dir, selection),
    }


def _access_state(work_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    split = load_json(work_dir / "config/split_manifest.json", "split manifest")
    access = load_json(work_dir / "config/test_access.json", "test access config")
    ledger = load_json(work_dir / "provenance/test_access_ledger.json", "test access ledger")
    test = split.get("test")
    require(isinstance(test, Mapping), "invalid_test_access_state", "split manifest lacks test aggregate state")
    authorized = [test.get("authorized", False), access.get("authorized"), ledger.get("authorized")]
    opened = [test.get("opened"), access.get("opened"), ledger.get("opened")]
    reads = [test.get("payload_reads"), access.get("payload_reads"), ledger.get("payload_reads")]
    require(all(isinstance(value, bool) for value in authorized + opened), "invalid_test_access_state", "authorization/open values must be booleans")
    require(all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in reads), "invalid_test_access_state", "payload-read counters must be nonnegative integers")
    require(len(set(authorized)) == len(set(opened)) == len(set(reads)) == 1, "test_access_state_mismatch", "test access records disagree", {"authorized": authorized, "opened": opened, "reads": reads})
    require(isinstance(ledger.get("events"), list), "invalid_test_access_ledger", "test access ledger events are missing")
    return dict(split), dict(access), dict(ledger), {"authorized": authorized[0], "opened": opened[0], "payload_reads": reads[0]}


def _write_access_state(work_dir: Path, split: dict[str, Any], access: dict[str, Any], ledger: dict[str, Any]) -> None:
    write_json(work_dir / "config/split_manifest.json", split)
    write_json(work_dir / "config/test_access.json", access)
    write_json(work_dir / "provenance/test_access_ledger.json", ledger)


def freeze_operating_point(work_dir: Path, selection_path: Path, *, authorized: bool = False) -> dict[str, Any]:
    work_dir = Path(work_dir).resolve()
    split, access, ledger, state = _access_state(work_dir)
    require(not state["opened"] and state["payload_reads"] == 0, "test_already_open", "test access is not pristine", state)
    require(not state["authorized"] and not ledger["events"], "authorization_already_recorded", "test authorization was already recorded")
    selection = load_json(selection_path, "validation selection")
    record = build_freeze_record(work_dir, selection, authorized=authorized)
    destination = work_dir / "config/frozen_operating_point.json"
    write_json(destination, record)
    if authorized:
        event = {"event": "test_authorized_at_freeze", "utc": utc_now(), "frozen_record_sha256": sha256_file(destination)}
        split_test = dict(split["test"])
        split_test["authorized"] = True
        split["test"] = split_test
        access["authorized"] = True
        ledger["authorized"] = True
        ledger["events"] = [*ledger["events"], event]
        _write_access_state(work_dir, split, access, ledger)
    return record


def verify_frozen_record(work_dir: Path, frozen: Mapping[str, Any]) -> None:
    work_dir = Path(work_dir).resolve()
    require(frozen.get("schema") == "rankbounds-adaptive-survivor-frozen-operating-point-v1" and frozen.get("frozen") is True, "not_frozen", "operating point is not frozen")
    require(frozen.get("authorized") is True, "not_authorized", "test access was not explicitly authorized")
    require(frozen.get("test_opened") is False, "test_already_open", "frozen record says test was opened")
    require(frozen.get("source_branch") == SOURCE_BRANCH and frozen.get("source_commit") == SOURCE_COMMIT, "wrong_source", "frozen source mismatch")
    require(frozen.get("model_sha256") == MODEL_SHA256, "wrong_model", "frozen model mismatch")
    require(frozen.get("research_gate", {}).get("passed") is True, "research_gate_failed", "frozen research gate failed")
    require(hash_code_tree(work_dir)["sha256"] == frozen.get("code_tree", {}).get("sha256"), "code_changed", "code tree changed after freeze")
    for relative, expected in frozen.get("validation_table_hashes", {}).items():
        path = work_dir / relative
        require(path.is_file() and sha256_file(path) == expected, "table_changed", "validation table changed after freeze", relative)
    for relative, expected in frozen.get("environment_hashes", {}).items():
        path = work_dir / relative
        require(path.is_file() and sha256_file(path) == expected, "environment_changed", "environment/config binding changed after freeze", relative)
    summary = frozen.get("validation_summary", {})
    summary_path = work_dir / str(summary.get("path", ""))
    require(summary_path.is_file() and sha256_file(summary_path) == summary.get("sha256"), "validation_summary_changed", "validation summary changed after freeze")
    runner = frozen.get("test_runner", {})
    runner_path = work_dir / str(runner.get("path", ""))
    require(runner_path.is_file() and sha256_file(runner_path) == runner.get("sha256"), "runner_changed", "frozen runner changed after freeze")
    current_isolation = _isolation_binding(work_dir)
    require(current_isolation["manifest_hashes"] == frozen.get("isolation", {}).get("manifest_hashes"), "isolation_binding_changed", "isolation evidence changed after freeze")
    metrics, hashes, binding = authenticate_validation_selection(work_dir, frozen.get("selection", {}))
    require(metrics == frozen.get("authenticated_validation_metrics") and hashes == frozen.get("validation_table_hashes") and binding["sha256"] == summary.get("sha256"), "frozen_evidence_changed", "validation evidence differs from freeze")
    _, _, ledger, state = _access_state(work_dir)
    require(state == {"authorized": True, "opened": False, "payload_reads": 0}, "test_access_not_pristine", "authorized test state is not pristine", state)
    authorization_events = [event for event in ledger["events"] if event.get("event") == "test_authorized_at_freeze"]
    require(len(authorization_events) == 1, "invalid_authorization_ledger", "authorization ledger is not one-shot")
    require(authorization_events[0].get("frozen_record_sha256") == sha256_file(work_dir / "config/frozen_operating_point.json"), "frozen_record_changed", "frozen record differs from the explicitly authorized bytes")
    require(not (work_dir / "provenance/single_test_open.claim.json").exists(), "test_claim_exists", "test-open claim already exists")


def run_frozen_test(work_dir: Path) -> int:
    """Atomically consume the frozen one-shot and invoke exactly its runner."""

    work_dir = Path(work_dir).resolve()
    frozen_path = work_dir / "config/frozen_operating_point.json"
    frozen = load_json(frozen_path, "frozen operating point")
    verify_frozen_record(work_dir, frozen)
    runner = work_dir / frozen["test_runner"]["path"]
    arguments = list(frozen["test_runner"]["arguments"])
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
    split_test = dict(split["test"])
    split_test.update(opened=True, payload_reads=1, opened_utc=opened_utc, access_state="claimed_before_runner")
    split["test"] = split_test
    access.update(opened=True, payload_reads=1, opened_utc=opened_utc, access_state="claimed_before_runner")
    ledger.update(opened=True, payload_reads=1)
    ledger["events"] = [*ledger["events"], claim]
    _write_access_state(work_dir, split, access, ledger)
    frozen = dict(frozen)
    frozen.update(test_opened=True, test_opened_utc=opened_utc)
    write_json(frozen_path, frozen)
    return_code = 1
    error: str | None = None
    try:
        completed = subprocess.run([sys.executable, "-B", str(runner), *arguments], cwd=work_dir, check=False, env=_child_environment(work_dir))
        return_code = int(completed.returncode)
    except BaseException as exc:  # the claim remains consumed on every failure
        error = f"{type(exc).__name__}: {exc}"
    completed_utc = utc_now()
    split_test.update(access_state="runner_completed", run_completed=True, run_exit_code=return_code, run_completed_utc=completed_utc)
    split["test"] = split_test
    access.update(access_state="runner_completed", run_completed=True, run_exit_code=return_code, run_completed_utc=completed_utc)
    ledger["events"] = [*ledger["events"], {"event": "frozen_runner_completed", "utc": completed_utc, "exit_code": return_code, "error": error}]
    _write_access_state(work_dir, split, access, ledger)
    frozen.update(test_run_completed=True, test_run_exit_code=return_code, test_run_completed_utc=completed_utc, test_run_error=error)
    write_json(frozen_path, frozen)
    if error is not None:
        raise OperationalFailure("runner_invocation_failed", "frozen runner could not be invoked", error)
    return return_code


def resume_state(work_dir: Path) -> dict[str, Any]:
    """Inventory WORK_DIR status without discovering validation/test trace payloads."""

    work_dir = Path(work_dir).resolve()
    stage_names = (
        "baseline_reproduction",
        "proof_byte_audit",
        "fixed_width_cascades",
        "hierarchical_refinement",
        "action_policy",
        "compact_norms",
        "page_layouts",
        "upper_factor",
        "final_validation",
    )
    stages: list[dict[str, Any]] = []
    next_stage: str | None = None
    for name in stage_names:
        path = work_dir / "runs" / name / "summary.json"
        if path.is_file():
            payload = load_json(path, f"{name} summary")
            status = str(payload.get("status", "unknown"))
            digest = sha256_file(path)
        else:
            status = "not_started"
            digest = None
            if next_stage is None:
                next_stage = name
        stages.append({"stage": name, "status": status, "summary_path": path.relative_to(work_dir).as_posix(), "summary_sha256": digest})
    frozen = load_json(work_dir / "config/frozen_operating_point.json", "frozen operating point")
    split = load_json(work_dir / "config/split_manifest.json", "split manifest")
    return {
        "schema": SCHEMA,
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "stages": stages,
        "next_stage": next_stage,
        "frozen": frozen.get("frozen") is True,
        "test_opened": bool(split.get("test", {}).get("opened")),
        "test_payload_reads": split.get("test", {}).get("payload_reads"),
        "trace_payload_discovery_performed": False,
    }


def _cli() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("verify-inputs", "verify-isolation", "resume"):
        child = subparsers.add_parser(command)
        child.add_argument("--work-dir", type=Path, required=True)
        child.add_argument("--output", type=Path)
        if command == "verify-inputs":
            child.add_argument("--full-model-hash", action="store_true")
        if command == "verify-isolation":
            child.add_argument("--allow-missing-after", action="store_true")
    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--work-dir", type=Path, required=True)
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--authorize", action="store_true")
    run = subparsers.add_parser("run-frozen-test")
    run.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "verify-inputs":
            result = verify_inputs(args.work_dir, full_model_hash=args.full_model_hash)
        elif args.command == "verify-isolation":
            result = verify_isolation(args.work_dir, require_after=not args.allow_missing_after)
            if args.output:
                write_json(args.output, result)
            print(json.dumps(result, sort_keys=True))
            return 0 if result["passed"] else 2
        elif args.command == "resume":
            result = resume_state(args.work_dir)
        elif args.command == "freeze":
            result = freeze_operating_point(args.work_dir, args.selection, authorized=args.authorize)
        else:
            return run_frozen_test(args.work_dir)
        if getattr(args, "output", None):
            write_json(args.output, result)
        print(json.dumps(result, sort_keys=True))
        return 0
    except OperationalFailure as exc:
        print(json.dumps({"status": "blocked", "code": exc.code, "message": exc.message, "details": exc.details}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli())

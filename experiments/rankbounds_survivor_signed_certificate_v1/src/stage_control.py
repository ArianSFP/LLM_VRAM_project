"""Fail-closed orchestration for the genuine validation stage scripts.

This module deliberately contains no certificate mathematics.  It authenticates
the immutable inputs, runs the controlled tests assigned to a stage, invokes the
genuine validation driver through its narrow ``--requested-stage`` interface,
and verifies that the driver produced the required run-directory contract.

When the genuine driver is not yet CLI-ready, a prerequisite failed, or a
scientific stop rule blocks a stage, the controller writes an explicit
``not_run``/``blocked`` decision.  It never replaces unavailable measurements
with zero and never opens the test split.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence


SOURCE_BRANCH = "agent/rankbounds-folded-mips-certificate-v1"
SOURCE_COMMIT = "ab7572fab6a0e2864c6234dc9199d0aa60c163e8"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
SCHEMA = "rankbounds-survivor-signed-stage-control-v1"


class StageControlFailure(RuntimeError):
    """Raised when an orchestration or authentication invariant fails."""

    def __init__(self, code: str, message: str, details: Any = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details


@dataclass(frozen=True)
class StageSpec:
    name: str
    controlled_tests: tuple[str, ...]
    implementation_files: tuple[str, ...]
    expected_tables: tuple[str, ...]
    requires_continuation_gate: bool = False


STAGES: dict[str, StageSpec] = {
    "expert_side_factor": StageSpec(
        "expert_side_factor",
        ("test_expert_side_factor.py",),
        ("expert_side_factor.py",),
        ("factorisation_inventory.csv", "factorisation_comparison.csv"),
    ),
    "deployable_vocabulary_scan": StageSpec(
        "deployable_vocabulary_scan",
        ("test_expert_side_factor.py", "test_vocabulary_scan.py"),
        ("expert_side_factor.py", "vocabulary_scan.py"),
        (
            "expert_side_residual_bounds.csv",
            "full_vocabulary_scan.csv",
            "full_vocabulary_survivors.csv",
        ),
    ),
    "residual_bound_metadata": StageSpec(
        "residual_bound_metadata",
        ("test_residual_bounds.py",),
        ("residual_bounds.py", "holder_bounds.py"),
        ("blockwise_pair_bounds.csv", "holder_bounds.csv"),
    ),
    "metric_library": StageSpec(
        "metric_library",
        ("test_residual_bounds.py",),
        ("metric_library.py", "residual_bounds.py"),
        ("metric_dictionary.csv", "metric_bound_results.csv"),
    ),
    "direct_d_survivor_cascade": StageSpec(
        "direct_d_survivor_cascade",
        ("test_direct_d.py",),
        ("progressive_direct_d.py", "sparse_direct_d.py"),
        (
            "direct_d_survivor_results.csv",
            "sparse_d_corrections.csv",
            "direct_d_precision_progression.csv",
            "exact_d_fallback.csv",
        ),
        True,
    ),
    "signed_column_refinement": StageSpec(
        "signed_column_refinement",
        ("test_signed_columns.py",),
        ("signed_columns.py",),
        (
            "signed_vocabulary_columns.csv",
            "column_refinement_progression.csv",
            "column_to_row_transition.csv",
        ),
        True,
    ),
    "upper_nmf": StageSpec(
        "upper_nmf",
        ("test_upper_nmf.py",),
        ("upper_nonnegative_factor.py", "signed_nmf_tail.py"),
        (
            "upper_nmf_inventory.csv",
            "upper_nmf_domination_audit.csv",
            "upper_nmf_results.csv",
            "signed_low_rank_nmf_results.csv",
        ),
    ),
    "activation_covers": StageSpec(
        "activation_covers",
        ("test_activation_covers.py",),
        ("activation_covers.py",),
        ("one_sided_activation_covers.csv", "activation_cover_results.csv"),
    ),
    "bound_intersections": StageSpec(
        "bound_intersections",
        ("test_intersections_multi_candidate.py",),
        ("interval_intersection.py",),
        ("bound_intersections.csv",),
    ),
    "multi_candidate": StageSpec(
        "multi_candidate",
        ("test_intersections_multi_candidate.py",),
        ("multi_candidate.py",),
        ("multi_candidate_results.csv",),
    ),
    "combined_cascade": StageSpec(
        "combined_cascade",
        (
            "test_expert_side_factor.py",
            "test_vocabulary_scan.py",
            "test_residual_bounds.py",
            "test_direct_d.py",
            "test_signed_columns.py",
            "test_upper_nmf.py",
            "test_activation_covers.py",
            "test_intersections_multi_candidate.py",
        ),
        (
            "genuine_validation.py",
            "expert_side_factor.py",
            "residual_bounds.py",
            "progressive_direct_d.py",
            "signed_columns.py",
            "proof_cascade.py",
        ),
        (
            "proof_cascade.csv",
            "runtime_traffic.csv",
            "soundness_audit.csv",
        ),
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for payload in iter(lambda: stream.read(8 << 20), b""):
            digest.update(payload)
    return digest.hexdigest()


def hash_config_tree(work_dir: Path) -> dict[str, Any]:
    """Bind stage reuse to every resolved JSON configuration input."""

    root = Path(work_dir) / "config"
    rows = [
        {
            "path": path.relative_to(work_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(root.glob("*.json"), key=lambda item: item.name.lower())
        if path.is_file()
    ]
    return {
        "file_count": len(rows),
        "sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "files": rows,
    }


def load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise StageControlFailure("missing_input", f"{label} is missing", str(path))
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StageControlFailure("invalid_json", f"{label} is unreadable", str(path)) from exc
    if not isinstance(value, dict):
        raise StageControlFailure("invalid_json", f"{label} must be a JSON object", str(path))
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    materialized = [dict(row) for row in rows]
    if not materialized:
        raise StageControlFailure("empty_table", "refusing to write an empty decision table")
    fields = list(materialized[0])
    if any(list(row) != fields for row in materialized):
        raise StageControlFailure("inconsistent_table", "decision rows have inconsistent fields")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)


def ensure_run_layout(run_dir: Path) -> None:
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)


def _status_is_success(status: Any) -> bool:
    return str(status).lower() in {
        "pass",
        "passed",
        "complete",
        "completed",
        "complete_partial",
        "pass_with_required_reclassification",
    }


def _status_is_terminal(status: Any) -> bool:
    return _status_is_success(status) or str(status).lower() in {
        "blocked",
        "failed",
        "not_run",
        "not_run_gate",
        "stopped",
        "skipped",
    }


def authenticate_inputs(work_dir: Path) -> dict[str, Any]:
    """Authenticate only existing manifests; never read a test payload."""

    work_dir = work_dir.resolve()
    repo_root = work_dir.parents[1]
    experiment = load_json(work_dir / "config/experiment.json", "experiment config")
    split = load_json(work_dir / "config/split_manifest.json", "split manifest")
    model = load_json(work_dir / "provenance/model_verification.json", "model verification")
    baseline = load_json(
        work_dir / "runs/baseline_reproduction/summary.json", "baseline summary"
    )
    evidence = load_json(work_dir / "runs/evidence_audit/summary.json", "evidence summary")
    checks = {
        "experiment_source_commit": experiment.get("source_commit") == SOURCE_COMMIT,
        "experiment_model_sha": experiment.get("model_sha256") == MODEL_SHA256,
        "model_sha_verified": model.get("sha256_verified") is True
        and model.get("sha256_observed") == MODEL_SHA256,
        "model_geometry_verified": model.get("geometry_verified") is True,
        "baseline_passed": _status_is_success(baseline.get("status")),
        "evidence_audit_passed": _status_is_success(evidence.get("status")),
        "test_closed": split.get("test_opened") is False,
        "test_payload_files_read_zero": split.get("test_payload_files_read", 0) == 0,
    }
    try:
        completed = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={repo_root.as_posix()}",
                "rev-parse",
                SOURCE_BRANCH,
            ],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
        observed_commit = completed.stdout.strip() if completed.returncode == 0 else ""
    except OSError:
        observed_commit = ""
    checks["source_branch_commit"] = observed_commit == SOURCE_COMMIT
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise StageControlFailure(
            "input_authentication_failed",
            "one or more immutable-input checks failed",
            {"failed_checks": failed, "checks": checks},
        )
    return {
        "checks": checks,
        "model_sha256": MODEL_SHA256,
        "source_branch": SOURCE_BRANCH,
        "source_commit": observed_commit,
        "test_opened": False,
        "test_payload_files_read": 0,
        "trace_sha256": baseline.get("trace_sha256", TRACE_SHA256),
    }


def controlled_test_command(
    work_dir: Path, spec: StageSpec, python: Path
) -> list[str]:
    return [
        str(python),
        "-B",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "--basetemp",
        str(work_dir / "tmp" / f"pytest_stage_{spec.name}"),
        *(str(work_dir / "tests" / name) for name in spec.controlled_tests),
    ]


def run_controlled_tests(
    work_dir: Path,
    run_dir: Path,
    spec: StageSpec,
    python: Path,
    *,
    skip: bool,
) -> dict[str, Any]:
    command = controlled_test_command(work_dir, spec, python)
    if skip:
        return {
            "command": command,
            "status": "not_run_operator_skip",
            "return_code": None,
            "test_files": list(spec.controlled_tests),
        }
    completed = subprocess.run(
        command,
        cwd=work_dir,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"},
    )
    log = (completed.stdout or "") + (completed.stderr or "")
    write_text(run_dir / "logs/controlled_tests.log", log)
    result = {
        "command": command,
        "log_sha256": sha256_file(run_dir / "logs/controlled_tests.log"),
        "return_code": completed.returncode,
        "status": "pass" if completed.returncode == 0 else "failed",
        "test_files": list(spec.controlled_tests),
    }
    if completed.returncode != 0:
        raise StageControlFailure(
            "controlled_tests_failed",
            f"controlled tests failed for {spec.name}",
            result,
        )
    return result


def genuine_driver_ready(work_dir: Path) -> bool:
    path = work_dir / "src/genuine_validation.py"
    if not path.is_file():
        return False
    source = path.read_text(encoding="utf-8")
    return "--requested-stage" in source and "__main__" in source


def genuine_driver_command(work_dir: Path, spec: StageSpec, python: Path) -> list[str]:
    repo_root = work_dir.parents[1]
    return [
        str(python),
        "-B",
        str(work_dir / "src/genuine_validation.py"),
        "--work-dir",
        str(work_dir),
        "--source-dir",
        str(repo_root / "experiments/rankbounds_folded_mips_certificate_v1"),
        "--dual-source-dir",
        str(repo_root / "experiments/rankbounds_signed_dual_atlas_v1"),
        "--trace-source-dir",
        str(repo_root / "experiments/rankbounds_token_certification_v1"),
        "--model",
        str(repo_root / "Qwen3.6-35B-A3B-Q8_0.gguf"),
        "--requested-stage",
        spec.name,
    ]


def _find_nested(value: Any, key: str) -> Any:
    if isinstance(value, Mapping):
        if key in value:
            return value[key]
        for child in value.values():
            found = _find_nested(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_nested(child, key)
            if found is not None:
                return found
    return None


def continuation_gate_passed(summary: Mapping[str, Any]) -> bool | None:
    value = _find_nested(summary, "continuation_gate")
    if isinstance(value, Mapping):
        passed = value.get("passed")
        return passed if isinstance(passed, bool) else None
    if isinstance(value, bool):
        return value
    value = _find_nested(summary, "continuation_gate_passed")
    if isinstance(value, bool):
        return value
    value = _find_nested(summary, "operator_continuation_gate")
    return value if isinstance(value, bool) else None


def prior_stop_decision(work_dir: Path, spec: StageSpec) -> dict[str, Any] | None:
    if not spec.requires_continuation_gate:
        return None
    candidates = (
        work_dir / "runs/genuine_validation/summary.json",
        work_dir / "runs/deployable_vocabulary_scan/summary.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        summary = load_json(path, "prior genuine summary")
        passed = continuation_gate_passed(summary)
        if passed is False:
            return {
                "status": "blocked",
                "reason": "continuation_gate_failed",
                "source_summary": path.relative_to(work_dir).as_posix(),
                "source_summary_sha256": sha256_file(path),
            }
        if passed is True:
            return None
    return None


def stage_decision_row(
    spec: StageSpec,
    *,
    status: str,
    reason: str,
    trace_sha: str = TRACE_SHA256,
) -> dict[str, Any]:
    """Produce a schema-complete row without inventing unavailable metrics."""

    return {
        "run_id": spec.name,
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_sha": trace_sha,
        "split": "validation",
        "sequence": "not_applicable",
        "token_position": "not_applicable",
        "candidate": "not_available",
        "competitor": "not_available",
        "expert": "not_available",
        "evidence_grade": "NOT_RUN_no_evidence" if status == "not_run" else "BLOCKED_no_evidence",
        "factorisation": "not_available",
        "rank": "not_available",
        "bound_family": "not_available",
        "block_width": "not_available",
        "metric_id": "not_available",
        "column_count": "not_available",
        "d_precision_or_correction_count": "not_available",
        "full_vocabulary_status": "not_evaluated",
        "containment_status": "not_evaluated",
        "stage_status": status,
        "reason": reason,
        "test_opened": False,
    }


def _hash_existing(paths: Sequence[Path], root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in paths:
        if path.is_file():
            try:
                key = path.relative_to(root).as_posix()
            except ValueError:
                key = str(path)
            hashes[key] = sha256_file(path)
    return dict(sorted(hashes.items()))


def write_controller_decision(
    work_dir: Path,
    run_dir: Path,
    spec: StageSpec,
    *,
    status: str,
    reason: str,
    authentication: Mapping[str, Any],
    test_result: Mapping[str, Any],
    stop_decision: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in {"not_run", "blocked"}:
        raise StageControlFailure("invalid_decision", "controller decision must fail closed")
    row = stage_decision_row(
        spec,
        status=status,
        reason=reason,
        trace_sha=str(authentication.get("trace_sha256", TRACE_SHA256)),
    )
    table = run_dir / "tables/stage_decision.csv"
    write_csv(table, [row])
    inputs = [
        work_dir / "src/stage_control.py",
        work_dir / "src/genuine_validation.py",
        work_dir / "config/experiment.json",
        work_dir / "config/split_manifest.json",
        work_dir / "provenance/model_verification.json",
        work_dir / "runs/baseline_reproduction/summary.json",
        work_dir / "runs/evidence_audit/summary.json",
        *(work_dir / "src" / name for name in spec.implementation_files),
        *(work_dir / "tests" / name for name in spec.controlled_tests),
    ]
    provenance = {
        "schema": SCHEMA,
        "producer": "stage_control",
        "run_id": spec.name,
        "authentication": dict(authentication),
        "input_hashes": _hash_existing(inputs, work_dir),
        "test_opened": False,
        "test_payload_files_read": 0,
    }
    resolved = {
        "schema": SCHEMA,
        "run_id": spec.name,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "requested_stage": spec.name,
        "controlled_tests": list(spec.controlled_tests),
        "implementation_files": list(spec.implementation_files),
        "expected_tables": list(spec.expected_tables),
        "requires_continuation_gate": spec.requires_continuation_gate,
        "test_opened": False,
    }
    summary = {
        "schema": SCHEMA,
        "producer": "stage_control",
        "run_id": spec.name,
        "status": status,
        "reason": reason,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_sha256": authentication.get("trace_sha256", TRACE_SHA256),
        "controlled_tests": dict(test_result),
        "stop_decision": dict(stop_decision) if stop_decision else None,
        "stage_decision_table": "tables/stage_decision.csv",
        "stage_decision_table_sha256": sha256_file(table),
        "unavailable_metrics_replaced_with_zero": False,
        "full_vocabulary_evaluated": False,
        "test_opened": False,
        "test_payload_files_read": 0,
    }
    write_json(run_dir / "resolved_config.json", resolved)
    write_json(run_dir / "provenance.json", provenance)
    write_json(run_dir / "summary.json", summary)
    heading = status.upper().replace("_", " ")
    write_text(
        run_dir / "STATUS.md",
        f"# {spec.name}\n\nStatus: `{status}`.\n\nReason: `{reason}`.\n\nThe test split remained closed.\n",
    )
    write_text(
        run_dir / "REPORT.md",
        f"# {spec.name}\n\n{heading}: {reason}. No unavailable measurement was replaced with zero, "
        "and no certificate claim was issued.\n",
    )
    return summary


def validate_driver_output(
    work_dir: Path,
    run_dir: Path,
    spec: StageSpec,
    authentication: Mapping[str, Any],
    test_result: Mapping[str, Any],
) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise StageControlFailure(
            "missing_stage_summary",
            "genuine driver returned success without a stage summary",
            str(summary_path),
        )
    summary = load_json(summary_path, "genuine stage summary")
    if summary.get("producer") == "stage_control":
        raise StageControlFailure(
            "stale_controller_decision",
            "genuine driver did not replace the prior controller decision",
            str(summary_path),
        )
    if summary.get("source_commit") not in {None, SOURCE_COMMIT}:
        raise StageControlFailure("wrong_source", "genuine stage summary has wrong source commit")
    if summary.get("model_sha256", summary.get("model_sha")) not in {None, MODEL_SHA256}:
        raise StageControlFailure("wrong_model", "genuine stage summary has wrong model SHA")
    if summary.get("test_opened") is not False:
        raise StageControlFailure("test_opened", "validation stage did not preserve the test gate")
    driver_path = work_dir / "src/genuine_validation.py"
    driver_sha = sha256_file(driver_path)
    if summary.get("executing_driver_sha256") != driver_sha:
        raise StageControlFailure(
            "stale_or_unauthenticated_stage_summary",
            "stage summary is not bound to the current genuine driver",
            {
                "expected": driver_sha,
                "observed": summary.get("executing_driver_sha256"),
            },
        )
    provenance_path = run_dir / "provenance.json"
    provenance = load_json(provenance_path, "genuine stage provenance")
    if not (
        provenance.get("source_commit") == SOURCE_COMMIT
        and provenance.get("model_sha") == MODEL_SHA256
        and provenance.get("executing_driver_sha256") == driver_sha
        and provenance.get("test_opened") is False
    ):
        raise StageControlFailure(
            "unauthenticated_stage_provenance",
            "stage provenance is not bound to current source/model/driver",
            str(provenance_path),
        )

    config_tree = hash_config_tree(work_dir)
    authentication_sha = hashlib.sha256(
        json.dumps(dict(authentication), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    prior_attestation_path = run_dir / "stage_control_attestation.json"
    if prior_attestation_path.is_file():
        prior = load_json(prior_attestation_path, "prior stage-control attestation")
        if (
            prior.get("genuine_summary_sha256") != sha256_file(summary_path)
            or prior.get("driver_sha256") != driver_sha
            or prior.get("config_tree", {}).get("sha256") != config_tree["sha256"]
            or prior.get("authentication_sha256") != authentication_sha
        ):
            raise StageControlFailure(
                "stale_stage_attestation",
                "terminal stage output is not bound to current code/config/input authentication",
            )

    # The genuine driver owns one authenticated table set and lightweight
    # stage summaries.  Materialize only the tables assigned to this stage,
    # checking each payload against the driver's table hash first.  This keeps
    # the per-stage directories self-contained without inventing a second
    # result or weakening the authentication chain.
    genuine_summary_path = work_dir / "runs/genuine_validation/summary.json"
    genuine_summary = (
        load_json(genuine_summary_path, "genuine validation summary")
        if genuine_summary_path.is_file()
        else {}
    )
    genuine_hashes = genuine_summary.get("table_hashes", {})
    if not isinstance(genuine_hashes, Mapping):
        genuine_hashes = {}
    if not (
        genuine_summary.get("source_commit") == SOURCE_COMMIT
        and genuine_summary.get("model_sha", genuine_summary.get("model_sha256")) == MODEL_SHA256
        and genuine_summary.get("executing_driver_sha256") == driver_sha
        and genuine_summary.get("validation_positions") == 32
        and genuine_summary.get("test_positions_opened") == 0
        and genuine_summary.get("test_opened") is False
    ):
        raise StageControlFailure(
            "unauthenticated_genuine_summary",
            "canonical genuine summary is not bound to current validation inputs/driver",
            str(genuine_summary_path),
        )
    stage_status = str(summary.get("status", "unknown"))
    present: list[str] = []
    for name in spec.expected_tables:
        destination = run_dir / "tables" / name
        source = work_dir / "runs/genuine_validation/tables" / name
        if not source.is_file():
            continue
        observed = sha256_file(source)
        expected = genuine_hashes.get(name)
        if expected != observed:
            raise StageControlFailure(
                "unauthenticated_stage_table",
                "genuine table does not match the driver summary",
                {"table": name, "expected": expected, "observed": observed},
            )
        if destination.is_file():
            destination_sha = sha256_file(destination)
            if destination_sha != observed:
                raise StageControlFailure(
                    "stale_stage_table",
                    "existing stage table differs from the authenticated genuine table",
                    {"table": name, "expected": observed, "observed": destination_sha},
                )
        else:
            shutil.copy2(source, destination)
        present.append(name)
    missing = [name for name in spec.expected_tables if name not in present]
    if _status_is_success(stage_status) and missing:
        raise StageControlFailure(
            "missing_stage_tables",
            "successful genuine stage omitted one or more declared tables; an explicit not-run CSV is required",
            missing,
        )
    attestation = {
        "schema": SCHEMA,
        "producer": "stage_control",
        "run_id": spec.name,
        "authentication": dict(authentication),
        "controlled_tests": dict(test_result),
        "genuine_summary_sha256": sha256_file(summary_path),
        "driver_sha256": driver_sha,
        "config_tree": config_tree,
        "authentication_sha256": authentication_sha,
        "present_expected_tables": present,
        "table_hashes": _hash_existing([run_dir / "tables" / name for name in present], work_dir),
        "test_opened": False,
        "test_payload_files_read": 0,
    }
    write_json(run_dir / "stage_control_attestation.json", attestation)
    return summary


def invoke_genuine_driver(
    work_dir: Path,
    run_dir: Path,
    spec: StageSpec,
    python: Path,
) -> dict[str, Any]:
    command = genuine_driver_command(work_dir, spec, python)
    completed = subprocess.run(
        command,
        cwd=work_dir,
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"},
    )
    log = (completed.stdout or "") + (completed.stderr or "")
    write_text(run_dir / "logs/genuine_driver.log", log)
    result = {
        "command": command,
        "return_code": completed.returncode,
        "log": "logs/genuine_driver.log",
        "log_sha256": sha256_file(run_dir / "logs/genuine_driver.log"),
    }
    if completed.returncode != 0:
        raise StageControlFailure(
            "genuine_driver_failed",
            f"genuine driver failed for requested stage {spec.name}",
            result,
        )
    return result


def run_stage(
    work_dir: Path,
    stage: str,
    *,
    python: Path | None = None,
    skip_tests: bool = False,
    no_invoke: bool = False,
) -> dict[str, Any]:
    work_dir = work_dir.resolve()
    if stage not in STAGES:
        raise StageControlFailure("unknown_stage", "unsupported requested stage", stage)
    spec = STAGES[stage]
    run_dir = work_dir / "runs" / stage
    ensure_run_layout(run_dir)
    python = (python or Path(sys.executable)).resolve()
    authentication = authenticate_inputs(work_dir)

    existing_path = run_dir / "summary.json"
    try:
        tests = run_controlled_tests(
            work_dir, run_dir, spec, python, skip=skip_tests
        )
    except StageControlFailure as exc:
        failure = {
            "schema": SCHEMA,
            "status": "blocked",
            "code": exc.code,
            "message": exc.message,
            "details": exc.details,
        }
        write_json(run_dir / "failures/controlled_tests.json", failure)
        tests = exc.details if isinstance(exc.details, Mapping) else {"status": "failed"}
        write_controller_decision(
            work_dir,
            run_dir,
            spec,
            status="blocked",
            reason="controlled_tests_failed",
            authentication=authentication,
            test_result=tests,
        )
        raise

    if existing_path.is_file():
        existing = load_json(existing_path, "existing stage summary")
        if existing.get("producer") != "stage_control" and _status_is_terminal(existing.get("status")):
            return validate_driver_output(work_dir, run_dir, spec, authentication, tests)

    stop = prior_stop_decision(work_dir, spec)
    if stop is not None:
        return write_controller_decision(
            work_dir,
            run_dir,
            spec,
            status="blocked",
            reason=str(stop["reason"]),
            authentication=authentication,
            test_result=tests,
            stop_decision=stop,
        )
    if no_invoke:
        return write_controller_decision(
            work_dir,
            run_dir,
            spec,
            status="not_run",
            reason="genuine_driver_invocation_disabled",
            authentication=authentication,
            test_result=tests,
        )
    if not genuine_driver_ready(work_dir):
        return write_controller_decision(
            work_dir,
            run_dir,
            spec,
            status="not_run",
            reason="genuine_driver_not_cli_ready",
            authentication=authentication,
            test_result=tests,
        )

    # Preserve the controller decision for audit, while allowing the genuine
    # driver to author the authoritative stage summary and tables.
    if existing_path.is_file():
        existing = load_json(existing_path, "prior controller decision")
        if existing.get("producer") == "stage_control":
            archived = run_dir / "checkpoints/stage_control_pre_driver_summary.json"
            shutil.copy2(existing_path, archived)
            existing_path.unlink()
    driver = invoke_genuine_driver(work_dir, run_dir, spec, python)
    summary = validate_driver_output(work_dir, run_dir, spec, authentication, tests)
    attestation_path = run_dir / "stage_control_attestation.json"
    attestation = load_json(attestation_path, "stage-control attestation")
    attestation["genuine_driver"] = driver
    write_json(attestation_path, attestation)
    return summary


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(STAGES))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--no-invoke", action="store_true")
    args = parser.parse_args()
    try:
        result = run_stage(
            args.work_dir,
            args.stage,
            python=args.python,
            skip_tests=args.skip_tests,
            no_invoke=args.no_invoke,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except StageControlFailure as exc:
        print(
            json.dumps(
                {
                    "status": "blocked",
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli())

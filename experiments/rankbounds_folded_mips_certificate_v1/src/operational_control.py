"""Fail-closed operational controls for the folded-MIPS certificate experiment.

This module controls provenance and test gating only.  It does not implement a
test payload loader or any mathematical certification method.  In particular,
test payload access is possible only through ``run-frozen-test`` after a
validation operating point is frozen, explicitly authorized, hash-bound, and
revalidated against an unchanged code and evidence tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import secrets
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA = "rankbounds-folded-mips-operational-control-v1"
VALIDATION_GATE_SCHEMA = "rankbounds-folded-mips-validation-gate-v1"
SOURCE_BRANCH = "agent/rankbounds-signed-dual-atlas-v1"
SOURCE_COMMIT = "81d8e59a7e20aac008e078aa88a5a02490adb0a1"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
MODEL_SIZE_BYTES = 36_903_140_320
TRACE_SPLIT_SHA256 = "2a07fc44998ee2ccf967512374aef98d424c822cdc573089c713f681b0e39f9f"
TRACE_CAPTURE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"
SOURCE_MODEL_VERIFICATION_SHA256 = (
    "9efe0776322294e2a3f99792e4a8601ba6cb6568e550eaa30eb4518190a123b4"
)
WORK_MODEL_VERIFICATION_SHA256 = (
    "8d272b605f37dda9e6f770d76adf9d3d5ae31aa816cafc4dfff623f7517cd206"
)

SOURCE_BEFORE_MANIFEST_SHA256 = (
    "fe52bb2855b0fc364397a3ba591f8be451e529aa64267d8db276776d5e800e2d"
)
TRACE_BEFORE_MANIFEST_SHA256 = (
    "8cfcf9b09cee0639813ff3a259c082d27b9b7006110f6e3f0e59df2f8b5f41df"
)
REPOSITORY_BEFORE_MANIFEST_SHA256 = (
    "0ddcd002495b669204484639d0cb5331ce54bd8d4efd79188b38b0bad96ed6db"
)
SOURCE_BEFORE_AGGREGATE_SHA256 = (
    "fd4a320796bcd12a934cb0a3b1ec68b2982f81034d5fabe99a3053e04a263502"
)
TRACE_BEFORE_AGGREGATE_SHA256 = (
    "2a7c76d2dc18d7600e75aa4a579bae2c8bc5798016a64728c3634c5cacc5e7e0"
)
REPOSITORY_BEFORE_AGGREGATE_SHA256 = (
    "6695212fcbc35eef9cae8efa6bfffb8d18abc60ad98d5fd6ab1d2e1b1bb71c66"
)

SOURCE_RELATIVE = Path("experiments/rankbounds_signed_dual_atlas_v1")
TRACE_RELATIVE = Path("experiments/rankbounds_token_certification_v1")
MODEL_RELATIVE = Path("Qwen3.6-35B-A3B-Q8_0.gguf")

VALIDATION_GATE_THRESHOLDS = {
    "containment_failures": ("eq", 0),
    "false_certificates": ("eq", 0),
    "conditional_grade_b2_certificate_rate": ("ge", 0.80),
    "median_surviving_competitors_before_direct_D": ("le", 32),
    "p95_surviving_competitors_before_direct_D": ("le", 256),
    "median_runtime_proof_bytes": ("le", 16 * 2**20),
    "p95_runtime_proof_bytes": ("le", 64 * 2**20),
    "exact_D_fallback_rate": ("le", 0.20),
    "unresolved_after_exact_D_correct_candidate_rate": ("le", 0.05),
}

REQUIRED_SELECTION_FIELDS = {
    "selected_candidate_source",
    "selected_factorisation",
    "selected_rank",
    "selected_factor_intersections",
    "selected_residual_bounds",
    "selected_metric_dictionary",
    "selected_search_method",
    "selected_D_cascade",
    "validation_table_paths",
}

ENVIRONMENT_BINDING_PATHS = (
    "provenance/environment.json",
    "provenance/model_verification.json",
    "provenance/reused_artifacts.json",
)

CODE_TREE_ROOTS = ("src", "scripts", "tests")
CODE_TREE_SUFFIXES = {".py", ".ps1"}

MUTABLE_TEST_FIELDS = {
    "test_opened",
    "test_opened_utc",
    "test_access_token_sha256",
    "test_runner_path",
    "test_runner_sha256",
    "test_run_completed",
    "test_run_completed_utc",
    "test_run_exit_code",
}

RATE_GATE_FIELDS = {
    "conditional_grade_b2_certificate_rate",
    "exact_D_fallback_rate",
    "unresolved_after_exact_D_correct_candidate_rate",
}
COUNT_GATE_FIELDS = {
    "containment_failures",
    "false_certificates",
    "median_surviving_competitors_before_direct_D",
    "p95_surviving_competitors_before_direct_D",
    "median_runtime_proof_bytes",
    "p95_runtime_proof_bytes",
}
SINGLE_TEST_OPEN_CLAIM = "provenance/single_test_open.claim.json"


class OperationalFailure(RuntimeError):
    """Fail-closed input, isolation, validation-gate, or freeze failure."""

    def __init__(self, code: str, message: str, details: Any | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details


def require(
    condition: bool,
    code: str,
    message: str,
    details: Any | None = None,
) -> None:
    if not condition:
        raise OperationalFailure(code, message, details)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any, *, pretty: bool = True) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        indent=2 if pretty else None,
        sort_keys=True,
        separators=None if pretty else (",", ":"),
    ) + ("\n" if pretty else "")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def aggregate_file_records(rows: Mapping[str, tuple[int, str, str]]) -> str:
    # Preserve manifest order.  bootstrap_workspace.ps1 writes the records in
    # the exact PowerShell Sort-Object order used to compute its aggregate;
    # re-sorting with Python would not reproduce Windows culture ordering.
    material = "".join(
        f"{relative}\0{fields[1]}\0{fields[0]}\n"
        for relative, fields in rows.items()
    ).encode("utf-8")
    return sha256_bytes(material)


def load_json(path: Path, *, label: str) -> Any:
    require(path.is_file(), "missing_json", f"{label} does not exist", {"path": str(path)})
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalFailure(
            "invalid_json",
            f"{label} is not valid UTF-8 JSON",
            {"path": str(path), "error": str(exc)},
        ) from exc


def parse_bool(value: Any, *, field: str) -> bool:
    if value is True:
        return True
    if value is False:
        return False
    raise OperationalFailure(
        "invalid_boolean",
        f"{field} must be a JSON Boolean",
        {"field": field, "value": value},
    )


def parse_number(value: Any, *, field: str) -> float:
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        "invalid_number",
        f"{field} must be a JSON number",
        {"field": field, "value": value},
    )
    parsed = float(value)
    require(
        math.isfinite(parsed),
        "nonfinite_number",
        f"{field} is non-finite",
        {"field": field, "value": value},
    )
    return parsed


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_paths(repo_root: Path, work_dir: Path) -> tuple[Path, Path]:
    repo = repo_root.resolve(strict=True)
    work = work_dir.resolve(strict=True)
    experiments = (repo / "experiments").resolve(strict=True)
    require(
        is_relative_to(work, experiments),
        "work_dir_outside_experiments",
        "WORK_DIR is outside the repository experiments directory",
        {"work_dir": str(work)},
    )
    require(
        work.name == "rankbounds_folded_mips_certificate_v1",
        "unexpected_work_dir",
        "refusing to operate on an unexpected work directory",
        {"work_dir": str(work)},
    )
    return repo, work


def resolve_under(root: Path, relative: str | Path, *, must_exist: bool = True) -> Path:
    relative_path = Path(relative)
    require(
        not relative_path.is_absolute(),
        "absolute_relative_path",
        "expected a relative path",
        {"path": str(relative_path)},
    )
    candidate = root / relative_path
    resolved = candidate.resolve(strict=must_exist)
    require(
        is_relative_to(resolved, root.resolve(strict=True)),
        "path_escape",
        "path escapes its declared root",
        {"path": str(resolved), "root": str(root)},
    )
    return resolved


def safe_write_json(path: Path, payload: Any, work_dir: Path) -> None:
    work = work_dir.resolve(strict=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = path.parent.resolve(strict=True)
    require(
        is_relative_to(parent, work),
        "write_outside_work_dir",
        "refusing to write outside WORK_DIR",
        {"path": str(path), "work_dir": str(work)},
    )
    temp_dir = work / "tmp" / "operational_control"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temporary = temp_dir / f"{path.name}.{secrets.token_hex(8)}.tmp"
    temporary.write_text(canonical_json(payload), encoding="utf-8", newline="")
    os.replace(temporary, path)


def git_resolve_source(repo_root: Path) -> str:
    command = [
        "git",
        "-c",
        f"safe.directory={repo_root.as_posix()}",
        "rev-parse",
        SOURCE_BRANCH,
    ]
    completed = subprocess.run(
        command,
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    require(
        completed.returncode == 0,
        "source_ref_resolution_failed",
        "could not resolve the source branch",
        {"stderr": completed.stderr.strip(), "command": command},
    )
    resolved = completed.stdout.strip()
    require(
        resolved == SOURCE_COMMIT,
        "source_commit_mismatch",
        "source branch no longer resolves to the frozen commit",
        {"expected": SOURCE_COMMIT, "observed": resolved},
    )
    return resolved


def _require_hash(path: Path, expected: str, label: str) -> str:
    observed = sha256_file(path)
    require(
        observed == expected,
        "hash_mismatch",
        f"{label} SHA-256 differs",
        {"path": str(path), "expected": expected, "observed": observed},
    )
    return observed


def _validate_model_manifest(payload: Mapping[str, Any], *, label: str) -> None:
    require(payload.get("status") == "verified", "model_not_verified", f"{label} is not verified")
    expected = payload.get("sha256_expected")
    observed = payload.get("sha256_observed")
    require(
        expected == MODEL_SHA256 and observed == MODEL_SHA256,
        "model_manifest_sha_mismatch",
        f"{label} records a different model SHA",
        {"expected_field": expected, "observed_field": observed},
    )
    require(
        payload.get("sha256_match") is True,
        "model_manifest_match_false",
        f"{label} records sha256_match=false",
    )
    geometry = payload.get("geometry")
    require(isinstance(geometry, dict), "model_geometry_missing", f"{label} lacks geometry")
    expected_geometry = {
        "transformer_layers": 40,
        "routed_experts_per_layer": 256,
        "selected_experts_per_token": 8,
        "residual_width": 2048,
        "expert_intermediate_width": 512,
        "vocabulary_rows": 248320,
        "final_layer_down_shape_per_expert": [2048, 512],
        "output_head_shape": [248320, 2048],
    }
    actual_geometry = {key: geometry.get(key) for key in expected_geometry}
    require(
        actual_geometry == expected_geometry,
        "model_geometry_mismatch",
        f"{label} geometry differs",
        {"expected": expected_geometry, "observed": actual_geometry},
    )


def verify_input_bindings(
    repo_root: Path,
    work_dir: Path,
    *,
    full_model_hash: bool,
) -> dict[str, Any]:
    repo, work = validate_paths(repo_root, work_dir)
    source = (repo / SOURCE_RELATIVE).resolve(strict=True)
    trace = (repo / TRACE_RELATIVE).resolve(strict=True)
    model_path = (repo / MODEL_RELATIVE).resolve(strict=True)
    require(model_path.is_file(), "model_missing", "authoritative GGUF is missing")

    source_commit = git_resolve_source(repo)

    experiment = load_json(work / "config" / "experiment.json", label="experiment config")
    split_binding = load_json(work / "config" / "split_manifest.json", label="split binding")
    require(
        experiment.get("source_branch") == SOURCE_BRANCH
        and experiment.get("source_commit") == SOURCE_COMMIT,
        "experiment_source_binding_mismatch",
        "experiment config does not bind the frozen source branch and commit",
    )
    require(
        experiment.get("model_sha256") == MODEL_SHA256,
        "experiment_model_binding_mismatch",
        "experiment config model SHA differs",
    )
    require(
        split_binding.get("source_split_manifest_sha256") == TRACE_SPLIT_SHA256,
        "split_binding_hash_mismatch",
        "WORK_DIR split binding has the wrong source split hash",
    )
    require(
        split_binding.get("capture_set_sha256") == TRACE_CAPTURE_SHA256,
        "capture_binding_hash_mismatch",
        "WORK_DIR split binding has the wrong capture-set hash",
    )
    require(
        split_binding.get("cross_split_sequence_overlap") == 0
        and split_binding.get("split_unit") == "whole_sequence",
        "split_binding_isolation_mismatch",
        "WORK_DIR split isolation contract differs",
    )
    require(
        split_binding.get("new_method_test_opened") is False,
        "test_already_open_in_split_binding",
        "WORK_DIR split binding says the test is opened",
    )

    trace_split_path = trace / "corpus" / "split_manifest.json"
    trace_capture_path = (
        trace / "traces" / "pilot_128_q8_contract_20260730" / "capture_set.json"
    )
    source_model_manifest_path = source / "provenance" / "model_verification.json"
    work_model_manifest_path = work / "provenance" / "model_verification.json"
    trace_split_hash = _require_hash(trace_split_path, TRACE_SPLIT_SHA256, "trace split manifest")
    trace_capture_hash = _require_hash(
        trace_capture_path, TRACE_CAPTURE_SHA256, "trace capture set"
    )
    source_model_manifest_hash = _require_hash(
        source_model_manifest_path,
        SOURCE_MODEL_VERIFICATION_SHA256,
        "source model verification",
    )
    work_model_manifest_hash = _require_hash(
        work_model_manifest_path,
        WORK_MODEL_VERIFICATION_SHA256,
        "WORK_DIR model verification",
    )
    source_model_manifest = load_json(
        source_model_manifest_path, label="source model verification"
    )
    work_model_manifest = load_json(
        work_model_manifest_path, label="WORK_DIR model verification"
    )
    _validate_model_manifest(source_model_manifest, label="source model verification")
    _validate_model_manifest(work_model_manifest, label="WORK_DIR model verification")

    trace_split = load_json(trace_split_path, label="trace split manifest")
    trace_capture = load_json(trace_capture_path, label="trace capture set")
    require(
        trace_capture.get("split_manifest_sha256") == TRACE_SPLIT_SHA256,
        "capture_split_chain_mismatch",
        "capture set does not authenticate the split manifest",
    )
    require(
        trace_capture.get("model_sha256") == MODEL_SHA256,
        "capture_model_chain_mismatch",
        "capture set does not bind the authoritative model",
    )
    require(
        trace_capture.get("committed_positions_observed") == 128
        and trace_capture.get("whole_sequence_split_isolation") is True,
        "capture_contract_mismatch",
        "capture count or isolation contract differs",
    )
    require(
        trace_split.get("sequence_count") == 16
        and trace_split.get("requested_committed_positions_total") == 128,
        "trace_split_counts_mismatch",
        "trace split counts differ",
    )

    before_paths = {
        "source": work / "provenance" / "source_before.json",
        "trace_source": work / "provenance" / "trace_source_before.json",
        "repository_outside": work / "provenance" / "repository_outside_before.json",
    }
    before_expected = {
        "source": (
            SOURCE_BEFORE_MANIFEST_SHA256,
            SOURCE_BEFORE_AGGREGATE_SHA256,
        ),
        "trace_source": (
            TRACE_BEFORE_MANIFEST_SHA256,
            TRACE_BEFORE_AGGREGATE_SHA256,
        ),
        "repository_outside": (
            REPOSITORY_BEFORE_MANIFEST_SHA256,
            REPOSITORY_BEFORE_AGGREGATE_SHA256,
        ),
    }
    before_records: dict[str, Any] = {}
    for name, path in before_paths.items():
        manifest_sha, aggregate_sha = before_expected[name]
        _require_hash(path, manifest_sha, f"{name} before manifest")
        payload = load_json(path, label=f"{name} before manifest")
        require(
            payload.get("phase") == "before"
            and payload.get("hash_algorithm") == "sha256"
            and payload.get("aggregate_sha256") == aggregate_sha,
            "before_manifest_binding_mismatch",
            f"{name} before manifest fields differ",
        )
        before_records[name] = {
            "manifest_sha256": manifest_sha,
            "aggregate_sha256": aggregate_sha,
            "file_count": payload.get("file_count"),
            "total_bytes": payload.get("total_bytes"),
            "enumeration_error_count": len(payload.get("enumeration_errors", [])),
        }

    repository_before = load_json(
        before_paths["repository_outside"], label="repository outside before manifest"
    )
    model_entries = [
        row
        for row in repository_before.get("files", [])
        if row.get("relative_path") == MODEL_RELATIVE.as_posix()
    ]
    require(
        len(model_entries) == 1,
        "model_before_entry_missing",
        "repository before manifest does not contain exactly one model record",
    )
    model_entry = model_entries[0]
    require(
        model_entry.get("sha256") == MODEL_SHA256
        and model_entry.get("bytes") == MODEL_SIZE_BYTES,
        "model_before_entry_mismatch",
        "model before-manifest record differs",
        {"entry": model_entry},
    )
    require(
        model_path.stat().st_size == MODEL_SIZE_BYTES,
        "model_size_mismatch",
        "authoritative model size differs",
        {"expected": MODEL_SIZE_BYTES, "observed": model_path.stat().st_size},
    )
    if full_model_hash:
        current_model_hash = _require_hash(model_path, MODEL_SHA256, "authoritative model")
        model_verification_mode = "current_full_sha256"
    else:
        current_model_hash = MODEL_SHA256
        model_verification_mode = (
            "hash_pinned_before_manifest_plus_current_size_and_manifest_chain"
        )

    return {
        "schema": f"{SCHEMA}-input-verification",
        "status": "pass",
        "verified_utc": utc_now(),
        "source_branch": SOURCE_BRANCH,
        "source_commit": source_commit,
        "source_dir": str(source),
        "trace_source_dir": str(trace),
        "model": {
            "path": str(model_path),
            "size_bytes": MODEL_SIZE_BYTES,
            "sha256": current_model_hash,
            "verification_mode": model_verification_mode,
        },
        "hashes": {
            "trace_split_manifest": trace_split_hash,
            "trace_capture_set": trace_capture_hash,
            "source_model_verification": source_model_manifest_hash,
            "work_model_verification": work_model_manifest_hash,
        },
        "split": {
            "unit": "whole_sequence",
            "train": {"sequences": 8, "positions": 64},
            "validation": {"sequences": 4, "positions": 32},
            "test_metadata_only": {"sequences": 4, "positions": 32},
            "cross_split_sequence_overlap": 0,
            "test_payload_files_read": 0,
        },
        "before_manifests": before_records,
    }


def input_verification_binding_sha256(payload: Mapping[str, Any]) -> str:
    stable = {key: value for key, value in payload.items() if key != "verified_utc"}
    return sha256_bytes(canonical_json(stable, pretty=False).encode("utf-8"))


def _manifest_error_signature(payload: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    result = []
    for row in payload.get("enumeration_errors", []):
        result.append(
            (
                str(row.get("target", "")),
                str(row.get("category", "")),
                str(row.get("message", "")),
            )
        )
    return sorted(result)


def _file_map(payload: Mapping[str, Any]) -> dict[str, tuple[int, str, str]]:
    rows = payload.get("files")
    require(isinstance(rows, list), "manifest_files_missing", "manifest files is not a list")
    result: dict[str, tuple[int, str, str]] = {}
    for row in rows:
        relative = str(row.get("relative_path", ""))
        require(relative and relative not in result, "duplicate_manifest_path", "duplicate path", {"path": relative})
        result[relative] = (
            int(row.get("bytes")),
            str(row.get("sha256")),
            str(row.get("last_write_utc")),
        )
    return result


def compare_manifest_pair(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    require(before.get("phase") == "before", "invalid_before_phase", f"{label} before phase differs")
    require(after.get("phase") == "after", "invalid_after_phase", f"{label} after phase differs")
    before_files = _file_map(before)
    after_files = _file_map(after)
    for phase, payload, files in (
        ("before", before, before_files),
        ("after", after, after_files),
    ):
        require(
            payload.get("hash_algorithm") == "sha256",
            "manifest_hash_algorithm_mismatch",
            f"{label} {phase} manifest does not use SHA-256",
        )
        require(
            payload.get("file_count") == len(files),
            "manifest_file_count_mismatch",
            f"{label} {phase} manifest file_count differs from its records",
        )
        require(
            payload.get("total_bytes") == sum(row[0] for row in files.values()),
            "manifest_total_bytes_mismatch",
            f"{label} {phase} manifest total_bytes differs from its records",
        )
        computed_aggregate = aggregate_file_records(files)
        require(
            payload.get("aggregate_sha256") == computed_aggregate,
            "manifest_aggregate_mismatch",
            f"{label} {phase} manifest aggregate differs from its records",
            {
                "declared": payload.get("aggregate_sha256"),
                "computed": computed_aggregate,
            },
        )
    require(
        before.get("repository_root") == after.get("repository_root")
        and before.get("work_dir") == after.get("work_dir"),
        "manifest_scope_mismatch",
        f"{label} before/after manifest roots differ",
    )
    added = sorted(set(after_files) - set(before_files))
    removed = sorted(set(before_files) - set(after_files))
    changed = sorted(
        path
        for path in set(before_files) & set(after_files)
        if before_files[path] != after_files[path]
    )
    before_errors = _manifest_error_signature(before)
    after_errors = _manifest_error_signature(after)
    errors_stable = before_errors == after_errors
    aggregate_equal = before.get("aggregate_sha256") == after.get("aggregate_sha256")
    passed = not added and not removed and not changed and errors_stable and aggregate_equal
    return {
        "label": label,
        "status": "pass" if passed else "fail",
        "passed": passed,
        "before_aggregate_sha256": before.get("aggregate_sha256"),
        "after_aggregate_sha256": after.get("aggregate_sha256"),
        "before_file_count": len(before_files),
        "after_file_count": len(after_files),
        "added_count": len(added),
        "removed_count": len(removed),
        "changed_count": len(changed),
        "added": added,
        "removed": removed,
        "changed": changed,
        "enumeration_errors_stable": errors_stable,
        "before_enumeration_errors": before_errors,
        "after_enumeration_errors": after_errors,
    }


def compare_isolation_manifests(work_dir: Path) -> dict[str, Any]:
    work = work_dir.resolve(strict=True)
    comparisons = []
    for label, stem in (
        ("source_experiment", "source"),
        ("trace_source_experiment", "trace_source"),
        ("repository_outside_work_dir", "repository_outside"),
    ):
        before = load_json(
            work / "provenance" / f"{stem}_before.json",
            label=f"{label} before manifest",
        )
        after = load_json(
            work / "provenance" / f"{stem}_after.json",
            label=f"{label} after manifest",
        )
        comparisons.append(compare_manifest_pair(before, after, label=label))
    passed = all(row["passed"] for row in comparisons)
    return {
        "schema": f"{SCHEMA}-isolation-comparison",
        "status": "pass" if passed else "fail",
        "passed": passed,
        "compared_utc": utc_now(),
        "comparisons": comparisons,
        "test_access_remains_closed_on_failure": True,
    }


def evaluate_validation_gate(gate: Mapping[str, Any]) -> dict[str, Any]:
    required_metadata = {
        "schema",
        "split",
        "positions",
        "correct_candidate_positions",
        "all_competitors_covered",
        "full_vocabulary_status",
        "test_opened",
        "validation_gate_passed",
    } | set(VALIDATION_GATE_THRESHOLDS)
    missing = sorted(required_metadata - set(gate))
    require(
        not missing,
        "validation_gate_fields_missing",
        "validation gate lacks required fields",
        {"missing": missing},
    )
    checks: list[dict[str, Any]] = []

    def exact_check(name: str, observed: Any, expected: Any) -> None:
        checks.append(
            {
                "condition": name,
                "comparison": "eq",
                "threshold": expected,
                "observed": observed,
                "passed": observed == expected,
            }
        )

    exact_check("schema", gate["schema"], VALIDATION_GATE_SCHEMA)
    exact_check("split", gate["split"], "validation")
    exact_check("positions", gate["positions"], 32)
    exact_check("correct_candidate_positions", gate["correct_candidate_positions"], 31)
    exact_check(
        "all_competitors_covered",
        parse_bool(gate["all_competitors_covered"], field="all_competitors_covered"),
        True,
    )
    exact_check("full_vocabulary_status", gate["full_vocabulary_status"], "complete")
    exact_check(
        "test_opened",
        parse_bool(gate["test_opened"], field="test_opened"),
        False,
    )

    for field, (comparison, threshold) in VALIDATION_GATE_THRESHOLDS.items():
        observed = parse_number(gate[field], field=field)
        if comparison == "eq":
            passed = observed == float(threshold)
        elif comparison == "ge":
            passed = observed >= float(threshold)
        elif comparison == "le":
            passed = observed <= float(threshold)
        else:
            raise AssertionError(comparison)
        checks.append(
            {
                "condition": field,
                "comparison": comparison,
                "threshold": threshold,
                "observed": gate[field],
                "passed": passed,
            }
        )
        if field in RATE_GATE_FIELDS:
            checks.append(
                {
                    "condition": f"{field}_domain",
                    "comparison": "closed_interval",
                    "threshold": [0.0, 1.0],
                    "observed": gate[field],
                    "passed": 0.0 <= observed <= 1.0,
                }
            )
        if field in COUNT_GATE_FIELDS:
            checks.append(
                {
                    "condition": f"{field}_domain",
                    "comparison": "nonnegative",
                    "threshold": 0,
                    "observed": gate[field],
                    "passed": observed >= 0.0,
                }
            )
    checks.extend(
        [
            {
                "condition": "survivor_quantile_order",
                "comparison": "le",
                "threshold": gate["p95_surviving_competitors_before_direct_D"],
                "observed": gate["median_surviving_competitors_before_direct_D"],
                "passed": parse_number(
                    gate["median_surviving_competitors_before_direct_D"],
                    field="median_surviving_competitors_before_direct_D",
                )
                <= parse_number(
                    gate["p95_surviving_competitors_before_direct_D"],
                    field="p95_surviving_competitors_before_direct_D",
                ),
            },
            {
                "condition": "traffic_quantile_order",
                "comparison": "le",
                "threshold": gate["p95_runtime_proof_bytes"],
                "observed": gate["median_runtime_proof_bytes"],
                "passed": parse_number(
                    gate["median_runtime_proof_bytes"],
                    field="median_runtime_proof_bytes",
                )
                <= parse_number(
                    gate["p95_runtime_proof_bytes"],
                    field="p95_runtime_proof_bytes",
                ),
            },
        ]
    )
    computed_pass = all(check["passed"] for check in checks)
    declared_pass = parse_bool(
        gate["validation_gate_passed"], field="validation_gate_passed"
    )
    require(
        declared_pass == computed_pass,
        "validation_gate_declaration_mismatch",
        "declared validation-gate outcome differs from exact recomputation",
        {"declared": declared_pass, "computed": computed_pass, "checks": checks},
    )
    return {
        "schema": f"{SCHEMA}-validation-gate-audit",
        "status": "pass" if computed_pass else "fail",
        "passed": computed_pass,
        "checks": checks,
        "failed_conditions": [
            check["condition"] for check in checks if not check["passed"]
        ],
    }


def compute_code_tree(work_dir: Path) -> dict[str, Any]:
    work = work_dir.resolve(strict=True)
    records: list[dict[str, Any]] = []
    for root_name in CODE_TREE_ROOTS:
        root = work / root_name
        require(root.is_dir(), "code_root_missing", f"code root is missing: {root_name}")
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in CODE_TREE_SUFFIXES:
                continue
            resolved = path.resolve(strict=True)
            require(
                is_relative_to(resolved, work),
                "code_tree_path_escape",
                "code-tree file escapes WORK_DIR",
                {"path": str(resolved)},
            )
            records.append(
                {
                    "relative_path": resolved.relative_to(work).as_posix(),
                    "bytes": resolved.stat().st_size,
                    "sha256": sha256_file(resolved),
                }
            )
    require(records, "empty_code_tree", "code tree contains no source files")
    material = "".join(
        f"{row['relative_path']}\0{row['sha256']}\0{row['bytes']}\n"
        for row in records
    ).encode("utf-8")
    return {
        "hash_contract": "sha256(relative_path NUL file_sha256 NUL bytes LF), sorted",
        "sha256": sha256_bytes(material),
        "file_count": len(records),
        "files": records,
    }


def compute_environment_hashes(work_dir: Path) -> dict[str, str]:
    work = work_dir.resolve(strict=True)
    result = {}
    for relative in ENVIRONMENT_BINDING_PATHS:
        path = resolve_under(work, relative)
        result[relative] = sha256_file(path)
    return result


def hash_validation_tables(
    work_dir: Path,
    relative_paths: Sequence[Any],
) -> dict[str, str]:
    require(
        isinstance(relative_paths, list) and bool(relative_paths),
        "validation_tables_missing",
        "selection must list at least one validation table",
    )
    work = work_dir.resolve(strict=True)
    result: dict[str, str] = {}
    for raw in relative_paths:
        require(isinstance(raw, str) and raw, "invalid_validation_table_path", "validation table path must be a nonempty string")
        path = resolve_under(work, raw)
        relative = path.relative_to(work).as_posix()
        require(
            relative.startswith("runs/"),
            "validation_table_outside_runs",
            "validation table must be beneath WORK_DIR/runs",
            {"path": relative},
        )
        require(
            path.suffix.lower() in {".csv", ".json"},
            "validation_table_bad_suffix",
            "validation table must be CSV or JSON",
            {"path": relative},
        )
        require(relative not in result, "duplicate_validation_table", "duplicate validation table", {"path": relative})
        result[relative] = sha256_file(path)
    return result


def freeze_binding_payload(frozen: Mapping[str, Any]) -> dict[str, Any]:
    excluded = MUTABLE_TEST_FIELDS | {"freeze_binding_sha256"}
    return {key: value for key, value in frozen.items() if key not in excluded}


def freeze_binding_sha256(frozen: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json(freeze_binding_payload(frozen), pretty=False).encode("utf-8"))


def invalidate_test_access(work_dir: Path, *, reason: str, details: Any = None) -> None:
    work = work_dir.resolve(strict=True)
    path = work / "config" / "frozen_operating_point.json"
    if path.is_file():
        try:
            payload = load_json(path, label="frozen operating point")
        except OperationalFailure:
            payload = {"schema": "rankbounds-folded-mips-frozen-operating-point-v1"}
    else:
        payload = {"schema": "rankbounds-folded-mips-frozen-operating-point-v1"}
    already_opened = payload.get("test_opened") is True
    payload.update(
        {
            "frozen": False,
            "test_authorized": False,
            "test_opened": already_opened,
            "invalidated": True,
            "invalidated_utc": utc_now(),
            "reason": reason,
            "failure_details": details,
        }
    )
    payload.pop("freeze_binding_sha256", None)
    safe_write_json(path, payload, work)


def freeze_operating_point(
    repo_root: Path,
    work_dir: Path,
    *,
    validation_gate_path: Path,
    selection_path: Path,
    authorize_test: bool,
) -> dict[str, Any]:
    repo, work = validate_paths(repo_root, work_dir)
    input_verification = verify_input_bindings(repo, work, full_model_hash=False)
    gate_path = validation_gate_path.resolve(strict=True)
    selection_resolved = selection_path.resolve(strict=True)
    require(
        is_relative_to(gate_path, work) and is_relative_to(selection_resolved, work),
        "freeze_input_outside_work_dir",
        "gate and selection inputs must be beneath WORK_DIR",
    )
    gate = load_json(gate_path, label="validation gate")
    gate_audit = evaluate_validation_gate(gate)
    selection = load_json(selection_resolved, label="validation selection")
    missing_selection = sorted(REQUIRED_SELECTION_FIELDS - set(selection))
    require(
        not missing_selection,
        "selection_fields_missing",
        "validation selection lacks required fields",
        {"missing": missing_selection},
    )
    require(
        selection.get("split") == "validation",
        "selection_split_mismatch",
        "operating-point selection must be validation-only",
    )
    require(
        selection.get("selection_used_test") is False
        and selection.get("test_opened") is False,
        "selection_used_test",
        "validation selection used or opened test data",
    )
    selected_rank = selection["selected_rank"]
    require(
        isinstance(selected_rank, int)
        and not isinstance(selected_rank, bool)
        and selected_rank in {0, 4, 8, 16, 32, 64, 128, 256},
        "invalid_selected_rank",
        "selected rank is not a declared factor rank",
        {"selected_rank": selected_rank},
    )
    validation_table_hashes = hash_validation_tables(
        work, selection["validation_table_paths"]
    )
    code_tree = compute_code_tree(work)
    environment_hashes = compute_environment_hashes(work)
    gate_hash = sha256_file(gate_path)
    selection_hash = sha256_file(selection_resolved)

    frozen_path = work / "config" / "frozen_operating_point.json"
    claim_path = work / SINGLE_TEST_OPEN_CLAIM
    require(
        not claim_path.exists(),
        "single_test_open_already_claimed",
        "a prior test opening was claimed; refreezing is forbidden",
        {"claim_path": str(claim_path)},
    )
    if frozen_path.is_file():
        existing = load_json(frozen_path, label="existing frozen operating point")
        require(
            existing.get("test_opened") is not True,
            "test_already_opened",
            "test has already been opened; refreezing is forbidden",
        )

    if not gate_audit["passed"]:
        closed = {
            "schema": "rankbounds-folded-mips-frozen-operating-point-v1",
            "frozen": False,
            "test_authorized": False,
            "test_opened": False,
            "reason": "validation_gate_failed",
            "validation_gate_path": gate_path.relative_to(work).as_posix(),
            "validation_gate_sha256": gate_hash,
            "validation_gate_audit": gate_audit,
            "evaluated_utc": utc_now(),
        }
        safe_write_json(frozen_path, closed, work)
        raise OperationalFailure(
            "validation_gate_failed",
            "validation operating point did not pass every predeclared condition",
            gate_audit,
        )

    frozen: dict[str, Any] = {
        "schema": "rankbounds-folded-mips-frozen-operating-point-v1",
        "schema_version": 1,
        "frozen": True,
        "frozen_utc": utc_now(),
        "single_open_contract": True,
        "test_authorized": bool(authorize_test),
        "test_opened": False,
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "code_tree_hash": code_tree["sha256"],
        "code_tree_file_count": code_tree["file_count"],
        "model_sha256": MODEL_SHA256,
        "trace_hashes": {
            "split_manifest_sha256": TRACE_SPLIT_SHA256,
            "capture_set_sha256": TRACE_CAPTURE_SHA256,
        },
        "selected_candidate_source": selection["selected_candidate_source"],
        "selected_factorisation": selection["selected_factorisation"],
        "selected_rank": selection["selected_rank"],
        "selected_factor_intersections": selection["selected_factor_intersections"],
        "selected_residual_bounds": selection["selected_residual_bounds"],
        "selected_metric_dictionary": selection["selected_metric_dictionary"],
        "selected_search_method": selection["selected_search_method"],
        "selected_D_cascade": selection["selected_D_cascade"],
        "validation_table_hashes": validation_table_hashes,
        "validation_gate_path": gate_path.relative_to(work).as_posix(),
        "validation_gate_sha256": gate_hash,
        "validation_gate_outcome": gate_audit,
        "selection_path": selection_resolved.relative_to(work).as_posix(),
        "selection_sha256": selection_hash,
        "environment_hashes": environment_hashes,
        "input_verification_digest": input_verification_binding_sha256(
            input_verification
        ),
        "test_access_policy": (
            "no test payload resolution or loading unless frozen=true, "
            "test_authorized=true, test_opened=false, and every binding revalidates"
        ),
        "reason": (
            "validation_gate_passed_test_authorized"
            if authorize_test
            else "validation_gate_passed_awaiting_explicit_test_authorization"
        ),
    }
    frozen["freeze_binding_sha256"] = freeze_binding_sha256(frozen)
    safe_write_json(frozen_path, frozen, work)
    frozen_file_sha = sha256_file(frozen_path)

    implementation_freeze = {
        "schema": f"{SCHEMA}-implementation-freeze",
        "status": "frozen",
        "created_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "code_tree": code_tree,
        "frozen_operating_point_path": "config/frozen_operating_point.json",
        "frozen_operating_point_sha256": frozen_file_sha,
        "freeze_binding_sha256": frozen["freeze_binding_sha256"],
        "validation_gate_sha256": gate_hash,
        "validation_table_hashes": validation_table_hashes,
        "environment_hashes": environment_hashes,
        "test_authorized": bool(authorize_test),
        "test_opened": False,
    }
    safe_write_json(
        work / "provenance" / "implementation_freeze.json",
        implementation_freeze,
        work,
    )
    return frozen


def require_test_access_state(frozen: Mapping[str, Any]) -> None:
    require(
        frozen.get("frozen") is True,
        "operating_point_not_frozen",
        "test access requires frozen=true",
    )
    require(
        frozen.get("test_authorized") is True,
        "test_not_authorized",
        "test access requires explicit authorization",
    )
    require(
        frozen.get("test_opened") is False,
        "test_already_opened",
        "test may be opened only once",
    )


def verify_frozen_bindings(repo_root: Path, work_dir: Path) -> dict[str, Any]:
    repo, work = validate_paths(repo_root, work_dir)
    frozen_path = work / "config" / "frozen_operating_point.json"
    frozen = load_json(frozen_path, label="frozen operating point")
    require_test_access_state(frozen)
    require(
        frozen.get("source_branch") == SOURCE_BRANCH
        and frozen.get("source_commit") == SOURCE_COMMIT,
        "frozen_source_binding_mismatch",
        "frozen source binding differs",
    )
    require(
        frozen.get("model_sha256") == MODEL_SHA256,
        "frozen_model_binding_mismatch",
        "frozen model binding differs",
    )
    require(
        frozen.get("trace_hashes")
        == {
            "split_manifest_sha256": TRACE_SPLIT_SHA256,
            "capture_set_sha256": TRACE_CAPTURE_SHA256,
        },
        "frozen_trace_binding_mismatch",
        "frozen trace binding differs",
    )
    expected_binding = freeze_binding_sha256(frozen)
    require(
        frozen.get("freeze_binding_sha256") == expected_binding,
        "freeze_binding_hash_mismatch",
        "frozen operating point fields were modified",
    )

    input_verification = verify_input_bindings(repo, work, full_model_hash=False)
    require(
        frozen.get("input_verification_digest")
        == input_verification_binding_sha256(input_verification),
        "input_binding_changed_after_freeze",
        "source, model, split, or before-manifest input binding differs",
    )
    current_code_tree = compute_code_tree(work)
    require(
        frozen.get("code_tree_hash") == current_code_tree["sha256"],
        "code_tree_changed_after_freeze",
        "code tree differs from the frozen implementation",
        {
            "frozen": frozen.get("code_tree_hash"),
            "current": current_code_tree["sha256"],
        },
    )
    current_environment = compute_environment_hashes(work)
    require(
        frozen.get("environment_hashes") == current_environment,
        "environment_changed_after_freeze",
        "environment binding differs from the frozen operating point",
    )
    gate_path = resolve_under(work, frozen["validation_gate_path"])
    require(
        sha256_file(gate_path) == frozen.get("validation_gate_sha256"),
        "validation_gate_changed_after_freeze",
        "validation gate file differs from its frozen hash",
    )
    gate_audit = evaluate_validation_gate(load_json(gate_path, label="validation gate"))
    require(gate_audit["passed"], "validation_gate_no_longer_passes", "validation gate no longer passes")
    current_tables = {}
    for relative, expected_sha in frozen.get("validation_table_hashes", {}).items():
        path = resolve_under(work, relative)
        observed = sha256_file(path)
        require(
            observed == expected_sha,
            "validation_table_changed_after_freeze",
            "validation table differs from its frozen hash",
            {"path": relative, "expected": expected_sha, "observed": observed},
        )
        current_tables[relative] = observed
    selection_path = resolve_under(work, frozen["selection_path"])
    require(
        sha256_file(selection_path) == frozen.get("selection_sha256"),
        "validation_selection_changed_after_freeze",
        "validation selection file differs from its frozen hash",
    )

    implementation_freeze_path = work / "provenance" / "implementation_freeze.json"
    implementation_freeze = load_json(
        implementation_freeze_path, label="implementation freeze"
    )
    require(
        implementation_freeze.get("frozen_operating_point_sha256")
        == sha256_file(frozen_path),
        "frozen_file_hash_mismatch",
        "frozen operating point no longer matches implementation freeze",
    )
    require(
        implementation_freeze.get("freeze_binding_sha256") == expected_binding,
        "implementation_freeze_binding_mismatch",
        "implementation freeze binding differs",
    )

    isolation_path = work / "provenance" / "isolation_comparison.json"
    isolation = load_json(isolation_path, label="isolation comparison")
    current_isolation = compare_isolation_manifests(work)
    require(
        isolation.get("passed") is True
        and isolation.get("status") == "pass"
        and current_isolation.get("passed") is True,
        "isolation_not_verified",
        "test access requires a passing before/after isolation comparison",
    )
    return {
        "status": "pass",
        "frozen": frozen,
        "code_tree": current_code_tree,
        "validation_table_hashes": current_tables,
        "environment_hashes": current_environment,
        "gate_audit": gate_audit,
        "isolation_comparison_sha256": sha256_file(isolation_path),
    }


def claim_single_test_open(
    work_dir: Path,
    *,
    runner_relative: str,
    runner_sha256: str,
) -> Path:
    work = work_dir.resolve(strict=True)
    claim_path = work / SINGLE_TEST_OPEN_CLAIM
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    claim = {
        "schema": f"{SCHEMA}-single-test-open-claim",
        "claimed_utc": utc_now(),
        "runner": runner_relative,
        "runner_sha256": runner_sha256,
        "process_id": os.getpid(),
        "single_open_consumed": True,
    }
    encoded = canonical_json(claim).encode("utf-8")
    try:
        descriptor = os.open(
            claim_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
        )
    except FileExistsError as exc:
        raise OperationalFailure(
            "single_test_open_already_claimed",
            "the one-time test opening has already been claimed",
            {"claim_path": str(claim_path)},
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        # The exclusive path is intentionally retained on failure: once the
        # opening is claimed, ambiguity consumes the one allowed opening.
        raise
    return claim_path


def run_frozen_test(
    repo_root: Path,
    work_dir: Path,
    *,
    runner: Path,
) -> dict[str, Any]:
    repo, work = validate_paths(repo_root, work_dir)
    runner_path = runner.resolve(strict=True)
    require(
        runner_path.is_file() and is_relative_to(runner_path, work),
        "test_runner_outside_work_dir",
        "test runner must be a file beneath WORK_DIR",
        {"runner": str(runner_path)},
    )
    require(
        runner_path.suffix.lower() == ".py",
        "invalid_test_runner",
        "test runner must be a Python file",
    )
    verification = verify_frozen_bindings(repo, work)
    frozen_path = work / "config" / "frozen_operating_point.json"
    frozen = dict(verification["frozen"])

    runner_sha = sha256_file(runner_path)
    code_tree_files = {
        row["relative_path"]: row["sha256"] for row in verification["code_tree"]["files"]
    }
    runner_relative = runner_path.relative_to(work).as_posix()
    require(
        code_tree_files.get(runner_relative) == runner_sha,
        "runner_not_in_frozen_code_tree",
        "test runner was not part of the frozen code tree",
        {"runner": runner_relative},
    )
    claim_path = claim_single_test_open(
        work,
        runner_relative=runner_relative,
        runner_sha256=runner_sha,
    )

    access_token = secrets.token_hex(32)
    opened_utc = utc_now()
    frozen.update(
        {
            "test_opened": True,
            "test_opened_utc": opened_utc,
            "test_access_token_sha256": sha256_bytes(access_token.encode("ascii")),
            "test_runner_path": runner_relative,
            "test_runner_sha256": runner_sha,
            "test_run_completed": False,
        }
    )
    # Mark opened before invoking the runner.  A crash can never permit a
    # second opening.
    safe_write_json(frozen_path, frozen, work)

    environment = os.environ.copy()
    environment.update(
        {
            "RANKBOUNDS_TEST_ACCESS_AUTHORIZED": "1",
            "RANKBOUNDS_TEST_ACCESS_TOKEN": access_token,
            "RANKBOUNDS_FROZEN_OPERATING_POINT": str(frozen_path),
            "RANKBOUNDS_TRACE_SOURCE_DIR": str((repo / TRACE_RELATIVE).resolve(strict=True)),
            "RANKBOUNDS_TEST_SPLIT_MANIFEST": str(
                (repo / TRACE_RELATIVE / "corpus" / "split_manifest.json").resolve(strict=True)
            ),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
        }
    )
    completed = subprocess.run(
        [sys.executable, "-B", str(runner_path)],
        cwd=work,
        env=environment,
        check=False,
    )
    completed_utc = utc_now()
    current = load_json(frozen_path, label="opened frozen operating point")
    current.update(
        {
            "test_run_completed": True,
            "test_run_completed_utc": completed_utc,
            "test_run_exit_code": completed.returncode,
        }
    )
    safe_write_json(frozen_path, current, work)
    record = {
        "schema": f"{SCHEMA}-single-test-access-record",
        "status": "pass" if completed.returncode == 0 else "runner_failed_after_open",
        "opened_utc": opened_utc,
        "completed_utc": completed_utc,
        "runner": runner_relative,
        "runner_sha256": runner_sha,
        "test_access_token_sha256": sha256_bytes(access_token.encode("ascii")),
        "exit_code": completed.returncode,
        "single_open_consumed": True,
        "single_open_claim_path": claim_path.relative_to(work).as_posix(),
        "single_open_claim_sha256": sha256_file(claim_path),
        "test_payload_loader": "external_frozen_runner_only",
    }
    safe_write_json(work / "provenance" / "test_access_record.json", record, work)
    require(
        completed.returncode == 0,
        "frozen_test_runner_failed",
        "frozen test runner returned nonzero after consuming the one-time opening",
        record,
    )
    return record


def resume_state(repo_root: Path, work_dir: Path) -> dict[str, Any]:
    repo, work = validate_paths(repo_root, work_dir)
    input_verification = verify_input_bindings(repo, work, full_model_hash=False)
    runs = []
    runs_root = work / "runs"
    if runs_root.is_dir():
        for run_dir in sorted(path for path in runs_root.iterdir() if path.is_dir()):
            summary_path = run_dir / "summary.json"
            status_path = run_dir / "STATUS.md"
            checkpoint_dir = run_dir / "checkpoints"
            runs.append(
                {
                    "run_id": run_dir.name,
                    "summary_present": summary_path.is_file(),
                    "summary_sha256": sha256_file(summary_path) if summary_path.is_file() else None,
                    "status_present": status_path.is_file(),
                    "checkpoint_files": sorted(
                        path.relative_to(work).as_posix()
                        for path in checkpoint_dir.rglob("*")
                        if path.is_file()
                    )
                    if checkpoint_dir.is_dir()
                    else [],
                }
            )
    frozen_path = work / "config" / "frozen_operating_point.json"
    frozen = load_json(frozen_path, label="frozen operating point")
    if frozen.get("test_opened") is True:
        test_state = "opened_single_open_consumed"
    elif frozen.get("frozen") is True and frozen.get("test_authorized") is True:
        test_state = "frozen_and_authorized_but_resume_does_not_open_test"
    elif frozen.get("frozen") is True:
        test_state = "frozen_awaiting_explicit_authorization"
    else:
        test_state = "closed_not_frozen"
    return {
        "schema": f"{SCHEMA}-resume-state",
        "status": "pass",
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "input_verification_digest": sha256_bytes(
            canonical_json(input_verification, pretty=False).encode("utf-8")
        ),
        "code_tree": compute_code_tree(work),
        "runs": runs,
        "test_state": test_state,
        "test_payload_files_read": 0,
        "resume_policy": (
            "resume from WORK_DIR checkpoints only; never infer missing results; "
            "never open test through resume"
        ),
    }


def command_verify_inputs(args: argparse.Namespace) -> dict[str, Any]:
    repo, work = validate_paths(args.repo_root, args.work_dir)
    result = verify_input_bindings(
        repo,
        work,
        full_model_hash=args.full_model_hash,
    )
    if not args.no_write:
        safe_write_json(work / "provenance" / "input_verification.json", result, work)
    return result


def command_verify_isolation(args: argparse.Namespace) -> dict[str, Any]:
    _, work = validate_paths(args.repo_root, args.work_dir)
    result = compare_isolation_manifests(work)
    if not args.no_write:
        safe_write_json(work / "provenance" / "isolation_comparison.json", result, work)
    if not result["passed"]:
        if not args.no_write:
            invalidate_test_access(
                work,
                reason="isolation_comparison_failed",
                details={
                    "failed_comparisons": [
                        row["label"] for row in result["comparisons"] if not row["passed"]
                    ]
                },
            )
        raise OperationalFailure(
            "isolation_comparison_failed",
            "one or more outside-WORK_DIR trees changed",
            result,
        )
    return result


def command_freeze(args: argparse.Namespace) -> dict[str, Any]:
    return freeze_operating_point(
        args.repo_root,
        args.work_dir,
        validation_gate_path=args.validation_gate,
        selection_path=args.selection,
        authorize_test=args.authorize_test,
    )


def command_run_frozen_test(args: argparse.Namespace) -> dict[str, Any]:
    return run_frozen_test(args.repo_root, args.work_dir, runner=args.runner)


def command_resume(args: argparse.Namespace) -> dict[str, Any]:
    _, work = validate_paths(args.repo_root, args.work_dir)
    result = resume_state(args.repo_root, work)
    if not args.no_write:
        safe_write_json(work / "provenance" / "resume_state.json", result, work)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def common(name: str) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(name)
        sub.add_argument("--repo-root", required=True, type=Path)
        sub.add_argument("--work-dir", required=True, type=Path)
        return sub

    verify_inputs_parser = common("verify-inputs")
    verify_inputs_parser.add_argument("--full-model-hash", action="store_true")
    verify_inputs_parser.add_argument("--no-write", action="store_true")
    verify_inputs_parser.set_defaults(handler=command_verify_inputs)

    isolation_parser = common("verify-isolation")
    isolation_parser.add_argument("--no-write", action="store_true")
    isolation_parser.set_defaults(handler=command_verify_isolation)

    freeze_parser = common("freeze")
    freeze_parser.add_argument("--validation-gate", required=True, type=Path)
    freeze_parser.add_argument("--selection", required=True, type=Path)
    freeze_parser.add_argument("--authorize-test", action="store_true")
    freeze_parser.set_defaults(handler=command_freeze)

    test_parser = common("run-frozen-test")
    test_parser.add_argument("--runner", required=True, type=Path)
    test_parser.set_defaults(handler=command_run_frozen_test)

    resume_parser = common("resume")
    resume_parser.add_argument("--no-write", action="store_true")
    resume_parser.set_defaults(handler=command_resume)
    return parser


def concise_result(command: str, result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "command": command,
        "status": result.get("status"),
        "test_opened": (
            result.get("test_opened")
            if "test_opened" in result
            else result.get("frozen", {}).get("test_opened")
            if isinstance(result.get("frozen"), dict)
            else None
        ),
        "source_commit": result.get("source_commit", SOURCE_COMMIT),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
        print(canonical_json(concise_result(args.command, result), pretty=False))
        return 0
    except OperationalFailure as exc:
        if args.command in {
            "verify-inputs",
            "freeze",
            "verify-isolation",
            "run-frozen-test",
        }:
            try:
                _, work = validate_paths(args.repo_root, args.work_dir)
                no_write = bool(getattr(args, "no_write", False))
                if not no_write:
                    invalidate_test_access(
                        work,
                        reason=exc.code,
                        details=exc.details,
                    )
            except BaseException:
                pass
        print(
            canonical_json(
                {
                    "command": args.command,
                    "status": "blocked",
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                    "test_access": "closed_or_single_open_consumed",
                },
                pretty=False,
            ),
            file=sys.stderr,
        )
        return 2
    except BaseException:
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

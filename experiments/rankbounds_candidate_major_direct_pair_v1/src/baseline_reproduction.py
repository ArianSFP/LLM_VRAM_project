"""Fail-closed authentication of the candidate-major source baseline.

This is deliberately an authenticated reproduction, not an independent
numerical rerun.  It reads a fixed allow-list of aggregate source results and
exactly two trace metadata files.  It never imports source-experiment code and
never opens a test trace directory, manifest, tensor, target, or logit file.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence


SCHEMA = "rankbounds-candidate-major-baseline-v1"
SOURCE_BRANCH = "agent/rankbounds-survivor-signed-certificate-v1"
SOURCE_COMMIT = "013917e61d733e1a2dbfd2603b1314a10a47d8a0"
PARENT_SOURCE_BRANCH = "agent/rankbounds-folded-mips-certificate-v1"
PARENT_SOURCE_COMMIT = "ab7572fab6a0e2864c6234dc9199d0aa60c163e8"
PRODUCER_COMMIT = "81d8e59a7e20aac008e078aa88a5a02490adb0a1"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SPLIT_SHA256 = "2a07fc44998ee2ccf967512374aef98d424c822cdc573089c713f681b0e39f9f"
TRACE_CAPTURE_SHA256 = "f154c1ff0f640d6e57559cb1445bd75b7b386d1ccfc24b562b97dac9be2400d0"

SOURCE_RELATIVE = Path("experiments/rankbounds_survivor_signed_certificate_v1")
PARENT_SOURCE_RELATIVE = Path("experiments/rankbounds_folded_mips_certificate_v1")
TRACE_RELATIVE = Path("experiments/rankbounds_token_certification_v1")
WORK_NAME = "rankbounds_candidate_major_direct_pair_v1"


@dataclass(frozen=True)
class InputSpec:
    root: str
    relative: str
    sha256: str
    access_class: str
    kind: str
    schema: str | None = None


INPUTS: dict[str, InputSpec] = {
    "survivor_baseline": InputSpec(
        "source",
        "artifacts/baseline_reproduction.json",
        "14f43b2bbf5831406b6479776e1630658dd7582ead6eaadcb07b7a8f52b5f182",
        "committed_source_aggregate_result",
        "json",
        "rankbounds-survivor-signed-baseline-v1",
    ),
    "survivor_baseline_provenance": InputSpec(
        "source",
        "runs/baseline_reproduction/provenance.json",
        "249195b1ce11aee2bfd536e9b9cb30845ac0dcd9fc9ed27b64d59a35eedcfc31",
        "committed_source_provenance",
        "json",
    ),
    "survivor_baseline_config": InputSpec(
        "source",
        "runs/baseline_reproduction/resolved_config.json",
        "a3a07ef0f41127f0c0c81fd93d6cfb14a160f4221917d35c027a48ed3f771deb",
        "committed_source_provenance",
        "json",
    ),
    "survivor_evidence_correction": InputSpec(
        "source",
        "EVIDENCE_CORRECTION.md",
        "d20f2066a929c2dbff92abe4b30e90c973216e7c16d1cd3691270e97d2580dab",
        "committed_source_interpretation",
        "text",
    ),
    "survivor_model_verification": InputSpec(
        "source",
        "provenance/model_verification.json",
        "b31b8d75e8bd149952db709ceda7a18b94c3a5f81a0d8af85339ad5d85c5abeb",
        "authenticated_model_metadata",
        "json",
        "rankbounds-survivor-model-verification-v1",
    ),
    "folded_baseline": InputSpec(
        "parent",
        "artifacts/baseline_reproduction.json",
        "f0dadddf71a71fd19ab2a5928b1c4b44514c1d612cc8bdc76e3d8de6484c766d",
        "prior_train_validation_result",
        "json",
        "rankbounds-folded-mips-baseline-v1",
    ),
    "direct_pair_summary": InputSpec(
        "parent",
        "runs/genuine_direct_pair_bounds/summary.json",
        "96a8ebf18c104e577f996280f443879272cddbcfc32e10ff5484306bd7c07627",
        "prior_train_validation_result",
        "json",
        "rankbounds-genuine-direct-pair-bounds-v1",
    ),
    "direct_pair_table": InputSpec(
        "parent",
        "runs/genuine_direct_pair_bounds/tables/bound_family_selection.csv",
        "c0a277816cb8f5055d411bb5d3c47c8fe10f230121ed1e7ec42a6a6d41183aa6",
        "prior_train_validation_result",
        "csv",
    ),
    "factor_summary": InputSpec(
        "parent",
        "runs/genuine_factor_validation/summary.json",
        "7145a0fb08405e87177eff637598f7049b85cc77cf9d949acf61e211ea0ec266",
        "prior_train_validation_result",
        "json",
        "rankbounds-genuine-factor-validation-v1",
    ),
    "final_soundness": InputSpec(
        "parent",
        "runs/final_report/tables/soundness_audit.csv",
        "332fd22ccd876c1b32a14f1440686476a3f81533801f7235f51742a0ece0eef7",
        "prior_train_validation_soundness_audit",
        "csv",
    ),
    "trace_split": InputSpec(
        "trace",
        "corpus/split_manifest.json",
        TRACE_SPLIT_SHA256,
        "aggregate_trace_metadata_only",
        "json",
        "rankbounds-token-certification-corpus-v1",
    ),
    "capture_set": InputSpec(
        "trace",
        "traces/pilot_128_q8_contract_20260730/capture_set.json",
        TRACE_CAPTURE_SHA256,
        "aggregate_trace_metadata_only",
        "json",
        "rankbounds-token-certification-capture-set-v1",
    ),
}

TRACE_ALLOWLIST = {
    "corpus/split_manifest.json",
    "traces/pilot_128_q8_contract_20260730/capture_set.json",
}

REQUIRED_SOUNDNESS_COLUMNS = {
    "run_id",
    "split",
    "sequence",
    "full_vocabulary_status",
    "containment_status",
    "containment_failure",
    "false_certificate",
    "containment_failures",
    "false_certificates",
}


class BaselineFailure(RuntimeError):
    """A hash, schema, evidence, split, or test-access failure."""

    def __init__(self, code: str, message: str, details: Any | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details


def require(condition: bool, code: str, message: str, details: Any = None) -> None:
    if not condition:
        raise BaselineFailure(code, message, details)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any, *, pretty: bool = True) -> str:
    return json.dumps(
        value,
        indent=2 if pretty else None,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=None if pretty else (",", ":"),
    ) + ("\n" if pretty else "")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(4 << 20):
            digest.update(block)
    return digest.hexdigest()


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_under(root: Path, relative: str) -> Path:
    relative_path = Path(relative)
    require(not relative_path.is_absolute(), "absolute_input_path", "input path must be relative")
    resolved_root = root.resolve(strict=True)
    resolved = (resolved_root / relative_path).resolve(strict=True)
    require(
        is_relative_to(resolved, resolved_root),
        "input_path_escape",
        "input path escapes its declared root",
        {"root": str(resolved_root), "path": str(resolved)},
    )
    require(resolved.is_file(), "input_not_file", "input is not a regular file", {"path": str(resolved)})
    return resolved


class AccessLedger:
    """Records every evidence read and rejects non-allow-listed trace access."""

    def __init__(self, trace_root: Path):
        self.trace_root = trace_root.resolve(strict=True)
        self.records: list[dict[str, Any]] = []
        self.test_payload_files_read = 0

    def read(self, *, name: str, path: Path, spec: InputSpec | None) -> bytes:
        resolved = path.resolve(strict=True)
        if is_relative_to(resolved, self.trace_root):
            relative = resolved.relative_to(self.trace_root).as_posix()
            require(
                relative in TRACE_ALLOWLIST,
                "trace_access_not_allowlisted",
                "refusing to open a non-allow-listed trace path",
                {"path": relative},
            )
        payload = resolved.read_bytes()
        observed = sha256_bytes(payload)
        if spec is not None:
            require(
                observed == spec.sha256,
                "input_hash_mismatch",
                f"SHA-256 mismatch for {name}",
                {"expected": spec.sha256, "observed": observed, "path": str(resolved)},
            )
            access_class = spec.access_class
        else:
            access_class = "work_dir_test_access_control"
        self.records.append(
            {
                "name": name,
                "path": str(resolved),
                "bytes": len(payload),
                "sha256": observed,
                "access_class": access_class,
                "test_payload": False,
            }
        )
        return payload


def parse_json_bytes(payload: bytes, *, name: str) -> Any:
    try:
        return json.loads(payload.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BaselineFailure("invalid_json", f"{name} is not valid UTF-8 JSON", str(exc)) from exc


def parse_csv_bytes(payload: bytes, *, name: str) -> list[dict[str, str]]:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BaselineFailure("invalid_csv_encoding", f"{name} is not UTF-8", str(exc)) from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    require(reader.fieldnames is not None, "csv_header_missing", f"{name} has no header")
    rows = list(reader)
    require(rows, "csv_rows_missing", f"{name} has no rows")
    return rows


def parse_bool(value: Any, *, field: str) -> bool:
    if value is True or value == "True":
        return True
    if value is False or value == "False":
        return False
    raise BaselineFailure("invalid_boolean", f"{field} is not an exact Boolean", {"value": value})


def parse_int(value: Any, *, field: str) -> int:
    require(not isinstance(value, bool), "invalid_integer", f"{field} is Boolean")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise BaselineFailure("invalid_integer", f"{field} is not an integer", {"value": value}) from exc
    require(str(parsed) == str(value) or isinstance(value, int), "lossy_integer", f"{field} is not canonical")
    return parsed


def parse_float(value: Any, *, field: str) -> float:
    require(not isinstance(value, bool), "invalid_float", f"{field} is Boolean")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise BaselineFailure("invalid_float", f"{field} is not numeric", {"value": value}) from exc
    require(math.isfinite(parsed), "nonfinite_float", f"{field} is non-finite")
    return parsed


def require_schema(payload: Mapping[str, Any], schema: str, *, name: str) -> None:
    require(payload.get("schema") == schema, "schema_mismatch", f"{name} schema differs")


def git(repo: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *arguments],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and result.returncode != 0:
        raise BaselineFailure(
            "git_command_failed",
            "read-only Git authentication failed",
            {"arguments": arguments, "stderr": result.stderr.strip()},
        )
    return result


def authenticate_git(repo: Path) -> dict[str, Any]:
    source = git(repo, "rev-parse", SOURCE_BRANCH).stdout.strip()
    parent = git(repo, "rev-parse", PARENT_SOURCE_BRANCH).stdout.strip()
    require(source == SOURCE_COMMIT, "source_commit_mismatch", "source branch moved")
    require(parent == PARENT_SOURCE_COMMIT, "parent_commit_mismatch", "parent branch moved")
    ancestry = git(repo, "merge-base", "--is-ancestor", PARENT_SOURCE_COMMIT, SOURCE_COMMIT, check=False)
    require(ancestry.returncode == 0, "source_ancestry_mismatch", "parent is not an ancestor of source")
    clean = git(
        repo,
        "diff",
        "--quiet",
        SOURCE_COMMIT,
        "--",
        SOURCE_RELATIVE.as_posix(),
        PARENT_SOURCE_RELATIVE.as_posix(),
        check=False,
    )
    require(clean.returncode == 0, "tracked_source_modified", "source evidence trees have tracked changes")
    return {
        "source_branch": SOURCE_BRANCH,
        "source_commit": source,
        "source_tree": git(repo, "rev-parse", f"{SOURCE_COMMIT}:{SOURCE_RELATIVE.as_posix()}").stdout.strip(),
        "parent_source_branch": PARENT_SOURCE_BRANCH,
        "parent_source_commit": parent,
        "parent_is_ancestor": True,
        "relevant_tracked_trees_clean": True,
    }


def load_inputs(
    roots: Mapping[str, Path],
    ledger: AccessLedger,
) -> tuple[dict[str, Any], dict[str, Any]]:
    data: dict[str, Any] = {}
    provenance: dict[str, Any] = {}
    for name, spec in INPUTS.items():
        path = resolve_under(roots[spec.root], spec.relative)
        raw = ledger.read(name=name, path=path, spec=spec)
        if spec.kind == "json":
            parsed = parse_json_bytes(raw, name=name)
            require(isinstance(parsed, dict), "json_object_required", f"{name} must be an object")
            if spec.schema is not None:
                require_schema(parsed, spec.schema, name=name)
            data[name] = parsed
        elif spec.kind == "csv":
            data[name] = parse_csv_bytes(raw, name=name)
        elif spec.kind == "text":
            data[name] = raw.decode("utf-8-sig")
        else:
            raise AssertionError(spec.kind)
        provenance[name] = dict(ledger.records[-1])
        provenance[name].update(
            {
                "root": spec.root,
                "relative_path": spec.relative,
                "expected_sha256": spec.sha256,
                "schema": spec.schema,
            }
        )
    return data, provenance


def validate_test_access_config(payload: Mapping[str, Any]) -> dict[str, Any]:
    require_schema(payload, "rankbounds-candidate-major-test-access-v1", name="test access config")
    allowed = payload.get("allowed_trace_metadata")
    require(isinstance(allowed, list), "test_allowlist_missing", "test access allow-list is missing")
    require(set(allowed) == TRACE_ALLOWLIST, "test_allowlist_mismatch", "trace metadata allow-list differs")
    observed = {
        "test_authorized": parse_bool(payload.get("test_authorized"), field="test_authorized"),
        "test_opened": parse_bool(payload.get("test_opened"), field="test_opened"),
        "test_payload_files_read": parse_int(
            payload.get("test_payload_files_read"), field="test_payload_files_read"
        ),
    }
    require(observed["test_authorized"] is False, "test_authorized", "test is authorized")
    require(observed["test_opened"] is False, "test_opened", "test has been opened")
    require(observed["test_payload_files_read"] == 0, "test_payload_read", "test payload read count is nonzero")
    return observed


def select_unique(
    rows: Sequence[Mapping[str, str]],
    predicates: Mapping[str, str],
    *,
    label: str,
) -> Mapping[str, str]:
    matches = [row for row in rows if all(row.get(key) == value for key, value in predicates.items())]
    require(
        len(matches) == 1,
        "row_selector_not_unique",
        f"{label} selector returned {len(matches)} rows",
        {"predicates": dict(predicates), "match_count": len(matches)},
    )
    return matches[0]


def audit_soundness(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    require(len(rows) == 673, "soundness_row_count_mismatch", "soundness table must have 673 rows")
    headers = set(rows[0]) if rows else set()
    missing = sorted(REQUIRED_SOUNDNESS_COLUMNS - headers)
    require(not missing, "soundness_columns_missing", "soundness table lacks required columns", missing)

    explicit_containment = [
        row for row in rows if row["containment_failure"] in {"True", "False"}
    ]
    explicit_false = [row for row in rows if row["false_certificate"] in {"True", "False"}]
    require(
        len(explicit_containment) == 672,
        "explicit_containment_rows_mismatch",
        "expected 672 explicit containment rows",
    )
    require(
        len(explicit_false) == 672,
        "explicit_false_rows_mismatch",
        "expected 672 explicit false-certificate rows",
    )
    containment_failures = sum(parse_bool(row["containment_failure"], field="containment_failure") for row in explicit_containment)
    false_certificates = sum(parse_bool(row["false_certificate"], field="false_certificate") for row in explicit_false)

    aggregate_rows = [
        row
        for row in rows
        if row["containment_failures"] not in {"", "not_reported"}
        or row["false_certificates"] not in {"", "not_reported"}
    ]
    require(
        len(aggregate_rows) == 1,
        "soundness_aggregate_not_unique",
        "expected exactly one aggregate soundness row",
        {"match_count": len(aggregate_rows)},
    )
    aggregate = aggregate_rows[0]
    aggregate_containment = parse_int(
        aggregate["containment_failures"], field="aggregate.containment_failures"
    )
    aggregate_false = parse_int(
        aggregate["false_certificates"], field="aggregate.false_certificates"
    )
    require(
        aggregate.get("run_id") == "genuine_direct_pair_bounds"
        and aggregate.get("split") == "validation"
        and aggregate.get("sequence") == "all_4_sequences"
        and aggregate.get("full_vocabulary_status") == "complete"
        and aggregate.get("containment_status") == "contained",
        "soundness_aggregate_identity_mismatch",
        "aggregate soundness row identity differs",
    )
    require(
        containment_failures == 0
        and false_certificates == 0
        and aggregate_containment == 0
        and aggregate_false == 0,
        "soundness_failure",
        "soundness audit contains a failure or false certificate",
    )
    return {
        "audited_rows": len(rows),
        "explicit_containment_rows": len(explicit_containment),
        "containment_failures": containment_failures,
        "explicit_false_certificate_rows": len(explicit_false),
        "false_certificates": false_certificates,
        "aggregate_rows": len(aggregate_rows),
        "aggregate_containment_failures": aggregate_containment,
        "aggregate_false_certificates": aggregate_false,
    }


def fact(
    metric: str,
    expected: Any,
    observed: Any,
    evidence: Sequence[str],
    evidence_grade: str,
    interpretation: str,
) -> dict[str, Any]:
    require(
        observed == expected,
        "baseline_fact_mismatch",
        f"baseline fact differs: {metric}",
        {"expected": expected, "observed": observed},
    )
    return {
        "metric": metric,
        "expected": expected,
        "observed": observed,
        "status": "pass",
        "evidence": list(evidence),
        "evidence_grade": evidence_grade,
        "interpretation": interpretation,
    }


def authenticate_cross_links(data: Mapping[str, Any], roots: Mapping[str, Path]) -> None:
    survivor = data["survivor_baseline"]
    require(
        survivor.get("status") == "pass"
        and survivor.get("facts_passed") == 11
        and survivor.get("facts_failed") == 0,
        "source_baseline_status_mismatch",
        "committed source baseline status differs",
    )
    require(
        survivor.get("source_commit") == PARENT_SOURCE_COMMIT
        and survivor.get("producer_commit_recorded_in_source_rows") == PRODUCER_COMMIT,
        "source_baseline_commit_chain_mismatch",
        "source baseline commit chain differs",
    )
    require(
        survivor.get("model_sha256") == MODEL_SHA256
        and survivor.get("trace_sha256") == TRACE_CAPTURE_SHA256,
        "source_baseline_data_binding_mismatch",
        "source baseline model or trace binding differs",
    )

    model = data["survivor_model_verification"]
    require(
        model.get("status") == "verified"
        and model.get("sha256_expected") == MODEL_SHA256
        and model.get("sha256_observed") == MODEL_SHA256
        and model.get("sha256_verified") is True
        and model.get("geometry_verified") is True,
        "model_verification_mismatch",
        "source model verification is incomplete",
    )

    folded = data["folded_baseline"]
    require(
        folded.get("status") == "pass"
        and folded.get("source_commit") == PRODUCER_COMMIT
        and folded.get("model_sha256") == MODEL_SHA256
        and folded.get("trace_capture_set_sha256") == TRACE_CAPTURE_SHA256
        and folded.get("test_opened") is False
        and folded.get("test_payload_files_read") == 0,
        "folded_baseline_binding_mismatch",
        "folded baseline chain differs",
    )

    correction = data["survivor_evidence_correction"]
    require(
        "ORACLE_RECLASSIFICATION_REQUIRED" in correction
        and "GRADE_B_activation_contracted_oracle" in correction
        and "not deployable Grade-B2 token certificates" in correction,
        "evidence_correction_contract_missing",
        "source evidence correction does not contain the required reclassification",
    )

    source_provenance = data["survivor_baseline_provenance"]
    source_config = data["survivor_baseline_config"]
    mapping = {
        "source_baseline": "folded_baseline",
        "direct_pair_summary": "direct_pair_summary",
        "direct_pair_table": "direct_pair_table",
        "factor_summary": "factor_summary",
        "final_soundness": "final_soundness",
        "trace_split": "trace_split",
        "capture_set": "capture_set",
    }
    for old_name, current_name in mapping.items():
        expected = INPUTS[current_name]
        record = source_provenance.get(old_name)
        require(isinstance(record, dict), "source_provenance_record_missing", f"missing {old_name}")
        require(record.get("sha256") == expected.sha256, "source_provenance_hash_mismatch", old_name)
        pinned = source_config.get("pinned_inputs", {}).get(old_name)
        require(
            isinstance(pinned, list) and len(pinned) == 3 and pinned[2] == expected.sha256,
            "source_resolved_config_mismatch",
            old_name,
        )
        recorded_path = Path(str(record.get("path", ""))).resolve(strict=True)
        actual_path = resolve_under(roots[expected.root], expected.relative)
        require(recorded_path == actual_path, "source_provenance_path_mismatch", old_name)

    capture = data["capture_set"]
    require(
        capture.get("run_status") == "complete"
        and capture.get("model_sha256") == MODEL_SHA256
        and capture.get("split_manifest_sha256") == TRACE_SPLIT_SHA256
        and capture.get("sequence_count_target") == 16
        and capture.get("committed_positions_target") == 128
        and capture.get("committed_positions_observed") == 128
        and capture.get("whole_sequence_split_isolation") is True,
        "capture_set_contract_mismatch",
        "capture-set scalar contract differs",
    )


def reproduce(
    repo_root: Path,
    work_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    repo = repo_root.resolve(strict=True)
    work = work_dir.resolve(strict=True)
    require(work.name == WORK_NAME, "unexpected_work_dir", "refusing unexpected WORK_DIR")
    require(work.parents[1] == repo, "work_repo_mismatch", "WORK_DIR is not under repository experiments")
    roots = {
        "source": (repo / SOURCE_RELATIVE).resolve(strict=True),
        "parent": (repo / PARENT_SOURCE_RELATIVE).resolve(strict=True),
        "trace": (repo / TRACE_RELATIVE).resolve(strict=True),
    }
    git_auth = authenticate_git(repo)
    ledger = AccessLedger(roots["trace"])
    data, provenance = load_inputs(roots, ledger)
    authenticate_cross_links(data, roots)

    test_config_path = resolve_under(work, "config/test_access.json")
    test_config_raw = ledger.read(name="candidate_test_access_config", path=test_config_path, spec=None)
    test_config = parse_json_bytes(test_config_raw, name="candidate test access config")
    require(isinstance(test_config, dict), "test_access_not_object", "test access config must be an object")
    test_state = validate_test_access_config(test_config)
    require(ledger.test_payload_files_read == 0, "runtime_test_payload_read", "runtime ledger records test access")

    split = data["trace_split"]
    capture = data["capture_set"]
    split_names = ("train", "validation", "test")
    require(set(split.get("splits", {})) == set(split_names), "split_names_mismatch", "split names differ")
    parts = capture.get("immutable_parts")
    require(isinstance(parts, list) and len(parts) == 16, "capture_parts_mismatch", "capture must have 16 parts")
    all_ids: list[str] = []
    counts: dict[str, Any] = {}
    for name in split_names:
        split_row = split["splits"][name]
        ids = split_row.get("sequence_ids")
        require(isinstance(ids, list), "split_ids_missing", f"{name} sequence IDs missing")
        all_ids.extend(str(value) for value in ids)
        selected = [part for part in parts if part.get("split") == name]
        require(
            {part.get("sequence_id") for part in selected} == set(ids),
            "capture_split_membership_mismatch",
            f"{name} capture membership differs",
        )
        require(
            all(part.get("run_status") == "complete" for part in selected),
            "capture_part_incomplete",
            f"{name} has an incomplete capture part",
        )
        counts[name] = {
            "sequences": parse_int(split_row.get("sequence_count"), field=f"{name}.sequence_count"),
            "positions": sum(
                parse_int(part.get("committed_token_count"), field="committed_token_count")
                for part in selected
            ),
        }
    isolation_contract = split.get("isolation_contract")
    require(isinstance(isolation_contract, dict), "isolation_contract_missing", "split isolation missing")
    isolation = {
        "whole_sequence_split": capture.get("whole_sequence_split_isolation") is True,
        "sequence_ids": len(all_ids),
        "unique_sequence_ids": len(set(all_ids)),
        "cross_split_overlap": len(all_ids) - len(set(all_ids)),
        "split_unit": isolation_contract.get("split_unit"),
        "tokens_may_cross_splits": not bool(
            isolation_contract.get("tokens_from_one_sequence_may_not_cross_splits")
        ),
    }

    headline = data["folded_baseline"].get("summary", {}).get("headline")
    require(isinstance(headline, dict), "folded_headline_missing", "folded baseline headline missing")
    folded_identity = headline.get("folded_identity")
    candidate = headline.get("validation_candidate_agreement")
    direct_d = headline.get("direct_D_K8")
    require(all(isinstance(value, dict) for value in (folded_identity, candidate, direct_d)), "headline_fields_missing", "folded headline fields missing")

    direct_rows = data["direct_pair_table"]
    l2 = select_unique(
        direct_rows,
        {"factorisation": "output_head_randomized", "rank": "4", "bound_family": "direct_pair_l2"},
        label="direct-pair L2",
    )
    width1 = select_unique(
        direct_rows,
        {"factorisation": "output_head_randomized", "rank": "4", "bound_family": "width1_absolute_product"},
        label="width-one",
    )
    for label, row in (("direct-pair L2", l2), ("width-one", width1)):
        require(
            row.get("split") == "validation"
            and row.get("source_commit") == PRODUCER_COMMIT
            and row.get("model_sha") == MODEL_SHA256
            and row.get("full_vocabulary_status") == "complete"
            and row.get("containment_status") == "contained"
            and parse_bool(row.get("test_opened"), field=f"{label}.test_opened") is False,
            "oracle_row_contract_mismatch",
            f"{label} row contract differs",
        )

    oracle = data["factor_summary"].get("best_operating_point")
    require(isinstance(oracle, dict), "factor_oracle_missing", "factor oracle operating point missing")
    require(
        oracle.get("bound_family") == "exact_activation_contracted_residual_abs_oracle"
        and oracle.get("split") == "validation"
        and oracle.get("full_vocabulary_status") == "complete"
        and oracle.get("containment_status") == "contained"
        and parse_bool(oracle.get("test_opened"), field="factor_oracle.test_opened") is False,
        "factor_oracle_contract_mismatch",
        "factor oracle contract differs",
    )
    soundness = audit_soundness(data["final_soundness"])

    facts = [
        fact(
            "corpus_counts",
            {
                "train": {"sequences": 8, "positions": 64},
                "validation": {"sequences": 4, "positions": 32},
                "test": {"sequences": 4, "positions": 32},
            },
            counts,
            ["trace_split", "capture_set"],
            "authenticated_provenance",
            "aggregate metadata; test payload remains unopened",
        ),
        fact(
            "whole_sequence_split_isolation",
            {
                "whole_sequence_split": True,
                "sequence_ids": 16,
                "unique_sequence_ids": 16,
                "cross_split_overlap": 0,
                "split_unit": "whole sequence",
                "tokens_may_cross_splits": False,
            },
            isolation,
            ["trace_split", "capture_set"],
            "authenticated_provenance",
            "whole-sequence membership is recomputed from exact IDs",
        ),
        fact(
            "new_method_test_unopened",
            {
                "test_authorized": False,
                "test_opened": False,
                "configured_test_payload_files_read": 0,
                "runtime_test_payload_files_read": 0,
            },
            {
                "test_authorized": test_state["test_authorized"],
                "test_opened": test_state["test_opened"],
                "configured_test_payload_files_read": test_state["test_payload_files_read"],
                "runtime_test_payload_files_read": ledger.test_payload_files_read,
            },
            ["candidate_test_access_config", "runtime_access_ledger"],
            "authenticated_operational_control",
            "proved from the new experiment, not copied from the source assertion",
        ),
        fact(
            "continuous_folded_head_identity",
            {"matches": 96, "tokens": 96},
            {
                "matches": parse_int(folded_identity.get("matches"), field="folded.matches"),
                "tokens": parse_int(folded_identity.get("tokens"), field="folded.tokens"),
            },
            ["folded_baseline"],
            "GRADE_B_nominal_geometry_or_oracle",
            "authenticated prior train/validation diagnostic, not a token certificate",
        ),
        fact(
            "rank_zero_candidate_correctness_validation",
            {"correct": 31, "tokens": 32},
            {
                "correct": parse_int(candidate.get("agreed"), field="candidate.agreed"),
                "tokens": parse_int(candidate.get("tokens"), field="candidate.tokens"),
            },
            ["folded_baseline"],
            "GRADE_A_empirical_shadow_agreement",
            "candidate agreement only",
        ),
        fact(
            "previous_aggregate_correction_direct_pair_l2",
            {
                "oracle_clearances": 3,
                "correct_candidates": 31,
                "median_survivors": 4.0,
                "p95_survivors": 85.59999999999998,
                "maximum_survivors": 1293,
            },
            {
                "oracle_clearances": parse_int(l2.get("grade_b2_certificates"), field="l2.clearances"),
                "correct_candidates": parse_int(l2.get("correct_candidates"), field="l2.correct_candidates"),
                "median_survivors": parse_float(l2.get("median_survivors"), field="l2.median"),
                "p95_survivors": parse_float(l2.get("p95_survivors"), field="l2.p95"),
                "maximum_survivors": parse_int(l2.get("maximum_survivors"), field="l2.maximum"),
            },
            ["direct_pair_table", "survivor_evidence_correction"],
            "GRADE_B_activation_contracted_oracle",
            "stale source Grade-B2 label is explicitly rejected",
        ),
        fact(
            "previous_aggregate_correction_width_one",
            {
                "oracle_clearances": 12,
                "correct_candidates": 31,
                "median_survivors": 1.0,
                "p95_survivors": 13.249999999999996,
                "maximum_survivors": 95,
            },
            {
                "oracle_clearances": parse_int(width1.get("grade_b2_certificates"), field="width1.clearances"),
                "correct_candidates": parse_int(width1.get("correct_candidates"), field="width1.correct_candidates"),
                "median_survivors": parse_float(width1.get("median_survivors"), field="width1.median"),
                "p95_survivors": parse_float(width1.get("p95_survivors"), field="width1.p95"),
                "maximum_survivors": parse_int(width1.get("maximum_survivors"), field="width1.maximum"),
            },
            ["direct_pair_table", "survivor_evidence_correction"],
            "GRADE_B_activation_contracted_oracle",
            "width-one is an oracle upper-performance diagnostic",
        ),
        fact(
            "previous_top8_progressive_direct_D",
            {
                "four_bit_clear": 26,
                "clear_by_six_bit": 31,
                "median_logical_bytes": 36864,
                "p95_logical_bytes": 39936,
            },
            {
                "four_bit_clear": parse_int(direct_d.get("four_bit_clears"), field="direct_d.four_bit"),
                "clear_by_six_bit": parse_int(direct_d.get("by_six_bit_clears"), field="direct_d.six_bit"),
                "median_logical_bytes": parse_int(direct_d.get("median_logical_bytes"), field="direct_d.median_bytes"),
                "p95_logical_bytes": parse_int(direct_d.get("p95_logical_bytes"), field="direct_d.p95_bytes"),
            },
            ["folded_baseline"],
            "GRADE_B_nominal_geometry_or_oracle",
            "top-eight clearance is incomplete-vocabulary geometry, not certification",
        ),
        fact(
            "exact_activation_contracted_residual_oracle",
            {
                "oracle_clearances": 31,
                "correct_candidates": 31,
                "conditional_clearance": 1.0,
                "median_survivors": 0.0,
                "p95_survivors": 0.0,
                "maximum_survivors": 1,
                "deployable": False,
            },
            {
                "oracle_clearances": parse_int(oracle.get("grade_b2_certificates"), field="oracle.clearances"),
                "correct_candidates": parse_int(oracle.get("correct_candidates"), field="oracle.correct_candidates"),
                "conditional_clearance": parse_float(oracle.get("conditional_certificate_rate"), field="oracle.rate"),
                "median_survivors": parse_float(oracle.get("median_survivors"), field="oracle.median"),
                "p95_survivors": parse_float(oracle.get("p95_survivors"), field="oracle.p95"),
                "maximum_survivors": parse_int(oracle.get("maximum_survivors"), field="oracle.maximum"),
                "deployable": False,
            },
            ["factor_summary", "survivor_evidence_correction"],
            "GRADE_B_activation_contracted_oracle",
            "exact validation correction was already evaluated",
        ),
        fact(
            "soundness_audit",
            {
                "audited_rows": 673,
                "explicit_containment_rows": 672,
                "containment_failures": 0,
                "explicit_false_certificate_rows": 672,
                "false_certificates": 0,
                "aggregate_rows": 1,
                "aggregate_containment_failures": 0,
                "aggregate_false_certificates": 0,
            },
            soundness,
            ["final_soundness"],
            "authenticated_soundness_audit",
            "explicit rows plus the unique aggregate row; no empty-filter defaults",
        ),
    ]
    require(len(facts) == 10, "baseline_fact_count_mismatch", "candidate baseline must contain ten facts")
    require(all(row["status"] == "pass" for row in facts), "baseline_fact_failed", "a fact failed")
    return facts, provenance, list(ledger.records), {
        "git": git_auth,
        "test_state": test_state,
        "soundness": soundness,
        "source_fact_count": len(data["survivor_baseline"].get("facts", [])),
        "candidate_fact_count": len(facts),
    }


BASELINE_COLUMNS = [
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
    "metric",
    "expected",
    "observed",
    "status",
    "evidence",
    "interpretation",
    "test_opened",
]


def baseline_table_rows(facts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in facts:
        rows.append(
            {
                "run_id": "baseline_reproduction",
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA256,
                "trace_sha": TRACE_CAPTURE_SHA256,
                "split": "train_validation_plus_test_metadata",
                "sequence": "aggregate",
                "token_position": "not_applicable",
                "candidate": "rank_zero_shadow_or_not_applicable",
                "competitor_or_node": "complete_vocabulary_or_not_applicable",
                "expert": "selected_8_or_not_applicable",
                "evidence_grade": item["evidence_grade"],
                "factorisation": "source_specific",
                "rank": "source_specific",
                "bound_family": "source_specific",
                "block_width": "not_applicable",
                "metric_id": "not_applicable",
                "search_method": "authenticated_prior_result",
                "d_precision_or_correction_count": "source_specific",
                "full_vocabulary_status": "source_specific",
                "containment_status": "contained_or_not_applicable",
                "metric": item["metric"],
                "expected": canonical_json(item["expected"], pretty=False),
                "observed": canonical_json(item["observed"], pretty=False),
                "status": item["status"],
                "evidence": ";".join(item["evidence"]),
                "interpretation": item["interpretation"],
                "test_opened": False,
            }
        )
    return rows


DEPLOYMENT_AUDIT_COLUMNS = [
    "run_id",
    "source_commit",
    "input_name",
    "input_class",
    "path_or_symbol",
    "allowed_for_baseline_authentication",
    "allowed_for_deployable_grade_b2",
    "read_count",
    "sha256",
    "status",
    "reason",
    "test_opened",
]


def deployment_input_rows(access_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in access_records:
        rows.append(
            {
                "run_id": "baseline_reproduction",
                "source_commit": SOURCE_COMMIT,
                "input_name": record["name"],
                "input_class": record["access_class"],
                "path_or_symbol": record["path"],
                "allowed_for_baseline_authentication": True,
                "allowed_for_deployable_grade_b2": record["name"]
                in {"candidate_test_access_config", "trace_split", "capture_set", "survivor_model_verification"},
                "read_count": 1,
                "sha256": record["sha256"],
                "status": "pass",
                "reason": "hash-authenticated allow-listed input",
                "test_opened": False,
            }
        )
    forbidden = {
        "test_trace_manifest_or_payload": "test manifests, tensors, targets, and logits remain unopened",
        "full_hidden": "forbidden deployment input",
        "direct_full_hidden": "forbidden deployment input",
        "correction_hidden": "forbidden deployment input",
        "exact_final_residual_correction": "forbidden deployment input",
        "target_token_or_target_logits": "audit-only after proof; never a proof input",
    }
    for name, reason in forbidden.items():
        rows.append(
            {
                "run_id": "baseline_reproduction",
                "source_commit": SOURCE_COMMIT,
                "input_name": name,
                "input_class": "forbidden",
                "path_or_symbol": name,
                "allowed_for_baseline_authentication": False,
                "allowed_for_deployable_grade_b2": False,
                "read_count": 0,
                "sha256": "not_read",
                "status": "pass",
                "reason": reason,
                "test_opened": False,
            }
        )
    return rows


def safe_output(path: Path, work_dir: Path, content: str) -> None:
    work = work_dir.resolve(strict=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    parent = path.parent.resolve(strict=True)
    require(is_relative_to(parent, work), "write_outside_work", "refusing output outside WORK_DIR")
    temporary_dir = work / "tmp" / "baseline_reproduction"
    temporary_dir.mkdir(parents=True, exist_ok=True)
    temporary = temporary_dir / f"{path.name}.{os.getpid()}.tmp"
    temporary.write_text(content, encoding="utf-8", newline="")
    os.replace(temporary, path)


def write_json(path: Path, value: Any, work_dir: Path) -> str:
    safe_output(path, work_dir, canonical_json(value))
    return sha256_file(path)


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    work_dir: Path,
) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    safe_output(path, work_dir, stream.getvalue())
    return sha256_file(path)


def run(repo_root: Path, work_dir: Path) -> dict[str, Any]:
    repo = repo_root.resolve(strict=True)
    work = work_dir.resolve(strict=True)
    run_dir = work / "runs" / "baseline_reproduction"
    for relative in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / relative).mkdir(parents=True, exist_ok=True)

    facts, provenance, access_records, audit = reproduce(repo, work)
    baseline_rows = baseline_table_rows(facts)
    deployment_rows = deployment_input_rows(access_records)
    table_hashes = {
        "baseline_metrics.csv": write_csv(
            run_dir / "tables" / "baseline_metrics.csv", baseline_rows, BASELINE_COLUMNS, work
        ),
        "baseline_reproduction.csv": write_csv(
            run_dir / "tables" / "baseline_reproduction.csv", baseline_rows, BASELINE_COLUMNS, work
        ),
        "deployment_input_audit.csv": write_csv(
            run_dir / "tables" / "deployment_input_audit.csv",
            deployment_rows,
            DEPLOYMENT_AUDIT_COLUMNS,
            work,
        ),
    }
    require(
        table_hashes["baseline_metrics.csv"] == table_hashes["baseline_reproduction.csv"],
        "baseline_table_alias_mismatch",
        "baseline table aliases differ",
    )

    resolved_config = {
        "schema": f"{SCHEMA}-resolved-config",
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "parent_source_branch": PARENT_SOURCE_BRANCH,
        "parent_source_commit": PARENT_SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_split_sha256": TRACE_SPLIT_SHA256,
        "trace_capture_sha256": TRACE_CAPTURE_SHA256,
        "pinned_inputs": {
            name: {
                "root": spec.root,
                "relative_path": spec.relative,
                "sha256": spec.sha256,
                "access_class": spec.access_class,
            }
            for name, spec in INPUTS.items()
        },
        "trace_read_allowlist": sorted(TRACE_ALLOWLIST),
        "baseline_fact_count": 10,
        "source_baseline_fact_count": 11,
        "soundness_pair_is_one_composite_fact": True,
        "evidence_policy": "oracle rows are Grade B; no deployable Grade-B2 claim",
        "test_authorized": False,
        "test_opened": False,
    }
    resolved_config_hash = write_json(run_dir / "resolved_config.json", resolved_config, work)
    provenance_payload = {
        "schema": f"{SCHEMA}-provenance",
        "generated_utc": utc_now(),
        "git_authentication": audit["git"],
        "inputs": provenance,
        "runtime_access_ledger": access_records,
        "runtime_test_payload_files_read": 0,
        "test_state": audit["test_state"],
        "source_empty_filter_bug_corrected": True,
        "soundness_authentication": audit["soundness"],
        "reproduction_command": "scripts/reproduce_baseline.ps1",
    }
    provenance_hash = write_json(run_dir / "provenance.json", provenance_payload, work)

    summary = {
        "schema": SCHEMA,
        "status": "pass",
        "completed_utc": utc_now(),
        "run_id": "baseline_reproduction",
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "parent_source_commit": PARENT_SOURCE_COMMIT,
        "producer_commit_recorded_in_source_rows": PRODUCER_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_sha256": TRACE_CAPTURE_SHA256,
        "authentication_kind": "hash_authenticated_prior_train_validation_evidence",
        "independent_numerical_rerun": False,
        "facts_passed": len(facts),
        "facts_failed": 0,
        "facts": facts,
        "source_baseline_fact_count": audit["source_fact_count"],
        "candidate_baseline_fact_count": audit["candidate_fact_count"],
        "source_empty_filter_bug_corrected": True,
        "soundness_authentication": audit["soundness"],
        "oracle_rows_reclassified_grade_b": True,
        "deployable_grade_b2_certificates": 0,
        "table_hashes": table_hashes,
        "resolved_config_sha256": resolved_config_hash,
        "provenance_sha256": provenance_hash,
        "test_authorized": False,
        "test_opened": False,
        "test_payload_files_read": 0,
    }
    write_json(run_dir / "summary.json", summary, work)
    write_json(work / "artifacts" / "baseline_reproduction.json", summary, work)

    report = """# Baseline authentication

All ten candidate-major baseline facts authenticate from hash-pinned committed
source artifacts and aggregate trace metadata. This is not an independent
numerical rerun. The source empty-filter soundness bug is corrected by checking
672 explicit rows and the unique aggregate row directly.

The aggregate-correction direct-pair, width-one, and exact residual results are
Grade B activation-contracted oracles, not deployable Grade-B2 certificates.
The new experiment's own access control and runtime ledger show that the test
remains unauthorized, unopened, and unread.
"""
    status = """# Status

PASS: 10/10 baseline authentication facts. Test unauthorized and unopened.
Oracle rows are Grade B. No deployable Grade-B2 claim is made.
"""
    write_json(run_dir / "STATUS.json", {"status": "pass", "facts": 10, "test_opened": False}, work)
    safe_output(run_dir / "REPORT.md", work, report)
    safe_output(run_dir / "STATUS.md", work, status)
    safe_output(run_dir / "plots" / "README.md", work, "No baseline plot is required.\n")
    safe_output(run_dir / "checkpoints" / "README.md", work, "Baseline authentication is atomic; no checkpoint required.\n")
    safe_output(run_dir / "logs" / "README.md", work, "The launcher streams the concise result to the console.\n")
    safe_output(run_dir / "failures" / "README.md", work, "No failure reproduction was emitted.\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run(args.repo_root, args.work_dir)
        print(
            canonical_json(
                {
                    "status": result["status"],
                    "facts_passed": result["facts_passed"],
                    "test_opened": result["test_opened"],
                    "source_commit": result["source_commit"],
                },
                pretty=False,
            )
        )
        return 0
    except BaselineFailure as exc:
        print(
            canonical_json(
                {
                    "status": "blocked",
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                    "test_opened": False,
                },
                pretty=False,
            ),
            file=os.sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

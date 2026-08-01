from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
MODULE_PATH = WORK_DIR / "src" / "baseline_reproduction.py"

SPEC = importlib.util.spec_from_file_location("candidate_major_baseline", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
baseline = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = baseline
SPEC.loader.exec_module(baseline)


def test_real_baseline_authenticates_ten_facts_without_test_payload() -> None:
    facts, provenance, access, audit = baseline.reproduce(REPO_ROOT, WORK_DIR)
    assert len(facts) == 10
    assert all(row["status"] == "pass" for row in facts)
    assert audit["source_fact_count"] == 11
    assert audit["candidate_fact_count"] == 10
    assert audit["test_state"] == {
        "test_authorized": False,
        "test_opened": False,
        "test_payload_files_read": 0,
    }
    assert {row["name"] for row in access if row["access_class"] == "aggregate_trace_metadata_only"} == {
        "trace_split",
        "capture_set",
    }
    assert all(row["test_payload"] is False for row in access)
    assert set(provenance) == set(baseline.INPUTS)


def test_oracle_rows_are_reclassified_grade_b() -> None:
    facts, _, _, _ = baseline.reproduce(REPO_ROOT, WORK_DIR)
    by_metric = {row["metric"]: row for row in facts}
    for name in (
        "previous_aggregate_correction_direct_pair_l2",
        "previous_aggregate_correction_width_one",
        "exact_activation_contracted_residual_oracle",
    ):
        assert by_metric[name]["evidence_grade"] == "GRADE_B_activation_contracted_oracle"
        assert "GRADE_B2" not in by_metric[name]["evidence_grade"]


def test_soundness_uses_explicit_rows_and_unique_aggregate() -> None:
    facts, _, _, audit = baseline.reproduce(REPO_ROOT, WORK_DIR)
    soundness = {row["metric"]: row for row in facts}["soundness_audit"]["observed"]
    assert soundness == audit["soundness"]
    assert soundness["audited_rows"] == 673
    assert soundness["explicit_containment_rows"] == 672
    assert soundness["explicit_false_certificate_rows"] == 672
    assert soundness["aggregate_rows"] == 1
    assert soundness["containment_failures"] == 0
    assert soundness["false_certificates"] == 0


def _soundness_rows() -> list[dict[str, str]]:
    columns = sorted(baseline.REQUIRED_SOUNDNESS_COLUMNS)
    explicit = {name: "" for name in columns}
    explicit.update(
        {
            "run_id": "row",
            "split": "validation",
            "sequence": "s",
            "full_vocabulary_status": "complete",
            "containment_status": "contained",
            "containment_failure": "False",
            "false_certificate": "False",
            "containment_failures": "not_reported",
            "false_certificates": "not_reported",
        }
    )
    aggregate = dict(explicit)
    aggregate.update(
        {
            "run_id": "genuine_direct_pair_bounds",
            "sequence": "all_4_sequences",
            "containment_failure": "not_reported",
            "false_certificate": "not_reported",
            "containment_failures": "0",
            "false_certificates": "0",
        }
    )
    return [dict(explicit) for _ in range(672)] + [aggregate]


def test_soundness_never_defaults_an_empty_filter_to_zero() -> None:
    rows = _soundness_rows()
    for row in rows:
        row.pop("containment_failure")
    with pytest.raises(baseline.BaselineFailure) as caught:
        baseline.audit_soundness(rows)
    assert caught.value.code == "soundness_columns_missing"


def test_soundness_detects_one_explicit_failure() -> None:
    rows = _soundness_rows()
    rows[7]["containment_failure"] = "True"
    with pytest.raises(baseline.BaselineFailure) as caught:
        baseline.audit_soundness(rows)
    assert caught.value.code == "soundness_failure"


def test_unique_selector_fails_closed() -> None:
    row = {"factorisation": "f", "rank": "4", "bound_family": "b"}
    predicates = dict(row)
    with pytest.raises(baseline.BaselineFailure):
        baseline.select_unique([], predicates, label="none")
    with pytest.raises(baseline.BaselineFailure):
        baseline.select_unique([row, dict(row)], predicates, label="duplicate")
    assert baseline.select_unique([row], predicates, label="one") is row


def test_test_access_config_must_be_closed() -> None:
    config = json.loads((WORK_DIR / "config" / "test_access.json").read_text(encoding="utf-8"))
    assert baseline.validate_test_access_config(config)["test_opened"] is False
    for field, value in (
        ("test_authorized", True),
        ("test_opened", True),
        ("test_payload_files_read", 1),
    ):
        changed = dict(config)
        changed[field] = value
        with pytest.raises(baseline.BaselineFailure):
            baseline.validate_test_access_config(changed)


def test_access_ledger_rejects_non_allowlisted_trace_path_before_read(tmp_path: Path) -> None:
    trace = tmp_path / "trace"
    forbidden = trace / "technical_test_01__offset_000" / "manifest.json"
    forbidden.parent.mkdir(parents=True)
    forbidden.write_text("should not be read", encoding="utf-8")
    ledger = baseline.AccessLedger(trace)
    with pytest.raises(baseline.BaselineFailure) as caught:
        ledger.read(name="forbidden", path=forbidden, spec=None)
    assert caught.value.code == "trace_access_not_allowlisted"
    assert ledger.records == []
    assert ledger.test_payload_files_read == 0


def test_generated_artifact_and_tables_are_consistent() -> None:
    artifact_path = WORK_DIR / "artifacts" / "baseline_reproduction.json"
    summary_path = WORK_DIR / "runs" / "baseline_reproduction" / "summary.json"
    assert artifact_path.is_file() and summary_path.is_file()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert artifact == summary
    assert artifact["facts_passed"] == 10
    assert artifact["source_empty_filter_bug_corrected"] is True
    assert artifact["oracle_rows_reclassified_grade_b"] is True
    assert artifact["deployable_grade_b2_certificates"] == 0
    assert artifact["test_opened"] is False
    tables = WORK_DIR / "runs" / "baseline_reproduction" / "tables"
    for name, expected in artifact["table_hashes"].items():
        assert baseline.sha256_file(tables / name) == expected


def test_deployment_audit_has_zero_forbidden_reads() -> None:
    table = WORK_DIR / "runs" / "baseline_reproduction" / "tables" / "deployment_input_audit.csv"
    rows = baseline.parse_csv_bytes(table.read_bytes(), name="deployment audit")
    forbidden = [row for row in rows if row["input_class"] == "forbidden"]
    assert forbidden
    assert all(row["read_count"] == "0" for row in forbidden)
    assert all(row["allowed_for_deployable_grade_b2"] == "False" for row in forbidden)
    assert all(row["test_opened"] == "False" for row in rows)

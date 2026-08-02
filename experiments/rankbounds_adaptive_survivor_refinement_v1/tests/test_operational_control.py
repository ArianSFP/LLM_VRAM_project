from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

import operational_control as operational
from operational_control import (
    EXPERIMENT_BRANCH,
    MODEL_SHA256,
    OperationalFailure,
    SOURCE_BRANCH,
    SOURCE_COMMIT,
    build_freeze_record,
    evaluate_research_gate,
    evaluate_strong_economic_gate,
    freeze_operating_point,
    run_frozen_test,
    sha256_file,
    verify_frozen_record,
    verify_isolation,
)


def _metrics(**updates: object) -> dict[str, object]:
    values: dict[str, object] = {
        "containment_failures": 0,
        "false_certificates": 0,
        "conditional_certification_rate": 0.80,
        "unconditional_certification_rate": 0.75,
        "median_total_proof_bytes": 16 * 2**20,
        "p95_total_proof_bytes": 64 * 2**20,
        "exact_d_fallback_rate": 0.20,
        "unresolved_after_exact_d_correct_candidate_rate": 0.05,
        "expert_weight_precision_escalation_count": 0,
        "complete_q8_final_down_bytes": 9_000_000,
        "complete_six_bit_residual_bytes": 6_500_000,
    }
    values.update(updates)
    return values


def test_research_gate_boundaries_pass_and_missing_never_means_zero() -> None:
    assert evaluate_research_gate(_metrics())["passed"]
    missing = _metrics()
    del missing["containment_failures"]
    result = evaluate_research_gate(missing)
    assert not result["passed"]
    assert "containment_failures" in result["failed_fields"]


def test_metric_alias_conflict_and_invalid_rate_fail_closed() -> None:
    conflict = _metrics(conditional_final_rate=0.81)
    with pytest.raises(OperationalFailure, match="conflicting_metric_aliases"):
        evaluate_research_gate(conflict)
    with pytest.raises(OperationalFailure, match="invalid_rate"):
        evaluate_research_gate(_metrics(exact_d_fallback_rate=1.01))


def test_strong_gate_is_strict_and_does_not_control_research_gate() -> None:
    equal = _metrics(
        median_total_proof_bytes=9_000_000,
        complete_q8_final_down_bytes=9_000_000,
    )
    assert evaluate_research_gate(equal)["passed"]
    strong = evaluate_strong_economic_gate(equal)
    assert not strong["passed"]
    assert not strong["below_complete_q8"]
    below = evaluate_strong_economic_gate(
        _metrics(
            median_total_proof_bytes=6_000_000,
            complete_q8_final_down_bytes=9_000_000,
            complete_six_bit_residual_bytes=6_000_000,
        )
    )
    assert below["passed"]
    assert not below["below_complete_six_bit_residual"]


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_table(path: Path, *, oracle: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "run_id": "validation_selected",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_sha": "a" * 64,
        "split": "validation",
        "sequence": "aggregate",
        "token_position": "aggregate",
        "candidate": "aggregate",
        "starting_width": 512,
        "current_width": 512,
        "action_path": "oracle_future_outcome" if oracle else "fixed_width_then_D4_D6",
        "norm_encoding": "FLOAT16_UPWARD",
        "page_layout": "expert_major_streams",
        "D_stage": "complete",
        "upper_factor_rank": "not_required",
        "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "containment_status": "contained",
        "failure": False,
        "test_opened": False,
    }
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def _manifests(root: Path) -> None:
    provenance = root / "provenance"
    record = {"relative_path": "scientific.bin", "bytes": 1, "sha256": "b" * 64}
    for before, after in operational.SOURCE_MANIFEST_PAIRS:
        payload = {
            "files": [record],
            "enumeration_errors": [],
            "aggregate_sha256": "ignored_but_bound_by_file_records",
        }
        _write_json(provenance / before, payload)
        _write_json(provenance / after, payload)
    checkpoint = {
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "expected_source_commit": SOURCE_COMMIT,
        "source_commit_matches": True,
        "current_branch": EXPERIMENT_BRANCH,
        "tracked_status": "",
        "untracked_status": "?? preexisting_outside/",
        "committed_paths_since_source": "",
    }
    _write_json(provenance / "source_checkpoint_before.json", checkpoint)
    _write_json(provenance / "source_checkpoint_after.json", checkpoint)
    _write_json(
        provenance / "integrity_incidents.json",
        {"schema": "test", "incidents": []},
    )


def _freeze_fixture(root: Path, *, oracle: bool = False) -> tuple[dict[str, object], dict[str, object]]:
    for directory in ("src", "scripts", "tests", "config", "provenance", "runs/final_validation/tables"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    runner = root / "src/frozen_test_runner.py"
    runner.write_text(
        "import argparse\n"
        "p=argparse.ArgumentParser(); p.add_argument('--preflight',action='store_true'); "
        "p.add_argument('--work-dir'); p.parse_args()\n",
        encoding="utf-8",
    )
    action_policy = root / "config/action_policy.json"
    _write_json(action_policy, {"schema": "policy", "uses_future_outcomes": False})
    for relative in operational.ENVIRONMENT_BINDING_PATHS:
        path = root / relative
        if not path.exists():
            _write_json(path, {"binding": relative})
    _manifests(root)
    table_paths: list[str] = []
    for name in sorted(operational.REQUIRED_VALIDATION_TABLE_NAMES):
        relative = f"runs/final_validation/tables/{name}"
        _write_table(root / relative, oracle=oracle and name == "action_paths.csv")
        table_paths.append(relative)
    table_hashes = {relative: sha256_file(root / relative) for relative in table_paths}
    trace_hashes = {"validation": "a" * 64}
    operating = {
        "selected_coarse_width": 512,
        "hierarchical_refinement_path": "fixed_width",
        "norm_encoding": "FLOAT16_UPWARD",
        "page_layout": "expert_major_streams",
        "direct_d_precision_path": ["D4", "D6", "DEXACT"],
        "action_policy_hash": sha256_file(action_policy),
        "upper_factor_configuration": "not_required",
    }
    metrics = _metrics(
        median_total_proof_bytes=12 * 2**20,
        p95_total_proof_bytes=40 * 2**20,
        complete_q8_final_down_bytes=9_000_000,
    )
    summary = {
        "schema": "validation-summary",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_hashes": trace_hashes,
        "split": "validation",
        "validation_sequences": 4,
        "validation_positions": 32,
        "test_opened": False,
        "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
        "complete_vocabulary": True,
        "deployment_input_audit_passed": True,
        "unavailable_runtime_inputs_used": False,
        "selected_operating_point": operating,
        "validation_metrics": metrics,
    }
    summary_path = root / "runs/final_validation/summary.json"
    _write_json(summary_path, summary)
    selection: dict[str, object] = {
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_hashes": trace_hashes,
        **operating,
        "validation_summary_path": "runs/final_validation/summary.json",
        "validation_summary_sha256": sha256_file(summary_path),
        "validation_table_paths": table_paths,
        "validation_table_hashes": table_hashes,
        "validation_metrics": metrics,
        "frozen_test_runner": "src/frozen_test_runner.py",
        "frozen_test_runner_args": ["--execute-frozen-test", "--work-dir", "."],
    }
    _write_json(
        root / "config/split_manifest.json",
        {
            "whole_sequence_isolation": True,
            "train": {"sequences": 8, "positions": 64},
            "validation": {"sequences": 4, "positions": 32},
            "test": {
                "sequences": 4,
                "positions": 32,
                "authorized": False,
                "opened": False,
                "payload_reads": 0,
            },
        },
    )
    _write_json(
        root / "config/test_access.json",
        {"authorized": False, "opened": False, "payload_reads": 0},
    )
    _write_json(
        root / "provenance/test_access_ledger.json",
        {"authorized": False, "opened": False, "payload_reads": 0, "events": []},
    )
    return selection, summary


def test_freeze_binds_actual_tables_but_strong_gate_does_not_block(tmp_path: Path) -> None:
    selection, _ = _freeze_fixture(tmp_path)
    frozen = build_freeze_record(tmp_path, selection, authorized=False)
    assert frozen["research_gate"]["passed"]
    assert not frozen["strong_economic_gate"]["passed"]
    assert frozen["authorized"] is False
    assert set(frozen["validation_table_hashes"]) == set(selection["validation_table_paths"])


def test_freeze_rejects_placeholder_hash_or_oracle_table(tmp_path: Path) -> None:
    selection, _ = _freeze_fixture(tmp_path / "hash")
    selection["validation_table_hashes"] = {"placeholder": "0" * 64}
    with pytest.raises(OperationalFailure, match="validation_table_hash_mismatch"):
        build_freeze_record(tmp_path / "hash", selection, authorized=False)
    oracle_selection, _ = _freeze_fixture(tmp_path / "oracle", oracle=True)
    with pytest.raises(OperationalFailure, match="oracle_selected_as_b2"):
        build_freeze_record(tmp_path / "oracle", oracle_selection, authorized=False)


def test_freeze_rejects_failed_gate_and_selected_output_mismatch(tmp_path: Path) -> None:
    selection, summary = _freeze_fixture(tmp_path / "gate")
    summary["validation_metrics"]["median_total_proof_bytes"] = 17 * 2**20
    _write_json(tmp_path / "gate/runs/final_validation/summary.json", summary)
    selection["validation_summary_sha256"] = sha256_file(
        tmp_path / "gate/runs/final_validation/summary.json"
    )
    selection["validation_metrics"]["median_total_proof_bytes"] = 17 * 2**20
    with pytest.raises(OperationalFailure, match="research_gate_failed"):
        build_freeze_record(tmp_path / "gate", selection, authorized=False)

    mismatch, summary2 = _freeze_fixture(tmp_path / "mismatch")
    summary2["selected_operating_point"]["selected_coarse_width"] = 256
    _write_json(tmp_path / "mismatch/runs/final_validation/summary.json", summary2)
    mismatch["validation_summary_sha256"] = sha256_file(
        tmp_path / "mismatch/runs/final_validation/summary.json"
    )
    with pytest.raises(OperationalFailure, match="selection_output_mismatch"):
        build_freeze_record(tmp_path / "mismatch", mismatch, authorized=False)


def test_authorized_freeze_keeps_test_closed_until_explicit_runner_call(tmp_path: Path) -> None:
    selection, _ = _freeze_fixture(tmp_path)
    selection_path = tmp_path / "config/validation_selection.json"
    _write_json(selection_path, selection)
    frozen = freeze_operating_point(tmp_path, selection_path, authorized=True)
    assert frozen["authorized"] is True
    assert frozen["test_opened"] is False
    split = json.loads((tmp_path / "config/split_manifest.json").read_text(encoding="utf-8"))
    assert split["test"]["authorized"] is True
    assert split["test"]["opened"] is False
    assert split["test"]["payload_reads"] == 0
    assert not (tmp_path / "provenance/single_test_open.claim.json").exists()


def test_unapproved_frozen_record_cannot_invoke_runner(tmp_path: Path) -> None:
    selection, _ = _freeze_fixture(tmp_path)
    frozen = build_freeze_record(tmp_path, selection, authorized=False)
    _write_json(tmp_path / "config/frozen_operating_point.json", frozen)
    with pytest.raises(OperationalFailure, match="not_authorized"):
        run_frozen_test(tmp_path)
    assert not (tmp_path / "provenance/single_test_open.claim.json").exists()


def test_authorized_frozen_bytes_cannot_be_changed_before_claim(tmp_path: Path) -> None:
    selection, _ = _freeze_fixture(tmp_path)
    selection_path = tmp_path / "config/validation_selection.json"
    _write_json(selection_path, selection)
    freeze_operating_point(tmp_path, selection_path, authorized=True)
    frozen_path = tmp_path / "config/frozen_operating_point.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen["tampered"] = True
    _write_json(frozen_path, frozen)
    with pytest.raises(OperationalFailure, match="frozen_record_changed"):
        verify_frozen_record(tmp_path, frozen)
    assert not (tmp_path / "provenance/single_test_open.claim.json").exists()


def test_isolation_accepts_stable_approved_cache_denial_and_ignores_timestamp(tmp_path: Path) -> None:
    work = tmp_path / "repo/experiments/work"
    (work / "provenance").mkdir(parents=True)
    cache = tmp_path / "repo/.pytest_cache/denied"
    error = {"path": str(cache), "type": "PermissionError", "message": "before"}
    for before, after in operational.SOURCE_MANIFEST_PAIRS:
        before_payload = {
            "files": [{"relative_path": "x", "bytes": 1, "sha256": "a" * 64, "last_write_utc": "before"}],
            "enumeration_errors": [error],
        }
        after_payload = json.loads(json.dumps(before_payload))
        after_payload["files"][0]["last_write_utc"] = "after"
        after_payload["enumeration_errors"][0]["message"] = "after"
        _write_json(work / "provenance" / before, before_payload)
        _write_json(work / "provenance" / after, after_payload)
    checkpoint = {
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "expected_source_commit": SOURCE_COMMIT,
        "source_commit_matches": True,
        "current_branch": EXPERIMENT_BRANCH,
        "tracked_status": "",
        "untracked_status": "",
        "committed_paths_since_source": "",
    }
    _write_json(work / "provenance/source_checkpoint_before.json", checkpoint)
    _write_json(work / "provenance/source_checkpoint_after.json", checkpoint)
    _write_json(work / "provenance/integrity_incidents.json", {"incidents": []})
    assert verify_isolation(work)["passed"]


def test_isolation_rejects_scientific_content_change(tmp_path: Path) -> None:
    work = tmp_path / "repo/experiments/work"
    (work / "provenance").mkdir(parents=True)
    for before, after in operational.SOURCE_MANIFEST_PAIRS:
        first = {"files": [{"relative_path": "x", "bytes": 1, "sha256": "a" * 64}], "enumeration_errors": []}
        second = json.loads(json.dumps(first))
        if before.startswith("source_"):
            second["files"][0]["sha256"] = "b" * 64
        _write_json(work / "provenance" / before, first)
        _write_json(work / "provenance" / after, second)
    checkpoint = {
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "expected_source_commit": SOURCE_COMMIT,
        "source_commit_matches": True,
        "current_branch": EXPERIMENT_BRANCH,
        "tracked_status": "",
        "untracked_status": "",
        "committed_paths_since_source": "",
    }
    _write_json(work / "provenance/source_checkpoint_before.json", checkpoint)
    _write_json(work / "provenance/source_checkpoint_after.json", checkpoint)
    _write_json(work / "provenance/integrity_incidents.json", {"incidents": []})
    assert not verify_isolation(work)["passed"]


def test_frozen_test_wrapper_exposes_no_runtime_override() -> None:
    source = (WORK_DIR / "scripts/run_frozen_test.ps1").read_text(encoding="utf-8")
    assert "$Runner" not in source
    assert "$RunnerArguments" not in source
    assert "run-frozen-test" in source

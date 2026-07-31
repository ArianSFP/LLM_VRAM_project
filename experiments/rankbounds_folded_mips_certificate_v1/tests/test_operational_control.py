from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = WORK_DIR / "src" / "operational_control.py"

SPEC = importlib.util.spec_from_file_location("folded_mips_operational_control", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
control = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = control
SPEC.loader.exec_module(control)


def passing_gate() -> dict[str, object]:
    return {
        "schema": "rankbounds-folded-mips-validation-gate-v1",
        "split": "validation",
        "positions": 32,
        "correct_candidate_positions": 31,
        "all_competitors_covered": True,
        "full_vocabulary_status": "complete",
        "test_opened": False,
        "containment_failures": 0,
        "false_certificates": 0,
        "conditional_grade_b2_certificate_rate": 0.80,
        "median_surviving_competitors_before_direct_D": 32,
        "p95_surviving_competitors_before_direct_D": 256,
        "median_runtime_proof_bytes": 16 * 2**20,
        "p95_runtime_proof_bytes": 64 * 2**20,
        "exact_D_fallback_rate": 0.20,
        "unresolved_after_exact_D_correct_candidate_rate": 0.05,
        "validation_gate_passed": True,
    }


def test_exact_gate_accepts_every_boundary() -> None:
    audit = control.evaluate_validation_gate(passing_gate())
    assert audit["passed"] is True
    assert audit["failed_conditions"] == []


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("conditional_grade_b2_certificate_rate", 1.01),
        ("exact_D_fallback_rate", -0.01),
        ("unresolved_after_exact_D_correct_candidate_rate", -0.01),
        ("median_surviving_competitors_before_direct_D", -1),
        ("median_runtime_proof_bytes", -1),
    ],
)
def test_gate_rejects_physically_impossible_values(
    field: str, bad_value: object
) -> None:
    gate = passing_gate()
    gate[field] = bad_value
    gate["validation_gate_passed"] = False
    audit = control.evaluate_validation_gate(gate)
    assert audit["passed"] is False
    assert f"{field}_domain" in audit["failed_conditions"]


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("containment_failures", 1),
        ("false_certificates", 1),
        ("conditional_grade_b2_certificate_rate", 0.799999),
        ("median_surviving_competitors_before_direct_D", 33),
        ("p95_surviving_competitors_before_direct_D", 257),
        ("median_runtime_proof_bytes", 16 * 2**20 + 1),
        ("p95_runtime_proof_bytes", 64 * 2**20 + 1),
        ("exact_D_fallback_rate", 0.200001),
        ("unresolved_after_exact_D_correct_candidate_rate", 0.050001),
    ],
)
def test_each_gate_miss_fails_closed(field: str, bad_value: object) -> None:
    gate = passing_gate()
    gate[field] = bad_value
    gate["validation_gate_passed"] = False
    audit = control.evaluate_validation_gate(gate)
    assert audit["passed"] is False
    assert field in audit["failed_conditions"]


def test_declared_gate_outcome_must_match_recomputation() -> None:
    gate = passing_gate()
    gate["validation_gate_passed"] = False
    with pytest.raises(control.OperationalFailure) as caught:
        control.evaluate_validation_gate(gate)
    assert caught.value.code == "validation_gate_declaration_mismatch"


def test_gate_requires_complete_vocabulary_and_closed_test() -> None:
    gate = passing_gate()
    gate["all_competitors_covered"] = False
    gate["validation_gate_passed"] = False
    audit = control.evaluate_validation_gate(gate)
    assert "all_competitors_covered" in audit["failed_conditions"]

    gate = passing_gate()
    gate["test_opened"] = True
    gate["validation_gate_passed"] = False
    audit = control.evaluate_validation_gate(gate)
    assert "test_opened" in audit["failed_conditions"]


def test_test_access_state_requires_frozen_authorized_and_unopened() -> None:
    control.require_test_access_state(
        {"frozen": True, "test_authorized": True, "test_opened": False}
    )
    for bad in (
        {"frozen": False, "test_authorized": True, "test_opened": False},
        {"frozen": True, "test_authorized": False, "test_opened": False},
        {"frozen": True, "test_authorized": True, "test_opened": True},
    ):
        with pytest.raises(control.OperationalFailure):
            control.require_test_access_state(bad)


def test_manifest_comparison_detects_add_remove_change_and_touch() -> None:
    initial_aggregate = control.aggregate_file_records({"x": (1, "1", "t1")})
    before = {
        "phase": "before",
        "repository_root": "repo",
        "work_dir": "work",
        "hash_algorithm": "sha256",
        "file_count": 1,
        "total_bytes": 1,
        "aggregate_sha256": initial_aggregate,
        "enumeration_errors": [],
        "files": [
            {
                "relative_path": "x",
                "bytes": 1,
                "sha256": "1",
                "last_write_utc": "t1",
            }
        ],
    }
    identical = {
        "phase": "after",
        "repository_root": "repo",
        "work_dir": "work",
        "hash_algorithm": "sha256",
        "file_count": 1,
        "total_bytes": 1,
        "aggregate_sha256": initial_aggregate,
        "enumeration_errors": [],
        "files": [
            {
                "relative_path": "x",
                "bytes": 1,
                "sha256": "1",
                "last_write_utc": "t1",
            }
        ],
    }
    assert control.compare_manifest_pair(before, identical, label="x")["passed"]

    touched = json.loads(json.dumps(identical))
    touched["files"][0]["last_write_utc"] = "t2"
    touched["aggregate_sha256"] = initial_aggregate
    result = control.compare_manifest_pair(before, touched, label="x")
    assert not result["passed"]
    assert result["changed"] == ["x"]

    added = json.loads(json.dumps(identical))
    added["files"].append(
        {
            "relative_path": "y",
            "bytes": 1,
            "sha256": "2",
            "last_write_utc": "t1",
        }
    )
    added["file_count"] = 2
    added["total_bytes"] = 2
    added["aggregate_sha256"] = control.aggregate_file_records(
        {"x": (1, "1", "t1"), "y": (1, "2", "t1")}
    )
    assert control.compare_manifest_pair(before, added, label="x")["added"] == ["y"]


def test_manifest_comparison_recomputes_declared_aggregate() -> None:
    record = {
        "relative_path": "x",
        "bytes": 1,
        "sha256": "1",
        "last_write_utc": "t1",
    }
    records = {"x": (1, "1", "t1")}
    aggregate = control.aggregate_file_records(records)
    before = {
        "phase": "before",
        "repository_root": "repo",
        "work_dir": "work",
        "hash_algorithm": "sha256",
        "file_count": 1,
        "total_bytes": 1,
        "aggregate_sha256": aggregate,
        "enumeration_errors": [],
        "files": [record],
    }
    after = dict(before)
    after["phase"] = "after"
    assert control.compare_manifest_pair(before, after, label="x")["passed"]
    after = dict(after)
    after["aggregate_sha256"] = "forged"
    with pytest.raises(control.OperationalFailure) as caught:
        control.compare_manifest_pair(before, after, label="x")
    assert caught.value.code == "manifest_aggregate_mismatch"


def test_code_tree_hash_is_deterministic_and_ignores_config(tmp_path: Path) -> None:
    work = tmp_path / "rankbounds_folded_mips_certificate_v1"
    for directory in ("src", "scripts", "tests", "config"):
        (work / directory).mkdir(parents=True)
    (work / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (work / "scripts" / "a.ps1").write_text("$x = 1\n", encoding="utf-8")
    (work / "tests" / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (work / "config" / "state.json").write_text("{}\n", encoding="utf-8")
    first = control.compute_code_tree(work)
    second = control.compute_code_tree(work)
    assert first["sha256"] == second["sha256"]
    (work / "config" / "state.json").write_text('{"changed": true}\n', encoding="utf-8")
    assert control.compute_code_tree(work)["sha256"] == first["sha256"]
    (work / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")
    assert control.compute_code_tree(work)["sha256"] != first["sha256"]


def test_freeze_binding_excludes_only_single_open_mutations() -> None:
    frozen = {
        "frozen": True,
        "test_authorized": True,
        "test_opened": False,
        "selected_rank": 16,
    }
    initial = control.freeze_binding_sha256(frozen)
    frozen["test_opened"] = True
    frozen["test_opened_utc"] = "now"
    assert control.freeze_binding_sha256(frozen) == initial
    frozen["selected_rank"] = 32
    assert control.freeze_binding_sha256(frozen) != initial


def test_atomic_single_open_claim_cannot_be_reused(tmp_path: Path) -> None:
    work = tmp_path / "rankbounds_folded_mips_certificate_v1"
    work.mkdir()
    first = control.claim_single_test_open(
        work,
        runner_relative="scripts/run.py",
        runner_sha256="a" * 64,
    )
    assert first.is_file()
    with pytest.raises(control.OperationalFailure) as caught:
        control.claim_single_test_open(
            work,
            runner_relative="scripts/run.py",
            runner_sha256="a" * 64,
        )
    assert caught.value.code == "single_test_open_already_claimed"


def test_real_input_bindings_pass_without_opening_test_payload() -> None:
    result = control.verify_input_bindings(
        REPO_ROOT,
        WORK_DIR,
        full_model_hash=False,
    )
    assert result["status"] == "pass"
    assert result["source_commit"] == control.SOURCE_COMMIT
    assert result["model"]["sha256"] == control.MODEL_SHA256
    assert result["split"]["test_payload_files_read"] == 0


def test_resume_state_does_not_open_test() -> None:
    state = control.resume_state(REPO_ROOT, WORK_DIR)
    assert state["status"] == "pass"
    assert state["test_payload_files_read"] == 0
    assert state["test_state"] == "closed_not_frozen"

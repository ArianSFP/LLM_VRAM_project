from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.exact_activation_oracle import (
    emit_capability as emit_oracle,
)
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.state_continuity import (
    FINAL_DOWN_Q8_REPLAY_BYTES,
    emit_capability as emit_state_continuity,
)
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.suffix_certificate import (
    StageAuthenticationError,
    authenticate_stage_a,
    emit_capability as emit_suffix,
)


SOURCE = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
MODEL = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_work(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    (work / "config").mkdir(parents=True)
    (work / "runs" / "trace_capability_audit").mkdir(parents=True)
    (work / "config" / "experiment.json").write_text(
        json.dumps({"source_commit": SOURCE, "model_sha256": MODEL}),
        encoding="utf-8",
    )
    (work / "config" / "rigorous_suffix.json").write_text("{}\n", encoding="utf-8")
    (work / "config" / "suffix_depths.json").write_text("{}\n", encoding="utf-8")
    (work / "config" / "state_continuity.json").write_text("{}\n", encoding="utf-8")
    (work / "runs" / "trace_capability_audit" / "summary.json").write_text(
        json.dumps(
            {
                "captured_operator_layers": [39],
                "trace_corpus_aggregate_sha256": "b" * 64,
            }
        ),
        encoding="utf-8",
    )
    return work


def _stage_a_metrics(*, gate_passed: bool = True) -> dict[str, object]:
    return {
        "positions": 32,
        "correct_candidates": 31,
        "coarse_certificates": 2,
        "first_certified_D4": 27,
        "first_certified_D6": 2,
        "first_certified_exact_D": 0,
        "conditional_certification": 1.0,
        "unconditional_certification": 31 / 32,
        "coarse_survivor_p50": 9.0,
        "coarse_survivor_p95": 269.65,
        "coarse_survivor_max": 3532,
        "median_logical_bytes": 4_100_000.0,
        "p95_logical_bytes": 4_600_000.0,
        "containment_failures": 0,
        "false_certificates": 0,
        "_gate": gate_passed,
    }


def _stage_b_metrics(*, gate_passed: bool = True) -> dict[str, object]:
    return {
        "positions": 32,
        "correct_candidates": 30,
        "certificates": 29,
        "conditional_certification": 29 / 30,
        "unconditional_certification": 29 / 32,
        "survivor_p50": 0.0,
        "survivor_p95": 3.0,
        "survivor_max": 12,
        "median_logical_bytes": 51_456.0,
        "p95_logical_bytes": 51_456.0,
        "containment_failures": 0,
        "false_certificates": 0,
        "precision_stage": "coarse_interval",
        "margin_bound_mode": "rowwise_directional_intersection",
        "gate_traffic_contract": "low_memory_actual_full_folded_G_interval_pass",
        "_gate": gate_passed,
    }


def _stage_b_zero_correct_metrics() -> dict[str, object]:
    return {
        "positions": 32,
        "correct_candidates": 0,
        "certificates": 0,
        "conditional_certification": "unavailable_no_correct_candidates",
        "unconditional_certification": 0.0,
        "survivor_p50": 248_319.0,
        "survivor_p95": 248_319.0,
        "survivor_max": 248_319,
        "median_logical_bytes": 4_068_526_336.0,
        "p95_logical_bytes": 4_068_526_336.0,
        "containment_failures": 0,
        "false_certificates": 0,
        "precision_stage": "coarse_then_survivor_D4_D6_DEXACT",
        "refinement_not_executed_projected": 32,
        "margin_bound_mode": "candidate_competitor_scalar_directional",
        "gate_traffic_contract": "low_memory_actual_full_folded_G_interval_pass",
        "_gate": False,
    }


def _write_stage(
    work: Path, run_id: str, selected_key: str, metrics: dict[str, object]
) -> None:
    run = work / "runs" / run_id
    tables = run / "tables"
    tables.mkdir(parents=True)
    table = tables / "result.csv"
    table.write_text("status\ncomplete\n", encoding="utf-8")
    proof = "c" * 64 if run_id == "float16_final_down" else "d" * 64
    gate = bool(metrics.pop("_gate"))
    summary = {
        "status": "complete",
        "source_commit": SOURCE,
        "model_sha": MODEL,
        "positions": 32,
        "sequences": 4,
        "test_opened": False,
        selected_key: metrics,
        "stage_A_gate_passed" if run_id == "float16_final_down" else "stage_B_gate_passed": gate,
        "proof_decision_digest": proof,
        "evidence_boundary_event": {"proof_decision_digest": proof},
        "table_hashes": {table.name: _sha(table)},
    }
    summary_path = run / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    summary_sha = _sha(summary_path)
    (run / "checkpoints").mkdir()
    (run / "checkpoints" / "complete.json").write_text(
        json.dumps({"status": "complete", "summary_sha256": summary_sha}),
        encoding="utf-8",
    )
    (run / "provenance.json").write_text(
        json.dumps({"summary_sha256": summary_sha}), encoding="utf-8"
    )


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_suffix_populates_authenticated_stage_a_k1(tmp_path: Path) -> None:
    work = _base_work(tmp_path)
    _write_stage(work, "float16_final_down", "selected_metrics", _stage_a_metrics())
    summary = emit_suffix(work, "down_only")
    assert summary["numeric_results"] is True
    assert summary["authenticated_completed_K1_result"] is True
    assert summary["partial_numeric_metrics_available"] is True
    assert summary["conditional_rate_available"] is True
    assert summary["K1_status"] == "complete_gate_passed"
    assert summary["K1_source_stage_gate_passed"] is True
    assert summary["K1_suffix_progression_gate_passed"] is False
    assert summary["progression_traffic_basis"] == "logical_proof_payload_bytes_only"
    row = _csv(work / "runs/down_only_suffix/tables/down_suffix_certification.csv")[0]
    assert row["evidence_grade"] == "GRADE_B2_deployable_continuous_suffix_certificate"
    assert row["positions"] == "32"
    assert row["conditional_certification"] == "1.0"
    assert row["complete_vocabulary_status"] == "complete_0_through_248319_exactly_once"


def test_suffix_keeps_numeric_k1_when_completed_gate_failed(tmp_path: Path) -> None:
    work = _base_work(tmp_path)
    _write_stage(
        work,
        "final_moe_scope_sweep",
        "selected_B5",
        _stage_b_metrics(gate_passed=False),
    )
    summary = emit_suffix(work, "complete_moe")
    assert summary["numeric_results"] is True
    assert summary["authenticated_completed_K1_result"] is True
    assert summary["partial_numeric_metrics_available"] is True
    assert summary["conditional_rate_available"] is True
    assert summary["K1_status"] == "complete_gate_failed"
    assert summary["K1_stage_gate_passed"] is False
    assert summary["K1_source_stage_gate_passed"] is False
    assert summary["K1_suffix_progression_gate_passed"] is True
    row = _csv(
        work / "runs/complete_moe_suffix/tables/full_moe_suffix_certification.csv"
    )[0]
    assert row["positions"] == "32"
    assert row["status"] == "complete_gate_failed"


def test_suffix_preserves_undefined_conditional_rate_for_zero_correct_candidates(
    tmp_path: Path,
) -> None:
    work = _base_work(tmp_path)
    _write_stage(
        work,
        "final_moe_scope_sweep",
        "selected_B5",
        _stage_b_zero_correct_metrics(),
    )
    summary = emit_suffix(work, "complete_moe")
    assert summary["numeric_results"] is False
    assert summary["authenticated_completed_K1_result"] is True
    assert summary["partial_numeric_metrics_available"] is True
    assert summary["conditional_rate_available"] is False
    assert summary["K1_status"] == "complete_gate_failed"
    assert summary["K1_metrics"]["correct_candidates"] == 0
    assert (
        summary["K1_metrics"]["conditional_certification"]
        == "unavailable_no_correct_candidates"
    )
    assert summary["K1_metrics"]["certificates"] == 0
    assert (
        summary["K1_metrics"]["first_clear_summary"]
        == "not_executed_projected_due_to_survivor_traffic_stop"
    )
    assert summary["K1_suffix_progression_gate_passed"] is False


def test_oracle_blocks_cleanly_on_zero_correct_failed_stage_b(tmp_path: Path) -> None:
    work = _base_work(tmp_path)
    _write_stage(
        work,
        "final_moe_scope_sweep",
        "selected_B5",
        _stage_b_zero_correct_metrics(),
    )
    summary = emit_oracle(work)
    assert summary["stage_C_gate_state"] == "blocked_stage_B_gate_failed"
    assert summary["numeric_K1_reference_results"] is False


def test_stage_authentication_rejects_declared_table_tampering(tmp_path: Path) -> None:
    work = _base_work(tmp_path)
    _write_stage(work, "float16_final_down", "selected_metrics", _stage_a_metrics())
    (work / "runs/float16_final_down/tables/result.csv").write_text(
        "status\ntampered\n", encoding="utf-8"
    )
    with pytest.raises(StageAuthenticationError, match="table hash differs"):
        authenticate_stage_a(work)


def test_oracle_distinguishes_pending_and_failed_stage_b(tmp_path: Path) -> None:
    pending_work = _base_work(tmp_path / "pending")
    pending = emit_oracle(pending_work)
    assert pending["stage_C_gate_state"] == "pending_stage_B_execution"
    pending_rows = _csv(
        pending_work / "runs/exact_activation_oracle/tables/exact_activation_oracle_by_depth.csv"
    )
    assert {row["status"] for row in pending_rows if row["suffix_depth"] == "1"} == {
        "pending_stage_B_execution"
    }

    failed_work = _base_work(tmp_path / "failed")
    _write_stage(
        failed_work,
        "final_moe_scope_sweep",
        "selected_B5",
        _stage_b_metrics(gate_passed=False),
    )
    failed = emit_oracle(failed_work)
    assert failed["stage_C_gate_state"] == "blocked_stage_B_gate_failed"
    assert failed["numeric_K1_reference_results"] is False


def test_oracle_populates_only_authenticated_k1_metrics_after_gate(tmp_path: Path) -> None:
    work = _base_work(tmp_path)
    _write_stage(work, "float16_final_down", "selected_metrics", _stage_a_metrics())
    _write_stage(
        work,
        "final_moe_scope_sweep",
        "selected_B5",
        _stage_b_metrics(gate_passed=True),
    )
    summary = emit_oracle(work)
    assert summary["stage_C_authorized"] is True
    assert summary["numeric_K1_reference_results"] is True
    assert summary["numeric_oracle_signed_effect_results"] is False
    rows = _csv(
        work / "runs/exact_activation_oracle/tables/exact_activation_oracle_by_depth.csv"
    )
    k1 = {row["uncertainty_scope"]: row for row in rows if row["suffix_depth"] == "1"}
    assert all(row["evidence_grade"] == "GRADE_B1_exact_activation_local_certificate" for row in k1.values())
    assert k1["down_residual_only"]["first_clear_stage"].startswith("{'D0': 2")
    assert (
        k1["complete_routed_moe"]["first_clear_stage"]
        == "not_available_stage_B_has_no_progressive_D_precision_cascade"
    )
    assert all(
        row["exact_local_signed_effect"] == "unavailable_not_recorded_by_source_stage"
        for row in k1.values()
    )
    assert all(row["positions"].startswith("unavailable") for row in rows if int(row["suffix_depth"]) >= 2)


def test_state_continuity_emits_authenticated_final_down_local_replay_accounting(
    tmp_path: Path,
) -> None:
    work = _base_work(tmp_path)
    _write_stage(work, "float16_final_down", "selected_metrics", _stage_a_metrics())
    summary = emit_state_continuity(work)
    rows = _csv(work / "runs/state_continuity/tables/replay_accounting.csv")

    assert summary["numeric_accounting_results"] is True
    assert summary["numeric_chain_results"] is False
    assert summary["accounting_scope"] == "final_down_local_periodic_replay"
    assert summary["complete_Q8_final_down_replay_bytes"] == FINAL_DOWN_Q8_REPLAY_BYTES
    assert [int(row["chain_depth"]) for row in rows] == [1, 2, 4, 8, 16]
    assert all(row["evidence_grade"] == "NOT_APPLICABLE" for row in rows)
    assert all(row["accounting_only"] == "True" for row in rows)
    assert all(row["whole_model_backend_performance"] == "False" for row in rows)
    assert all(row["rigorous_H_gt_1_state_propagation"] == "False" for row in rows)
    for row in rows:
        depth = int(row["chain_depth"])
        expected = 4_100_000.0 + FINAL_DOWN_Q8_REPLAY_BYTES / depth
        assert float(row["average_bytes_per_token"]) == pytest.approx(expected)


def test_state_continuity_keeps_pending_or_tampered_stage_a_unavailable(
    tmp_path: Path,
) -> None:
    pending = _base_work(tmp_path / "pending")
    pending_summary = emit_state_continuity(pending)
    pending_rows = _csv(pending / "runs/state_continuity/tables/replay_accounting.csv")
    assert pending_summary["numeric_accounting_results"] is False
    assert pending_summary["stage_A_authentication"] == "PENDING"
    assert all(row["average_bytes_per_token"] == "unavailable" for row in pending_rows)
    assert all(row["evidence_grade"] == "NOT_APPLICABLE" for row in pending_rows)

    tampered = _base_work(tmp_path / "tampered")
    _write_stage(tampered, "float16_final_down", "selected_metrics", _stage_a_metrics())
    (tampered / "runs/float16_final_down/tables/result.csv").write_text(
        "status\ntampered\n", encoding="utf-8"
    )
    tampered_summary = emit_state_continuity(tampered)
    tampered_rows = _csv(tampered / "runs/state_continuity/tables/replay_accounting.csv")
    assert tampered_summary["numeric_accounting_results"] is False
    assert tampered_summary["stage_A_authentication"] == "AUTHENTICATION_FAILED"
    assert all(row["average_bytes_per_token"] == "unavailable" for row in tampered_rows)
    assert all(
        row["source_stage_authentication"] == "AUTHENTICATION_FAILED"
        for row in tampered_rows
    )

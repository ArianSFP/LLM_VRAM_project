from __future__ import annotations

import math
import hashlib
import json
import csv
from pathlib import Path
import tempfile

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.accounting import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    candidate_agreement,
    cluster_bootstrap,
    expert_projection_storage_bytes,
    percentile,
)
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.reporting import (
    CANONICAL_EVIDENCE_GRADES,
    GRADE_A,
    GRADE_B,
    GRADE_B2,
    FLOAT16_CANDIDATE_MAJOR_MODEL_MULTIPLE,
    FLOAT16_CANDIDATE_MAJOR_TIB,
    FOLDED_G_F64_PASS_BYTES,
    MAX_STORAGE_SWEEP_TIB,
    NOT_APPLICABLE,
    RunState,
    TABLE_SOURCES,
    WHOLE_MODEL_ROUTED_MOE_SIX_BIT_BYTES,
    _accounting_only_whole_model_impact,
    _authenticated_replay_optimum,
    _authenticated_k1_handoff,
    _normalise_result_rows,
    _report_markdown,
    _stage_a_reporting_gate,
    _svg,
    _write_csv,
    authenticate_run,
)


def _completed_stage_a(
    *, median_page_bytes: float, p95_page_bytes: float, median_logical_bytes: float = 4_000_000
) -> RunState:
    return RunState(
        "float16_final_down",
        "COMPLETE_ARTIFACT_SCIENTIFIC_RESULT",
        "authenticated",
        {
            "status": "complete",
            "selected_encoding": "FLOAT16_UPWARD",
            "stage_A_gate_passed": True,
            "stage_A_gate_checks": {
                "decoded_underestimates_zero": True,
                "containment_failures_zero": True,
                "false_certificates_zero": True,
                "conditional_certification_at_least_0_95": True,
                "median_below_six_bit_final_down": True,
                "p95_below_Q8_final_down": True,
            },
            "selected_metrics": {
                "norm_encoding": "FLOAT16_UPWARD",
                "conditional_certification": 1.0,
                "containment_failures": 0,
                "false_certificates": 0,
                "median_logical_bytes": median_logical_bytes,
                "p95_logical_bytes": 4_500_000,
                "median_page_bytes": median_page_bytes,
                "p95_page_bytes": p95_page_bytes,
            },
            "encodings": [
                {
                    "norm_encoding": "FLOAT16_UPWARD",
                    "conditional_certification": 1.0,
                }
            ],
        },
        "a" * 64,
        (),
        "SCIENTIFIC_GATE_PASSED",
    )


def _pending_stage_b() -> RunState:
    return RunState(
        "final_moe_scope_sweep", "PENDING", "not started", None, None, ()
    )


def test_percentile_matches_linear_definition() -> None:
    assert percentile([0.0, 10.0], 0.95) == 9.5
    assert percentile([2.0], 0.5) == 2.0


def test_whole_sequence_cluster_bootstrap_is_deterministic() -> None:
    rows = [
        {"sequence": "a", "candidate_correct": True},
        {"sequence": "a", "candidate_correct": False},
        {"sequence": "b", "candidate_correct": True},
    ]
    first = cluster_bootstrap(rows, candidate_agreement, replicates=200, seed=BOOTSTRAP_SEED)
    second = cluster_bootstrap(rows, candidate_agreement, replicates=200, seed=BOOTSTRAP_SEED)
    assert first == second
    assert first[0] == 2 / 3
    assert 0 <= first[1] <= first[2] <= 1


def test_full_projection_storage_coefficient_count() -> None:
    # 40 * 256 * (2048 + 2048 + 512) * rank * two bytes.
    assert expert_projection_storage_bytes(8) == 40 * 256 * 4608 * 8 * 2


def test_declared_bootstrap_contract() -> None:
    assert BOOTSTRAP_REPLICATES == 2000
    assert BOOTSTRAP_SEED == 20260730


def test_genuine_run_table_hash_and_completion_marker_are_fail_closed() -> None:
    local_tmp = Path(__file__).resolve().parents[1] / "tmp"
    local_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="report-auth-", dir=local_tmp) as directory:
        temp_root = Path(directory)
        run = temp_root / "runs" / "float16_final_down"
        (run / "tables").mkdir(parents=True)
        (run / "checkpoints").mkdir()
        table = run / "tables" / "result.csv"
        table.write_text("status\nCOMPLETE\n", encoding="utf-8")
        table_hash = hashlib.sha256(table.read_bytes()).hexdigest()
        summary = {"status": "complete", "table_hashes": {"result.csv": table_hash}}
        summary_path = run / "summary.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        summary_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
        (run / "checkpoints" / "complete.json").write_text(
            json.dumps({"status": "complete", "summary_sha256": summary_hash}), encoding="utf-8"
        )

        authenticated = authenticate_run(temp_root, "float16_final_down")
        assert authenticated.status == "COMPLETE_ARTIFACT_SCIENTIFIC_RESULT"
        assert authenticated.complete
        table.write_text("status\nTAMPERED\n", encoding="utf-8")
        state = authenticate_run(temp_root, "float16_final_down")
        assert state.status == "BLOCKED"
        assert "hash mismatch" in state.reason


def test_published_rows_have_canonical_grade_and_common_identifiers() -> None:
    heldout = _normalise_result_rows(
        [
            {
                "run_id": "heldout_preflight",
                "evidence_grade": "CONTROLLED_SYNTHETIC_PREFLIGHT_NOT_SCIENTIFIC_EVIDENCE",
            }
        ],
        "heldout_preflight.csv",
    )[0]
    assert heldout["evidence_grade"] == NOT_APPLICABLE
    assert heldout["competitor_count"] == "NOT_APPLICABLE"
    assert heldout["projection"] == "NOT_APPLICABLE"

    storage = _normalise_result_rows(
        [{"evidence_grade": "static_authenticated_geometry_not_certificate"}],
        "storage_budget_pareto.csv",
    )[0]
    assert storage["evidence_grade"] == NOT_APPLICABLE
    assert storage["projection"] == "NOT_APPLICABLE"

    nominal = _normalise_result_rows(
        [{"evidence_grade": "GRADE_B_nominal_adjoint_oracle"}],
        "adjoint_basis_comparison.csv",
    )[0]
    assert nominal["evidence_grade"] == GRADE_B

    for row in (heldout, storage, nominal):
        assert row["evidence_grade"] in CANONICAL_EVIDENCE_GRADES


def test_baseline_candidate_agreement_is_grade_a_and_certificate_is_grade_b2() -> None:
    rows = _normalise_result_rows(
        [
            {"metric": "validation_candidate_agreement", "evidence_grade": "authenticated_source_result"},
            {"metric": "float32_width512_complete_cascade", "evidence_grade": "authenticated_source_result"},
            {"metric": "corpus_counts", "evidence_grade": "authenticated_source_result"},
        ],
        "baseline_reproduction.csv",
    )
    assert [row["evidence_grade"] for row in rows] == [GRADE_A, GRADE_B2, NOT_APPLICABLE]


def test_csv_writer_enforces_contract_fields() -> None:
    local_tmp = Path(__file__).resolve().parents[1] / "tmp"
    local_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="report-schema-", dir=local_tmp) as directory:
        output = Path(directory) / "heldout_preflight.csv"
        _write_csv(output, [{"run_id": "synthetic", "evidence_grade": "NOT_APPLICABLE"}])
        with output.open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        assert "competitor_count" in row
        assert "projection" in row
        assert row["evidence_grade"] == NOT_APPLICABLE


def test_unrun_plot_is_not_labelled_grade_b2() -> None:
    local_tmp = Path(__file__).resolve().parents[1] / "tmp"
    local_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="report-plot-", dir=local_tmp) as directory:
        output = Path(directory) / "blocked.svg"
        _svg(
            output,
            "Unrun stage",
            [],
            [],
            metadata="evidence=NOT_APPLICABLE | split=validation",
            unit="value",
            blocker="prerequisite unavailable",
            unavailable_status="BLOCKED / NOT RUN",
        )
        text = output.read_text(encoding="utf-8")
        assert "evidence=NOT_APPLICABLE" in text
        assert "GRADE_B2" not in text


def test_pending_stage_verdicts_are_not_reported_as_blocked() -> None:
    states = {
        "float16_final_down": RunState(
            "float16_final_down", "PENDING", "run in progress", None, None, ()
        ),
        "final_moe_scope_sweep": RunState(
            "final_moe_scope_sweep", "PENDING", "not started", None, None, ()
        ),
    }
    report = _report_markdown(states)
    assert "FLOAT16 FINAL-DOWN: **NOT_EVALUATED** - PENDING" in report
    assert "COMPLETE FINAL-MoE: **NOT_EVALUATED** - PENDING" in report
    assert all(ord(character) < 128 for character in report)


def test_stage_a_verdict_uses_emitted_logical_gate_not_page_diagnostic() -> None:
    stage_a = _completed_stage_a(
        median_page_bytes=4_292_608,
        p95_page_bytes=12_881_100.8,
    )
    gate = _stage_a_reporting_gate(stage_a)
    assert gate["progression_gate_traffic_kind"] == "LOGICAL_PROOF_PAYLOAD_BYTES"
    assert gate["source_emitted_logical_gate_passed"] is True
    assert gate["concrete_page_traffic_role"] == "DIAGNOSTIC_ONLY"
    assert gate["concrete_page_diagnostic_controls_progression"] is False
    assert gate["concrete_page_diagnostic_below_both_references"] is False
    assert gate["verdict"] == "PROMISING"

    report = _report_markdown(
        {
            "float16_final_down": stage_a,
            "final_moe_scope_sweep": _pending_stage_b(),
        }
    )
    assert "FLOAT16 FINAL-DOWN: **PROMISING**" in report
    assert "logical-payload progression gate: **True**" in report
    assert "Concrete-page comparison: **False**" in report
    assert "diagnostic only; it does not control progression or this verdict" in report
    assert "3.81 MiB" in report  # selected logical median
    assert "4.09 MiB" in report  # selected concrete-page median
    assert "12.28 MiB" in report  # selected concrete-page p95


def test_stage_a_marginal_when_authenticated_logical_gate_fails_even_if_pages_pass() -> None:
    stage_a = _completed_stage_a(
        median_page_bytes=5_000_000,
        p95_page_bytes=8_000_000,
    )
    gate = _stage_a_reporting_gate(stage_a)
    assert gate["concrete_page_diagnostic_below_both_references"] is True
    assert gate["verdict"] == "PROMISING"

    assert isinstance(stage_a.summary, dict)
    stage_a.summary["stage_A_gate_passed"] = False
    gate = _stage_a_reporting_gate(stage_a)
    assert gate["concrete_page_diagnostic_below_both_references"] is True
    assert gate["verdict"] == "MARGINAL"


def test_authenticated_replay_optimum_is_accounting_only() -> None:
    stage_a = _completed_stage_a(
        median_page_bytes=4_292_608,
        p95_page_bytes=12_881_100.8,
        median_logical_bytes=3_992_880,
    )
    state = RunState(
        "state_continuity",
        "COMPLETE_ARTIFACT_BLOCKED_SCIENCE",
        "authenticated",
        {
            "status": "blocked_beyond_single_exact_checkpoint",
            "numeric_accounting_results": True,
            "numeric_chain_results": False,
            "accounting_scope": "final_down_local_periodic_replay",
            "stage_A_authentication": "AUTHENTICATED_COMPLETE",
            "accounting_is_whole_model_backend_performance": False,
            "accounting_is_rigorous_H_gt_1_state_propagation": False,
            "selected_median_proof_bytes": 3_992_880,
            "complete_Q8_final_down_replay_bytes": 8_912_896,
            "replay_depths": [1, 2, 4, 8, 16],
        },
        "b" * 64,
        ("state_continuity.csv", "replay_accounting.csv"),
        "SCIENTIFIC_STAGE_BLOCKED",
    )
    states = {
        "float16_final_down": stage_a,
        "final_moe_scope_sweep": _pending_stage_b(),
        "state_continuity": state,
    }
    optimum = _authenticated_replay_optimum(states)
    assert optimum["status"] == "AUTHENTICATED_ACCOUNTING_ONLY"
    assert optimum["best_tested_H"] == 16
    assert optimum["best_tested_average_bytes_per_token"] == 4_549_936
    assert optimum["state_feasibility_evidence"] is False
    assert optimum["backend_performance_evidence"] is False

    report = _report_markdown(states)
    assert "best tested H=16" in report
    assert "4,549,936 bytes" in report
    assert "not evidence that hidden/KV state remains feasible" in report
    assert "not measured backend performance" in report


def test_replay_optimum_fails_closed_for_stale_or_unauthenticated_output() -> None:
    stage_a = _completed_stage_a(
        median_page_bytes=4_292_608,
        p95_page_bytes=12_881_100.8,
        median_logical_bytes=3_992_880,
    )
    state = RunState(
        "state_continuity",
        "COMPLETE_ARTIFACT_BLOCKED_SCIENCE",
        "authenticated",
        {
            "numeric_accounting_results": True,
            "numeric_chain_results": False,
            "accounting_scope": "final_down_local_periodic_replay",
            "stage_A_authentication": "AUTHENTICATED_COMPLETE",
            "accounting_is_whole_model_backend_performance": False,
            "accounting_is_rigorous_H_gt_1_state_propagation": False,
            "selected_median_proof_bytes": 4_000_000,  # stale Stage-A value
            "complete_Q8_final_down_replay_bytes": 8_912_896,
            "replay_depths": [1, 2, 4, 8, 16],
        },
        "b" * 64,
        ("replay_accounting.csv",),
        "SCIENTIFIC_STAGE_BLOCKED",
    )
    result = _authenticated_replay_optimum(
        {"float16_final_down": stage_a, "state_continuity": state}
    )
    assert result["status"] == "NOT_AVAILABLE"
    assert result["state_feasibility_evidence"] is False


def test_completed_blocked_capability_is_not_plain_complete() -> None:
    local_tmp = Path(__file__).resolve().parents[1] / "tmp"
    local_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="report-capability-", dir=local_tmp) as directory:
        temp_root = Path(directory)
        run = temp_root / "runs" / "exact_activation_oracle"
        (run / "tables").mkdir(parents=True)
        (run / "tables" / "oracle.csv").write_text("status\nblocked\n", encoding="utf-8")
        (run / "summary.json").write_text(
            json.dumps(
                {
                    "schema": "rankbounds-exact-activation-oracle-capability-v1",
                    "status": "blocked_beyond_K1",
                    "numeric_K1_reference_results": False,
                }
            ),
            encoding="utf-8",
        )
        state = authenticate_run(temp_root, "exact_activation_oracle")
        assert state.complete
        assert state.status == "COMPLETE_ARTIFACT_BLOCKED_SCIENCE"
        assert state.scientific_outcome == "SCIENTIFIC_STAGE_BLOCKED"


def test_k1_handoff_requires_source_summary_hash_binding() -> None:
    source = RunState(
        "float16_final_down",
        "COMPLETE_ARTIFACT_SCIENTIFIC_RESULT",
        "authenticated",
        {"status": "complete"},
        "a" * 64,
        (),
        "SCIENTIFIC_GATE_PASSED",
    )
    metrics = {
        "positions": 32,
        "correct_candidates": 31,
        "conditional_certification": 1.0,
        "unconditional_certification": 31 / 32,
        "median_proof_bytes": 4_000_000,
        "p95_proof_bytes": 4_500_000,
        "proof_six_bit_ratio": 4_000_000 / 6_291_520,
        "containment_failures": 0,
        "false_certificates": 0,
    }
    suffix_summary = {
        "numeric_results": True,
        "K1_metrics": metrics,
        "authenticated_source_stage": "float16_final_down",
        "authenticated_source_stage_summary_sha256": "a" * 64,
    }
    suffix = RunState(
        "down_only_suffix",
        "COMPLETE_ARTIFACT_PARTIAL_SCIENCE",
        "authenticated",
        suffix_summary,
        "b" * 64,
        (),
        "AUTHENTICATED_K1_NUMERIC_K2_PLUS_BLOCKED",
    )
    states = {"float16_final_down": source, "down_only_suffix": suffix}
    assert _authenticated_k1_handoff(
        states, suffix_run="down_only_suffix", source_run="float16_final_down"
    ) == metrics
    suffix_summary["authenticated_source_stage_summary_sha256"] = "c" * 64
    assert _authenticated_k1_handoff(
        states, suffix_run="down_only_suffix", source_run="float16_final_down"
    ) is None


def test_static_and_whole_model_accounting_boundaries() -> None:
    assert 28.7 < FLOAT16_CANDIDATE_MAJOR_TIB < 28.8
    assert 855 < FLOAT16_CANDIDATE_MAJOR_MODEL_MULTIPLE < 856
    assert FLOAT16_CANDIDATE_MAJOR_TIB > MAX_STORAGE_SWEEP_TIB
    assert WHOLE_MODEL_ROUTED_MOE_SIX_BIT_BYTES == 40 * 18_874_560
    stage = RunState(
        "float16_final_down",
        "COMPLETE_ARTIFACT_SCIENTIFIC_RESULT",
        "authenticated",
        {"selected_metrics": {"median_logical_bytes": 4_000_000}},
        "d" * 64,
        (),
        "SCIENTIFIC_GATE_PASSED",
    )
    impact = _accounting_only_whole_model_impact(stage)
    assert impact["stage_A_final_down_savings_bytes"] == 2_291_520
    assert impact["multilayer_elimination_established"] is False


def test_report_discloses_stage_b_low_memory_gate_contract() -> None:
    states = {
        "float16_final_down": RunState(
            "float16_final_down", "PENDING", "run in progress", None, None, ()
        ),
        "final_moe_scope_sweep": RunState(
            "final_moe_scope_sweep", "PENDING", "not started", None, None, ()
        ),
    }
    report = _report_markdown(states)
    assert "charges one complete cache-cold binary64 folded-G interval pass" in report
    assert f"{FOLDED_G_F64_PASS_BYTES:,} bytes" in report
    assert "hypothetical projection and cannot pass the executed gate" in report
    assert "outside the declared 100x sweep" in report
    assert "28.720 TiB" in report


def test_final_report_traffic_aggregates_survivor_refinement_rows() -> None:
    assert (
        "final_moe_scope_sweep",
        "final_moe_survivor_direct_d_results.csv",
    ) in TABLE_SOURCES["final_moe_traffic.csv"]

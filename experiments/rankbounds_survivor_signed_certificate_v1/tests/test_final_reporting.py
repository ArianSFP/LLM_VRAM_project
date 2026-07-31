from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from final_reporting import (  # noqa: E402
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    DIRECT_D_STAGE_ORDER,
    GENUINE_SCHEMA,
    GENUINE_TABLES,
    MODEL_SHA256,
    REQUIRED_PLOTS,
    REQUIRED_TABLES,
    SOURCE_COMMIT,
    _question_answers,
    _summary_metrics,
    clustered_bootstrap,
    generate_report,
)
from reporting import validate_evidence_row  # noqa: E402


def test_required_inventory_covers_every_named_deliverable() -> None:
    assert len(REQUIRED_TABLES) == 38
    assert len(set(REQUIRED_TABLES)) == 38
    assert "oracle_reclassification.csv" in REQUIRED_TABLES
    assert "soundness_audit.csv" in REQUIRED_TABLES
    assert len(REQUIRED_PLOTS) == 23
    assert "validation_vs_frozen_test.svg" in REQUIRED_PLOTS


def test_oracle_row_cannot_be_relabelled_grade_b2() -> None:
    with pytest.raises(ValueError, match="oracle"):
        validate_evidence_row(
            {
                "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
                "bound_family": "activation_contracted_oracle",
                "full_vocabulary_status": "complete",
            }
        )


def test_grade_b2_requires_full_vocabulary() -> None:
    with pytest.raises(ValueError, match="complete vocabulary"):
        validate_evidence_row(
            {
                "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
                "bound_family": "direct_pair_l2",
                "full_vocabulary_status": "top_k_only",
            }
        )


def test_cluster_bootstrap_is_sequence_clustered_and_deterministic() -> None:
    rows = [
        {"sequence": "a", "value": 0.0},
        {"sequence": "a", "value": 0.0},
        {"sequence": "b", "value": 1.0},
        {"sequence": "b", "value": 1.0},
    ]
    first = clustered_bootstrap(rows, lambda row: row["value"], lambda values: sum(values) / len(values), replicates=200, seed=BOOTSTRAP_SEED)
    second = clustered_bootstrap(rows, lambda row: row["value"], lambda values: sum(values) / len(values), replicates=200, seed=BOOTSTRAP_SEED)
    assert first == second
    assert first["sequence_clusters"] == 2
    assert first["estimate"] == 0.5


def test_production_bootstrap_contract_is_predeclared() -> None:
    assert BOOTSTRAP_REPLICATES == 2000
    assert BOOTSTRAP_SEED == 20260730


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _make_report_workspace(root: Path) -> Path:
    (root / "runs/expert_side_factor/tables").mkdir(parents=True)
    (root / "runs/deployable_vocabulary_scan/tables").mkdir(parents=True)
    (root / "runs/evidence_audit/tables").mkdir(parents=True)
    (root / "runs/baseline_reproduction/tables").mkdir(parents=True)
    for run_id, payload in {
        "expert_side_factor": {"status": "pass", "centre_identity": True},
        "deployable_vocabulary_scan": {
            "status": "pass",
            "containment_failures": 0,
            "false_certificates": 0,
            "median_coarse_survivors": 5,
            "p95_coarse_survivors": 90,
            "maximum_coarse_survivors": 1000,
            "conditional_coarse_certificate_rate": 0.1,
            "unconditional_coarse_certificate_rate": 0.09,
        },
        "evidence_audit": {
            "status": "pass_with_required_reclassification",
            "headline": {
                "evidence_correction_verdict": "ORACLE_RECLASSIFICATION_REQUIRED",
                "reclassified_headlines": {"old_width_one": {"conditional": 0.38}},
            },
        },
        "baseline_reproduction": {"trace_sha256": "trace", "status": "pass"},
    }.items():
        path = root / "runs" / run_id / "summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    common = {
        "run_id": "deployable_vocabulary_scan",
        "source_commit": "source",
        "model_sha": "model",
        "trace_sha": "trace",
        "split": "validation",
        "sequence": "s0",
        "token_position": 1,
        "candidate": 7,
        "competitor": "complete_vocabulary",
        "expert": "selected_8",
        "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
        "factorisation": "output_head_basis",
        "rank": 4,
        "bound_family": "direct_pair_l2",
        "block_width": "not_applicable",
        "metric_id": "not_applicable",
        "column_count": 0,
        "D_precision/correction_count": "D0",
        "full_vocabulary_status": "complete",
        "containment_status": "contained",
        "status": "measured",
        "survivors": 5,
    }
    _write_csv(root / "runs/deployable_vocabulary_scan/tables/full_vocabulary_survivors.csv", [common])
    _write_csv(root / "runs/deployable_vocabulary_scan/tables/full_vocabulary_scan.csv", [common])
    _write_csv(root / "runs/evidence_audit/tables/oracle_reclassification.csv", [{**common, "evidence_grade": "GRADE_B_activation_contracted_oracle", "bound_family": "activation_contracted_oracle"}])
    return root


def test_report_emits_complete_inventory_and_explicit_not_run(tmp_path: Path) -> None:
    work = _make_report_workspace(tmp_path / "work")
    summary = generate_report(work, require_genuine=False)
    assert summary["table_count"] == 38
    assert summary["plot_count"] == 23
    assert summary["evidence_correction"]["verdict"] == "ORACLE_RECLASSIFICATION_REQUIRED"
    assert not summary["deployment_contract_gate"]["passed"]
    assert not summary["continuation_gate"]["passed"]  # payload economics missing
    assert not summary["final_validation_gate"]["passed"]
    assert summary["test_opened"] is False
    table = work / "runs/final_report/tables/direct_d_survivor_results.csv"
    rows = list(csv.DictReader(table.open(encoding="utf-8")))
    assert rows[0]["status"] == "not_run"
    assert rows[0]["reason"]
    assert (work / "REPORT.md").is_file()
    assert (work / "STATUS.md").is_file()
    assert len(list((work / "runs/final_report/plots").glob("*.svg"))) == 23


def test_report_refuses_to_run_before_genuine_outputs(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="genuine outputs"):
        generate_report(tmp_path / "work")


def _actual_common(**updates: object) -> dict[str, object]:
    row: dict[str, object] = {
        "run_id": "genuine_validation",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "trace_sha": "trace",
        "split": "validation",
        "sequence": "all_4_sequences",
        "token_position": "",
        "candidate": "rank_zero_shadow",
        "competitor": "complete_vocabulary",
        "expert": "selected_8",
        "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
        "factorisation": "folded_uniform_true_T_columns",
        "rank": 16,
        "bound_family": "expert_operator_block_l2_plus_relation_enclosure",
        "block_width": 128,
        "metric_id": "",
        "column_count": "",
        "d_precision_or_correction_count": "",
        "full_vocabulary_status": "complete",
        "containment_status": "contained",
        "interval_complete_arithmetic": True,
        "authenticated_records": True,
        "test_opened": False,
        "status": "measured",
        "reason": "",
    }
    row.update(updates)
    return row


def _actual_not_run(stage: str) -> dict[str, object]:
    return _actual_common(
        evidence_grade="not_evaluated",
        competitor="not_applicable",
        factorisation="not_run",
        bound_family=stage,
        full_vocabulary_status="not_run",
        containment_status="not_run",
        interval_complete_arithmetic=False,
        authenticated_records=False,
        status="not_run",
        reason=f"{stage} deliberately not run",
    )


def _make_actual_schema_workspace(root: Path) -> Path:
    tables = root / "runs/genuine_validation/tables"
    tables.mkdir(parents=True)
    (root / "config").mkdir(parents=True)
    (root / "config/direct_d.json").write_text(
        json.dumps({"expert_weight_precision_fallback": False}), encoding="utf-8"
    )

    scan_rows: list[dict[str, object]] = []
    for index in range(32):
        scan_rows.append(
            _actual_common(
                sequence=f"seq{index // 8}",
                token_position=index % 8,
                candidate=100 + index,
                candidate_correct=index != 31,
                grade_b2_certificate=index < 16,
                survivor_count=0 if index < 16 else 2,
                logical_bytes=100,
                pages_4k=1,
                rows_covered=248_320,
                competitor_rows_covered=248_319,
                containment_failures=0,
                false_certificate=False,
            )
        )

    best = _actual_common(
        positions=32,
        correct_candidates=31,
        grade_b2_certificates=16,
        conditional_certificate_rate=16 / 31,
        unconditional_certificate_rate=0.5,
        median_survivors=1.0,
        p95_survivors=2.0,
        maximum_survivors=2,
        containment_failures=0,
        false_certificates=0,
        status="complete",
    )
    selection = {
        **best,
        "selected": True,
        "operator_continuation_gate": True,
        "continuation_gate": True,
        "final_gate": True,
    }

    column_rows: list[dict[str, object]] = []
    for index in range(16, 32):
        for count in (0, 2):
            column_rows.append(
                _actual_common(
                    sequence=f"seq{index // 8}",
                    token_position=index % 8,
                    candidate=100 + index,
                    competitor="survivor_set",
                    column_count=count,
                    survivors_entering=2,
                    survivors_remaining=2,
                    survivor_reduction=0,
                    logical_bytes=count * 248_320 * 8,
                    full_vocabulary_status=(
                        "complete_via_prior_scan_plus_refined_survivors"
                    ),
                )
            )

    direct_rows: list[dict[str, object]] = []
    for index in range(32):
        token_fields = {
            "sequence": f"seq{index // 8}",
            "token_position": index % 8,
            "candidate": 100 + index,
            "competitor": "survivor_set",
            "factorisation": "direct_D",
            "rank": 0,
            "survivors_entering": 0 if index < 16 else 2,
        }
        if index < 16:
            direct_rows.append(
                _actual_common(
                    **token_fields,
                    d_precision_or_correction_count="D0",
                    survivors_remaining=0,
                    token_certified=True,
                    logical_bytes=0,
                )
            )
            continue
        for stage in DIRECT_D_STAGE_ORDER:
            if index < 24:
                remaining = 0
            elif index < 28:
                remaining = 0 if DIRECT_D_STAGE_ORDER.index(stage) >= DIRECT_D_STAGE_ORDER.index("6") else 2
            elif index < 31:
                remaining = 0 if stage == "exact_interval" else 2
            else:
                remaining = 2
            direct_rows.append(
                _actual_common(
                    **token_fields,
                    d_precision_or_correction_count=stage,
                    survivors_remaining=remaining,
                    token_certified=remaining == 0,
                    logical_bytes=10,
                )
            )

    refined_rows = [
        _actual_common(
            sequence=f"seq{index // 8}",
            token_position=index % 8,
            candidate=100 + index,
            competitor=200_000 + offset,
            bound_family="width_one",
            lower_endpoint=1.0 if offset == 0 else -1.0,
        )
        for index in range(16, 32)
        for offset in range(2)
    ]
    holder_rows = [
        _actual_common(
            sequence="seq2",
            token_position=0,
            candidate=116,
            competitor=200_000,
            expert=3,
            bound_family="holder_family",
            holder_p="p2",
            holder_bound=1.0,
        )
    ]
    multi_rows = [
        _actual_common(
            evidence_grade="GRADE_A_empirical_shadow_agreement",
            candidate_set_size=count,
            target_containment=31 + int(count > 1),
            certification_status=(
                "evaluated_top1" if count == 1 else "not_run_full_candidate_proofs"
            ),
            full_vocabulary_status="complete" if count == 1 else "not_run",
            containment_status="contained" if count == 1 else "not_run",
            interval_complete_arithmetic=count == 1,
            authenticated_records=count == 1,
        )
        for count in (1, 2, 4, 8)
    ]
    projected = 248_320 * 248_320 * 16 * 4
    storage_rows = [
        _actual_common(
            evidence_grade="accounting",
            bound_family="candidate_major_G_block_norms_float32_upward",
            projected_all_candidates_bytes=projected,
            pages_4k=(projected + 4095) // 4096,
            full_vocabulary_status="projected_complete_database",
        )
    ]
    factor_inventory = [
        _actual_common(
            evidence_grade="GRADE_B_oracle_or_incomplete_geometry",
            construction="true_T_column_range",
            orthogonality_defect=1e-12,
            status="complete",
        )
    ]

    payloads: dict[str, list[dict[str, object]]] = {
        name: [_actual_not_run(name.removesuffix(".csv"))]
        for name in GENUINE_TABLES
    }
    payloads.update(
        {
            "factorisation_inventory.csv": factor_inventory,
            "factorisation_comparison.csv": [best],
            "expert_side_residual_bounds.csv": refined_rows,
            "full_vocabulary_scan.csv": scan_rows,
            "full_vocabulary_survivors.csv": scan_rows,
            "blockwise_pair_bounds.csv": holder_rows,
            "holder_bounds.csv": holder_rows,
            "metric_bound_results.csv": holder_rows,
            "bound_intersections.csv": refined_rows,
            "signed_vocabulary_columns.csv": column_rows,
            "column_refinement_progression.csv": column_rows,
            "column_to_row_transition.csv": column_rows,
            "direct_d_survivor_results.csv": direct_rows,
            "direct_d_precision_progression.csv": direct_rows,
            "exact_d_fallback.csv": direct_rows,
            "multi_candidate_results.csv": multi_rows,
            "proof_cascade.csv": direct_rows,
            "storage_accounting.csv": storage_rows,
            "runtime_traffic.csv": [best],
            "validation_selection.csv": [selection],
        }
    )
    table_hashes: dict[str, str] = {}
    for name, rows in payloads.items():
        path = tables / name
        _write_csv(path, rows)
        table_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    summary = {
        "schema": GENUINE_SCHEMA,
        "run_id": "genuine_validation",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "train_positions": 64,
        "validation_positions": 32,
        "test_positions_opened": 0,
        "candidate_agreement": 31 / 32,
        "best_coarse_operating_point": best,
        "operator_continuation_gate": True,
        "continuation_gate": True,
        "post_direct_d_conditional_rate": 1.0,
        "post_direct_d_unconditional_rate": 31 / 32,
        "exact_d_fallback_rate": 4 / 32,
        "unresolved_after_exact_d_rate": 0.0,
        "median_runtime_bytes": 170.0,
        "p95_runtime_bytes": 240.0,
        "final_validation_gate": True,
        "containment_failures": 0,
        "false_certificates": 0,
        "test_opened": False,
        "table_hashes": table_hashes,
        "expert_load_audit": [
            {"expert": 1, "source_reconstruction_equal": True},
            {"expert": 2, "source_reconstruction_equal": True},
        ],
    }
    (root / "runs/genuine_validation/summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    return root


def test_actual_genuine_schema_maps_headlines_and_reconstructs_tokens(tmp_path: Path) -> None:
    work = _make_actual_schema_workspace(tmp_path / "actual")
    summary = generate_report(work)
    metrics = summary["validation_metrics"]
    assert metrics["conditional_post_direct_d_certificate_rate"] == 1.0
    assert metrics["unconditional_post_direct_d_certificate_rate"] == 31 / 32
    assert metrics["median_runtime_proof_bytes"] == 170.0
    assert metrics["p95_runtime_proof_bytes"] == 240.0
    assert metrics["unresolved_after_exact_d_correct_candidate_rate"] == 0.0
    assert metrics["expert_weight_precision_fallback_count"] == 0
    assert metrics["survivor_direct_d_payload_below_complete_repair"] is None
    assert not summary["continuation_gate"]["passed"]
    assert not summary["final_validation_gate"]["passed"]
    assert "continuation_gate" in summary["final_validation_gate"]["failed_fields"]
    assert summary["best_factorisation"] == "folded_uniform_true_T_columns"
    assert summary["best_rank"] == 16
    assert summary["direct_d4_clear"] == 8
    assert summary["direct_d6_clear"] == 4
    assert summary["exact_d_fallback_count"] == 4
    assert summary["unresolved_after_exact_d_count"] == 1
    assert summary["unresolved_after_exact_d_correct_candidate_count"] == 0
    assert summary["table_inventory"]["metric_dictionary.csv"]["status"] == "not_run"
    assert summary["table_inventory"]["full_vocabulary_scan.csv"]["status"] == "available"
    assert len(_question_answers(summary)) == 29

    confidence = list(
        csv.DictReader(
            (work / "runs/final_report/tables/confidence_intervals.csv").open(
                encoding="utf-8"
            )
        )
    )
    estimates = {row["metric"]: float(row["estimate"]) for row in confidence}
    assert estimates["conditional_coarse_grade_b2_certificate_rate"] == pytest.approx(16 / 31)
    assert estimates["unconditional_coarse_grade_b2_certificate_rate"] == 0.5
    assert estimates["conditional_post_direct_d_certificate_rate"] == 1.0
    assert estimates["median_proof_bytes"] == 170.0
    assert all(row["test_opened"] == "False" for row in confidence)


def test_actual_genuine_table_hash_mismatch_blocks_reporting(tmp_path: Path) -> None:
    work = _make_actual_schema_workspace(tmp_path / "tampered")
    path = work / "runs/genuine_validation/tables/full_vocabulary_scan.csv"
    path.write_text(path.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="table hash mismatch"):
        generate_report(work)


def test_actual_field_names_take_priority_over_legacy_stage_aliases(tmp_path: Path) -> None:
    work = _make_actual_schema_workspace(tmp_path / "priority")
    legacy = work / "runs/combined_cascade/summary.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text(
        json.dumps(
            {
                "conditional_post_direct_d_certificate_rate": 0.0,
                "median_runtime_proof_bytes": 999_999_999,
            }
        ),
        encoding="utf-8",
    )
    metrics = _summary_metrics(work)
    assert metrics["conditional_post_direct_d_certificate_rate"] == 1.0
    assert metrics["median_runtime_proof_bytes"] == 170.0


def test_protocol_limitations_force_scientifically_blocked_verdict(tmp_path: Path) -> None:
    work = _make_actual_schema_workspace(tmp_path / "protocol_block")
    _write_csv(
        work / "artifacts/protocol_limitations_audit.csv",
        [
            {
                "limitation_id": "L1",
                "status": "not_evaluated",
                "evidence_grade": "not_evaluated",
                "requested_scope": "full comparison",
                "current_boundary": "narrow pilot",
                "claim_prohibited": "complete requested comparison",
                "test_gate_effect": "blocks_freeze",
            }
        ],
    )
    summary = generate_report(work)
    assert summary["primary_verdict"] == "SCIENTIFICALLY BLOCKED"
    assert summary["protocol_limitations"]["blocking_count"] == 1

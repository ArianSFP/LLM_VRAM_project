from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys

import pytest


WORK = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("adaptive_reporting", WORK / "src" / "reporting.py")
assert SPEC is not None and SPEC.loader is not None
reporting = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = reporting
SPEC.loader.exec_module(reporting)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def token_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sequence_index in range(4):
        for position in range(8):
            correct = not (sequence_index == 3 and position == 7)
            stage = "D4" if position < 6 else "D6"
            rows.append({
                "run_id": "combined_cascade",
                "source_commit": reporting.SOURCE_COMMIT,
                "model_sha": reporting.MODEL_SHA,
                "trace_sha": f"{sequence_index * 8 + position + 1:064x}",
                "split": "validation",
                "sequence": f"sequence_{sequence_index}",
                "token_position": position,
                "candidate": 10 + position,
                "candidate_correct": correct,
                "certified": correct,
                "starting_width": 512,
                "current_width": 512,
                "action_path": "always_D4_immediately",
                "norm_encoding": "float32_upward",
                "page_layout": "logical_byte_policy",
                "first_successful_stage": stage,
                "survivors_after_D6": 0,
                "survivors_after_exact": 0,
                "total_proof_bytes": 8_000_000 + position,
                "minimum_bytes": 7_500_000 + position,
                "policy_regret_bytes": 500_000,
                "evidence_grade": reporting.GRADE_B2,
                "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
                "containment_status": "contained",
                "test_opened_status": False,
            })
    return rows


def test_quantile_is_linear_and_deterministic() -> None:
    assert reporting._quantile([0.0, 10.0], 0.95) == pytest.approx(9.5)
    assert reporting._quantile([3.0], 0.2) == 3.0


def test_bootstrap_is_clustered_and_uses_2000_replicates(tmp_path: Path) -> None:
    work = tmp_path
    write_csv(work / "runs" / "combined_cascade" / "tables" / "proof_cascade.csv", token_rows())
    summary = {
        "complete_q8_0_final_down_logical_bytes": 8_912_896,
        "complete_six_bit_residual_logical_bytes": 6_291_520,
    }
    (work / "runs" / "proof_byte_audit").mkdir(parents=True)
    (work / "runs" / "proof_byte_audit" / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    first, first_sha = reporting.bootstrap_confidence_intervals(work, work / "first.csv")
    second, second_sha = reporting.bootstrap_confidence_intervals(work, work / "second.csv")
    assert first == second
    assert first_sha == second_sha
    assert len(first) == 10
    assert all(row["bootstrap_replicates"] == 2_000 for row in first)
    assert all(row["cluster_unit"] == "whole_sequence" for row in first)


def test_freeze_view_rejects_oracle_values_and_normalizes_grade() -> None:
    trace = "1" * 64
    rows = [
        {"split": "validation", "trace_sha": trace, "action_path": "deployable_threshold", "complete_vocabulary_status": "complete_0_through_248319_exactly_once"},
        {"split": "validation", "trace_sha": trace, "action_path": "oracle_future_outcome", "complete_vocabulary_status": "complete_0_through_248319_exactly_once"},
    ]
    safe = reporting._sanitize_freeze_rows(rows, trace_fallback=trace, table_name="action_paths.csv")
    assert len(safe) == 1
    assert safe[0]["evidence_grade"] == reporting.GRADE_B2
    assert "oracle" not in " ".join(str(value).lower() for value in safe[0].values())


def test_not_run_table_is_nonempty_and_not_numeric_zero(tmp_path: Path) -> None:
    row = reporting._explicit_row("upper_factor_results.csv", "conditional stage unavailable")
    digest = reporting.write_csv(tmp_path / "result.csv", [row])
    assert len(digest) == 64
    loaded = reporting.read_csv(tmp_path / "result.csv")
    assert loaded[0]["status"] == "not_run"
    assert loaded[0]["reason"] == "conditional stage unavailable"


def test_svg_always_states_evidence_and_test_status(tmp_path: Path) -> None:
    metadata = "split=validation | evidence=Grade B2 | sequences=4 | positions=32 | test opened=false"
    reporting._svg(
        tmp_path / "plot.svg",
        "Measured plot",
        [(1.0, 2.0, "point")],
        x_label="x",
        y_label="y",
        metadata=metadata,
    )
    text = (tmp_path / "plot.svg").read_text(encoding="utf-8")
    assert "evidence=Grade B2" in text
    assert "test opened=false" in text


def test_selected_metrics_match_gate_contract(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "proof_byte_audit"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({
        "complete_q8_0_final_down_logical_bytes": 8_912_896,
        "complete_six_bit_residual_logical_bytes": 6_291_520,
    }), encoding="utf-8")
    metrics = reporting._selected_metrics(tmp_path, token_rows())
    assert metrics["conditional_certification_rate"] == 1.0
    assert metrics["unconditional_certification_rate"] == 31 / 32
    assert metrics["containment_failures"] == 0
    assert metrics["false_certificates"] == 0
    checks, passed, strong = reporting._gate(metrics)
    assert checks["median_at_most_16_MiB"]
    assert passed
    assert strong["below_complete_Q8"]
    assert not strong["below_complete_six_bit_residual"]


def test_complete_static_projection_is_not_pilot_scale(tmp_path: Path) -> None:
    run = tmp_path / "runs" / "baseline_reproduction"
    run.mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({"trace_sha256": "2" * 64}), encoding="utf-8")
    rows, digest = reporting.static_storage_projection(tmp_path, tmp_path / "projection.csv")
    expected_records = 248_320 * 248_319 * 256
    assert len(digest) == 64
    assert all(row["record_count"] == expected_records for row in rows)
    float32 = next(row for row in rows if row["norm_encoding"] == "FLOAT32_UPWARD")
    uint16 = next(row for row in rows if row["norm_encoding"] == "UINT16_UPWARD")
    assert float32["packed_TiB"] == pytest.approx(57.42774724960327)
    assert uint16["packed_TiB"] == pytest.approx(28.713873624801636)
    exact = next(row for row in rows if row["D_stage"] == "DEXACT")
    assert exact["packed_PiB"] > 100


def test_cached_clean_rerun_preserves_elapsed_and_measured_peak_ram(tmp_path: Path) -> None:
    summaries = {
        "fixed_widths": {
            "elapsed_seconds": 764.7339410000131,
            "work_direct_D_built_competitors": 0,
            "source_direct_D_reused_competitors": 5_179,
        },
        "norm_encoding_pilot": {"elapsed_seconds": 29.0},
        "upper_factor_pilot": {
            "elapsed_seconds": 28.0,
            "best_by_float64_factor_scan_bytes": {"observed_in_memory_bytes": 3_973_184},
        },
        "baseline_reproduction": {"trace_sha256": "3" * 64},
    }
    for name, payload in summaries.items():
        run = tmp_path / "runs" / name
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps(payload), encoding="utf-8")

    builds, resources = reporting.measured_build_and_resource_tables(tmp_path)
    clean_build = next(row for row in builds if row["component"] == "clean_two_phase_fixed_width_validation_rerun")
    clean_resource = next(row for row in resources if row["component"] == "clean_two_phase_fixed_width_validation_rerun")
    projection = next(row for row in builds if row["component"] == "complete_nested_direct_D_database_projection")

    assert clean_build["elapsed_seconds"] == pytest.approx(764.7339410000131)
    assert clean_build["new_competitors"] == 0
    assert clean_build["expert_rows_per_second"] == "not_a_build_rate_zero_new_rows"
    assert clean_resource["peak_RAM_bytes"] == 7_601_909_760
    assert clean_resource["peak_RAM_status"] == "measured_external_process_peak_working_set"
    assert float(projection["projected_seconds"]) > 0


def test_report_distinguishes_hierarchy_page_proxy_from_layout_simulation() -> None:
    summary = {
        "validation_metrics": {
            "containment_failures": 0,
            "false_certificates": 0,
            "conditional_certification_rate": 1.0,
            "exact_d_fallback_rate": 1 / 32,
            "median_policy_regret_bytes": 2_080,
            "p95_policy_regret_bytes": 158_566.4,
            "median_total_proof_bytes": 7_965_216,
            "p95_total_proof_bytes": 8_515_708.8,
            "median_total_page_bytes": 8_273_920,
            "p95_total_page_bytes": 16_012_083.2,
            "complete_q8_final_down_bytes": 8_912_896,
            "complete_six_bit_residual_bytes": 6_291_520,
        },
        "selected_operating_point": {
            "selected_coarse_width": 512,
            "hierarchical_refinement_path": "H0:512->D4->D6->DEXACT",
            "selected_action_policy": "always_D4_immediately_H0",
        },
        "strong_economic_gate": {
            "below_complete_Q8": True,
            "below_complete_six_bit_residual": False,
        },
        "research_gate_passed": True,
        "test_opened": False,
    }
    report = reporting.make_report(
        summary,
        fixed_rows=[],
        hierarchy_rows=[],
        encoding_rows=[],
        layout_rows=[{"page_layout": "expert_major_random_rows_cascade"}],
        upper_rows=[],
    )
    assert "sum_of_page_rounded_expert_records" in report
    assert "8,241,152-byte H0 figure" in report
    assert "authenticated address-level page-layout simulation" in report
    assert "8,273,920 bytes" in report

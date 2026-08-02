from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import reporting


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv(path: Path, rows: list[dict[str, object]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _work(tmp_path: Path) -> Path:
    work = tmp_path / "candidate_report"
    for name in ("config", "provenance", "runs", "plots", "artifacts", "src", "scripts", "tests"):
        (work / name).mkdir(parents=True, exist_ok=True)
    _json(work / "config" / "experiment.json", {"test_opened": False})
    _json(work / "config" / "split_manifest.json", {"test_opened": False})
    _json(work / "config" / "test_access.json", {"test_opened": False})
    _json(work / "config" / "frozen_operating_point.json", {"test_opened": False})
    _json(work / "provenance" / "test_access_ledger.json", {"opened": False})
    return work


def _run_table(
    work: Path,
    run: str,
    table: str,
    rows: list[dict[str, object]],
    *,
    declared_hash: str | None = None,
    summary_updates: dict[str, object] | None = None,
) -> Path:
    run_dir = work / "runs" / run
    path = run_dir / "tables" / table
    observed = _csv(path, rows)
    summary: dict[str, object] = {
        "status": "complete",
        "table_hashes": {table: observed if declared_hash is None else declared_hash},
    }
    if summary_updates:
        summary.update(summary_updates)
    _json(run_dir / "summary.json", summary)
    return path


def _scan_row(*, sequence: str, position: int, width: int, survivors: int, certified: bool) -> dict[str, object]:
    return {
        "run_id": "genuine_candidate_major",
        "source_commit": reporting.SOURCE_COMMIT,
        "model_sha": reporting.MODEL_SHA,
        "trace_sha": f"trace-{sequence}",
        "split": "validation",
        "sequence": sequence,
        "token_position": position,
        "candidate": 7,
        "competitor": "all_vocabulary",
        "expert": "all_selected",
        "evidence_grade": "GRADE_B2_continuous_full_vocabulary_certificate",
        "bound_family": "width_one_direct_pair",
        "block_width": width,
        "norm_encoding": "float32_upward",
        "direct_D_stage": "D0",
        "correction_count": 0,
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "containment_status": "contained",
        "test_opened": False,
        "candidate_correct": True,
        "certified": certified,
        "survivors": survivors,
        "logical_bytes": 4096 + survivors * 128,
    }


def test_missing_stages_are_explicit_and_all_artifacts_exist(tmp_path: Path) -> None:
    work = _work(tmp_path)
    summary = reporting.generate_report(work, bootstrap_replicates=20)

    tables = work / "runs" / "final_report" / "tables"
    plots = work / "runs" / "final_report" / "plots"
    assert set(path.name for path in tables.glob("*.csv")) == set(reporting.REQUIRED_TABLES)
    assert set(path.name for path in plots.glob("*.svg")) == set(reporting.REQUIRED_PLOTS)
    assert summary["validation_state"] == "not_run"
    assert summary["validation_positions"] is None
    assert summary["containment_failures"] is None

    row = next(csv.DictReader((tables / "direct_d_survivor_results.csv").open(encoding="utf-8")))
    assert row["status"] == "not_run"
    assert row["complete_vocabulary_status"] == "not_run"
    assert "No authenticated" in row["reason"]
    assert "NOT RUN" in (plots / "cascade_waterfall.svg").read_text(encoding="utf-8")


def test_completed_validation_is_preferred_to_pilot_and_hash_is_bound(tmp_path: Path) -> None:
    work = _work(tmp_path)
    _run_table(
        work,
        "multi_candidate",
        "full_vocabulary_scan.csv",
        [_scan_row(sequence="rank_two", position=0, width=512, survivors=99, certified=False)],
    )
    _run_table(
        work,
        "pilot_b",
        "full_vocabulary_scan.csv",
        [_scan_row(sequence="pilot", position=0, width=1, survivors=9, certified=False)],
    )
    _run_table(
        work,
        "validation",
        "full_vocabulary_scan.csv",
        [_scan_row(sequence="validation", position=0, width=1, survivors=2, certified=False)],
        summary_updates={
            "positions": 1,
            "best_block_width": 1,
            "best_survivor_statistics": {"p50": 2, "p95": 2, "maximum": 2},
        },
    )

    reporting.generate_report(work, bootstrap_replicates=20)
    rows = list(
        csv.DictReader(
            (work / "runs" / "final_report" / "tables" / "full_vocabulary_scan.csv").open(
                encoding="utf-8"
            )
        )
    )
    assert len(rows) == 1
    assert rows[0]["sequence"] == "validation"
    assert rows[0]["source_run"] == "validation"
    assert rows[0]["source_hash_status"] == "declared_hash_verified"


def test_declared_source_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    work = _work(tmp_path)
    _run_table(
        work,
        "validation",
        "full_vocabulary_scan.csv",
        [_scan_row(sequence="validation", position=0, width=1, survivors=2, certified=False)],
        declared_hash="0" * 64,
    )
    with pytest.raises(reporting.ReportingFailure, match="hash mismatch"):
        reporting.generate_report(work, bootstrap_replicates=20)


def test_clustered_bootstrap_is_sequence_clustered_and_deterministic() -> None:
    records = [
        {"sequence": sequence, "value": value}
        for sequence, values in {
            "a": (0.0, 0.0),
            "b": (1.0, 1.0),
            "c": (2.0, 2.0),
            "d": (3.0, 3.0),
        }.items()
        for value in values
    ]

    def mean(sample: list[dict[str, object]] | tuple[dict[str, object], ...]) -> float:
        return sum(float(row["value"]) for row in sample) / len(sample)

    first = reporting.clustered_bootstrap(records, mean, replicates=200, seed=20260730)
    second = reporting.clustered_bootstrap(records, mean, replicates=200, seed=20260730)
    assert first == second
    assert first[0] == 1.5
    assert first[1] <= first[0] <= first[2]


def test_complete_validation_produces_clustered_confidence_rows(tmp_path: Path) -> None:
    work = _work(tmp_path)
    rows = [
        _scan_row(
            sequence=sequence,
            position=position,
            width=1,
            survivors=(sequence_index + position) % 5,
            certified=(position % 2 == 0),
        )
        for sequence_index, sequence in enumerate(("a", "b", "c", "d"))
        for position in range(8)
    ]
    _run_table(
        work,
        "validation",
        "full_vocabulary_scan.csv",
        rows,
        summary_updates={
            "positions": 32,
            "best_block_width": 1,
            "candidate_agreement": 1.0,
            "best_survivor_statistics": {"p50": 2, "p95": 4, "maximum": 4},
        },
    )
    reporting.generate_report(work, bootstrap_replicates=40)
    confidence = list(
        csv.DictReader(
            (work / "runs" / "final_report" / "tables" / "confidence_intervals.csv").open(
                encoding="utf-8"
            )
        )
    )
    assert len(confidence) == 11
    by_metric = {row["metric"]: row for row in confidence}
    coarse_metrics = {
        "candidate_agreement",
        "coarse_conditional_grade_b2_certificate_rate",
        "coarse_unconditional_grade_b2_certificate_rate",
        "median_survivors",
        "p95_survivors",
    }
    assert all(by_metric[name]["status"] == "reported" for name in coarse_metrics)
    assert by_metric["post_direct_d_conditional_certificate_rate"]["status"] == "not_run"
    assert by_metric["median_runtime_bytes"]["status"] == "not_run"
    assert by_metric["top_two_recovery_rate"]["status"] == "not_run"
    assert all(row["cluster_unit"] == "whole_sequence" for row in confidence)
    assert all(row["bootstrap_seed"] == "20260730" for row in confidence)


def test_failure_json_is_not_erased_by_no_failures_placeholder(tmp_path: Path) -> None:
    work = _work(tmp_path)
    _run_table(
        work,
        "pilot_a",
        "failure_reproductions.csv",
        [{"status": "no_failures", "complete_vocabulary_status": "not_run"}],
    )
    _json(
        work / "runs" / "pilot_a" / "failures" / "attempt_001.json",
        {
            "schema": "execution-failure-v1",
            "status": "implementation_failure_no_scientific_result",
            "failure": "chunk accumulator omitted its slice",
            "scientific_claim_issued": False,
        },
    )
    reporting.generate_report(work, bootstrap_replicates=20)
    rows = list(
        csv.DictReader(
            (work / "runs" / "final_report" / "tables" / "failure_reproductions.csv").open(
                encoding="utf-8"
            )
        )
    )
    assert len(rows) == 1
    assert rows[0]["status"] == "implementation_failure_no_scientific_result"
    assert "chunk accumulator" in rows[0]["failure"]
    assert rows[0]["source_run"] == "pilot_a"


def test_concrete_test_result_is_rejected_while_test_is_closed(tmp_path: Path) -> None:
    work = _work(tmp_path)
    row = _scan_row(sequence="test_sequence", position=0, width=1, survivors=0, certified=True)
    row["split"] = "test"
    row["test_opened"] = True
    _run_table(work, "frozen_test", "test_results.csv", [row])
    with pytest.raises(reporting.ReportingFailure, match="test opened|test-results"):
        reporting.generate_report(work, bootstrap_replicates=20)


def test_top_one_cascade_table_is_not_replaced_by_top_two_table(tmp_path: Path) -> None:
    work = _work(tmp_path)
    base = {
        "split": "validation",
        "sequence": "a",
        "token_position": 0,
        "status": "reported",
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "containment_status": "contained",
    }
    _run_table(
        work,
        "multi_candidate",
        "direct_d_survivor_results.csv",
        [{**base, "candidate": 22, "candidate_rank": 2}],
    )
    _run_table(
        work,
        "validation_survivor_direct_d",
        "direct_d_survivor_results.csv",
        [{**base, "candidate": 11, "candidate_rank": 1}],
    )
    reporting.generate_report(work, bootstrap_replicates=20)
    row = next(
        csv.DictReader(
            (work / "runs" / "final_report" / "tables" / "direct_d_survivor_results.csv").open(
                encoding="utf-8"
            )
        )
    )
    assert row["candidate"] == "11"
    assert row["source_run"] == "validation_survivor_direct_d"


def test_soundness_audit_merges_all_completed_scientific_stages(tmp_path: Path) -> None:
    work = _work(tmp_path)
    for run, family in (
        ("validation", "coarse"),
        ("validation_survivor_direct_d", "top_one_direct_D"),
        ("multi_candidate", "top_two"),
    ):
        _run_table(
            work,
            run,
            "soundness_audit.csv",
            [
                {
                    "split": "validation",
                    "sequence": "a",
                    "token_position": 0,
                    "bound_family": family,
                    "status": "reported",
                    "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
                    "containment_status": "contained",
                }
            ],
        )
    reporting.generate_report(work, bootstrap_replicates=20)
    rows = list(
        csv.DictReader(
            (work / "runs" / "final_report" / "tables" / "soundness_audit.csv").open(
                encoding="utf-8"
            )
        )
    )
    assert {row["source_run"] for row in rows} == {
        "validation",
        "validation_survivor_direct_d",
        "multi_candidate",
    }
    assert {row["bound_family"] for row in rows} == {"coarse", "top_one_direct_D", "top_two"}


def test_frozen_operating_point_json_becomes_concrete_required_csv(tmp_path: Path) -> None:
    work = _work(tmp_path)
    _json(
        work / "config" / "frozen_operating_point.json",
        {
            "schema": "rankbounds-candidate-major-frozen-operating-point-v1",
            "frozen": True,
            "authorized": True,
            "test_opened": False,
            "source_commit": reporting.SOURCE_COMMIT,
            "model_sha256": reporting.MODEL_SHA,
            "selection": {
                "selected_candidate_source": "rank_zero_shadow_top1",
                "selected_candidate_count": 1,
                "selected_block_width": 512,
                "selected_norm_encoding": "float32_upward",
                "selected_residual_bounds": ["expert_sum_direct_pair_l2"],
                "selected_direct_d_cascade": ["D4", "DS", "D6", "DEXACT"],
            },
            "final_validation_gate": {"passed": True},
            "code_tree": {"sha256": "1" * 64},
        },
    )
    reporting.generate_report(work, bootstrap_replicates=20)
    row = next(
        csv.DictReader(
            (work / "runs" / "final_report" / "tables" / "frozen_operating_point.csv").open(
                encoding="utf-8"
            )
        )
    )
    assert row["status"] == "frozen"
    assert row["block_width"] == "512"
    assert row["source_run"] == "config/frozen_operating_point.json"


def test_svg_embeds_required_evidence_metadata(tmp_path: Path) -> None:
    work = _work(tmp_path)
    reporting.generate_report(work, bootstrap_replicates=20)
    svg = (
        work / "runs" / "final_report" / "plots" / "survivors_vs_block_width.svg"
    ).read_text(encoding="utf-8")
    assert "<metadata>" in svg
    assert "test_opened" in svg
    assert "full_vocabulary_status" in svg
    assert "sample_count" in svg
    assert "sequence_count" in svg
    assert "position_count" in svg
    assert "candidate_count" in svg
    assert "NOT RUN" in svg


def test_svg_pads_single_large_magnitude_axis_value() -> None:
    payload = reporting.PlotPayload(
        points=(reporting.PlotPoint(1.0e20, 3.0, "projected static bytes"),),
        x_label="bytes",
        y_label="value",
        source_tables=("static_storage_projection.csv",),
    )
    svg = reporting._svg(
        "large singleton",
        payload,
        {
            "split": "validation",
            "evidence_grade": "GRADE_B2",
            "sample_count": 1,
            "sequence_count": 1,
            "position_count": 1,
            "candidate_count": 1,
            "test_opened": False,
            "full_vocabulary_status": "complete",
            "bound_family": "candidate_major",
            "block_width": 32,
            "norm_encoding": "float32_upward",
        },
    )
    assert "large singleton" in svg
    assert "projected static bytes" in svg


def test_blocked_top_two_run_is_reported_without_becoming_a_certificate(
    tmp_path: Path,
) -> None:
    work = _work(tmp_path)
    _run_table(
        work,
        "multi_candidate",
        "multi_candidate_results.csv",
        [
            {
                "split": "validation",
                "sequence": "math_val_01",
                "token_position": 1,
                "candidate": 647,
                "evidence_grade": "GRADE_B_incomplete_geometry_blocked_before_containment_audit",
                "status": "blocked_before_rank2_cascade_completion",
                "rank2_scan_complete": True,
                "rank2_survivors": 152220,
                "certificate_issued": False,
                "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
                "containment_status": "not_available_posthoc_audit_not_reached",
            }
        ],
        summary_updates={
            "status": "blocked",
            "rank2_scan_complete": True,
            "rank2_cascade_complete": False,
            "exact_survivor_count_from_completed_expert": 152220,
            "minimum_D4_page_bytes": 4987944960,
            "minimum_D4_to_complete_repair_ratio": 559.6323529411765,
            "reason": "rank2_survivor_refinement_exceeds_memory_and_repair_traffic",
            "containment_failures": "not_available_rank2_posthoc_audit_not_reached",
            "false_certificates": "not_applicable_no_rank2_certificate_issued",
        },
    )

    summary = reporting.generate_report(work, bootstrap_replicates=20)
    assert summary["top_two_state"] == "blocked"
    assert summary["component_verdicts"]["top_two_candidate_certification"] == "BLOCKED"
    row = next(
        csv.DictReader(
            (
                work
                / "runs"
                / "final_report"
                / "tables"
                / "multi_candidate_results.csv"
            ).open(encoding="utf-8")
        )
    )
    assert row["rank2_survivors"] == "152220"
    assert row["source_run"] == "multi_candidate"
    assert "GRADE_B2" not in row["evidence_grade"]
    report = (work / "REPORT.md").read_text(encoding="utf-8")
    assert "152220" in report
    assert "No rank-two certificate was issued" in report
    top_two_plot = (
        work / "runs" / "final_report" / "plots" / "top1_vs_top2.svg"
    ).read_text(encoding="utf-8")
    assert "BLOCKED" in top_two_plot
    assert "NOT RUN" not in top_two_plot


def test_completed_zero_clear_sparse_stage_is_not_marked_not_run(tmp_path: Path) -> None:
    work = _work(tmp_path)
    cascade_base = {
        "split": "validation",
        "sequence": "math_val_01",
        "token_position": 0,
        "candidate": 680,
        "complete_vocabulary_status": "coarse_complete_then_all_survivors_refined",
        "containment_status": "contained",
    }
    _run_table(
        work,
        "validation_survivor_direct_d",
        "proof_cascade.csv",
        [
            {**cascade_base, "stage": "D0", "survivors_remaining": 7},
            {**cascade_base, "stage": "D4", "survivors_remaining": 1},
        ],
    )
    # Add a second table while preserving the first table's declared hash.
    run = work / "runs" / "validation_survivor_direct_d"
    sparse_path = run / "tables" / "sparse_d_corrections.csv"
    sparse_hash = _csv(
        sparse_path,
        [
            {**cascade_base, "direct_D_stage": "DS4", "correction_count": 4},
            {**cascade_base, "direct_D_stage": "DS8", "correction_count": 8},
        ],
    )
    run_summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    run_summary["table_hashes"]["sparse_d_corrections.csv"] = sparse_hash
    _json(run / "summary.json", run_summary)

    reporting.generate_report(work, bootstrap_replicates=20)
    plots = work / "runs" / "final_report" / "plots"
    assert "NOT RUN" not in (plots / "cascade_waterfall.svg").read_text(encoding="utf-8")
    assert "NOT RUN" not in (plots / "sparse_correction_counts.svg").read_text(encoding="utf-8")

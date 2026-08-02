from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from final_reporting import (
    IDENTITY_COLUMNS,
    REQUIRED_PLOTS,
    REQUIRED_TABLES,
    run_final_reporting,
)


MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"


def _minimal_work(tmp_path: Path) -> Path:
    work = tmp_path / "rankbounds_signed_dual_atlas_v1"
    (work / "provenance").mkdir(parents=True)
    (work / "runs" / "baseline_reproduction" / "tables").mkdir(
        parents=True
    )
    (work / "provenance" / "model_verification.json").write_text(
        json.dumps(
            {
                "sha256_match": True,
                "sha256_observed": MODEL_SHA,
            }
        ),
        encoding="utf-8",
    )
    baseline = work / "runs" / "baseline_reproduction"
    (baseline / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "baseline_reproduction",
                "status": "pass",
                "new_method_test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    (baseline / "tables" / "baseline_metrics.csv").write_text(
        "run_id,metric,status,model_sha\n"
        f"baseline_reproduction,corpus_counts,pass,{MODEL_SHA}\n",
        encoding="utf-8",
    )
    return work


def test_fail_closed_report_emits_complete_matrix_without_imputation(
    tmp_path: Path,
) -> None:
    work = _minimal_work(tmp_path)
    source_run = work / "runs" / "baseline_reproduction"
    before_source_files = sorted(
        path.relative_to(source_run).as_posix()
        for path in source_run.rglob("*")
        if path.is_file()
    )
    summary = run_final_reporting(work)
    run = work / "runs" / "final_report"
    assert summary["test_opened"] is False
    assert summary["grade_b2_certificate_claim"] is False
    assert summary["validation_gate_passed"] is False
    assert len(summary["required_tables"]) == len(REQUIRED_TABLES)
    assert len(summary["required_plots"]) == len(REQUIRED_PLOTS)

    missing_stage = run / "tables" / "authoritative_head_results.csv"
    with missing_stage.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["record_status"] == "BLOCKED"
    assert rows[0]["containment_status"] == "not_evaluated"
    assert rows[0]["runtime_bytes"] == "not_measured"
    assert all(column in rows[0] for column in IDENTITY_COLUMNS)

    baseline = run / "tables" / "baseline_reproduction.csv"
    with baseline.open(encoding="utf-8", newline="") as stream:
        baseline_rows = list(csv.DictReader(stream))
    assert baseline_rows[0]["metric"] == "corpus_counts"
    assert baseline_rows[0]["source_artifact"].endswith(
        "baseline_metrics.csv"
    )

    for filename in REQUIRED_PLOTS:
        content = (run / "plots" / filename).read_text(encoding="utf-8")
        assert content.startswith("<svg")
        assert "test-opened status: closed" in content
        assert "full-vocabulary status:" in content

    # Aggregation is read-only with respect to every genuine/active run.
    after_source_files = sorted(
        path.relative_to(source_run).as_posix()
        for path in source_run.rglob("*")
        if path.is_file()
    )
    assert after_source_files == before_source_files
    assert summary["run_contract_audit"]["mutations_to_other_runs"] == 0
    assert (
        summary["run_contract_audit"]["run_count_with_omissions"] == 1
    )


def test_active_run_without_summary_is_not_mutated(tmp_path: Path) -> None:
    work = _minimal_work(tmp_path)
    active = work / "runs" / "dual_pilot_k8"
    (active / "tables").mkdir(parents=True)
    (active / "in_progress.marker").write_text("active\n", encoding="utf-8")
    (active / "tables" / "progressive_dual_precision.csv").write_text(
        "run_id,record_status,pair_clear\n"
        "dual_pilot_k8,MEASURED,true\n",
        encoding="utf-8",
    )
    run_final_reporting(work)
    assert not (active / "summary.json").exists()
    assert not (active / "resolved_config.json").exists()
    assert not (active / "STATUS.md").exists()
    assert (
        active / "in_progress.marker"
    ).read_text(encoding="utf-8") == "active\n"
    with (
        work
        / "runs"
        / "final_report"
        / "tables"
        / "progressive_dual_precision.csv"
    ).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["record_status"] == "NOT_RUN"


def test_reporting_is_deterministic_for_unchanged_inputs(tmp_path: Path) -> None:
    work = _minimal_work(tmp_path)
    first = run_final_reporting(work)
    hashes_first = first["outputs"]
    second = run_final_reporting(work)
    assert second["outputs"] == hashes_first
    assert (
        (work / "runs" / "final_report" / "summary.json").read_text(
            encoding="utf-8"
        )
        == (work / "runs" / "final_report" / "summary.json").read_text(
            encoding="utf-8"
        )
    )


def test_reporting_refuses_open_test_claim(tmp_path: Path) -> None:
    work = _minimal_work(tmp_path)
    summary_path = (
        work / "runs" / "baseline_reproduction" / "summary.json"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["new_method_test_opened"] = True
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(RuntimeError, match="test opened"):
        run_final_reporting(work)


def test_reporting_refuses_validation_gate_without_grade_b2(
    tmp_path: Path,
) -> None:
    work = _minimal_work(tmp_path)
    summary_path = (
        work / "runs" / "baseline_reproduction" / "summary.json"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["validation_gate_passed"] = True
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot pass"):
        run_final_reporting(work)

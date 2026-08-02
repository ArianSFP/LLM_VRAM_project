from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
MODULE_PATH = WORK_DIR / "src" / "final_reporting.py"
SPEC = importlib.util.spec_from_file_location("folded_mips_final_reporting", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
reporting = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = reporting
SPEC.loader.exec_module(reporting)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _factor_common(
    *,
    sequence: str = "validation_1",
    token_position: int = 0,
    rank: int = 0,
) -> dict[str, object]:
    return {
        "run_id": "genuine_factor_validation",
        "source_commit": reporting.SOURCE_COMMIT,
        "model_sha": reporting.MODEL_SHA256,
        "trace_sha": "validation_manifest_set",
        "split": "validation",
        "sequence": sequence,
        "token_position": token_position,
        "candidate": 100 + token_position,
        "competitor_or_node": "complete_vocabulary",
        "expert": "selected_8",
        "evidence_grade": "GRADE_B2_continuous_full_vocabulary_certificate",
        "factorisation": "output_head_randomized",
        "rank": rank,
        "bound_family": "exact_activation_contracted_residual_abs_oracle",
        "block_width": "",
        "metric_id": "",
        "search_method": "complete_sequential_scan",
        "d_precision_or_corrections": "",
        "full_vocabulary_status": "complete",
        "containment_status": "contained",
        "test_opened": False,
    }


def _make_fixture(work: Path) -> None:
    baseline_dir = work / "runs" / "baseline_reproduction"
    factor_dir = work / "runs" / "genuine_factor_validation"
    baseline_table = [
        {
            "run_id": "baseline_reproduction",
            "fact_id": 1,
            "metric": "corpus_counts",
            "status": "pass",
            "source_commit": reporting.SOURCE_COMMIT,
            "model_sha": reporting.MODEL_SHA256,
            "trace_sha": reporting.TRACE_SHA256,
            "split": "aggregate",
            "evidence_grade": "provenance_or_source_reproduction",
            "full_vocabulary_status": "not_applicable",
            "containment_status": "not_applicable",
            "test_opened": False,
        }
    ]
    _write_csv(baseline_dir / "tables" / "baseline_metrics.csv", baseline_table)
    baseline_summary = {
        "schema": "rankbounds-folded-mips-baseline-v1",
        "status": "pass",
        "source_commit": reporting.SOURCE_COMMIT,
        "model_sha256": reporting.MODEL_SHA256,
        "test_opened": False,
        "containment_failures": 0,
        "false_certificates": 0,
        "baseline_gate_passed": True,
        "facts_passed": 12,
        "facts_failed": 0,
        "headline": {
            "corpus": {
                "train": {"sequences": 8, "positions": 64},
                "validation": {"sequences": 4, "positions": 32},
                "test": {"sequences": 4, "positions": 32},
                "total_sequences": 16,
                "total_positions": 128,
            },
            "vocabulary_tree": {
                "median_logical_pages_4k": 144566,
                "median_logical_bytes": 592142336,
            },
        },
    }
    _write_json(baseline_dir / "summary.json", baseline_summary)

    inventory = [
        {
            "run_id": "genuine_factor_validation",
            "factorisation": "output_head_randomized",
            "construction": "controlled_fixture",
            "rank_max": 4,
            "random_seed": reporting.BOOTSTRAP_SEED,
            "oversampling": 0,
            "power_iterations": 0,
            "matrix_passes": 1,
            "orthogonality_defect": 1e-15,
            "basis_bytes_f64": reporting.VOCABULARY_ROWS * 4 * 8,
            "approximate_core_bytes_f64": 4 * 2048 * 8,
            "explicit_residual_evaluated": True,
            "test_opened": False,
        }
    ]
    spectrum = [
        {
            "run_id": "genuine_factor_validation",
            "factorisation": "output_head_randomized",
            "component": component,
            "direction_score": 10.0 / component,
            "certified_singular_value": False,
            "split": "train",
            "test_opened": False,
        }
        for component in range(1, 5)
    ]
    reconstruction = []
    for factorisation, offset in (
        ("output_head_randomized", 0.02),
        ("correction_query_svd_train", 0.01),
        ("joint_query_svd_train", 0.03),
    ):
        for rank in (0, 4):
            reconstruction.append(
                {
                    "run_id": "genuine_factor_validation",
                    "factorisation": factorisation,
                    "rank": rank,
                    "split": "validation",
                    "signed_centre_error_mean_abs": offset + 0.1 / (rank + 1),
                    "signed_centre_error_p95_abs": offset + 0.2 / (rank + 1),
                    "explicit_residual_recomputed": True,
                    "residual_bound": "outward_abs_exact_activation_contracted",
                    "test_opened": False,
                }
            )
    scan: list[dict[str, object]] = []
    survivors: list[dict[str, object]] = []
    audit: list[dict[str, object]] = []
    for index, sequence in enumerate(
        ("validation_1", "validation_2", "validation_3", "validation_4")
    ):
        common = _factor_common(sequence=sequence, token_position=index)
        scan.append(
            {
                **common,
                "candidate_correct": True,
                "target": 100 + index,
                "all_competitors_covered": True,
                "rows_scored": reporting.VOCABULARY_ROWS,
                "chunks": 122,
                "chunk_checksum": f"checksum-{index}",
                "survivors": 0,
                "certificate": True,
                "false_certificate": False,
                "minimum_lower_margin": 1.0,
                "largest_competitor_upper_margin": -1.0,
                "h_bytes_read": 0,
                "norm_bytes_read": 1_986_560,
                "logical_bytes": 1_986_560,
                "pages_4k": 485,
                "macs": reporting.VOCABULARY_ROWS,
                "elapsed_seconds": 0.1,
            }
        )
        survivors.append(
            {
                **common,
                "survivor_count": 0,
                "survivor_ids_sha256": "empty",
                "survivor_ids": "",
                "survivor_list_truncated": False,
            }
        )
        audit.append(
            {
                **common,
                "exact_margin_min": 1.0,
                "centre_margin_min": 1.1,
                "radius_max": 0.2,
                "exact_inside_interval": True,
                "complete_scan_includes_every_unresolved_competitor": True,
                "containment_failure": False,
                "false_certificate": False,
                "reproduction_command": "fixture",
            }
        )
    aggregate = {
        **_factor_common(sequence="all_4_sequences"),
        "positions": 32,
        "correct_candidates": 31,
        "grade_b2_certificates": 31,
        "conditional_certificate_rate": 1.0,
        "unconditional_certificate_rate": 0.96875,
        "median_survivors": 0,
        "p95_survivors": 0,
        "maximum_survivors": 1,
        "median_bound_over_actual_abs_residual": 1.0,
        "logical_bytes_per_token": 1_986_560,
    }
    source_tables = {
        "factorisation_inventory.csv": inventory,
        "factorisation_spectrum.csv": spectrum,
        "factorisation_reconstruction.csv": reconstruction,
        "factorisation_comparison.csv": [aggregate],
        "full_vocabulary_scan.csv": scan,
        "full_vocabulary_survivors.csv": survivors,
        "certification_by_rank.csv": [aggregate],
        "soundness_audit.csv": audit,
    }
    table_hashes: dict[str, str] = {}
    for filename, rows in source_tables.items():
        path = factor_dir / "tables" / filename
        _write_csv(path, rows)
        table_hashes[filename] = reporting.sha256_file(path)
    factor_summary = {
        "schema": "rankbounds-genuine-factor-validation-v1",
        "run_id": "genuine_factor_validation",
        "source_commit": reporting.SOURCE_COMMIT,
        "model_sha256": reporting.MODEL_SHA256,
        "test_opened": False,
        "test_positions_opened": 0,
        "containment_failures": 0,
        "false_certificates": 0,
        "train_positions": 64,
        "validation_positions": 32,
        "candidate_agreement": 0.96875,
        "g_build_seconds": 2.0,
        "g_cache_bytes": 1000,
        "g_cache_sha256": "fixture",
        "factor_and_query_multiply_seconds": 1.0,
        "best_operating_point": aggregate,
        "table_hashes": table_hashes,
    }
    _write_json(factor_dir / "summary.json", factor_summary)
    _write_json(
        work / "config" / "frozen_operating_point.json",
        {
            "schema": "rankbounds-folded-mips-frozen-operating-point-v1",
            "frozen": False,
            "test_authorized": False,
            "test_opened": False,
            "reason": "validation_gate_not_yet_evaluated",
        },
    )


def test_required_inventory_is_complete_and_unique() -> None:
    assert len(reporting.REQUIRED_TABLES) == len(set(reporting.REQUIRED_TABLES))
    assert len(reporting.REQUIRED_PLOTS) == len(set(reporting.REQUIRED_PLOTS))
    assert "soundness_audit.csv" in reporting.REQUIRED_TABLES
    assert "validation_vs_frozen_test.svg" in reporting.REQUIRED_PLOTS


def test_clustered_bootstrap_is_deterministic_and_sequence_clustered() -> None:
    rows = [
        {"sequence": "a", "value": 0.0},
        {"sequence": "a", "value": 0.0},
        {"sequence": "b", "value": 10.0},
        {"sequence": "b", "value": 10.0},
    ]

    def mean(sample: list[dict[str, object]]) -> float:
        return sum(float(row["value"]) for row in sample) / len(sample)

    first = reporting.clustered_bootstrap(rows, mean)
    second = reporting.clustered_bootstrap(rows, mean)
    assert first == second
    assert first["replicates"] == 2000
    assert first["seed"] == 20260730
    assert first["cluster_unit"] == "whole_sequence"
    assert first["lower_95"] == 0.0
    assert first["upper_95"] == 10.0


def test_oracle_operating_point_is_not_deployable() -> None:
    oracle = {
        "factorisation": "output_head_randomized",
        "rank": 4,
        "bound_family": "exact_activation_contracted_residual_abs_oracle",
        "full_vocabulary_status": "complete",
        "containment_status": "contained",
        "search_method": "complete_sequential_scan",
        "conditional_certificate_rate": 1.0,
        "median_survivors": 0,
    }
    assert reporting._is_deployable(oracle) is False
    assert reporting._best_deployable([oracle]) is None


def test_all_gate_fields_and_deployable_selection_are_required() -> None:
    selected = {
        "bound_family": "direct_pair_l2",
        "factorisation": "correction_only",
        "rank": 32,
        "full_vocabulary_status": "complete",
        "containment_status": "contained",
        "search_method": "complete_sequential_scan",
        "conditional_certificate_rate": 0.9,
        "median_survivors": 8,
        "p95_survivors": 100,
    }
    direct = {
        "containment_failures": 0,
        "false_certificates": 0,
        "validation_gate_metrics": {
            "median_runtime_proof_bytes": 1_000_000,
            "p95_runtime_proof_bytes": 2_000_000,
            "exact_D_fallback_rate": 0.1,
            "unresolved_after_exact_D_correct_candidate_rate": 0.0,
        },
    }
    gate = reporting._evaluate_gate(
        inputs={
            "factor": {"containment_failures": 0, "false_certificates": 0},
            "direct": direct,
        },
        selected_deployable=selected,
    )
    assert gate["validation_gate_passed"] is True
    assert gate["test_open_eligible"] is True
    missing = reporting._evaluate_gate(
        inputs={
            "factor": {"containment_failures": 0, "false_certificates": 0},
            "direct": None,
        },
        selected_deployable=None,
    )
    assert missing["status"] == "not_run"
    assert missing["test_open_eligible"] is False


def test_generate_report_emits_fail_closed_complete_inventory(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    _make_fixture(work)
    summary = reporting.generate_report(
        work, generated_utc="2026-07-31T12:00:00+00:00"
    )
    run = work / "runs" / "final_report"
    assert summary["test_opened"] is False
    assert summary["test_open_action"] == "none"
    assert summary["validation_gate"]["status"] == "not_run"
    assert summary["validation_gate"]["test_open_eligible"] is False
    assert summary["factorisation"]["oracle_only"] is True
    assert summary["table_inventory"]["generated_count"] == len(
        reporting.REQUIRED_TABLES
    )
    assert summary["plot_inventory"]["generated_count"] == len(
        reporting.REQUIRED_PLOTS
    )

    for filename in reporting.REQUIRED_TABLES:
        path = run / "tables" / filename
        assert path.is_file()
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            assert set(reporting.COMMON_COLUMNS).issubset(reader.fieldnames or [])
            rows = list(reader)
        assert rows
        for row in rows:
            if row["status"] == "not_run":
                assert row["reason"]

    holder = list(
        csv.DictReader(
            (run / "tables" / "holder_bounds.csv").open(
                "r", encoding="utf-8", newline=""
            )
        )
    )
    assert holder[0]["status"] == "not_run"
    assert "winner" not in holder[0]
    scan_rows = list(
        csv.DictReader(
            (run / "tables" / "full_vocabulary_scan.csv").open(
                "r", encoding="utf-8", newline=""
            )
        )
    )
    assert {
        row["evidence_grade"] for row in scan_rows
    } == {"GRADE_B_nominal_geometry_or_oracle"}
    assert all(
        row["certificate_interpretation"]
        == "oracle_clearance_not_grade_b2_token_certificate"
        for row in scan_rows
    )
    assert all(row["grade_b2_certificate"] == "false" for row in scan_rows)
    assert all(row["oracle_clearance"] == "true" for row in scan_rows)
    test_results = list(
        csv.DictReader(
            (run / "tables" / "test_results.csv").open(
                "r", encoding="utf-8", newline=""
            )
        )
    )
    assert test_results[0]["status"] == "not_run"
    assert test_results[0]["test_opened"] == "false"

    for filename in reporting.REQUIRED_PLOTS:
        svg = (run / "plots" / filename).read_text(encoding="utf-8")
        assert "split=" in svg
        assert "evidence_grade=" in svg
        assert "sample_count=" in svg
        assert "factorisation=" in svg
        assert "bound_family=" in svg
        assert "search_method=" in svg
        assert "full_vocabulary_status=" in svg
        assert "test_opened=" in svg

    report_text = (work / "REPORT.md").read_text(encoding="utf-8")
    for index, question in enumerate(reporting.QUESTION_TEXT, 1):
        assert f"{index}. **{question}**" in report_text
    confidence = list(
        csv.DictReader(
            (run / "tables" / "confidence_intervals.csv").open(
                "r", encoding="utf-8", newline=""
            )
        )
    )
    computed = [row for row in confidence if row["status"] == "computed"]
    assert computed
    assert all(row["replicates"] == "2000" for row in computed)
    assert all(row["seed"] == "20260730" for row in computed)
    assert all(row["cluster_unit"] == "whole_sequence" for row in computed)
    assert json.loads(
        (work / "config" / "frozen_operating_point.json").read_text(
            encoding="utf-8"
        )
    )["test_opened"] is False


def test_hash_bound_input_tampering_blocks_reporting(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    _make_fixture(work)
    path = (
        work
        / "runs"
        / "genuine_factor_validation"
        / "tables"
        / "factorisation_inventory.csv"
    )
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(reporting.ReportingFailure, match="hash-bound table changed"):
        reporting.generate_report(work)


def test_generate_report_wrapper_is_safe_and_parses() -> None:
    path = WORK_DIR / "scripts" / "generate_report.ps1"
    source = path.read_text(encoding="utf-8")
    for fragment in (
        "src\\final_reporting.py",
        "tests\\test_final_reporting.py",
        "no:cacheprovider",
        "PYTHONDONTWRITEBYTECODE",
        "--work-dir",
    ):
        assert fragment in source
    for forbidden in (
        "run_frozen_test.ps1",
        "RANKBOUNDS_TEST_ACCESS_AUTHORIZED",
        "test_sequences.txt",
    ):
        assert forbidden not in source

    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is unavailable")
    escaped = str(path).replace("'", "''")
    command = (
        "$tokens=$null;$errors=$null;"
        f"[System.Management.Automation.Language.Parser]::ParseFile('{escaped}',"
        "[ref]$tokens,[ref]$errors)|Out-Null;"
        "if($errors.Count -ne 0){"
        "$errors|ForEach-Object{Write-Error $_.Message};exit 1}"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", command],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

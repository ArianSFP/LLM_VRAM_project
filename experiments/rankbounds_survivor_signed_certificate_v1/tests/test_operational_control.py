from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from accounting import (  # noqa: E402
    StorageProjection,
    candidate_major_pair_projection,
    units_for_bytes,
)
import operational_control as operational  # noqa: E402
from operational_control import (  # noqa: E402
    ENVIRONMENT_BINDING_PATHS,
    OperationalFailure,
    SOURCE_COMMIT,
    build_freeze_record,
    evaluate_continuation_gate,
    evaluate_final_gate,
    hash_code_tree,
    run_frozen_test,
    verify_frozen_record,
    verify_isolation,
)


def continuation_metrics() -> dict[str, object]:
    return {
        "containment_failures": 0,
        "false_certificates": 0,
        "median_coarse_survivors": 8,
        "p95_coarse_survivors": 128,
        "maximum_coarse_survivors": 2048,
        "survivor_direct_d_payload_below_complete_repair": True,
    }


def final_metrics() -> dict[str, object]:
    return {
        **continuation_metrics(),
        "conditional_post_direct_d_certificate_rate": 0.80,
        "median_runtime_proof_bytes": 16 * 2**20,
        "p95_runtime_proof_bytes": 64 * 2**20,
        "exact_d_fallback_rate": 0.20,
        "unresolved_after_exact_d_correct_candidate_rate": 0.05,
        "expert_weight_precision_fallback_count": 0,
    }


def test_continuation_gate_is_exact_at_boundaries_and_fails_missing() -> None:
    assert evaluate_continuation_gate(continuation_metrics())["passed"]
    missing = continuation_metrics()
    del missing["p95_coarse_survivors"]
    result = evaluate_continuation_gate(missing)
    assert not result["passed"]
    assert "p95_coarse_survivors" in result["failed_fields"]


def test_continuation_gate_requires_payload_economics_boolean() -> None:
    metrics = continuation_metrics()
    metrics["survivor_direct_d_payload_below_complete_repair"] = False
    assert not evaluate_continuation_gate(metrics)["passed"]


def test_final_gate_passes_boundaries_and_never_replaces_missing_with_zero() -> None:
    assert evaluate_final_gate(final_metrics())["passed"]
    values = final_metrics()
    values["exact_d_fallback_rate"] = None
    result = evaluate_final_gate(values)
    assert not result["passed"]
    check = next(row for row in result["checks"] if row["field"] == "exact_d_fallback_rate")
    assert check["observed"] is None
    assert check["reason"] == "missing"


def test_rate_outside_unit_interval_is_rejected() -> None:
    metrics = final_metrics()
    metrics["conditional_post_direct_d_certificate_rate"] = 80
    with pytest.raises(OperationalFailure, match="invalid_rate"):
        evaluate_final_gate(metrics)


def test_accounting_rounds_pages_and_projects_without_materialisation() -> None:
    assert units_for_bytes(0, 4096) == 0
    assert units_for_bytes(4097, 4096) == 2
    projection = StorageProjection(value_count=1025, scalar_bytes=4, checksum_bytes=32)
    assert projection.total_bytes == 4132
    assert projection.pages_4k == 2
    pair = candidate_major_pair_projection(10, 2, 3, 4, 2)
    assert pair.value_count == 240
    assert pair.total_bytes > pair.value_bytes


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def _make_freeze_workspace(
    root: Path,
    *,
    oracle_table: bool = False,
    positions: int = 32,
) -> tuple[Path, dict[str, object]]:
    for name in (
        "src",
        "scripts",
        "tests",
        "config",
        "provenance",
        "runs/genuine_validation/tables",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "src/a.py").write_text("x = 1\n", encoding="utf-8")
    driver = root / "src/genuine_validation.py"
    driver.write_text("# authenticated genuine driver fixture\n", encoding="utf-8")
    runner = root / "scripts/frozen_test_runner.py"
    runner.write_text("raise SystemExit(0)\n", encoding="utf-8")
    (root / "config/split_manifest.json").write_text(
        json.dumps(
            {
                "whole_sequence_isolation": True,
                "test_opened": False,
                "test_payload_files_read": 0,
            }
        ),
        encoding="utf-8",
    )
    for relative in ENVIRONMENT_BINDING_PATHS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    common = {
        "source_commit": SOURCE_COMMIT,
        "model_sha": operational.MODEL_SHA256,
        "split": "validation",
        "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
        "full_vocabulary_status": "complete",
        "interval_complete_arithmetic": True,
        "authenticated_records": True,
        "containment_status": "contained",
    }
    scan_rows: list[dict[str, object]] = []
    proof_rows: list[dict[str, object]] = []
    for index in range(positions):
        identity = {
            "sequence": f"validation_sequence_{index // 8}",
            "token_position": index,
            "trace_sha": f"trace_{index // 8}",
        }
        scan_rows.append(
            {
                **common,
                **identity,
                "factorisation": "output_head_basis",
                "rank": 4,
                "bound_family": (
                    "activation_contracted_oracle" if oracle_table else "direct_pair_l2"
                ),
                "rows_covered": operational.VOCABULARY_ROWS,
                "competitor_rows_covered": operational.VOCABULARY_ROWS - 1,
                "survivor_count": 0,
                "candidate_correct": True,
                "logical_bytes": 1024,
                "false_certificate": False,
            }
        )
        proof_rows.append(
            {
                **common,
                **identity,
                "factorisation": "direct_D",
                "rank": 0,
                "bound_family": "no_direct_D_rows_required",
                "competitor": "survivor_set",
                "d_precision_or_correction_count": "D0",
                "token_certified": True,
                "logical_bytes": 0,
            }
        )
    tables = root / "runs/genuine_validation/tables"
    scan = tables / "full_vocabulary_scan.csv"
    proof = tables / "proof_cascade.csv"
    columns = tables / "signed_vocabulary_columns.csv"
    _write_rows(scan, scan_rows)
    _write_rows(proof, proof_rows)
    _write_rows(
        columns,
        [
            {
                "evidence_grade": "not_evaluated",
                "sequence": "not_applicable",
                "token_position": "",
                "reason": "no columns required by the controlled fixture",
            }
        ],
    )
    derived_metrics: dict[str, object] = {
        "containment_failures": 0,
        "false_certificates": 0,
        "median_coarse_survivors": 0.0,
        "p95_coarse_survivors": 0.0,
        "maximum_coarse_survivors": 0,
        "survivor_direct_d_payload_below_complete_repair": True,
        "conditional_post_direct_d_certificate_rate": 1.0,
        "median_runtime_proof_bytes": 1024.0,
        "p95_runtime_proof_bytes": 1024.0,
        "exact_d_fallback_rate": 0.0,
        "unresolved_after_exact_d_correct_candidate_rate": 0.0,
        "expert_weight_precision_fallback_count": 0,
    }
    summary = {
        "schema": "rankbounds-survivor-genuine-validation-v1",
        "run_id": "genuine_validation",
        "source_commit": SOURCE_COMMIT,
        "model_sha": operational.MODEL_SHA256,
        "executing_driver_sha256": _sha(driver),
        "validation_positions": 32,
        "test_positions_opened": 0,
        "test_opened": False,
        "best_coarse_operating_point": {
            "factorisation": "output_head_basis",
            "rank": 4,
        },
        "containment_failures": 0,
        "false_certificates": 0,
        "median_coarse_survivors": 0.0,
        "p95_coarse_survivors": 0.0,
        "maximum_coarse_survivors": 0,
        "survivor_direct_d_payload_below_complete_repair": True,
        "post_direct_d_conditional_rate": 1.0,
        "median_runtime_bytes": 1024.0,
        "p95_runtime_bytes": 1024.0,
        "exact_d_fallback_rate": 0.0,
        "unresolved_after_exact_d_rate": 0.0,
        "expert_weight_precision_fallback_count": 0,
        "table_hashes": {
            scan.name: _sha(scan),
            proof.name: _sha(proof),
            columns.name: _sha(columns),
        },
    }
    (root / "runs/genuine_validation/summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    selection: dict[str, object] = {
        "selected_candidate_set_size": 1,
        "selected_h_construction": "output_head_basis",
        "selected_rank": 4,
        "selected_residual_bound_intersection": ["direct_pair_l2"],
        "selected_column_refinement_policy": "none",
        "selected_direct_d_precision_cascade": ["D4", "D6", "DEXACT"],
        "selected_sparse_correction_order": "largest_absolute",
        "validation_table_paths": [
            "runs/genuine_validation/tables/full_vocabulary_scan.csv",
            "runs/genuine_validation/tables/proof_cascade.csv",
            "runs/genuine_validation/tables/signed_vocabulary_columns.csv",
        ],
        "validation_metrics": derived_metrics,
        "frozen_test_runner": "scripts/frozen_test_runner.py",
        "frozen_test_runner_args": ["--frozen-fixture"],
    }
    return root, selection


def test_freeze_binds_code_tables_environment_and_authorization(tmp_path: Path) -> None:
    work, selection = _make_freeze_workspace(tmp_path / "work")
    frozen = build_freeze_record(work, selection, authorized=True)
    assert frozen["source_commit"] == SOURCE_COMMIT
    verify_frozen_record(work, frozen)
    (work / "src/a.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(OperationalFailure, match="code_changed"):
        verify_frozen_record(work, frozen)


def test_test_guard_requires_explicit_authorization(tmp_path: Path) -> None:
    work, selection = _make_freeze_workspace(tmp_path / "work")
    frozen = build_freeze_record(work, selection, authorized=False)
    with pytest.raises(OperationalFailure, match="not_authorized"):
        verify_frozen_record(work, frozen)


def test_freeze_rejects_oracle_grade_b2_table(tmp_path: Path) -> None:
    work, selection = _make_freeze_workspace(tmp_path / "work", oracle_table=True)
    with pytest.raises(OperationalFailure, match="oracle_selected_as_b2"):
        build_freeze_record(work, selection, authorized=True)


def test_freeze_rejects_forged_declared_metrics(tmp_path: Path) -> None:
    work, selection = _make_freeze_workspace(tmp_path / "work")
    selection["validation_metrics"] = {
        **selection["validation_metrics"],
        "median_coarse_survivors": 8,
    }
    with pytest.raises(OperationalFailure, match="declared_metric_mismatch"):
        build_freeze_record(work, selection, authorized=True)


def test_freeze_binds_factor_rank_and_candidate_set_to_genuine_cascade(tmp_path: Path) -> None:
    work, selection = _make_freeze_workspace(tmp_path / "work")
    selection["selected_rank"] = 8
    with pytest.raises(OperationalFailure, match="selection_not_genuine_operating_point"):
        build_freeze_record(work, selection, authorized=True)
    selection["selected_rank"] = 4
    selection["selected_candidate_set_size"] = 2
    with pytest.raises(OperationalFailure, match="candidate_set_not_evaluated"):
        build_freeze_record(work, selection, authorized=True)


def test_freeze_requires_exactly_32_selected_b2_positions(tmp_path: Path) -> None:
    work, selection = _make_freeze_workspace(tmp_path / "work", positions=31)
    with pytest.raises(OperationalFailure, match="incomplete_selected_validation"):
        build_freeze_record(work, selection, authorized=True)


def test_freeze_recomputes_and_rejects_forged_genuine_summary_metric(tmp_path: Path) -> None:
    work, selection = _make_freeze_workspace(tmp_path / "work")
    path = work / "runs/genuine_validation/summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["median_runtime_bytes"] = 0
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(OperationalFailure, match="summary_metric_mismatch"):
        build_freeze_record(work, selection, authorized=True)


def test_frozen_runner_and_arguments_are_exact_and_split_is_marked_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, selection = _make_freeze_workspace(tmp_path / "work")
    frozen = build_freeze_record(work, selection, authorized=True)
    frozen_path = work / "config/frozen_operating_point.json"
    frozen_path.write_text(json.dumps(frozen), encoding="utf-8")

    with pytest.raises(OperationalFailure, match="runner_not_frozen"):
        run_frozen_test(work, work / "src/a.py", ["--frozen-fixture"])
    with pytest.raises(OperationalFailure, match="runner_arguments_not_frozen"):
        run_frozen_test(work, work / "scripts/frozen_test_runner.py", ["--changed"])

    observed: dict[str, object] = {}

    def fake_run(command, cwd):
        observed["command"] = command
        observed["cwd"] = cwd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(operational.subprocess, "run", fake_run)
    assert run_frozen_test(work) == 0
    split = json.loads((work / "config/split_manifest.json").read_text(encoding="utf-8"))
    assert split["test_opened"] is True
    assert split["test_payload_files_read"] == 1
    assert split["test_open_claims"] == 1
    assert split["test_access_state"] == "frozen_runner_completed"
    assert split["test_run_exit_code"] == 0
    assert observed["command"][-1] == "--frozen-fixture"


def test_frozen_test_wrapper_has_no_runtime_runner_override() -> None:
    source = (WORK_DIR / "scripts/run_frozen_test.ps1").read_text(encoding="utf-8")
    assert "$Runner" not in source
    assert "$RunnerArguments" not in source
    assert '"run-frozen-test"' in source


def test_isolation_manifest_comparison_fails_changed_aggregate(tmp_path: Path) -> None:
    provenance = tmp_path / "provenance"
    provenance.mkdir()
    for before, after in (
        ("source_before.json", "source_after.json"),
        ("dual_source_before.json", "dual_source_after.json"),
        ("trace_source_before.json", "trace_source_after.json"),
        ("repository_outside_before.json", "repository_outside_after.json"),
    ):
        records = [{"relative_path": "a", "bytes": 1, "sha256": "record"}]
        (provenance / before).write_text(json.dumps({"aggregate_sha256": "a", "file_count": 1, "total_bytes": 1, "files": records, "enumeration_errors": []}), encoding="utf-8")
        observed = "b" if before.startswith("dual") else "a"
        (provenance / after).write_text(json.dumps({"aggregate_sha256": observed, "file_count": 1, "total_bytes": 1, "files": records, "enumeration_errors": []}), encoding="utf-8")
    result = verify_isolation(tmp_path)
    assert not result["passed"]
    assert next(row for row in result["comparisons"] if row["before"].startswith("dual"))["status"] == "fail"


def test_isolation_fails_closed_on_enumeration_errors_and_record_drift(tmp_path: Path) -> None:
    provenance = tmp_path / "provenance"
    provenance.mkdir()
    for before, after in operational.SOURCE_MANIFEST_PAIRS:
        before_payload = {
            "aggregate_sha256": "a",
            "file_count": 1,
            "total_bytes": 1,
            "files": [{"relative_path": "a", "bytes": 1, "sha256": "same"}],
            "enumeration_errors": [],
        }
        after_payload = json.loads(json.dumps(before_payload))
        if before.startswith("source"):
            before_payload["enumeration_errors"] = [{"target": "denied", "category": "PermissionDenied"}]
            after_payload["enumeration_errors"] = list(before_payload["enumeration_errors"])
        if before.startswith("trace"):
            after_payload["files"][0]["sha256"] = "different-even-with-same-aggregate"
        (provenance / before).write_text(json.dumps(before_payload), encoding="utf-8")
        (provenance / after).write_text(json.dumps(after_payload), encoding="utf-8")
    result = verify_isolation(tmp_path)
    assert not result["passed"]
    source = next(row for row in result["comparisons"] if row["before"].startswith("source"))
    trace = next(row for row in result["comparisons"] if row["before"].startswith("trace"))
    assert source["before_complete"] is False
    assert trace["file_records_equal"] is False


def test_bootstrap_hashes_fresh_content_and_blocks_enumeration_errors() -> None:
    source = (WORK_DIR / "scripts/bootstrap_workspace.ps1").read_text(encoding="utf-8")
    assert "hash_cache_" not in source
    assert "Get-FileHash -LiteralPath $File.FullName" in source
    assert "Recursive repository enumeration was incomplete" in source


def test_code_tree_hash_is_deterministic(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/z.py").write_text("z=1\n", encoding="utf-8")
    assert hash_code_tree(tmp_path)["sha256"] == hash_code_tree(tmp_path)["sha256"]

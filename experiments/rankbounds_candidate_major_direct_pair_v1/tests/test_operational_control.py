from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC = WORK_DIR / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import operational_control as operational  # noqa: E402
import freeze_selection  # noqa: E402
from operational_control import (  # noqa: E402
    FOLDED_G_SHA256,
    MODEL_SHA256,
    SOURCE_BRANCH,
    SOURCE_COMMIT,
    OperationalFailure,
    build_freeze_record,
    evaluate_continuation_gate,
    evaluate_final_gate,
    freeze_operating_point,
    run_frozen_test,
    verify_frozen_record,
    verify_isolation,
)


def final_metrics() -> dict[str, object]:
    return {
        "containment_failures": 0,
        "false_certificates": 0,
        "at_least_one_width_meets_all_geometry_and_D6_traffic_limits": True,
        "conditional_post_direct_d_certificate_rate": 0.80,
        "unconditional_post_direct_d_certificate_rate": 0.80,
        "median_pre_direct_d_survivors": 32,
        "p95_pre_direct_d_survivors": 256,
        "maximum_pre_direct_d_survivors": 256,
        "median_runtime_proof_bytes": 16 * 2**20,
        "p95_runtime_proof_bytes": 64 * 2**20,
        "exact_d_fallback_rate": 0.20,
        "unresolved_after_exact_d_correct_candidate_rate": 0.05,
        "expert_weight_precision_fallback_count": 0,
    }


def test_gates_pass_boundaries_and_missing_is_not_zero() -> None:
    metrics = final_metrics()
    assert evaluate_continuation_gate(metrics)["passed"]
    assert evaluate_final_gate(metrics)["passed"]
    metrics["containment_failures"] = None
    result = evaluate_final_gate(metrics)
    assert not result["passed"]
    check = next(row for row in result["checks"] if row["field"] == "containment_failures")
    assert check["reason"] == "missing"
    assert check["observed"] is None


def test_rate_outside_unit_interval_is_rejected() -> None:
    metrics = final_metrics()
    metrics["conditional_post_direct_d_certificate_rate"] = 80
    with pytest.raises(OperationalFailure, match="invalid_rate"):
        evaluate_final_gate(metrics)


def test_final_gate_uses_post_cascade_rates_and_traffic_not_a_second_coarse_gate() -> None:
    metrics = final_metrics()
    metrics["median_pre_direct_d_survivors"] = 10_000
    metrics["p95_pre_direct_d_survivors"] = 20_000
    metrics["maximum_pre_direct_d_survivors"] = 30_000
    assert evaluate_final_gate(metrics)["passed"]


def _manifest(error_path: Path | None = None, *, digest: str = "a" * 64) -> dict[str, object]:
    errors = [] if error_path is None else [
        {"path": str(error_path), "type": "PermissionError", "message": "message may vary"}
    ]
    return {
        "aggregate_sha256": "b" * 64,
        "file_count": 1,
        "total_bytes": 7,
        "files": [
            {
                "relative_path": "experiments/source/a.txt",
                "bytes": 7,
                "last_write_utc": "2026-01-01T00:00:00Z",
                "sha256": digest,
            }
        ],
        "enumeration_errors": errors,
    }


def _write_isolation_fixture(
    work: Path,
    *,
    approved_error: bool = True,
    drift_error: bool = False,
    drift_record: bool = False,
    outside_tracked: bool = False,
) -> None:
    provenance = work / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    (provenance / "integrity_incidents.json").write_text(
        json.dumps(
            {
                "schema": "rankbounds-candidate-major-integrity-incidents-v1",
                "incidents": [],
            }
        ),
        encoding="utf-8",
    )
    repo = work.parents[1]
    cache = repo / (".pytest_cache" if approved_error else "private_model_data")
    for before_name, after_name in operational.SOURCE_MANIFEST_PAIRS:
        before = _manifest(cache)
        after_cache = repo / "pytest_cache_audit" if drift_error and before_name.startswith("trace") else cache
        after = _manifest(after_cache, digest=("c" * 64 if drift_record and before_name.startswith("source") else "a" * 64))
        after["files"][0]["last_write_utc"] = "2030-12-31T23:59:59Z"
        (provenance / before_name).write_text(json.dumps(before), encoding="utf-8")
        (provenance / after_name).write_text(json.dumps(after), encoding="utf-8")
    checkpoint = {
        "source_branch": SOURCE_BRANCH,
        "source_commit": SOURCE_COMMIT,
        "expected_source_commit": SOURCE_COMMIT,
        "source_commit_matches": True,
        "current_branch": operational.EXPERIMENT_BRANCH,
        "committed_paths_since_source": "",
        "committed_paths_touched_since_source": "",
        "tracked_status": " M README.md" if outside_tracked else f" M {work.relative_to(repo).as_posix()}/src/a.py",
        "untracked_status": f"?? {work.relative_to(repo).as_posix()}/",
    }
    (provenance / "source_checkpoint_before.json").write_text(json.dumps(checkpoint), encoding="utf-8")
    (provenance / "source_checkpoint_after.json").write_text(json.dumps(checkpoint), encoding="utf-8")


def test_isolation_allows_unchanged_approved_cache_errors_and_ignores_timestamps(tmp_path: Path) -> None:
    work = tmp_path / "repo" / "experiments" / "work"
    _write_isolation_fixture(work)
    result = verify_isolation(work)
    assert result["passed"]
    assert result["final_verification"]
    assert all(row["file_records_equal_ignoring_timestamps"] for row in result["comparisons"])
    assert all(row["approved_unchanged_inaccessible_cache_paths"] for row in result["comparisons"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"drift_error": True},
        {"drift_record": True},
        {"approved_error": False},
        {"outside_tracked": True},
    ],
)
def test_isolation_rejects_error_record_policy_or_tracked_drift(tmp_path: Path, kwargs: dict[str, bool]) -> None:
    work = tmp_path / "repo" / "experiments" / "work"
    _write_isolation_fixture(work, **kwargs)
    assert not verify_isolation(work)["passed"]


def test_missing_after_is_explicitly_pending_not_a_final_pass(tmp_path: Path) -> None:
    work = tmp_path / "repo" / "experiments" / "work"
    _write_isolation_fixture(work)
    for _, after in operational.SOURCE_MANIFEST_PAIRS:
        (work / "provenance" / after).unlink()
    (work / "provenance/source_checkpoint_after.json").unlink()
    result = verify_isolation(work, require_after=False)
    assert result["passed"]
    assert result["status"] == "pass_pending_after"
    assert not result["final_verification"]
    assert not verify_isolation(work, require_after=True)["passed"]


def test_isolation_rejects_new_untracked_path_outside_work(tmp_path: Path) -> None:
    work = tmp_path / "repo" / "experiments" / "work"
    _write_isolation_fixture(work)
    path = work / "provenance/source_checkpoint_after.json"
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    checkpoint["untracked_status"] += "\n?? new-outside-cache/"
    path.write_text(json.dumps(checkpoint), encoding="utf-8")
    assert not verify_isolation(work)["passed"]


def test_isolation_rejects_any_commit_that_touched_outside_work(tmp_path: Path) -> None:
    work = tmp_path / "repo" / "experiments" / "work"
    _write_isolation_fixture(work)
    path = work / "provenance/source_checkpoint_after.json"
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    checkpoint["committed_paths_touched_since_source"] = "README.md"
    path.write_text(json.dumps(checkpoint), encoding="utf-8")
    assert not verify_isolation(work)["passed"]


def test_integrity_incident_must_be_removed_and_outside_work(tmp_path: Path) -> None:
    work = tmp_path / "repo" / "experiments" / "work"
    _write_isolation_fixture(work)
    incident_path = work.parents[1] / "v/cache/nodeids"
    incident_path.parent.mkdir(parents=True)
    incident_path.write_text("[]", encoding="utf-8")
    ledger = {
        "schema": "rankbounds-candidate-major-integrity-incidents-v1",
        "incidents": [
            {
                "repository_relative_path": "v/cache/nodeids",
                "status": "removed",
                "scientific_impact": "none",
                "remediation": "removed",
            }
        ],
    }
    (work / "provenance/integrity_incidents.json").write_text(
        json.dumps(ledger), encoding="utf-8"
    )
    assert not verify_isolation(work)["passed"]
    incident_path.unlink()
    assert verify_isolation(work)["passed"]


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_freeze_workspace(
    root: Path,
    *,
    oracle: bool = False,
    positions: int = 32,
    selected: bool = True,
) -> tuple[Path, dict[str, object], Path]:
    for name in (
        "src",
        "scripts",
        "tests",
        "config",
        "provenance",
        "runs/validation/tables",
        "runs/validation_survivor_direct_d/tables",
        "runs/validation_survivor_direct_d/checkpoints",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "src/a.py").write_text("x = 1\n", encoding="utf-8")
    runner = root / "src/frozen_test_runner.py"
    runner.write_text("raise SystemExit(0)\n", encoding="utf-8")
    for relative in operational.ENVIRONMENT_BINDING_PATHS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    split = {
        "train": {"sequences": 8, "positions": 64},
        "validation": {"sequences": 4, "positions": 32},
        "test": {"sequences": 4, "positions": 32},
        "whole_sequence_overlap": 0,
        "test_authorized": False,
        "test_opened": False,
        "test_payload_reads": 0,
    }
    access = {
        "test_authorized": False,
        "test_opened": False,
        "test_payload_files_read": 0,
    }
    ledger = {"authorized": False, "opened": False, "payload_reads": 0, "events": []}
    (root / "config/split_manifest.json").write_text(json.dumps(split), encoding="utf-8")
    (root / "config/test_access.json").write_text(json.dumps(access), encoding="utf-8")
    (root / "provenance/test_access_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
    _write_isolation_fixture(root)

    common = {
        "run_id": "validation",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA256,
        "split": "validation",
        "evidence_grade": "GRADE_B2_deployable_continuous_full_vocabulary_certificate",
        "bound_family": "activation_contracted_oracle" if oracle else "expert_sum_direct_pair_l2",
        "block_width": 512,
        "norm_encoding": "float32_upward",
        "direct_D_stage": "D0",
        "correction_count": 0,
        "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
        "containment_status": "contained",
        "test_opened": False,
    }
    scans: list[dict[str, object]] = []
    proofs: list[dict[str, object]] = []
    for index in range(positions):
        identity = {
            "sequence": f"validation_{index // 8}",
            "token_position": index % 8,
            "candidate": 1000 + index,
            "trace_sha": f"trace_{index // 8}",
        }
        scans.append(
            {
                **common,
                **identity,
                "competitor": "all_vocabulary",
                "expert": "all_selected",
                "candidate_correct": True,
                "false_certificate": False,
                "certified": True,
                "survivors": 0,
                "logical_bytes": 1024,
                "containment_failures": 0,
            }
        )
        proofs.append(
            {
                **common,
                **identity,
                "competitor": "survivor_set",
                "expert": "all_selected",
                "token_certified": True,
                "survivors_remaining": 0,
                "incremental_logical_bytes": 1024,
                "cumulative_logical_bytes": 1024,
            }
        )
    tables = root / "runs/validation/tables"
    audit_rows = [
        {
            **common,
            **{
                "sequence": f"validation_{index // 8}",
                "token_position": index % 8,
                "candidate": 1000 + index,
                "trace_sha": f"trace_{index // 8}",
            },
            "competitor": "chunk",
            "expert": 1,
            "failure_count": 0,
        }
        for index in range(positions)
    ]
    rows_by_name: dict[str, list[dict[str, object]]] = {
        "full_vocabulary_scan.csv": scans,
        "proof_cascade.csv": proofs,
        "validation_selection.csv": [
            {
                **common,
                "sequence": "aggregate",
                "token_position": "aggregate",
                "candidate": "aggregate",
                "competitor": "all_vocabulary",
                "expert": "all_selected",
                "trace_sha": "not_applicable",
                "bound_family": "validation_selection",
                "selected": selected,
                "continuation_gate_passed": True,
                "selected_candidate_source": "rank_zero_shadow_top1",
            }
        ],
        "soundness_audit.csv": audit_rows,
    }
    for name in operational.REQUIRED_GATE_TABLE_NAMES:
        rows_by_name.setdefault(name, [{"status": "not_applicable", "evidence_grade": "not_evaluated"}])
    coarse_hashes: dict[str, str] = {}
    cascade_hashes: dict[str, str] = {}
    for name, rows in rows_by_name.items():
        if name in operational.COARSE_GATE_TABLE_NAMES:
            path = tables / name
            hashes = coarse_hashes
        else:
            path = root / "runs/validation_survivor_direct_d/tables" / name
            hashes = cascade_hashes
            if name == "direct_d_survivor_results.csv":
                rows = [
                    {
                        **common,
                        **{
                            "sequence": f"validation_{index // 8}",
                            "token_position": index % 8,
                            "candidate": 1000 + index,
                            "trace_sha": f"trace_{index // 8}",
                        },
                        "complete_vocabulary_status": "coarse_complete_then_all_survivors_refined",
                        "candidate_correct": True,
                        "certified": True,
                        "false_certificate": False,
                        "containment_failures": 0,
                        "survivors_entering_D4": 0,
                        "survivors_after_exact": 0,
                        "exact_D_fallback": False,
                        "uncertified_after_exact_D": False,
                        "total_logical_bytes": 1024,
                    }
                    for index in range(positions)
                ]
            elif name == "soundness_audit.csv":
                rows = audit_rows
        _write_rows(path, rows)
        hashes[name] = _sha(path)
    summary = {
        "schema": "rankbounds-candidate-major-genuine-stage-v1",
        "stage": "validation",
        "status": "complete",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "folded_g_sha256": FOLDED_G_SHA256,
        "positions": 32,
        "continuation_gate_passed": True,
        "test_opened": False,
        "best_block_width": 512,
        "table_hashes": coarse_hashes,
    }
    coarse_summary_path = root / "runs/validation/summary.json"
    coarse_summary_path.write_text(json.dumps(summary), encoding="utf-8")
    (root / "runs/validation/resolved_config.json").write_text(
        json.dumps(
            {
                "schema": "rankbounds-candidate-major-genuine-run-config-v1",
                "stage": "validation",
                "source_commit": SOURCE_COMMIT,
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    metrics = {
        "containment_failures": 0,
        "false_certificates": 0,
        "at_least_one_width_meets_all_geometry_and_D6_traffic_limits": True,
        "conditional_post_direct_d_certificate_rate": 1.0,
        "unconditional_post_direct_d_certificate_rate": 1.0,
        "median_pre_direct_d_survivors": 0.0,
        "p95_pre_direct_d_survivors": 0.0,
        "maximum_pre_direct_d_survivors": 0,
        "median_runtime_proof_bytes": 1024.0,
        "p95_runtime_proof_bytes": 1024.0,
        "exact_d_fallback_rate": 0.0,
        "unresolved_after_exact_d_correct_candidate_rate": 0.0,
        "expert_weight_precision_fallback_count": 0,
    }
    cascade_summary = {
        "schema": "rankbounds-candidate-major-survivor-cascade-v1",
        "status": "complete",
        "run_id": "validation_survivor_direct_d",
        "coarse_run_id": "validation",
        "coarse_summary_sha256": _sha(coarse_summary_path),
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "folded_g_sha256": FOLDED_G_SHA256,
        "positions": 32,
        "containment_failures": 0,
        "false_certificates": 0,
        "conditional_certificate_rate": 1.0,
        "unconditional_certificate_rate": 1.0,
        "exact_D_fallback_rate": 0.0,
        "unresolved_after_exact_D_correct_candidate_rate": 0.0,
        "median_runtime_logical_bytes": 1024.0,
        "p95_runtime_logical_bytes": 1024.0,
        "test_opened": False,
        "table_hashes": cascade_hashes,
    }
    cascade_summary_path = root / "runs/validation_survivor_direct_d/summary.json"
    cascade_summary_path.write_text(json.dumps(cascade_summary), encoding="utf-8")
    (root / "runs/validation_survivor_direct_d/resolved_config.json").write_text(
        json.dumps(
            {
                "schema": "rankbounds-candidate-major-survivor-cascade-config-v1",
                "run_id": "validation_survivor_direct_d",
                "coarse_run_id": "validation",
                "coarse_summary_sha256": _sha(coarse_summary_path),
                "source_commit": SOURCE_COMMIT,
                "model_sha256": MODEL_SHA256,
                "folded_g_sha256": FOLDED_G_SHA256,
                "test_opened": False,
                "stages": ["D4", "DS4", "DS8", "DS16", "DS32", "D6", "DEXACT"],
                "sparse_order": "largest_absolute_residual_coefficient",
            }
        ),
        encoding="utf-8",
    )
    (root / "runs/validation_survivor_direct_d/checkpoints/run_complete.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "summary_sha256": _sha(cascade_summary_path),
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    paths = [
        *(f"runs/validation/tables/{name}" for name in sorted(operational.COARSE_GATE_TABLE_NAMES)),
        *(
            f"runs/validation_survivor_direct_d/tables/{name}"
            for name in sorted(operational.CASCADE_GATE_TABLE_NAMES)
        ),
    ]
    selection_payload: dict[str, object] = {
        "coarse_validation_run_id": "validation",
        "survivor_cascade_run_id": "validation_survivor_direct_d",
        "selected_candidate_source": "rank_zero_shadow_top1",
        "selected_candidate_count": 1,
        "selected_block_width": 512,
        "selected_norm_encoding": "float32_upward",
        "selected_residual_bounds": ["expert_sum_direct_pair_l2"],
        "selected_direct_d_cascade": ["D4", "DS4", "DS8", "DS16", "DS32", "D6", "DEXACT"],
        "selected_sparse_order": "largest_absolute_residual_coefficient",
        "static_database_format": "candidate_major_float32_upward_block_norms_plus_nested_direct_D_dual_v1",
        "validation_table_paths": paths,
        "validation_metrics": metrics,
        "frozen_test_runner": "src/frozen_test_runner.py",
        "frozen_test_runner_args": ["--execute-frozen-test", "--work-dir", "."],
    }
    selection_path = root / "config/selection.json"
    selection_path.write_text(json.dumps(selection_payload), encoding="utf-8")
    return root, selection_payload, selection_path


def test_freeze_binds_code_tables_environment_summary_and_isolation(tmp_path: Path) -> None:
    work, selection, _ = _make_freeze_workspace(tmp_path / "repo/experiments/work")
    frozen = build_freeze_record(work, selection, authorized=True)
    assert frozen["source_commit"] == SOURCE_COMMIT
    assert frozen["authenticated_validation_metrics"]["median_runtime_proof_bytes"] == 1024.0
    assert frozen["authenticated_validation_metrics"]["p95_runtime_proof_bytes"] == 1024.0
    (work / "src/a.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(OperationalFailure, match="code_changed"):
        verify_frozen_record(work, frozen)


def test_selection_is_derived_separately_without_mutating_coarse_table(tmp_path: Path) -> None:
    work, _, _ = _make_freeze_workspace(tmp_path / "repo/experiments/work", selected=False)
    coarse_table = work / "runs/validation/tables/validation_selection.csv"
    before = coarse_table.read_bytes()
    selection = freeze_selection.build_selection(work)
    assert selection["selected_block_width"] == 512
    assert selection["coarse_validation_run_id"] == "validation"
    assert selection["survivor_cascade_run_id"] == "validation_survivor_direct_d"
    assert selection["final_validation_gate_preview"]["passed"] is True
    assert coarse_table.read_bytes() == before


def test_freeze_rejects_oracle_incomplete_positions_and_mismatched_selection(tmp_path: Path) -> None:
    work, selection, _ = _make_freeze_workspace(tmp_path / "one/repo/experiments/work", oracle=True)
    with pytest.raises(OperationalFailure, match="oracle_selected_as_b2"):
        build_freeze_record(work, selection, authorized=True)
    work2, selection2, _ = _make_freeze_workspace(tmp_path / "two/repo/experiments/work", positions=31)
    with pytest.raises(OperationalFailure, match="incomplete_selected_validation"):
        build_freeze_record(work2, selection2, authorized=True)
    work3, selection3, _ = _make_freeze_workspace(tmp_path / "three/repo/experiments/work", selected=False)
    selection3["selected_block_width"] = 64
    with pytest.raises(OperationalFailure, match="selected_width_mismatch"):
        build_freeze_record(work3, selection3, authorized=True)


def test_freeze_rejects_forged_declared_metric(tmp_path: Path) -> None:
    work, selection, _ = _make_freeze_workspace(tmp_path / "repo/experiments/work")
    selection["validation_metrics"] = {**selection["validation_metrics"], "median_runtime_proof_bytes": 0}
    with pytest.raises(OperationalFailure, match="declared_metric_mismatch"):
        build_freeze_record(work, selection, authorized=True)


def test_freeze_rejects_untrusted_runner_path(tmp_path: Path) -> None:
    work, selection, _ = _make_freeze_workspace(tmp_path / "repo/experiments/work")
    alternate = work / "scripts/alternate.py"
    alternate.write_text("raise SystemExit(0)\n", encoding="utf-8")
    selection["frozen_test_runner"] = "scripts/alternate.py"
    with pytest.raises(OperationalFailure, match="untrusted_frozen_runner"):
        build_freeze_record(work, selection, authorized=True)


def test_preflight_failure_does_not_consume_test_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, _, selection_path = _make_freeze_workspace(tmp_path / "repo/experiments/work")
    monkeypatch.setattr(
        operational.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=9, stderr="not ready"),
    )
    with pytest.raises(OperationalFailure, match="frozen_runner_preflight_failed"):
        freeze_operating_point(work, selection_path, authorized=True)
    split = json.loads((work / "config/split_manifest.json").read_text(encoding="utf-8"))
    access = json.loads((work / "config/test_access.json").read_text(encoding="utf-8"))
    assert split["test_opened"] is False and split["test_payload_reads"] == 0
    assert access["test_opened"] is False and access["test_payload_files_read"] == 0


def test_authorized_freeze_and_frozen_runner_are_one_time_and_synchronized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work, _, selection_path = _make_freeze_workspace(tmp_path / "repo/experiments/work")
    frozen = freeze_operating_point(work, selection_path, authorized=True)
    verify_frozen_record(work, frozen)
    observed: dict[str, object] = {}

    def fake_run(command, cwd, check, **kwargs):
        observed.update(command=command, cwd=cwd, check=check)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(operational.subprocess, "run", fake_run)
    assert run_frozen_test(work) == 0
    split = json.loads((work / "config/split_manifest.json").read_text(encoding="utf-8"))
    access = json.loads((work / "config/test_access.json").read_text(encoding="utf-8"))
    ledger = json.loads((work / "provenance/test_access_ledger.json").read_text(encoding="utf-8"))
    assert split["test_opened"] and access["test_opened"] and ledger["opened"]
    assert split["test_payload_reads"] == access["test_payload_files_read"] == ledger["payload_reads"] == 1
    assert observed["command"][-1] == "."
    with pytest.raises(OperationalFailure, match="test_already_open"):
        run_frozen_test(work)


def test_frozen_test_wrapper_exposes_no_runner_override() -> None:
    source = (WORK_DIR / "scripts/run_frozen_test.ps1").read_text(encoding="utf-8")
    assert "$Runner" not in source
    assert "$RunnerArguments" not in source
    assert '"run-frozen-test"' in source


def test_code_tree_hash_is_deterministic(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("x = 1\n", encoding="utf-8")
    assert operational.hash_code_tree(tmp_path)["sha256"] == operational.hash_code_tree(tmp_path)["sha256"]

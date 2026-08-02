from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from stage_control import (  # noqa: E402
    MODEL_SHA256,
    SOURCE_COMMIT,
    STAGES,
    StageControlFailure,
    continuation_gate_passed,
    ensure_run_layout,
    genuine_driver_command,
    genuine_driver_ready,
    stage_decision_row,
    validate_driver_output,
    write_controller_decision,
)


REQUIRED_WRAPPERS = {
    "expert_side_factor": "build_expert_side_factor.ps1",
    "deployable_vocabulary_scan": "run_deployable_vocabulary_scan.ps1",
    "residual_bound_metadata": "build_residual_bound_metadata.ps1",
    "metric_library": "train_metric_library.ps1",
    "direct_d_survivor_cascade": "run_direct_d_survivor_cascade.ps1",
    "signed_column_refinement": "run_signed_column_refinement.ps1",
    "upper_nmf": "train_upper_nmf.ps1",
    "activation_covers": "train_activation_covers.ps1",
    "bound_intersections": "run_bound_intersections.ps1",
    "multi_candidate": "run_multi_candidate.ps1",
    "combined_cascade": "run_combined_cascade.ps1",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_driver_contract(
    work: Path,
    run: Path,
    *,
    status: str,
    table_hashes: dict[str, str] | None = None,
) -> None:
    driver = work / "src/genuine_validation.py"
    driver.parent.mkdir(parents=True, exist_ok=True)
    if not driver.exists():
        driver.write_text("# authenticated genuine validation fixture\n", encoding="utf-8")
    (work / "config").mkdir(parents=True, exist_ok=True)
    config = work / "config/experiment.json"
    if not config.exists():
        config.write_text('{"fixture":true}\n', encoding="utf-8")
    driver_sha = _sha(driver)
    (run / "summary.json").write_text(
        json.dumps(
            {
                "run_id": run.name,
                "status": status,
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA256,
                "executing_driver_sha256": driver_sha,
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    (run / "provenance.json").write_text(
        json.dumps(
            {
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA256,
                "executing_driver_sha256": driver_sha,
                "test_opened": False,
            }
        ),
        encoding="utf-8",
    )
    genuine = work / "runs/genuine_validation"
    ensure_run_layout(genuine)
    (genuine / "summary.json").write_text(
        json.dumps(
            {
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA256,
                "executing_driver_sha256": driver_sha,
                "validation_positions": 32,
                "test_positions_opened": 0,
                "test_opened": False,
                "table_hashes": table_hashes or {},
            }
        ),
        encoding="utf-8",
    )


def test_every_required_wrapper_requests_exactly_its_genuine_stage() -> None:
    assert set(STAGES) == set(REQUIRED_WRAPPERS)
    for stage, filename in REQUIRED_WRAPPERS.items():
        path = WORK_DIR / "scripts" / filename
        source = path.read_text(encoding="utf-8")
        assert f'"{stage}"' in source
        assert "src\\stage_control.py" in source
        assert "run_frozen_test" not in source
        assert "test payload" not in source.lower()


def test_genuine_command_is_validation_only_and_exactly_pins_requested_stage(
    tmp_path: Path,
) -> None:
    work = tmp_path / "repo" / "experiments" / "work"
    work.mkdir(parents=True)
    command = genuine_driver_command(work, STAGES["combined_cascade"], Path(sys.executable))
    assert command[-2:] == ["--requested-stage", "combined_cascade"]
    assert "--trace-source-dir" in command
    assert "--model" in command
    assert not any("test" == item.lower() for item in command)
    assert "--run-frozen-test" not in command


def test_driver_readiness_requires_both_cli_contract_and_main(tmp_path: Path) -> None:
    source = tmp_path / "src"
    source.mkdir()
    driver = source / "genuine_validation.py"
    driver.write_text("# --requested-stage\n", encoding="utf-8")
    assert not genuine_driver_ready(tmp_path)
    driver.write_text(
        "# --requested-stage\nif __name__ == '__main__':\n    pass\n",
        encoding="utf-8",
    )
    assert genuine_driver_ready(tmp_path)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"continuation_gate": {"passed": True}}, True),
        ({"headline": {"continuation_gate_passed": False}}, False),
        ({"operator_continuation_gate": True}, True),
        ({"other": 1}, None),
    ],
)
def test_continuation_gate_extraction_fails_closed_without_invention(
    value: dict[str, object], expected: bool | None
) -> None:
    assert continuation_gate_passed(value) is expected


def test_not_run_row_is_schema_complete_and_never_uses_zero_as_missing() -> None:
    row = stage_decision_row(
        STAGES["metric_library"], status="not_run", reason="scientific_stop_rule"
    )
    required = {
        "run_id",
        "source_commit",
        "model_sha",
        "trace_sha",
        "split",
        "sequence",
        "token_position",
        "candidate",
        "competitor",
        "expert",
        "evidence_grade",
        "factorisation",
        "rank",
        "bound_family",
        "block_width",
        "metric_id",
        "column_count",
        "d_precision_or_correction_count",
        "full_vocabulary_status",
        "containment_status",
    }
    assert required <= set(row)
    assert row["source_commit"] == SOURCE_COMMIT
    assert row["model_sha"] == MODEL_SHA256
    assert row["candidate"] == "not_available"
    assert not any(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == 0
        for value in row.values()
    )
    assert row["test_opened"] is False


def test_controller_decision_is_deterministic_and_has_standard_layout(tmp_path: Path) -> None:
    work = tmp_path / "work"
    run = work / "runs" / "upper_nmf"
    ensure_run_layout(run)
    authentication = {
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA256,
        "trace_sha256": "trace",
        "test_opened": False,
    }
    tests = {"status": "pass", "test_files": ["test_upper_nmf.py"]}
    write_controller_decision(
        work,
        run,
        STAGES["upper_nmf"],
        status="not_run",
        reason="genuine_driver_not_cli_ready",
        authentication=authentication,
        test_result=tests,
    )
    first = {name: _sha(run / name) for name in ("summary.json", "resolved_config.json", "provenance.json")}
    write_controller_decision(
        work,
        run,
        STAGES["upper_nmf"],
        status="not_run",
        reason="genuine_driver_not_cli_ready",
        authentication=authentication,
        test_result=tests,
    )
    second = {name: _sha(run / name) for name in first}
    assert first == second
    assert all((run / name).is_dir() for name in ("tables", "plots", "checkpoints", "logs", "failures"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert summary["unavailable_metrics_replaced_with_zero"] is False
    assert summary["test_opened"] is False


def test_driver_success_without_declared_table_fails_closed(tmp_path: Path) -> None:
    work = tmp_path / "work"
    run = work / "runs" / "metric_library"
    ensure_run_layout(run)
    _prepare_driver_contract(work, run, status="complete")
    with pytest.raises(StageControlFailure, match="missing_stage_tables"):
        validate_driver_output(
            work,
            run,
            STAGES["metric_library"],
            {"test_opened": False},
            {"status": "pass"},
        )


def test_driver_blocked_result_does_not_fabricate_tables(tmp_path: Path) -> None:
    work = tmp_path / "work"
    run = work / "runs" / "activation_covers"
    ensure_run_layout(run)
    _prepare_driver_contract(work, run, status="blocked")
    result = validate_driver_output(
        work,
        run,
        STAGES["activation_covers"],
        {"test_opened": False},
        {"status": "pass"},
    )
    assert result["status"] == "blocked"
    attestation = json.loads(
        (run / "stage_control_attestation.json").read_text(encoding="utf-8")
    )
    assert attestation["present_expected_tables"] == []


def test_stage_table_is_copied_only_after_genuine_hash_authentication(tmp_path: Path) -> None:
    work = tmp_path / "work"
    run = work / "runs" / "bound_intersections"
    genuine = work / "runs" / "genuine_validation"
    ensure_run_layout(run)
    ensure_run_layout(genuine)
    payload = genuine / "tables" / "bound_intersections.csv"
    payload.write_text("status\ncomplete\n", encoding="utf-8")
    _prepare_driver_contract(
        work, run, status="complete", table_hashes={payload.name: _sha(payload)}
    )
    validate_driver_output(
        work,
        run,
        STAGES["bound_intersections"],
        {"test_opened": False},
        {"status": "pass"},
    )
    assert _sha(run / "tables" / payload.name) == _sha(payload)


def test_stage_table_copy_rejects_hash_mismatch(tmp_path: Path) -> None:
    work = tmp_path / "work"
    run = work / "runs" / "bound_intersections"
    genuine = work / "runs" / "genuine_validation"
    ensure_run_layout(run)
    ensure_run_layout(genuine)
    payload = genuine / "tables" / "bound_intersections.csv"
    payload.write_text("status\ncomplete\n", encoding="utf-8")
    _prepare_driver_contract(
        work, run, status="complete", table_hashes={payload.name: "0" * 64}
    )
    with pytest.raises(StageControlFailure, match="unauthenticated_stage_table"):
        validate_driver_output(
            work,
            run,
            STAGES["bound_intersections"],
            {"test_opened": False},
            {"status": "pass"},
        )


def test_preexisting_stage_table_must_match_authenticated_genuine_payload(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    run = work / "runs/bound_intersections"
    genuine = work / "runs/genuine_validation"
    ensure_run_layout(run)
    ensure_run_layout(genuine)
    payload = genuine / "tables/bound_intersections.csv"
    payload.write_text("status\ncomplete\n", encoding="utf-8")
    (run / "tables/bound_intersections.csv").write_text(
        "status\nforged\n", encoding="utf-8"
    )
    _prepare_driver_contract(
        work, run, status="complete", table_hashes={payload.name: _sha(payload)}
    )
    with pytest.raises(StageControlFailure, match="stale_stage_table"):
        validate_driver_output(
            work,
            run,
            STAGES["bound_intersections"],
            {"test_opened": False},
            {"status": "pass"},
        )


def test_success_requires_every_expected_table_not_just_one(tmp_path: Path) -> None:
    work = tmp_path / "work"
    run = work / "runs/metric_library"
    genuine = work / "runs/genuine_validation"
    ensure_run_layout(run)
    ensure_run_layout(genuine)
    only_one = genuine / "tables/metric_dictionary.csv"
    only_one.write_text("status\nnot_run\n", encoding="utf-8")
    _prepare_driver_contract(
        work, run, status="complete", table_hashes={only_one.name: _sha(only_one)}
    )
    with pytest.raises(StageControlFailure, match="missing_stage_tables") as captured:
        validate_driver_output(
            work,
            run,
            STAGES["metric_library"],
            {"test_opened": False},
            {"status": "pass"},
        )
    assert captured.value.details == ["metric_bound_results.csv"]


def test_explicit_not_run_csv_satisfies_each_declared_table_contract(tmp_path: Path) -> None:
    work = tmp_path / "work"
    run = work / "runs/metric_library"
    genuine = work / "runs/genuine_validation"
    ensure_run_layout(run)
    ensure_run_layout(genuine)
    hashes: dict[str, str] = {}
    for name in STAGES["metric_library"].expected_tables:
        path = genuine / "tables" / name
        path.write_text("status,evidence_grade\nnot_run,not_evaluated\n", encoding="utf-8")
        hashes[name] = _sha(path)
    _prepare_driver_contract(work, run, status="complete", table_hashes=hashes)
    result = validate_driver_output(
        work,
        run,
        STAGES["metric_library"],
        {"test_opened": False},
        {"status": "pass"},
    )
    assert result["status"] == "complete"
    assert all((run / "tables" / name).is_file() for name in hashes)


def test_terminal_stage_reuse_rejects_config_drift(tmp_path: Path) -> None:
    work = tmp_path / "work"
    run = work / "runs/bound_intersections"
    genuine = work / "runs/genuine_validation"
    ensure_run_layout(run)
    ensure_run_layout(genuine)
    payload = genuine / "tables/bound_intersections.csv"
    payload.write_text("status\ncomplete\n", encoding="utf-8")
    _prepare_driver_contract(
        work, run, status="complete", table_hashes={payload.name: _sha(payload)}
    )
    validate_driver_output(
        work,
        run,
        STAGES["bound_intersections"],
        {"test_opened": False},
        {"status": "pass"},
    )
    (work / "config/experiment.json").write_text('{"fixture":false}\n', encoding="utf-8")
    with pytest.raises(StageControlFailure, match="stale_stage_attestation"):
        validate_driver_output(
            work,
            run,
            STAGES["bound_intersections"],
            {"test_opened": False},
            {"status": "pass"},
        )

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.common import WORK_DIR
from src.reporting import TABLE_EXTRA_COLUMNS
from src.stage_status import write_unavailable_run


REQUIRED_SCRIPTS = {
    "bootstrap_workspace.ps1",
    "verify_inputs.ps1",
    "freeze_gate_a_contract.ps1",
    "build_cache_alignment.ps1",
    "run_gate_a.ps1",
    "audit_trace_capability.ps1",
    "run_layer39_smoke.ps1",
    "run_k2_smoke.ps1",
    "capture_calibration.ps1",
    "run_block_width_sweep.ps1",
    "run_cancellation_analysis.ps1",
    "run_progressive_row_repair.ps1",
    "run_all_layer_screen.ps1",
    "train_activation_codebooks.ps1",
    "run_validation.ps1",
    "freeze_operating_point.ps1",
    "run_fresh_heldout.ps1",
    "build_gpu_poc.ps1",
    "generate_report.ps1",
    "verify_isolation.ps1",
    "resume_experiment.ps1",
}

REQUIRED_CONFIGS = {
    "experiment.json",
    "gate_a.json",
    "trace_plan.json",
    "block_widths.json",
    "norm_encodings.json",
    "residual_stages.json",
    "block_refinement.json",
    "codebooks.json",
    "gpu_poc.json",
    "split_manifest.json",
    "frozen_operating_point.json",
}


def test_required_wrapper_and_config_inventory() -> None:
    assert REQUIRED_SCRIPTS <= {path.name for path in (WORK_DIR / "scripts").glob("*.ps1")}
    assert REQUIRED_CONFIGS <= {path.name for path in (WORK_DIR / "config").glob("*.json")}
    for name in REQUIRED_CONFIGS:
        value = json.loads((WORK_DIR / "config" / name).read_text(encoding="utf-8"))
        assert isinstance(value, dict)
        assert value


def test_unavailable_run_has_complete_contract(tmp_path: Path, monkeypatch) -> None:
    # Keep the production run tree untouched while testing the writer contract.
    import src.stage_status as module

    monkeypatch.setattr(module, "make_run_directory", lambda category, run_id: _make(tmp_path / category / run_id))
    run_dir = write_unavailable_run(
        category="blocked_stage",
        run_id="deterministic-test",
        stage="TEST_STAGE",
        reason="authenticated_input_unavailable",
    )
    for name in ("resolved_config.json", "provenance.json", "summary.json", "STATUS.md", "REPORT.md"):
        assert (run_dir / name).is_file()
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        assert (run_dir / name).is_dir()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "UNAVAILABLE_NOT_RUN"
    assert summary["numeric_zero_imputed"] is False
    assert summary["heldout_opened"] is False
    assert {path.name for path in (run_dir / "tables").glob("*.csv")} == set(TABLE_EXTRA_COLUMNS)
    for table in (run_dir / "tables").glob("*.csv"):
        with table.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert rows[0]["status"] == "UNAVAILABLE_NOT_RUN"
        assert rows[0]["unavailable_reason"] == "authenticated_input_unavailable"


def test_unavailable_writer_refuses_to_relabel_scientific_run(tmp_path: Path, monkeypatch) -> None:
    import pytest
    import src.stage_status as module

    run_dir = tmp_path / "runs" / "blocked_stage" / "existing-run"
    run_dir.mkdir(parents=True)
    (run_dir / "summary.json").write_text(
        json.dumps({"status": "pass", "scientific_result_claimed": True}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        module,
        "make_run_directory",
        lambda category, run_id: _make(tmp_path / "runs" / category / run_id),
    )
    # Align the computed intended path with the patched run-directory factory.
    monkeypatch.setattr(module, "WORK_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        module.write_unavailable_run(
            category="blocked_stage",
            run_id="existing-run",
            stage="TEST_STAGE",
            reason="input_unavailable",
        )


def _make(path: Path) -> Path:
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        (path / name).mkdir(parents=True, exist_ok=True)
    return path

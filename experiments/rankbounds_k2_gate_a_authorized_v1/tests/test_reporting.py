from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

import reporting  # noqa: E402


def _payloads() -> tuple[dict, dict, dict, str, str]:
    return (
        {"schema": "test-config-v1", "held_out_status": "closed"},
        {"schema": "test-provenance-v1", "held_out_opened": False},
        {"schema": "test-summary-v1", "held_out_status": "closed"},
        "# Status\n\nDeterministic. Held-out closed.\n",
        "# Report\n\nUnavailable values stay unavailable.\n",
    )


def test_heldout_closure_accepts_only_closed_evidence() -> None:
    reporting.assert_heldout_closed(
        {
            "held_out_status": "closed",
            "heldout_opened": False,
            "nested": [{"heldout_allowed": False}],
        }
    )
    with pytest.raises(reporting.ReportingContractError):
        reporting.assert_heldout_closed({"held_out_status": "open"})
    with pytest.raises(reporting.ReportingContractError):
        reporting.assert_heldout_closed({"heldout_opened": True})
    with pytest.raises(reporting.ReportingContractError):
        reporting.assert_heldout_closed({"heldout_allowed": True})


def test_unavailable_row_has_complete_identity_and_no_numeric_zero() -> None:
    row = reporting.unavailable_row("stage not authorized")
    reporting.validate_scientific_row(row)
    assert set(reporting.REQUIRED_ROW_IDENTITY_FIELDS) <= set(row)
    assert row["availability"] == "unavailable"
    assert row["reported_as_zero"] == "false"
    assert all(value != 0 and value != 0.0 for value in row.values())


def test_required_row_identity_rejects_missing_field() -> None:
    row = reporting.unavailable_row("stage not authorized")
    del row["trace_sha"]
    with pytest.raises(reporting.ReportingContractError):
        reporting.validate_scientific_row(row)


def test_missing_tables_get_only_explicit_unavailable_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reporting, "WORK_DIR", tmp_path)
    existing = tmp_path / "artifacts" / reporting.REQUIRED_TABLES[0]
    existing.parent.mkdir(parents=True)
    existing.write_text("sentinel\n", encoding="utf-8")
    created = reporting.ensure_required_table_placeholders(reason="not authorized")
    assert len(created) == len(reporting.REQUIRED_TABLES) - 1
    assert existing.read_text(encoding="utf-8") == "sentinel\n"
    for path in created:
        assert reporting.validate_table_identity(path) == 1
        text = path.read_text(encoding="utf-8")
        assert ",unavailable," in text
        assert ",0," not in text


def test_reporting_snapshot_rerun_is_deterministic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reporting, "WORK_DIR", tmp_path)
    first = reporting.generate_reporting_snapshot(
        run_id="deterministic-report", placeholder_reason="not authorized"
    )
    run_dir = tmp_path / "runs" / "reporting" / "deterministic-report"
    before = {
        path.relative_to(run_dir): path.read_bytes()
        for path in run_dir.rglob("*")
        if path.is_file()
    }
    second = reporting.generate_reporting_snapshot(
        run_id="deterministic-report", placeholder_reason="not authorized"
    )
    after = {
        path.relative_to(run_dir): path.read_bytes()
        for path in run_dir.rglob("*")
        if path.is_file()
    }
    assert first == second
    assert before == after


def test_run_scaffold_resume_is_byte_deterministic(tmp_path: Path) -> None:
    run_dir = tmp_path / "deterministic-run"
    resolved, provenance, summary, status, report = _payloads()
    first = reporting.initialize_or_resume_run(
        run_dir,
        resolved_config=resolved,
        provenance=provenance,
        summary=summary,
        status_text=status,
        report_text=report,
    )
    assert first is False
    manifest_before = (run_dir / "checkpoints" / "run_scaffold_manifest.json").read_bytes()
    hashes_before = {
        name: (run_dir / name).read_bytes()
        for name in ("resolved_config.json", "provenance.json", "summary.json", "STATUS.md", "REPORT.md")
    }
    second = reporting.initialize_or_resume_run(
        run_dir,
        resolved_config=resolved,
        provenance=provenance,
        summary=summary,
        status_text=status,
        report_text=report,
    )
    assert second is True
    assert manifest_before == (run_dir / "checkpoints" / "run_scaffold_manifest.json").read_bytes()
    assert hashes_before == {
        name: (run_dir / name).read_bytes()
        for name in hashes_before
    }
    verified = reporting.resume_run(run_dir)
    assert verified["resume_verified"] is True
    assert verified["held_out_status"] == "closed"
    for name in ("tables", "plots", "checkpoints", "logs", "failures"):
        assert (run_dir / name).is_dir()


def test_run_resume_rejects_changed_config_and_tampered_file(tmp_path: Path) -> None:
    run_dir = tmp_path / "tamper-run"
    resolved, provenance, summary, status, report = _payloads()
    reporting.initialize_or_resume_run(
        run_dir,
        resolved_config=resolved,
        provenance=provenance,
        summary=summary,
        status_text=status,
        report_text=report,
    )
    changed = dict(resolved)
    changed["new_setting"] = True
    with pytest.raises(reporting.ReportingContractError):
        reporting.initialize_or_resume_run(
            run_dir,
            resolved_config=changed,
            provenance=provenance,
            summary=summary,
            status_text=status,
            report_text=report,
        )
    (run_dir / "summary.json").write_text(json.dumps({"tampered": True}), encoding="utf-8")
    with pytest.raises(reporting.ReportingContractError):
        reporting.resume_run(run_dir)

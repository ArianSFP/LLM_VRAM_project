from pathlib import Path

import pytest

from src.reporting import (
    REQUIRED_ROW_FIELDS,
    ReportingError,
    create_run_bundle,
    remote_only_manifest,
    unavailable_record,
    validate_rows,
)


def complete_row():
    return {field: "not_applicable" for field in REQUIRED_ROW_FIELDS} | {
        "run_id": "controlled",
        "heldout_opened_status": False,
    }


def test_required_identity_row_passes():
    assert validate_rows([complete_row()]) == tuple(complete_row().keys())


def test_missing_identity_fails_closed():
    row = complete_row()
    del row["route_status"]
    with pytest.raises(ReportingError):
        validate_rows([row])


def test_unavailable_is_not_numeric_zero():
    record = unavailable_record("genuine trace absent", blocking_operation="layer38_trace")
    assert record["availability"] == "unavailable"
    assert record["numeric_value"] is None


def test_run_bundle_has_required_children(tmp_path: Path):
    work = tmp_path / "work"
    work.mkdir()
    run = create_run_bundle(work, "smoke", resolved_config={}, provenance={})
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        assert (run / child).is_dir()
    for name in ("resolved_config.json", "provenance.json", "summary.json", "STATUS.md", "REPORT.md"):
        assert (run / name).is_file()


def test_remote_only_manifest_stays_under_workspace():
    manifest = remote_only_manifest(
        [{"remote_path": "/workspace/results/huge.db", "reason": "too large"}]
    )
    assert manifest["entries"][0]["remote_path"].endswith("huge.db")
    with pytest.raises(ReportingError):
        remote_only_manifest([{"remote_path": "/tmp/leak", "reason": "bad"}])

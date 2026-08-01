from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import combined_cascade


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _work(tmp_path: Path) -> Path:
    work = tmp_path / "combined_work"
    for relative, value in (
        (
            "config/split_manifest.json",
            {"test_authorized": False, "test_opened": False, "test_payload_reads": 0},
        ),
        (
            "config/test_access.json",
            {"test_authorized": False, "test_opened": False, "test_payload_files_read": 0},
        ),
        (
            "provenance/test_access_ledger.json",
            {"authorized": False, "opened": False, "payload_reads": 0, "events": []},
        ),
    ):
        _json(work / relative, value)
    for name in ("src", "scripts", "tests"):
        (work / name).mkdir(parents=True, exist_ok=True)
        (work / name / "marker.txt").write_text(name, encoding="utf-8")
    return work


def _top_two_run(work: Path) -> Path:
    run = work / "runs" / "multi_candidate"
    table = run / "tables" / "multi_candidate_results.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text("status\ncomplete\n", encoding="utf-8")
    table_hashes = {table.name: _sha(table)}
    summary = {
        "schema": "rankbounds-candidate-major-genuine-top-two-v1",
        "status": "complete",
        "run_id": "multi_candidate",
        "coarse_run_id": "validation",
        "coarse_summary_sha256": "a" * 64,
        "top_one_cascade_run_id": "validation_survivor_direct_d",
        "top_one_cascade_summary_sha256": "b" * 64,
        "source_commit": combined_cascade.SOURCE_COMMIT,
        "model_sha256": combined_cascade.MODEL_SHA,
        "model_content_hash_verified": True,
        "positions": 32,
        "new_rank2_full_vocabulary_scans": 32,
        "all_rank2_scans_cover_every_vocabulary_id": True,
        "target_routing_used": False,
        "containment_failures": 0,
        "false_certificates": 0,
        "pair_false_certificates": 0,
        "test_opened": False,
        "table_hashes": table_hashes,
    }
    _json(run / "summary.json", summary)
    _json(
        run / "resolved_config.json",
        {
            "schema": "rankbounds-candidate-major-top-two-config-v1",
            "run_id": "multi_candidate",
            "coarse_run_id": "validation",
            "top_one_cascade_run_id": "validation_survivor_direct_d",
            "test_opened": False,
        },
    )
    _json(
        run / "provenance.json",
        {
            "schema": "rankbounds-candidate-major-genuine-top-two-provenance-v1",
            "source_commit": combined_cascade.SOURCE_COMMIT,
            "model_sha256": combined_cascade.MODEL_SHA,
            "coarse_summary_sha256": "a" * 64,
            "top_one_cascade_summary_sha256": "b" * 64,
            "table_hashes": table_hashes,
            "test_opened": False,
        },
    )
    _json(
        run / "checkpoints" / "run_complete.json",
        {
            "schema": "rankbounds-candidate-major-genuine-top-two-checkpoint-v1",
            "status": "complete",
            "summary_sha256": _sha(run / "summary.json"),
            "test_opened": False,
        },
    )
    return run


def test_combined_access_guard_rejects_authorization_or_claim(tmp_path: Path) -> None:
    work = _work(tmp_path)
    assert combined_cascade.assert_test_closed(work)["opened"] is False
    split = json.loads((work / "config" / "split_manifest.json").read_text(encoding="utf-8"))
    split["test_authorized"] = True
    _json(work / "config" / "split_manifest.json", split)
    with pytest.raises(combined_cascade.CombinedCascadeError, match="closed test access"):
        combined_cascade.assert_test_closed(work)


def test_partial_validation_is_reported_and_never_authenticated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _work(tmp_path)
    _json(work / "runs" / "validation" / "checkpoints" / "progress.json", {"status": "in_progress"})
    monkeypatch.setattr(
        combined_cascade,
        "authenticate_coarse_run",
        lambda *_args, **_kwargs: pytest.fail("partial validation must not be authenticated as complete"),
    )
    state = combined_cascade.pipeline_status(work)
    assert state["stages"]["validation"]["state"] == "partial_or_in_progress"
    with pytest.raises(combined_cascade.CombinedCascadeError, match="not complete"):
        combined_cascade.require_stage(work, "validation")


def test_top_two_authentication_binds_summary_and_tables(tmp_path: Path) -> None:
    work = _work(tmp_path)
    run = _top_two_run(work)
    result = combined_cascade.authenticate_top_two_run(
        work,
        validation_run_id="validation",
        cascade_run_id="validation_survivor_direct_d",
        top_two_run_id="multi_candidate",
    )
    assert result["positions"] == 32
    assert result["test_opened"] is False
    (run / "tables" / "multi_candidate_results.csv").write_text(
        "status\ntampered\n", encoding="utf-8"
    )
    with pytest.raises(combined_cascade.CombinedCascadeError, match="table hash differs"):
        combined_cascade.authenticate_top_two_run(
            work,
            validation_run_id="validation",
            cascade_run_id="validation_survivor_direct_d",
            top_two_run_id="multi_candidate",
        )


def test_finalize_writes_only_orchestration_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _work(tmp_path)
    code = combined_cascade.hash_code_tree(work)
    combined_cascade.record_decision(
        work, status="in_progress", stage="preflight", message="started"
    )
    fake = {
        "test_access": {"authorized": False, "opened": False, "payload_reads": 0},
        "stages": {
            "validation": {"state": "complete_authenticated", "run_id": "validation", "summary_sha256": "a" * 64, "positions": 32},
            "survivor_cascade": {"state": "complete_authenticated", "run_id": "validation_survivor_direct_d", "summary_sha256": "b" * 64, "positions": 32},
            "top_two": {"state": "complete_authenticated", "run_id": "multi_candidate", "summary_sha256": "c" * 64, "positions": 32},
        },
        "code_tree": code,
    }
    monkeypatch.setattr(combined_cascade, "require_stage", lambda *_args, **_kwargs: fake)
    summary = combined_cascade.finalize(work)
    assert summary["status"] == "complete"
    run = work / "runs" / "combined_cascade"
    assert (run / "tables" / "stage_manifest.csv").is_file()
    assert not (run / "tables" / "full_vocabulary_scan.csv").exists()
    assert (run / "checkpoints" / "run_complete.json").is_file()


def test_combined_wrapper_has_strict_stage_order_and_partial_guard() -> None:
    script = (WORK_DIR / "scripts" / "run_combined_cascade.ps1").read_text(encoding="utf-8")
    validation = script.index("run_full_vocabulary_bounds.ps1")
    cascade = script.index("genuine_survivor_cascade.py")
    top_two = script.index("run_multi_candidate.ps1")
    assert validation < cascade < top_two
    assert "partial_or_in_progress" in script
    assert "refusing duplicate launch" in script
    assert 'RequiredStage "closed"' in script
    assert "diagnostic-sparse-counts" in script

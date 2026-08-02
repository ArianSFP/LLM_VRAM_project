from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baseline_loader import BaselineAuthenticationError, run  # noqa: E402


def _temporary_work_dir(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    config_dir = work / "config"
    config_dir.mkdir(parents=True)
    for name in ("baseline_reproduction.json", "experiment.json"):
        shutil.copy2(WORK_DIR / "config" / name, config_dir / name)
    return work


def test_real_source_authentication_passes_without_payload_access() -> None:
    result = run(REPO_ROOT, WORK_DIR, emit=False)

    assert result["status"] == "pass"
    assert result["independent_numerical_rerun"] is False
    assert result["source_parent_commit"] == "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
    assert result["source_experiment_head"] == "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
    assert result["source_parent_commit"] != result["source_experiment_head"]
    assert result["facts_passed"] == 19
    assert result["facts_failed"] == 0
    assert result["trace_payload_files_opened"] == 0
    assert result["heldout_payload_files_opened"] == 0
    assert all(row["access"] == "aggregate_metadata_or_table_only" for row in result["authenticated_inputs"])


def test_emission_writes_complete_authentication_run(tmp_path: Path) -> None:
    work = _temporary_work_dir(tmp_path)
    result = run(REPO_ROOT, work, emit=True)
    run_dir = work / "runs" / "baseline_reproduction"

    required = (
        work / "artifacts" / "baseline_reproduction.json",
        run_dir / "resolved_config.json",
        run_dir / "provenance.json",
        run_dir / "summary.json",
        run_dir / "STATUS.md",
        run_dir / "REPORT.md",
        run_dir / "tables" / "baseline_reproduction.csv",
        run_dir / "tables" / "baseline_metrics.csv",
        run_dir / "tables" / "soundness_audit.csv",
        run_dir / "plots" / "README.md",
        run_dir / "checkpoints" / "README.md",
        run_dir / "logs" / "README.md",
        run_dir / "failures" / "README.md",
    )
    assert all(path.is_file() for path in required)
    assert result["status"] == "pass"
    assert result["independent_numerical_rerun"] is False

    persisted = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert persisted["facts_passed"] == 19
    assert persisted["facts_failed"] == 0
    assert persisted["trace_payload_files_opened"] == 0
    assert persisted["heldout_payload_files_opened"] == 0

    with (run_dir / "tables" / "baseline_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 19
    assert {row["source_parent_commit"] for row in rows} == {
        "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
    }
    assert {row["source_experiment_head"] for row in rows} == {
        "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
    }
    assert all(row["heldout_opened_status"] == "False" for row in rows)


def test_artifact_hash_mismatch_fails_closed_before_emission(tmp_path: Path) -> None:
    work = _temporary_work_dir(tmp_path)
    config_path = work / "config" / "baseline_reproduction.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["artifacts"]["trace_capability"]["summary_sha256"] = "0" * 64
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(
        BaselineAuthenticationError, match="hash differs|SHA-256 mismatch"
    ):
        run(REPO_ROOT, work, emit=True)

    assert not (work / "artifacts" / "baseline_reproduction.json").exists()
    assert not (work / "runs" / "baseline_reproduction" / "summary.json").exists()


def test_expected_scientific_fact_mismatch_fails_closed(tmp_path: Path) -> None:
    work = _temporary_work_dir(tmp_path)
    config_path = work / "config" / "baseline_reproduction.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["expected"]["float16_positions"] = 33
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    with pytest.raises(
        BaselineAuthenticationError,
        match="baseline mismatch for float16_validation_candidate_agreement",
    ):
        run(REPO_ROOT, work, emit=True)

    assert not (work / "artifacts" / "baseline_reproduction.json").exists()

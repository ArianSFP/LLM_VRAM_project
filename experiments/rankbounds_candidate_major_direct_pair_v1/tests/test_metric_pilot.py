from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from genuine_survivor_cascade import AuthenticatedCoarseRun, CoarseTokenSurvivors
import metric_bounds
import metric_pilot


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _work(tmp_path: Path) -> Path:
    work = tmp_path / "metric_work"
    _json(
        work / "config" / "split_manifest.json",
        {"test_authorized": False, "test_opened": False, "test_payload_reads": 0},
    )
    _json(
        work / "config" / "test_access.json",
        {"test_authorized": False, "test_opened": False, "test_payload_files_read": 0},
    )
    _json(
        work / "provenance" / "test_access_ledger.json",
        {"authorized": False, "opened": False, "payload_reads": 0, "events": []},
    )
    _json(
        work / "config" / "metrics.json",
        {
            "schema": "rankbounds-candidate-major-metric-config-v1",
            "status": "deferred_until_primary_cascade_complete",
            "library_sizes": [1, 2, 4, 8, 16, 32],
            "training_split_only": True,
        },
    )
    return work


def _coarse(work: Path) -> AuthenticatedCoarseRun:
    tokens = tuple(
        CoarseTokenSurvivors(
            sequence=f"sequence_{sequence}",
            position=position,
            trace_sha=f"{sequence + 1:064x}",
            candidate=100 + sequence,
            survivor_ids=tuple(range((sequence + position) % 4)),
            coarse_logical_bytes=4096,
            coarse_pages_4k=1,
            survivor_checksum=f"{sequence + position + 10:064x}",
        )
        for sequence in range(4)
        for position in range(8)
    )
    return AuthenticatedCoarseRun(
        run_id="validation",
        run_dir=work / "runs" / "validation",
        source_commit=metric_pilot.SOURCE_COMMIT,
        model_sha=metric_pilot.MODEL_SHA,
        folded_g_sha="f" * 64,
        stage="validation",
        best_block_width=512,
        selection=tuple((token.sequence, token.position) for token in tokens),
        tokens=tokens,
        summary_sha="a" * 64,
        table_hashes={"full_vocabulary_scan.csv": "b" * 64},
        source_tensor_hashes={expert: f"{expert + 20:064x}" for expert in range(8)},
    )


def test_every_diagonal_metric_and_library_min_contains_dot() -> None:
    rng = np.random.default_rng(17)
    residuals = rng.normal(size=(24, 12)) * np.exp(np.linspace(-1.5, 1.5, 12))
    activations = rng.normal(size=(24, 12))
    metrics = metric_bounds.train_metric_dictionary(residuals, activations, count=3, iterations=60)
    assert all(np.all(metric.diagonal > 0.0) for metric in metrics)
    assert all(np.all(metric.diagonal * metric.inverse_diagonal >= 1.0) for metric in metrics)
    assert all(abs(metric.gauge_sum) < 1e-12 for metric in metrics)
    for residual, activation in zip(residuals, activations, strict=True):
        exact = metric_bounds.exact_dot_absolute(residual, activation)
        selected, winner = metric_bounds.library_bound(residual, activation, metrics)
        assert selected >= exact
        assert winner in {metric.metric_id for metric in metrics}
        assert metric_bounds.l2_bound(residual, activation) >= exact
        assert metric_bounds.width_one_bound(residual, activation) >= exact


def test_metric_training_is_deterministic_and_rejects_nonpositive_decode() -> None:
    train_v, train_x, _, _ = metric_pilot.controlled_dataset()
    first = metric_bounds.train_metric(train_v, train_x, metric_id="m", iterations=30)
    second = metric_bounds.train_metric(train_v, train_x, metric_id="m", iterations=30)
    np.testing.assert_array_equal(first.log_diagonal, second.log_diagonal)
    with pytest.raises(metric_bounds.MetricBoundError):
        metric_bounds.decode_metric([1000.0, -1000.0])


def test_controlled_metric_pilot_is_grade_b_not_selected(tmp_path: Path) -> None:
    work = _work(tmp_path)
    coarse = _coarse(work)
    summary = metric_pilot.run(
        work,
        dictionary_sizes=(1, 2),
        authenticator=lambda _work, _run: coarse,
    )
    assert summary["status"] == "complete"
    assert summary["scientific_status"] == "diagnostic_not_selected"
    assert summary["evidence_grade"] == metric_pilot.GRADE_B
    assert summary["selected"] is False
    assert summary["grade_b2_status"].startswith("not_evaluated")
    assert summary["test_opened"] is False
    assert summary["controlled_containment_failures"] == 0

    run_dir = work / "runs" / "metric_library"
    assert (run_dir / "checkpoints" / "run_complete.json").is_file()
    selection = list(
        csv.DictReader((run_dir / "tables" / "validation_selection.csv").open(encoding="utf-8"))
    )
    assert selection
    assert all(row["selected"] == "False" for row in selection)
    assert all(row["evidence_grade"] == metric_pilot.GRADE_B for row in selection)
    assert all("not materialized" in row["reason"] for row in selection)
    result_rows = list(
        csv.DictReader((run_dir / "tables" / "metric_bound_results.csv").open(encoding="utf-8"))
    )
    assert result_rows
    assert all(row["containment_status"] == "contained" for row in result_rows)
    assert all("GRADE_B2" not in row["evidence_grade"] for row in result_rows)


def test_metric_pilot_rejects_any_test_authorization(tmp_path: Path) -> None:
    work = _work(tmp_path)
    access = json.loads((work / "config" / "test_access.json").read_text(encoding="utf-8"))
    access["test_authorized"] = True
    _json(work / "config" / "test_access.json", access)
    with pytest.raises(metric_pilot.MetricPilotError, match="closed test access"):
        metric_pilot.run(
            work,
            dictionary_sizes=(1,),
            authenticator=lambda _work, _run: _coarse(work),
        )


def test_metric_wrapper_is_functional_not_empty() -> None:
    script = (WORK_DIR / "scripts" / "train_metric_library.ps1").read_text(encoding="utf-8")
    assert "src\\metric_pilot.py" in script
    assert "--dictionary-sizes" in script
    assert "run_complete.json" in script
    assert "GRADE-B" in script

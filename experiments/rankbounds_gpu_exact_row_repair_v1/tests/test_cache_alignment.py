from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from cache_alignment import ARTIFACT_PATH, comparison_metrics  # noqa: E402


def test_scale_aware_metrics_are_zero_for_identical_arrays() -> None:
    value = np.asarray([0.0, -2.0, 4.0], dtype=np.float64)
    metrics = comparison_metrics(value, value.copy())
    assert metrics["normalized_rms"] == 0.0
    assert metrics["relative_l2"] == 0.0
    assert metrics["scaled_max"] == 0.0
    assert metrics["exact_match_fraction"] == 1.0


def test_executed_alignment_artifact_is_complete_and_does_not_authorize_vjp() -> None:
    artifact = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    assert artifact["status"] == "pass"
    assert artifact["decision"] == "PASS"
    assert artifact["cache_store_key_exact"] is True
    assert artifact["cache_store_value_exact"] is True
    assert len(artifact["records"]) == 7
    assert all(record["status"] == "pass" for record in artifact["records"])
    assert artifact["vjp_correctness_authorized"] is False
    assert artifact["heldout_opened"] is False

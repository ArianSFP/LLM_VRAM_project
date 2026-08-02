from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from gate_a_contract import ContractError, evaluate_boundary, validate_contract  # noqa: E402


def contract() -> dict[str, object]:
    return json.loads((WORK_DIR / "config" / "gate_a.json").read_text(encoding="utf-8"))


def test_real_contract_is_valid_and_explicitly_not_tuned_from_run07() -> None:
    value = contract()
    validate_contract(value)
    assert value["threshold_selection"]["observed_run_used_to_select_thresholds"] is False
    assert value["threshold_selection"]["post_failure_retuning_allowed"] is False
    assert value["decision"]["null_is_pass"] is False


def test_contract_rejects_observed_boundary_records() -> None:
    value = contract()
    value["boundary_audits"] = [{"absolute_error_max": 0.1}]
    with pytest.raises(ContractError, match="observed run diagnostics"):
        validate_contract(value)


def test_operation_aware_boundary_evaluation_passes_and_fails_closed() -> None:
    record = {
        "normalized_root_mean_square_error": 0.01,
        "relative_l2_error": 0.02,
        "max_error_over_max_one_captured_absolute_max": 0.03,
        "semantic_sentinel_status": "pass",
    }
    threshold = {"normalized_rms": 0.015625, "relative_l2": 0.03125, "scaled_max": 0.03125}
    assert evaluate_boundary(record, threshold)["status"] == "pass"
    record["normalized_root_mean_square_error"] = 0.02
    result = evaluate_boundary(record, threshold)
    assert result["status"] == "fail"
    assert result["failures"]


def test_nonfinite_or_unavailable_metric_is_not_numeric_zero() -> None:
    threshold = {"normalized_rms": 1.0, "relative_l2": 1.0, "scaled_max": 1.0}
    record = {
        "normalized_root_mean_square_error": None,
        "relative_l2_error": 0.0,
        "max_error_over_max_one_captured_absolute_max": 0.0,
        "semantic_sentinel_status": "pass",
    }
    result = evaluate_boundary(record, threshold)
    assert result["status"] == "fail"
    assert "unavailable" in result["failures"][0]


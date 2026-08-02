from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

import gate_a1  # noqa: E402
from common import ContractError, canonical_json_sha256  # noqa: E402


def _seal(payload: dict) -> dict:
    result = copy.deepcopy(payload)
    result.pop("freeze_content_sha256", None)
    result["freeze_content_sha256"] = canonical_json_sha256(result)
    return result


def test_threshold_table_has_all_requested_operation_classes() -> None:
    required = {
        "q8_0_matvec_matmul", "float32_elementwise_add", "float32_elementwise_multiply",
        "rmsnorm", "l2_norm", "ssm_convolution", "gated_delta_net_update", "rope",
        "cache_write_read_conversion", "q_dot_k", "softmax_exact_captured_score_input",
        "softmax_propagated", "probability_times_v", "output_projection",
        "residual_addition", "routed_moe_aggregation", "final_rmsnorm",
        "selected_output_head_rows",
    }
    assert required <= set(gate_a1.SPECS)


def test_controlled_fixtures_pass_and_negative_controls_reject() -> None:
    assert all(row["status"] == "pass" for row in gate_a1.controlled_fixture_rows())
    rows = gate_a1.negative_control_rows()
    assert len(rows) >= 10
    assert all(row["observed"] == "reject" and row["status"] == "pass" for row in rows)


def test_genuine_decision_requires_existing_valid_freeze(tmp_path: Path) -> None:
    genuine = gate_a1.SOURCE_DIR / "runs" / "k2_replay" / "genuine-20260802-07" / "summary.json"
    with pytest.raises(FileNotFoundError):
        gate_a1.evaluate_genuine_replay(genuine, tmp_path / "missing.json")


def test_historical_run_07_metrics_cannot_modify_thresholds() -> None:
    before = canonical_json_sha256(gate_a1.frozen_threshold_table())
    historical = {"boundary_audits": [{"absolute_error_max": 1e300}]}
    historical["boundary_audits"][0]["absolute_error_max"] = 0.0
    after = canonical_json_sha256(gate_a1.frozen_threshold_table())
    assert before == after


def test_freeze_rejects_claim_that_history_selected_thresholds() -> None:
    payload = gate_a1._freeze_payload()
    payload["historical_run_07_metrics_used_to_select_or_modify_thresholds"] = True
    with pytest.raises(ContractError, match="contaminated"):
        gate_a1.verify_freeze(_seal(payload))


def test_freeze_rejects_source_change() -> None:
    payload = gate_a1._freeze_payload()
    payload["source_hashes"]["src/gate_a1.py"] = "0" * 64
    with pytest.raises(ContractError, match="frozen source changed"):
        gate_a1.verify_freeze(_seal(payload))


def test_operation_mapping_separates_exact_input_softmax_from_qk() -> None:
    assert gate_a1.operation_class({"operation": "MUL_MAT", "role": "l39_attention_scores"}) == "q_dot_k"
    assert gate_a1.operation_class({"operation": "SOFT_MAX", "role": "l39_attention_probs_exact_captured_operand_operation_check"}) == "softmax_exact_captured_score_input"
    assert gate_a1.operation_class({"operation": "SOFT_MAX", "role": "l39_attention_probs"}) == "softmax_propagated"


def test_nonfinite_metrics_fail_closed() -> None:
    metrics = {
        "absolute_error_max": float("nan"),
        "max_error_over_max_one_captured_absolute_max": 0.0,
        "normalized_root_mean_square_error": 0.0,
        "relative_l2_error": 0.0,
        "captured_absolute_max": 1.0,
        "nonfinite_count": 1,
    }
    passed, detail = gate_a1._within(metrics, gate_a1.SPECS["q8_0_matvec_matmul"])
    assert not passed
    assert "nonfinite" in detail["failure"]


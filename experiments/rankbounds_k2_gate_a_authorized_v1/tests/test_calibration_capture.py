from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

import calibration_capture as capture  # noqa: E402


def _plan() -> dict:
    return {
        "schema": capture.PLAN_SCHEMA,
        "pod_id": "stopped-pod-id",
        "gpu_type": "NVIDIA TEST GPU",
        "gpu_count": 1,
        "hourly_rate_usd": 2.0,
        "expected_duration_hours": 2.5,
        "maximum_expected_cost_usd": 5.5,
        "container_image": "example/image:pinned",
        "network_volume_id": "retained-volume-id",
        "volume_mount": "/workspace",
        "tmux_session_name": "k2-calibration-test",
        "exact_tmux_command": "tmux new-session -d -s k2-calibration-test 'cd /workspace/experiment && python -B run.py'",
        "output_paths": ["/workspace/experiment/runs/four-position"],
        "checkpoint_frequency": "after every position and every gate",
        "stop_procedure": "stop the pod after retained-output hash verification; do not delete the volume",
        "delete_or_resize_volume": False,
        "remote_contact_performed": False,
        "billable_compute_started": False,
        "live_price_verified": True,
    }


def _sequences() -> dict:
    return {
        "schema": "rankbounds-k2-calibration-sequence-manifest-v1",
        "heldout_allowed": False,
        "sequences": [
            {
                "sequence_id": f"calibration-{index}",
                "teacher_forced": True,
                "held_out": False,
                "split": "calibration",
            }
            for index in range(4)
        ],
    }


def _grade_b1() -> dict:
    return {
        "schema": "test-one-token-grade-b1-v1",
        "evidence_grade": "GRADE B1",
        "gate_a0_pass": True,
        "gate_a1_pass": True,
        "gate_a2_pass": True,
        "cache_forward_alignment_resolved": True,
        "oracle_factory_authenticated": True,
        "one_token_geometry_favorable": True,
        "reconstruction_failures": 0,
        "authentication_failures": 0,
        "held_out_opened": False,
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_plan_and_sequence_validation_is_fail_closed() -> None:
    capture.validate_remote_plan(_plan())
    assert len(capture.validate_sequence_manifest(_sequences())) == 4
    duplicate = _sequences()
    duplicate["sequences"][3]["sequence_id"] = duplicate["sequences"][0]["sequence_id"]
    with pytest.raises(capture.CalibrationContractError):
        capture.validate_sequence_manifest(duplicate)
    heldout = _sequences()
    heldout["sequences"][0]["held_out"] = True
    with pytest.raises(Exception):
        capture.validate_sequence_manifest(heldout)
    underpriced = _plan()
    underpriced["maximum_expected_cost_usd"] = 1.0
    with pytest.raises(capture.CalibrationContractError):
        capture.validate_remote_plan(underpriced)


def test_prepare_seals_plan_but_does_not_authorize_execution(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    sequences_path = tmp_path / "sequences.json"
    grade_path = tmp_path / "grade-b1.json"
    output_path = tmp_path / "sealed.json"
    _write_json(plan_path, _plan())
    _write_json(sequences_path, _sequences())
    _write_json(grade_path, _grade_b1())
    sealed = capture.prepare_remote_plan(
        remote_plan_path=plan_path,
        sequence_manifest_path=sequences_path,
        one_token_summary_path=grade_path,
        output_path=output_path,
    )
    assert output_path.is_file()
    assert sealed["approval_status"] == "awaiting_explicit_user_approval"
    assert sealed["execution_permitted"] is False
    assert sealed["remote_contact_performed"] is False
    assert sealed["billable_compute_started"] is False
    assert capture.authenticate_sealed_plan(sealed) == sealed["plan_binding_sha256"]


def test_approval_requires_exact_sealed_binding_and_explicit_text(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    sequences_path = tmp_path / "sequences.json"
    grade_path = tmp_path / "grade-b1.json"
    sealed_path = tmp_path / "sealed.json"
    marker_path = tmp_path / "marker.json"
    output_path = tmp_path / "authorization.json"
    _write_json(plan_path, _plan())
    _write_json(sequences_path, _sequences())
    _write_json(grade_path, _grade_b1())
    sealed = capture.prepare_remote_plan(
        remote_plan_path=plan_path,
        sequence_manifest_path=sequences_path,
        one_token_summary_path=grade_path,
        output_path=sealed_path,
    )
    bad_marker = {
        "schema": capture.APPROVAL_SCHEMA,
        "scope": capture.APPROVAL_SCOPE,
        "approved_by_user": True,
        "plan_binding_sha256": "0" * 64,
        "approval_text": "I approve this exact plan.",
        "held_out_status": "closed",
    }
    _write_json(marker_path, bad_marker)
    with pytest.raises(capture.CalibrationContractError):
        capture.validate_explicit_approval(
            sealed_plan_path=sealed_path,
            approval_marker_path=marker_path,
            output_path=output_path,
        )
    good_marker = copy.deepcopy(bad_marker)
    good_marker["plan_binding_sha256"] = sealed["plan_binding_sha256"]
    _write_json(marker_path, good_marker)
    authorization = capture.validate_explicit_approval(
        sealed_plan_path=sealed_path,
        approval_marker_path=marker_path,
        output_path=output_path,
    )
    assert authorization["execution_permitted_by_marker"] is True
    assert authorization["remote_command_executed"] is False
    assert authorization["remote_contact_performed"] is False


def test_grade_b1_prerequisite_cannot_be_replaced_by_pre_gate_diagnostic() -> None:
    diagnostic = _grade_b1()
    diagnostic["evidence_grade"] = "PRE_GATE_A_DIAGNOSTIC"
    with pytest.raises(capture.CalibrationContractError):
        capture.validate_one_token_prerequisite(diagnostic)

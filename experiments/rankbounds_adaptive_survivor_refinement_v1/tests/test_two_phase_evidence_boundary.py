from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FIXED_PATH = ROOT / "src" / "fixed_width_cascade.py"
TRACE_PATH = ROOT / "src" / "deployment_trace_loader.py"
FROZEN_PATH = ROOT / "src" / "frozen_test_runner.py"
SPEC = importlib.util.spec_from_file_location("adaptive_fixed_two_phase", FIXED_PATH)
assert SPEC is not None and SPEC.loader is not None
fixed = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixed)


def _called_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    output: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            output.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            output.add(node.func.attr)
    return output


def test_validation_audit_factory_cannot_run_before_decision_seal() -> None:
    calls: list[str] = []

    def audit_factory() -> tuple[str, ...]:
        calls.append("audit")
        return ("posthoc",)

    inputs = fixed._TwoPhaseValidationInputs(
        deployment=(object(),),
        residuals={},
        expert_rows=(),
        audit_factory=audit_factory,
        train_positions_authenticated=64,
        validation_positions_authenticated=32,
    )
    with pytest.raises(fixed.FixedWidthCascadeError, match="before all deployment"):
        _ = inputs.audit
    assert calls == []
    digest = inputs.seal_proof_decisions(
        [{"sequence": "validation", "certified": True}]
    )
    assert len(digest) == 64
    assert inputs.audit == ("posthoc",)
    assert inputs.audit == ("posthoc",)
    assert calls == ["audit"]
    event = inputs.evidence_boundary_event
    assert event["construction_phase"] == "post_deployment_decision_seal"
    assert event["proof_decision_digest"] == digest
    assert event["audit_factory_calls"] == 1


def test_fixed_runner_does_not_call_eager_genuine_loader() -> None:
    calls = _called_names(FIXED_PATH)
    assert "load_genuine_inputs" not in calls
    text = FIXED_PATH.read_text(encoding="utf-8")
    recovery_body = text[text.index("def authenticate_recovery") : text.index("def authenticate_scan")]
    assert "route_centres.npy" not in recovery_body
    assert "route_errors.npy" not in recovery_body
    assert '"status": "complete"' in text
    assert 'run_dir / "checkpoints" / "progress.json"' in text
    assert '"proof_decision_digest": proof_decision_digest' in text


def test_selective_trace_reader_never_calls_all_record_or_final_logit_loader() -> None:
    calls = _called_names(TRACE_PATH)
    assert "load_raw_capture" not in calls
    assert "load_raw_final_layer" not in calls
    assert "_load_final_logits" not in calls
    text = TRACE_PATH.read_text(encoding="utf-8")
    assert "selected_payload_ranges" in text
    assert '"final_logits_files_opened": False' in text
    assert '"exact_output_roles_materialized": False' in text


def test_frozen_runner_uses_selective_loader_and_seals_before_audit() -> None:
    calls = _called_names(FROZEN_PATH)
    assert "load_raw_final_layer" not in calls
    text = FROZEN_PATH.read_text(encoding="utf-8")
    assert "load_selective_deployment_traces" in text
    assert "genuine.seal_proof_decisions" in text
    assert "test audit requested before deployment proof decisions were sealed" in text

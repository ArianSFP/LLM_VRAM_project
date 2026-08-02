"""Controlled propagation and content-addressed fixed-route gate tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments.rankbounds_k2_signed_directional_v1.src.affine_uncertainty import (
    generator_box,
)
from experiments.rankbounds_k2_signed_directional_v1.src.k2_fixed_route import (
    AuthenticatedFixedRoutePrerequisites,
    CONTROLLED_EVIDENCE,
    ControlledOperation,
    EVIDENCE_GRADE,
    EXPECTED_MODEL_SHA256,
    EXPECTED_SOURCE_EXPERIMENT_HEAD,
    EXPECTED_SOURCE_PARENT_COMMIT,
    FixedRouteError,
    GATE_GRADES,
    GATE_INPUTS,
    GENUINE_DATA_CLASS,
    PREREQUISITE_SCHEMA,
    REQUIRED_SCIENTIFIC_INPUTS,
    RESULT_SCHEMA,
    authenticate_fixed_route_prerequisites,
    authenticate_genuine_fixed_route_result,
    propagate_controlled_fixed_route,
)
from experiments.rankbounds_k2_signed_directional_v1.src.operation_bounds import (
    UnsupportedOperationError,
)


NEW_HEAD = "d" * 40
TRACE_SHA = "e" * 64


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def reference(path: Path, root: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }


def binding(schema: str) -> dict[str, Any]:
    return {
        "schema": schema,
        "data_class": GENUINE_DATA_CLASS,
        "source_parent_commit": EXPECTED_SOURCE_PARENT_COMMIT,
        "source_experiment_head": EXPECTED_SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": NEW_HEAD,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_sha256": TRACE_SHA,
        "heldout_opened": False,
    }


def build_prerequisites(
    root: Path,
    *,
    failed_gate: str | None = None,
    bad_binding_gate: str | None = None,
) -> Path:
    inputs_dir = root / "inputs"
    gates_dir = root / "gates"
    inputs_dir.mkdir(parents=True)
    gates_dir.mkdir(parents=True)
    input_refs: dict[str, Any] = {}
    input_hashes: dict[str, str] = {}
    for label in sorted(REQUIRED_SCIENTIFIC_INPUTS):
        path = inputs_dir / f"{label}.json"
        write_json(
            path,
            {
                **binding(
                    f"rankbounds-fixed-route-scientific-input-{label.replace('_', '-')}-v1"
                ),
                "artifact_role": label,
                "status": "authenticated",
                "all_transitive_inputs_hashed": True,
                "transitive_input_aggregate_sha256": hashlib.sha256(
                    f"controlled:{label}".encode("utf-8")
                ).hexdigest(),
            },
        )
        ref = reference(path, root)
        input_refs[label] = ref
        input_hashes[label] = ref["sha256"]
    gate_refs: dict[str, Any] = {}
    for gate in sorted(GATE_GRADES):
        expected = {label: input_hashes[label] for label in sorted(GATE_INPUTS[gate])}
        if gate == bad_binding_gate:
            first = next(iter(expected))
            expected[first] = "0" * 64
        payload = {
            **binding(f"rankbounds-authenticated-gate-{gate.lower()}-v1"),
            "gate": gate,
            "passed": gate != failed_gate,
            "scientific_use_authorized": True,
            "evidence_grade": GATE_GRADES[gate],
            "input_sha256": expected,
            "containment_failures": 0,
            "false_certificates": 0,
        }
        path = gates_dir / f"gate_{gate.lower()}.json"
        write_json(path, payload)
        gate_refs[gate] = reference(path, root)
    manifest = {
        **binding(PREREQUISITE_SCHEMA),
        "scientific_inputs": input_refs,
        "gate_artifacts": gate_refs,
    }
    path = root / "prerequisites.json"
    write_json(path, manifest)
    return path


def build_result(root: Path, prerequisites: AuthenticatedFixedRoutePrerequisites, *, ratio: float = 0.5, declared: bool = True) -> Path:
    payload = {
        **binding(RESULT_SCHEMA),
        "evidence_grade": EVIDENCE_GRADE,
        "prerequisite_manifest_sha256": prerequisites.manifest_sha256,
        "scientific_input_aggregate_sha256": prerequisites.input_aggregate_sha256,
        "start_checkpoint": "exact_layer_38_input",
        "route_condition": "fixed",
        "uncertain_layers": [38, 39],
        "uncertainty_scope": "selected_routed_down_residuals_only",
        "operation_coverage": "complete_observed_suffix",
        "first_unsupported_operation": None,
        "complete_vocabulary_covered": False,
        "correct_candidates": 10,
        "conditional_certificates": 8,
        "containment_failures": 0,
        "false_certificates": 0,
        "median_proof_to_two_layer_six_bit_ratio": ratio,
        "gate_f_passed": declared,
    }
    path = root / "fixed_route_result.json"
    write_json(path, payload)
    return path


def test_controlled_affine_k2_path_preserves_both_layer_generators() -> None:
    exact = np.array([1.0, -2.0])
    layer38 = generator_box(
        np.zeros(2), ("layer38",), np.array([[0.2, -0.1]])
    )
    layer39 = generator_box(
        np.zeros(2), ("layer39",), np.array([[0.05, 0.3]])
    )
    matrix = np.array([[2.0, 0.5], [-1.0, 1.5]])
    result = propagate_controlled_fixed_route(
        exact,
        layer38,
        (ControlledOperation("fixed_linear", matrix=matrix),),
        layer39,
    )
    assert result.evidence == CONTROLLED_EVIDENCE
    assert not result.scientific_use_authorized
    assert result.final_state.generator_ids == ("layer38", "layer39")
    for e38 in np.linspace(-1.0, 1.0, 11):
        for e39 in np.linspace(-1.0, 1.0, 11):
            expected = matrix @ (exact + e38 * np.array([0.2, -0.1]))
            expected += e39 * np.array([0.05, 0.3])
            actual = result.final_state.sample({"layer38": e38, "layer39": e39})
            assert np.allclose(actual, expected, rtol=0.0, atol=2e-15)
            assert np.all(result.final_state.interval().contains(expected))


def test_controlled_path_reports_first_unsupported_affine_operation() -> None:
    point = generator_box(np.zeros(2), (), np.empty((0, 2)))
    with pytest.raises(UnsupportedOperationError, match="index 0: rmsnorm"):
        propagate_controlled_fixed_route(
            np.ones(2), point, (ControlledOperation("rmsnorm"),), point
        )
    with pytest.raises(UnsupportedOperationError, match="gdn_state_update"):
        propagate_controlled_fixed_route(
            np.ones(2), point, (ControlledOperation("gdn_state_update"),), point
        )


def test_all_five_content_addressed_prerequisites_and_gate_f_can_authenticate(tmp_path: Path) -> None:
    manifest = build_prerequisites(tmp_path)
    prerequisites = authenticate_fixed_route_prerequisites(manifest)
    assert set(prerequisites.gate_artifact_sha256) == set("ABCDE")
    assert set(prerequisites.scientific_input_sha256) == REQUIRED_SCIENTIFIC_INPUTS
    result_path = build_result(tmp_path, prerequisites)
    result = authenticate_genuine_fixed_route_result(result_path, prerequisites)
    assert result.gate_passed
    assert result.evidence_grade == EVIDENCE_GRADE
    assert result.conditional_certification == 0.8
    assert result.median_proof_to_six_bit_ratio == 0.5
    assert result.verdict == "PROMISING"


def test_missing_failed_or_unbound_gate_never_issues_prerequisite_capability(tmp_path: Path) -> None:
    failed = build_prerequisites(tmp_path / "failed", failed_gate="D")
    with pytest.raises(FixedRouteError, match="Gate D"):
        authenticate_fixed_route_prerequisites(failed)
    unbound = build_prerequisites(tmp_path / "unbound", bad_binding_gate="E")
    with pytest.raises(FixedRouteError, match="Gate E"):
        authenticate_fixed_route_prerequisites(unbound)
    missing = build_prerequisites(tmp_path / "missing")
    payload = json.loads(missing.read_text(encoding="utf-8"))
    del payload["gate_artifacts"]["C"]
    write_json(missing, payload)
    with pytest.raises(FixedRouteError, match="incomplete"):
        authenticate_fixed_route_prerequisites(missing)


def test_prerequisite_capability_cannot_be_constructed_from_status_strings(tmp_path: Path) -> None:
    with pytest.raises(FixedRouteError, match="must come from authentication"):
        AuthenticatedFixedRoutePrerequisites(
            object(),
            manifest_path=tmp_path / "fake.json",
            manifest_sha256="0" * 64,
            source_parent_commit=EXPECTED_SOURCE_PARENT_COMMIT,
            source_experiment_head=EXPECTED_SOURCE_EXPERIMENT_HEAD,
            new_experiment_head=NEW_HEAD,
            model_sha256=EXPECTED_MODEL_SHA256,
            trace_sha256=TRACE_SHA,
            scientific_input_sha256={},
            input_aggregate_sha256="0" * 64,
            gate_artifact_sha256={},
        )


def test_gate_f_is_recomputed_and_result_contract_cannot_overclaim(tmp_path: Path) -> None:
    prerequisites = authenticate_fixed_route_prerequisites(build_prerequisites(tmp_path))
    bad_declaration = build_result(tmp_path, prerequisites, ratio=0.9, declared=True)
    with pytest.raises(FixedRouteError, match="differs"):
        authenticate_genuine_fixed_route_result(bad_declaration, prerequisites)
    payload = json.loads(bad_declaration.read_text(encoding="utf-8"))
    payload["gate_f_passed"] = False
    payload["complete_vocabulary_covered"] = True
    write_json(bad_declaration, payload)
    with pytest.raises(FixedRouteError, match="contract"):
        authenticate_genuine_fixed_route_result(bad_declaration, prerequisites)


def test_prerequisite_content_tamper_and_wrong_model_fail_closed(tmp_path: Path) -> None:
    tampered = build_prerequisites(tmp_path / "tamper")
    input_path = tampered.parent / "inputs" / "replay_result.json"
    input_path.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(FixedRouteError, match="content-address"):
        authenticate_fixed_route_prerequisites(tampered)
    wrong = build_prerequisites(tmp_path / "wrong")
    payload = json.loads(wrong.read_text(encoding="utf-8"))
    payload["model_sha256"] = "0" * 64
    write_json(wrong, payload)
    with pytest.raises(FixedRouteError, match="model SHA"):
        authenticate_fixed_route_prerequisites(wrong)

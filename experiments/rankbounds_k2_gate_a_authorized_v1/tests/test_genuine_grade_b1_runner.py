from __future__ import annotations

import shutil
import inspect
from types import SimpleNamespace
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src import genuine_grade_b1_runner as runner
from src.k2_down_geometry import make_captured_layer_inputs, recompute_q_selected_bit_exact


def _evaluation() -> SimpleNamespace:
    competitors = (1528, 77)
    captured = {}
    q = {}
    selected = {}
    for layer in runner.LAYERS:
        weights = np.asarray(
            [0.21, 0.18, 0.16, 0.14, 0.11, 0.09, 0.07, 0.04],
            dtype=np.float32,
        )
        captured[layer] = make_captured_layer_inputs(
            layer=layer,
            routes=np.arange(8, dtype=np.int32),
            route_weights=weights,
            x_down=np.arange(8 * 512, dtype=np.float32).reshape(8, 512),
        )
        q[layer] = np.arange(2 * 2048, dtype=np.float64).reshape(2, 2048) / 4097.0
        selected[layer] = recompute_q_selected_bit_exact(q[layer], weights)
    return SimpleNamespace(
        competitors=competitors,
        nominal_linearized_base_margins=np.asarray([1.0, 2.0], dtype=np.float64),
        captured_inputs=captured,
        q_aggregate=q,
        q_selected=selected,
    )


def _a2(binding: str, *, passed: bool = True) -> dict[str, object]:
    q_bindings = {
        layer: {
            "route_ids_sha256": "1" * 64,
            "captured_route_weights_raw_payload_sha256": "2" * 64,
            "captured_route_weights_sha256": "3" * 64,
            "q_aggregate_sha256": "4" * 64,
            "q_selected_sha256": "5" * 64,
            "source_dtype": "float32",
            "output_dtype": "float64",
            "route_weight_application_count": 1,
        }
        for layer in ("layer38", "layer39")
    }
    return {
        "schema": runner.AUTHORIZATION_SCHEMA,
        "status": "pass" if passed else "fail",
        "gate_a2_pass": passed,
        "thresholds_enabled": True,
        "scientific_prerequisites": True,
        "scientific_use_authorized": passed,
        "inventory_missing": [],
        "inventory_unexpected": [],
        "nonfinite_count": 0,
        "boundary_count": 6,
        "random_direction_count_per_boundary": 16,
        "sampled_coordinate_count_per_boundary": 16,
        "threshold_contract": dict(runner.THRESHOLD_CONTRACT),
        "finite_difference_steps": list(runner.FINITE_DIFFERENCE_STEPS),
        "required_boundaries": list(runner.REQUIRED_BOUNDARIES),
        "finite_difference_record_count": runner.EXPECTED_FINITE_DIFFERENCE_RECORDS,
        "torch_boundary_count": len(runner.REQUIRED_BOUNDARIES),
        "direct_identity_count": runner.EXPECTED_DIRECT_IDENTITIES,
        "q_selected_bindings": q_bindings,
        "threshold_config_sha256": runner.sha256_file(
            runner.WORK_DIR / "config" / "vjp_authorization.json"
        ),
        "source_harness_binding_sha256": "6" * 64,
        "literal_fp16_cast_derivative_claimed": False,
        "straight_through_estimator_used": False,
        "held_out_status": "closed",
        "prerequisite_binding_sha256": binding,
        "source_commit": runner.RESOLVED_SOURCE_COMMIT,
        "model_sha256": runner.MODEL_SHA256,
        "trace_manifest_sha256": runner.TRACE_MANIFEST_SHA256,
        "graph_sha256": runner.GRAPH_SHA256,
        "llama_cpp_commit": runner.LLAMA_CPP_COMMIT,
        "sequence_id": "k2-smoke-replay-inputs-20260802-01",
        "token_position": 0,
        "candidate": 11,
        "competitor": 1528,
    }


def test_record_has_exact_factory_dtypes_and_route_weight_once() -> None:
    arrays = runner._record_arrays(_evaluation())
    assert set(arrays) == runner.factory.RECORD_ARRAY_NAMES
    assert arrays["competitor_ids"].dtype == np.int32
    assert arrays["base_margins"].dtype == np.float64
    for layer in runner.LAYERS:
        assert arrays[f"layer{layer}_expert_ids"].dtype == np.int32
        assert arrays[f"layer{layer}_routing_weights"].dtype == np.float64
        assert arrays[f"layer{layer}_x_down"].dtype == np.float32
        q = arrays[f"layer{layer}_q_moe_aggregate"]
        weights = arrays[f"layer{layer}_routing_weights"]
        assert np.array_equal(
            arrays[f"layer{layer}_q_selected_down_output"],
            q[:, None, :] * weights[None, :, None],
        )


def test_route_weight_applied_twice_fails_record_builder() -> None:
    value = _evaluation()
    value.q_selected[38] = value.q_selected[38] * value.captured_inputs[38].route_weights[None, :, None]
    with pytest.raises(runner.GradeB1RunnerError, match="route-weight-once"):
        runner._record_arrays(value)


def test_pinned_competitor_q_arrays_are_cross_linked_to_a2() -> None:
    arrays = runner._record_arrays(_evaluation())
    document = _a2("a" * 64)
    bindings = document["q_selected_bindings"]
    assert isinstance(bindings, dict)
    for layer in runner.LAYERS:
        bindings[f"layer{layer}"]["q_aggregate_sha256"] = runner._vjp_array_sha256(
            arrays[f"layer{layer}_q_moe_aggregate"][0]
        )
        bindings[f"layer{layer}"]["q_selected_sha256"] = runner._vjp_array_sha256(
            arrays[f"layer{layer}_q_selected_down_output"][0]
        )
    runner._validate_pinned_q_crosslink(arrays, document)
    altered = dict(arrays)
    altered_q = np.array(altered["layer38_q_moe_aggregate"], copy=True)
    altered_q[0, 0] = np.nextafter(altered_q[0, 0], np.inf)
    altered["layer38_q_moe_aggregate"] = altered_q
    with pytest.raises(runner.GradeB1RunnerError, match="pinned-competitor q aggregate"):
        runner._validate_pinned_q_crosslink(altered, document)


def test_a2_is_mandatory_passed_and_bound_to_designated_prerequisites() -> None:
    prerequisite = SimpleNamespace(binding_sha256="a" * 64)
    runner._validate_genuine_a2(_a2(prerequisite.binding_sha256), prerequisite)
    with pytest.raises(runner.GradeB1RunnerError, match="genuine A2"):
        runner._validate_genuine_a2(_a2(prerequisite.binding_sha256, passed=False), prerequisite)
    with pytest.raises(runner.GradeB1RunnerError, match="genuine A2"):
        runner._validate_genuine_a2(_a2("b" * 64), prerequisite)


@pytest.mark.parametrize(
    ("field", "replacement"),
    (
        ("threshold_contract", {}),
        ("finite_difference_steps", [1e-2]),
        ("required_boundaries", ["layer39_moe_output"]),
        ("finite_difference_record_count", 0),
        ("torch_boundary_count", 0),
        ("direct_identity_count", 0),
        ("q_selected_bindings", {}),
    ),
)
def test_a2_exact_contract_and_inventories_fail_closed(field: str, replacement: object) -> None:
    prerequisite = SimpleNamespace(binding_sha256="a" * 64)
    document = _a2(prerequisite.binding_sha256)
    document[field] = replacement
    with pytest.raises(runner.GradeB1RunnerError, match="genuine A2"):
        runner._validate_genuine_a2(document, prerequisite)


def test_npz_is_deterministic_and_preserves_exact_dtypes() -> None:
    root = runner.WORK_DIR / "tmp" / "grade_b1_runner_tests"
    root.mkdir(parents=True, exist_ok=True)
    case = Path(tempfile.mkdtemp(prefix="case-", dir=root))
    try:
        arrays = runner._record_arrays(_evaluation())
        first = case / "first.npz"
        second = case / "second.npz"
        runner._deterministic_npz(first, arrays)
        runner._deterministic_npz(second, arrays)
        assert first.read_bytes() == second.read_bytes()
        with np.load(first, allow_pickle=False) as archive:
            assert set(archive.files) == runner.factory.RECORD_ARRAY_NAMES
            assert archive["layer38_x_down"].dtype == np.float32
    finally:
        shutil.rmtree(case)


def test_grade_rows_remain_top_k_nominal_not_certificates() -> None:
    source = {
        **runner.scientific_row_defaults(),
        "precision_stage": "D4",
        "proof_decision_authorized": False,
    }
    row = runner._promote_rows([source], 8)[0]
    assert row["evidence_grade"] == "GRADE B1"
    assert row["complete_vocabulary_status"] == "top_k_only_not_token_certificate"
    assert row["outcome_name"] == "nominal oracle clearance"
    assert row["proof_decision_authorized"] is False
    assert "target" not in " ".join(row).lower()


def test_build_cli_has_no_caller_prerequisite_path_overrides() -> None:
    parser = runner._parser()
    args = parser.parse_args(["build-record", "--run-id", "canonical-only"])
    assert not hasattr(args, "gate_a0_artifact")
    assert not hasattr(args, "gate_a1_artifact")
    assert not hasattr(args, "cache_authorization_artifact")
    with pytest.raises(SystemExit):
        parser.parse_args([
            "build-record", "--run-id", "forbidden-override",
            "--gate-a0-artifact", "caller.json",
        ])


def test_runner_and_factory_share_five_fixed_canonical_prerequisites() -> None:
    observed = {
        "gate_a0": runner.CANONICAL_GATE_A0_PATH,
        "gate_a1": runner.CANONICAL_GATE_A1_PATH,
        "cache_alignment": runner.CANONICAL_CACHE_ALIGNMENT_PATH,
        "cache_authorization": runner.CANONICAL_CACHE_AUTHORIZATION_PATH,
        "vjp_authorization": runner.CANONICAL_VJP_AUTHORIZATION_PATH,
    }
    assert observed == dict(runner.factory.GENUINE_PREREQUISITE_PATHS)
    assert "cache_authorization_path" in inspect.signature(
        runner.factory.authorize_genuine_oracle
    ).parameters
    assert set(inspect.signature(runner.build_record).parameters) == {
        "run_id",
        "competitor_limit",
    }


def test_noncanonical_factory_run_id_fails_before_bundle_or_model_access() -> None:
    with pytest.raises(runner.GradeB1RunnerError, match="canonical genuine factory run"):
        runner.build_record(run_id="caller-selected", competitor_limit=32)


def test_128_is_rejected_until_a_sealed_128_record_exists() -> None:
    parser = runner._parser()
    with pytest.raises(SystemExit):
        parser.parse_args([
            "run-grade-b1", "--run-id", "x", "--factory-run-id", "y",
            "--competitor-count", "128",
        ])
    with pytest.raises(runner.GradeB1RunnerError, match="128 competitors"):
        runner.run_grade_b1(run_id="x", factory_run_id="y", competitor_count=128)


def test_traffic_rows_have_complete_scientific_identity() -> None:
    row = runner._traffic_row(
        run_id="traffic", count=8, precision_stage="D4",
        proof_bytes=1024, six_bit_bytes=4096, q8_bytes=8192,
    )
    for field in runner.scientific_row_defaults():
        assert field in row
        assert row[field] != "not_applicable"
    assert row["evidence_grade"] == "GRADE B1"
    assert row["complete_vocabulary_status"] == "top_k_only_not_token_certificate"
    assert row["proof_decision_authorized"] is False

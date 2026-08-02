from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from k2_down_oracle import (  # noqa: E402
    AUTHENTICATED_FACTORY_STATUS,
    AUTHENTICATION_CONTRACT,
    AUTHORIZED_GENUINE_RESULT_STATUS,
    BASE_ONLY_CLEARANCE_STATUS,
    COMPETITOR_COUNTS,
    CONTROLLED_DATA_CLASS,
    CONTROLLED_RESULT_STATUS,
    EXPECTED_LLAMA_CPP_COMMIT,
    EXPECTED_MODEL_SHA256,
    EXPECTED_SOURCE_EXPERIMENT_HEAD,
    EXPECTED_SOURCE_PARENT_COMMIT,
    FALSE_CERTIFICATE_STATUS,
    GENUINE_DATA_CLASS,
    GGUF_CROSS_BINDING_STATUS,
    GenuineOracleBlocked,
    IMPLEMENTATION_STATUS,
    INPUT_SCHEMA,
    InputAuthenticationError,
    MissingGenuineInputError,
    OracleContractError,
    OracleGeometry,
    PRE_GATE_VJP_AUDIT_SCHEMA,
    Q_BOUNDARY_CONTRACT,
    Q_SELECTED_DOWN_CONTRACT,
    RECONSTRUCTION_CONTRACT,
    REPLAY_EVIDENCE_SCHEMA,
    RESULT_SCHEMA,
    SCIENTIFIC_FACTORY_STATUS,
    TRAFFIC_DOMINANCE_STATUS,
    VJP_EVIDENCE_SCHEMA,
    X_DOWN_ACTIVATION_CONTRACT,
    array_sha256,
    build_directional_stages,
    canonical_sha256,
    controlled_base_codec,
    evaluate_authenticated_oracle,
    evaluate_oracle,
    expected_traffic_baselines,
    load_authenticated_corpus,
    load_configuration,
    sha256_file,
    write_genuine_result,
)


CONFIG_PATH = WORK_DIR / "config" / "k2_oracle.json"
GEOMETRY = OracleGeometry(
    output_width=2048,
    down_width=2,
    selected_experts=2,
    experts_per_layer=8,
    vocabulary_rows=1000,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _fixture(
    root: Path,
    *,
    authoritative_candidate: int = 10,
    omit_array: str | None = None,
    break_reconstruction: bool = False,
    add_target_field: bool = False,
    zero_first_margin: bool = False,
    wrong_q_boundary: bool = False,
    tamper_replay_evidence: bool = False,
    wrong_vjp_q_binding: bool = False,
    wrong_selected_q_relation: bool = False,
    wrong_original_q_dtype: bool = False,
    wrong_replay_identity: bool = False,
    wrong_vjp_identity: bool = False,
    wrong_vjp_base_binding: bool = False,
    coherent_nonzero_base: bool = False,
    pre_gate_vjp_schema: bool = False,
    genuine_data_class: bool = False,
) -> tuple[Path, str, dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    competitors = np.arange(100, 228, dtype=np.int32)
    base_margins = np.full(128, 0.05, dtype=np.float64)
    if zero_first_margin:
        # Exact sum of the F32 fixture residual scalars at layers 38 and 39.
        correction = float(np.float32(0.4)) + float(np.float32(-0.3))
        base_margins[0] = -correction

    record_arrays: dict[str, np.ndarray] = {
        "competitor_ids": competitors,
        "base_margins": base_margins,
    }
    for layer, experts in ((38, (0, 1)), (39, (2, 3))):
        q_dtype = np.float32 if wrong_original_q_dtype and layer == 38 else np.float64
        q_aggregate = np.zeros((128, GEOMETRY.output_width), dtype=q_dtype)
        q_aggregate[:, 0] = 1.0
        weights = np.asarray((0.5, 0.5), dtype=np.float64)
        q_selected = np.multiply(
            q_aggregate.astype(np.float64, copy=False)[:, None, :],
            weights[None, :, None],
            dtype=np.float64,
        )
        if wrong_selected_q_relation and layer == 38:
            q_selected = q_selected.copy()
            q_selected[0, 0, 0] = np.nextafter(
                q_selected[0, 0, 0], np.float64(np.inf)
            )
        record_arrays.update(
            {
                f"layer{layer}_expert_ids": np.asarray(experts, dtype=np.int32),
                f"layer{layer}_routing_weights": weights,
                f"layer{layer}_x_down": np.asarray(
                    ((1.0, 0.0), (1.0, 0.0)), dtype=np.float32
                ),
                f"layer{layer}_q_moe_aggregate": q_aggregate,
                f"layer{layer}_q_selected_down_output": q_selected,
            }
        )
    if omit_array is not None:
        del record_arrays[omit_array]
    record_path = root / "record.npz"
    np.savez(record_path, **record_arrays)

    model_sha256 = EXPECTED_MODEL_SHA256 if genuine_data_class else "a" * 64
    trace_sha256 = "b" * 64
    base_codec = controlled_base_codec()
    base_codec_binding = canonical_sha256(base_codec)
    residual_rows: list[dict[str, Any]] = []
    selected_payloads: dict[tuple[int, int], str] = {}
    for layer, experts, coefficient in (
        (38, (0, 1), np.float32(0.4)),
        (39, (2, 3), np.float32(-0.3)),
    ):
        for expert in experts:
            residual = np.zeros(
                (GEOMETRY.output_width, GEOMETRY.down_width), dtype=np.float32
            )
            residual[0, 0] = coefficient
            path = root / f"residual_{layer}_{expert}.npy"
            np.save(path, residual)
            base = np.zeros_like(residual)
            if coherent_nonzero_base and layer == 38 and expert == 0:
                base[0, 0] = np.float32(0.125)
            authoritative = np.add(base, residual, dtype=residual.dtype)
            if break_reconstruction and layer == 38 and expert == 0:
                authoritative = authoritative.copy()
                authoritative[0, 0] = np.nextafter(
                    authoritative[0, 0], np.float32(np.inf), dtype=np.float32
                )
            base_path = root / f"base_{layer}_{expert}.npy"
            authoritative_path = root / f"authoritative_{layer}_{expert}.npy"
            np.save(base_path, base)
            np.save(authoritative_path, authoritative)
            selected_payloads[(layer, expert)] = path.name
            residual_rows.append(
                {
                    "layer": layer,
                    "expert": expert,
                    "projection": "down",
                    "payload_file": path.name,
                    "payload_sha256": sha256_file(path),
                    "array_sha256": array_sha256(residual),
                    "authoritative_projection_file": authoritative_path.name,
                    "authoritative_projection_payload_sha256": sha256_file(authoritative_path),
                    "authoritative_projection_array_sha256": array_sha256(authoritative),
                    "base_projection_file": base_path.name,
                    "base_projection_payload_sha256": sha256_file(base_path),
                    "base_projection_array_sha256": array_sha256(base),
                    "source_gguf_tensor_sha256": "d" * 64,
                    "source_model_sha256": model_sha256,
                    "reconstruction_contract": RECONSTRUCTION_CONTRACT,
                    "base_codec_binding_sha256": base_codec_binding,
                }
            )
    # This declared expert is never selected. Its absent payload must not be
    # opened merely because metadata for it exists.
    residual_rows.append(
        {
            "layer": 38,
            "expert": 7,
            "projection": "down",
            "payload_file": "unselected_absent.npy",
            "payload_sha256": "1" * 64,
            "array_sha256": "2" * 64,
            "authoritative_projection_file": "unselected_authoritative_absent.npy",
            "authoritative_projection_payload_sha256": "3" * 64,
            "authoritative_projection_array_sha256": "4" * 64,
            "base_projection_file": "unselected_base_absent.npy",
            "base_projection_payload_sha256": "5" * 64,
            "base_projection_array_sha256": "6" * 64,
            "source_gguf_tensor_sha256": "7" * 64,
            "source_model_sha256": model_sha256,
            "reconstruction_contract": RECONSTRUCTION_CONTRACT,
            "base_codec_binding_sha256": base_codec_binding,
        }
    )

    baselines = expected_traffic_baselines(GEOMETRY)
    record_hashes = {
        name: array_sha256(value) for name, value in record_arrays.items()
    }
    record_identity = {
        "candidate_id": 10,
        "shadow_candidate_id": 10,
        "authoritative_candidate_id": authoritative_candidate,
    }
    replay_identity = dict(record_identity)
    vjp_identity = dict(record_identity)
    if wrong_replay_identity:
        replay_identity["candidate_id"] = 11
    if wrong_vjp_identity:
        vjp_identity["authoritative_candidate_id"] = 12
    replay_evidence = {
        "schema": REPLAY_EVIDENCE_SCHEMA,
        "model_sha256": model_sha256,
        "manifest_sha256": trace_sha256,
        "llama_cpp_commit": EXPECTED_LLAMA_CPP_COMMIT,
        "x_down_activation_contract": X_DOWN_ACTIVATION_CONTRACT,
        "input_authentication_passed": True,
        "instrumentation_equivalence_passed": True,
        "gate_a_replay_agreement_passed": True,
        "model_reverified_after_replay": True,
        "scientific_use_authorized": False,
        "record_identity": {"controlled-sequence|0": replay_identity},
        "record_exact_input_array_sha256": {
            "controlled-sequence|0": {
                key: value
                for key, value in record_hashes.items()
                if key
                in {
                    "layer38_expert_ids",
                    "layer38_routing_weights",
                    "layer38_x_down",
                    "layer39_expert_ids",
                    "layer39_routing_weights",
                    "layer39_x_down",
                }
            }
        },
    }
    replay_path = root / "replay_evidence.json"
    _write_json(replay_path, replay_evidence)
    replay_sha256 = sha256_file(replay_path)
    vjp_evidence = {
        "schema": PRE_GATE_VJP_AUDIT_SCHEMA if pre_gate_vjp_schema else VJP_EVIDENCE_SCHEMA,
        "status": "pass",
        "model_sha256": model_sha256,
        "trace_sha256": trace_sha256,
        "replay_artifact_sha256": replay_sha256,
        "q_boundary_contract": (
            "wrong_boundary" if wrong_q_boundary else Q_BOUNDARY_CONTRACT
        ),
        "q_selected_down_contract": Q_SELECTED_DOWN_CONTRACT,
        "base_model_binding_sha256": (
            "9" * 64 if wrong_vjp_base_binding else base_codec_binding
        ),
        "directional_audit_status": "pass",
        "scientific_use_authorized": False,
        "record_identity": {"controlled-sequence|0": vjp_identity},
        "record_oracle_array_sha256": {
            "controlled-sequence|0": {
                key: value
                for key, value in record_hashes.items()
                if key
                in {
                    "competitor_ids",
                    "base_margins",
                    "layer38_q_moe_aggregate",
                    "layer38_q_selected_down_output",
                    "layer39_q_moe_aggregate",
                    "layer39_q_selected_down_output",
                }
            }
        },
    }
    if wrong_vjp_q_binding:
        vjp_evidence["record_oracle_array_sha256"]["controlled-sequence|0"][
            "layer38_q_moe_aggregate"
        ] = "9" * 64
    vjp_path = root / "vjp_evidence.json"
    _write_json(vjp_path, vjp_evidence)
    if tamper_replay_evidence:
        replay_path.write_text(replay_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    manifest: dict[str, Any] = {
        "schema": INPUT_SCHEMA,
        "data_class": GENUINE_DATA_CLASS if genuine_data_class else CONTROLLED_DATA_CLASS,
        "run_id": "controlled-k2-fixture",
        "source_parent_commit": (
            EXPECTED_SOURCE_PARENT_COMMIT if genuine_data_class else "d" * 40
        ),
        "source_experiment_head": (
            EXPECTED_SOURCE_EXPERIMENT_HEAD if genuine_data_class else "e" * 40
        ),
        "new_experiment_head": "f" * 40,
        "q_boundary_contract": (
            "wrong_boundary" if wrong_q_boundary else Q_BOUNDARY_CONTRACT
        ),
        "q_selected_down_contract": Q_SELECTED_DOWN_CONTRACT,
        "x_down_activation_contract": X_DOWN_ACTIVATION_CONTRACT,
        "implementation_status": IMPLEMENTATION_STATUS,
        "authentication_contract": AUTHENTICATION_CONTRACT,
        "heldout_opened": False,
        "competitor_order_contract": "descending_shadow_logit_excluding_shadow_candidate",
        "competitor_counts": list(COMPETITOR_COUNTS),
        "complete_vocabulary_status": "top_k_only_not_token_certificate",
        "split": "controlled_validation",
        "model_sha256": model_sha256,
        "llama_cpp_commit": EXPECTED_LLAMA_CPP_COMMIT,
        "trace_sha256": trace_sha256,
        "vjp_sha256": sha256_file(vjp_path),
        "base_codec": base_codec,
        "base_codec_binding_sha256": base_codec_binding,
        "evidence_artifacts": {
            "two_layer_replay": {
                "payload_file": replay_path.name,
                "payload_sha256": replay_sha256,
            },
            "vjp_directional_audit": {
                "payload_file": vjp_path.name,
                "payload_sha256": sha256_file(vjp_path),
            },
        },
        "geometry": {
            "output_width": GEOMETRY.output_width,
            "down_width": GEOMETRY.down_width,
            "selected_experts": GEOMETRY.selected_experts,
            "experts_per_layer": GEOMETRY.experts_per_layer,
            "vocabulary_rows": GEOMETRY.vocabulary_rows,
        },
        "traffic_baselines": {
            "verification_status": "pass",
            **baselines.__dict__,
        },
        "records": [
            {
                "sequence": "controlled-sequence",
                "token_position": 0,
                "candidate_id": 10,
                "shadow_candidate_id": 10,
                "authoritative_candidate_id": authoritative_candidate,
                "q_boundary_contract": (
                    "wrong_boundary" if wrong_q_boundary else Q_BOUNDARY_CONTRACT
                ),
                "q_selected_down_contract": Q_SELECTED_DOWN_CONTRACT,
                "x_down_activation_contract": X_DOWN_ACTIVATION_CONTRACT,
                "base_model_binding_sha256": base_codec_binding,
                "payload_file": record_path.name,
                "payload_sha256": sha256_file(record_path),
                "array_sha256": record_hashes,
            }
        ],
        "residuals": residual_rows,
    }
    if add_target_field:
        manifest["target_token"] = 10
    manifest_path = root / "manifest.json"
    _write_json(manifest_path, manifest)
    return manifest_path, sha256_file(manifest_path), manifest


def _evaluate(root: Path, **options: object) -> dict[str, Any]:
    manifest, digest, _ = _fixture(root, **options)
    return evaluate_authenticated_oracle(
        CONFIG_PATH,
        manifest,
        expected_manifest_sha256=digest,
        allow_controlled_test=True,
    )


def _assert_no_target_keys(value: object) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            assert "target" not in str(key).lower()
            _assert_no_target_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            _assert_no_target_keys(nested)


def test_configuration_uses_the_exact_declared_gate() -> None:
    configuration = load_configuration(CONFIG_PATH)
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert raw["schema"] == "rankbounds-k2-down-oracle-config-v2"
    assert raw["precision_stages"] == [
        "base_only_unavailable",
        "D4",
        "D6",
        "exact_directional_row",
    ]
    assert raw["implementation_status"] == IMPLEMENTATION_STATUS
    assert raw["q_selected_down_contract"] == Q_SELECTED_DOWN_CONTRACT
    assert raw["x_down_activation_contract"] == X_DOWN_ACTIVATION_CONTRACT
    assert configuration.competitor_counts == (2, 8, 32, 128)
    assert configuration.gate.candidate_agreement_min == 0.90
    assert configuration.gate.median_proof_to_six_bit_max == 0.75
    assert configuration.gate.p95_proof_to_q8_max == 1.00
    assert configuration.gate.d4_or_d6_correct_clearance_min == 0.80
    assert configuration.gate.max_unexplained_single_layer_traffic_fraction == 0.90


def test_gate_thresholds_are_frozen_not_caller_tunable(tmp_path: Path) -> None:
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["gate"]["candidate_agreement_min"] = 0.0
    path = tmp_path / "forged-config.json"
    _write_json(path, raw)
    with pytest.raises(OracleContractError, match="frozen declared gate"):
        load_configuration(path)


def test_unavailable_or_wrongly_pinned_manifest_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(MissingGenuineInputError, match="manifest is absent"):
        load_authenticated_corpus(
            tmp_path / "absent.json", expected_manifest_sha256="0" * 64
        )
    manifest, _digest, _ = _fixture(tmp_path / "fixture")
    with pytest.raises(InputAuthenticationError, match="manifest SHA-256 differs"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256="0" * 64,
            allow_controlled_test=True,
        )


def test_target_labelled_manifest_field_is_refused(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(tmp_path, add_target_field=True)
    with pytest.raises(OracleContractError, match="target-labelled"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_only_route_selected_residual_payloads_are_opened(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(tmp_path)
    corpus = load_authenticated_corpus(
        manifest,
        expected_manifest_sha256=digest,
        allow_controlled_test=True,
    )
    assert set(corpus.selected_residual_files_authenticated) == {
        "residual_38_0.npy",
        "residual_38_1.npy",
        "residual_39_2.npy",
        "residual_39_3.npy",
    }
    assert "unselected_absent.npy" not in corpus.selected_residual_files_authenticated
    assert set(corpus.selected_projection_files_authenticated) == {
        "authoritative_38_0.npy",
        "base_38_0.npy",
        "authoritative_38_1.npy",
        "base_38_1.npy",
        "authoritative_39_2.npy",
        "base_39_2.npy",
        "authoritative_39_3.npy",
        "base_39_3.npy",
    }
    assert set(corpus.evidence_files_authenticated) == {
        "replay_evidence.json",
        "vjp_evidence.json",
    }


def test_authenticated_residual_lookup_is_immutable(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(tmp_path)
    corpus = load_authenticated_corpus(
        manifest,
        expected_manifest_sha256=digest,
        allow_controlled_test=True,
    )
    with pytest.raises(TypeError):
        corpus.residuals[(38, 0)] = corpus.residuals[(39, 2)]  # type: ignore[index]


def test_opened_evidence_hash_and_q_boundary_fail_closed(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(
        tmp_path / "tampered", tamper_replay_evidence=True
    )
    with pytest.raises(InputAuthenticationError, match="evidence artifact SHA-256 differs"):
        load_authenticated_corpus(
            manifest, expected_manifest_sha256=digest, allow_controlled_test=True
        )
    manifest, digest, _ = _fixture(
        tmp_path / "wrong-boundary", wrong_q_boundary=True
    )
    with pytest.raises(OracleContractError, match="q boundary contract differs"):
        load_authenticated_corpus(
            manifest, expected_manifest_sha256=digest, allow_controlled_test=True
        )
    manifest, digest, _ = _fixture(
        tmp_path / "wrong-q-binding", wrong_vjp_q_binding=True
    )
    with pytest.raises(OracleContractError, match="does not bind every record oracle/q"):
        load_authenticated_corpus(
            manifest, expected_manifest_sha256=digest, allow_controlled_test=True
        )


def test_signed_k2_oracle_clears_at_d4_with_verified_traffic(tmp_path: Path) -> None:
    result = _evaluate(tmp_path)
    assert result["schema"] == RESULT_SCHEMA
    assert result["status"] == CONTROLLED_RESULT_STATUS
    assert result["scientific_result_emitted"] is False
    assert result["complete_vocabulary_status"] == "top_k_only_not_token_certificate"
    assert result["q_boundary_contract"] == Q_BOUNDARY_CONTRACT
    assert result["source_parent_commit"] == "d" * 40
    assert result["source_experiment_head"] == "e" * 40
    assert result["new_experiment_head"] == "f" * 40
    assert result["false_certificates"] == FALSE_CERTIFICATE_STATUS
    assert result["nominal_oracle_clearance_only"] is True
    assert result["scientific_result_emittable"] is False
    assert result["implementation_status"] == IMPLEMENTATION_STATUS
    assert result["scientific_factory_status"] == SCIENTIFIC_FACTORY_STATUS
    assert result["scientific_emission_blockers"] == [
        IMPLEMENTATION_STATUS,
        SCIENTIFIC_FACTORY_STATUS,
        GGUF_CROSS_BINDING_STATUS,
    ]
    assert result["gate"]["passed"] is False
    assert result["gate"]["decision_status"] == "blocked_non_evaluable_gate"
    assert result["gate"]["configured"] == {
        "candidate_agreement_min": 0.9,
        "reconstruction_failures_max": 0,
        "median_proof_to_six_bit_max": 0.75,
        "p95_proof_to_q8_max": 1.0,
        "d4_or_d6_correct_clearance_min": 0.8,
        "max_unexplained_single_layer_traffic_fraction": 0.9,
    }
    by_count = {row["competitor_count"]: row for row in result["traffic_rows"]}
    assert set(by_count) == {2, 8, 32, 128}
    primary = by_count[128]
    assert primary["first_oracle_clear_stage"] == "D4"
    assert primary["nominal_top_k_oracle_cleared"] is True
    assert primary["proof_bytes_layer38"] == 2_304
    assert primary["proof_bytes_layer39"] == 2_304
    assert primary["total_proof_bytes"] == 4_608
    assert primary["proof_to_two_layer_six_bit_ratio"] == pytest.approx(4608 / 12320)
    assert primary["proof_to_two_layer_q8_ratio"] == pytest.approx(4608 / 17408)
    assert primary["maximum_single_layer_traffic_fraction"] is None
    assert primary["single_layer_traffic_dominance_status"] == TRAFFIC_DOMINANCE_STATUS
    assert result["gate"]["checks"]["max_unexplained_single_layer_traffic_fraction"] is None
    assert result["gate"]["non_evaluable_checks"] == [
        "max_unexplained_single_layer_traffic_fraction"
    ]
    assert primary["exact_fallback_rows"] == 0
    assert primary["containment_failures"] == 0
    assert primary["reconstruction_failures"] == 0


def test_signed_layers_cancel_before_strict_margin_decision(tmp_path: Path) -> None:
    result = _evaluate(tmp_path)
    margin = result["margin_rows"][0]
    assert margin["layer38_exact_signed_contribution"] == pytest.approx(0.4)
    assert margin["layer39_exact_signed_contribution"] == pytest.approx(-0.3)
    assert margin["signed_cross_layer_contribution"] == pytest.approx(0.1)
    assert margin["interaction"] == "cancellation"
    assert margin["cancellation_fraction"] > 0.8
    assert margin["base_only_lower"] is None
    assert margin["base_only_upper"] is None
    assert margin["base_only_clearance_status"] == BASE_ONLY_CLEARANCE_STATUS
    assert margin["D4_lower"] > 0.0
    assert margin["first_pair_oracle_clear_stage"] == "D4"
    contribution = result["contribution_rows"][0]
    assert contribution["exact_local_scalar"] == pytest.approx(0.2)
    assert contribution["q_boundary_contract"] == Q_BOUNDARY_CONTRACT
    primary = next(
        row for row in result["traffic_rows"] if row["competitor_count"] == 128
    )
    assert primary["cancellation_pairs"] == 128
    assert primary["reinforcement_pairs"] == 0


def test_strict_positive_rule_does_not_clear_zero_exact_margin(tmp_path: Path) -> None:
    result = _evaluate(tmp_path, zero_first_margin=True)
    margin = result["margin_rows"][0]
    assert margin["nominal_oracle_margin"] == pytest.approx(0.0, abs=1e-15)
    assert margin["exact_directional_row_lower"] <= 0.0
    assert margin["first_pair_oracle_clear_stage"] == "UNCLEARED_AFTER_EXACT"
    top2 = next(row for row in result["traffic_rows"] if row["competitor_count"] == 2)
    assert top2["nominal_top_k_oracle_cleared"] is False


def test_missing_exact_nominal_q_is_never_replaced_by_zero(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(
        tmp_path, omit_array="layer38_q_moe_aggregate"
    )
    with pytest.raises(OracleContractError, match="array_sha256 keys differ"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_failed_residual_reconstruction_blocks_loading(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(tmp_path, break_reconstruction=True)
    with pytest.raises(OracleContractError, match="deterministic controlled residual derivation failed"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_candidate_disagreement_fails_the_configured_gate(tmp_path: Path) -> None:
    result = _evaluate(tmp_path, authoritative_candidate=11)
    assert result["gate"]["passed"] is False
    assert result["gate"]["checks"]["candidate_agreement_min"] is False
    assert result["gate"]["observed"]["candidate_agreement_min"] == 0.0
    assert result["gate"]["observed"]["d4_or_d6_correct_clearance_min"] is None
    assert result["gate"]["decision_status"] == "fail_with_non_evaluable_checks"
    assert result["gate"]["failed_checks"] == ["candidate_agreement_min"]
    assert result["gate"]["non_evaluable_checks"] == [
        "d4_or_d6_correct_clearance_min",
        "max_unexplained_single_layer_traffic_fraction",
    ]


@pytest.mark.parametrize("evidence", ["replay", "vjp"])
def test_candidate_identities_are_bound_to_replay_and_vjp_evidence(
    tmp_path: Path, evidence: str
) -> None:
    manifest, digest, _ = _fixture(
        tmp_path,
        wrong_replay_identity=evidence == "replay",
        wrong_vjp_identity=evidence == "vjp",
    )
    with pytest.raises(OracleContractError, match="record identities"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_selected_down_q_identity_rejects_coherently_rehashed_payload(
    tmp_path: Path,
) -> None:
    manifest, digest, _ = _fixture(tmp_path, wrong_selected_q_relation=True)
    with pytest.raises(
        OracleContractError,
        match=r"route_weight \* q_moe_aggregate bit-exact",
    ):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_original_q_dtype_is_validated_before_float64_promotion(
    tmp_path: Path,
) -> None:
    manifest, digest, _ = _fixture(tmp_path, wrong_original_q_dtype=True)
    with pytest.raises(OracleContractError, match="original dtype must be float64"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_deterministic_base_codec_rejects_coherent_alternative_decomposition(
    tmp_path: Path,
) -> None:
    manifest, digest, _ = _fixture(tmp_path, coherent_nonzero_base=True)
    with pytest.raises(OracleContractError, match="base is not all positive zero"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_base_margins_and_vjp_are_bound_to_same_base_codec(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(tmp_path, wrong_vjp_base_binding=True)
    with pytest.raises(OracleContractError, match="base-margin model binding differs"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_pre_gate_vjp_producer_cannot_authorize_oracle(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(tmp_path, pre_gate_vjp_schema=True)
    with pytest.raises(OracleContractError, match="pre-Gate-A VJP producer"):
        load_authenticated_corpus(
            manifest,
            expected_manifest_sha256=digest,
            allow_controlled_test=True,
        )


def test_genuine_input_is_pinned_then_blocked_before_evaluation(tmp_path: Path) -> None:
    manifest, digest, _ = _fixture(tmp_path, genuine_data_class=True)
    with pytest.raises(GenuineOracleBlocked, match="hard-blocked before records"):
        load_authenticated_corpus(manifest, expected_manifest_sha256=digest)


def test_direct_caller_cannot_relabel_controlled_corpus_as_genuine(
    tmp_path: Path,
) -> None:
    manifest, digest, _ = _fixture(tmp_path)
    controlled = load_authenticated_corpus(
        manifest,
        expected_manifest_sha256=digest,
        allow_controlled_test=True,
    )
    forged = replace(controlled, data_class=GENUINE_DATA_CLASS)
    with pytest.raises(GenuineOracleBlocked, match="genuine K=2 evaluation is unavailable"):
        evaluate_oracle(forged, load_configuration(CONFIG_PATH))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("source_parent_commit", "0" * 40, "source_parent_commit differs"),
        ("source_experiment_head", "1" * 40, "source_experiment_head differs"),
        ("model_sha256", "2" * 64, "model SHA-256 differs"),
        ("llama_cpp_commit", "3" * 40, "llama.cpp commit differs"),
    ],
)
def test_genuine_provenance_pins_fail_before_builder_block(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    manifest_path, _digest, manifest = _fixture(
        tmp_path, genuine_data_class=True
    )
    manifest[field] = value
    _write_json(manifest_path, manifest)
    with pytest.raises(OracleContractError, match=message):
        load_authenticated_corpus(
            manifest_path, expected_manifest_sha256=sha256_file(manifest_path)
        )


def test_progressive_directional_rows_are_nested_and_contain_signed_values() -> None:
    exact = np.asarray(
        [[-1.0, -0.37, 0.0, 0.81], [0.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    stages = build_directional_stages(exact)
    assert tuple(stages) == ("D4", "D6", "exact_directional_row")
    for stage in stages.values():
        assert np.all(stage.lower <= exact)
        assert np.all(stage.upper >= exact)
    assert np.all(stages["D6"].lower >= stages["D4"].lower)
    assert np.all(stages["D6"].upper <= stages["D4"].upper)
    assert np.all(stages["exact_directional_row"].lower >= stages["D6"].lower)
    assert np.all(stages["exact_directional_row"].upper <= stages["D6"].upper)


def test_authenticated_genuine_byte_contracts_are_exact() -> None:
    genuine = OracleGeometry(2048, 512, 8, 256, 248_320)
    baselines = expected_traffic_baselines(genuine)
    assert baselines.six_bit_per_layer == 6_291_520
    assert baselines.q8_per_layer == 8_912_896
    assert baselines.six_bit_two_layer == 12_583_040
    assert baselines.q8_two_layer == 17_825_792
    stages = build_directional_stages(np.zeros((1, 512), dtype=np.float64))
    assert stages["D4"].incremental_payload_bytes == 264
    assert stages["D6"].incremental_payload_bytes == 392
    assert stages["exact_directional_row"].incremental_payload_bytes == 8_192


def test_controlled_fixture_cannot_emit_scientific_results_or_target_keys(
    tmp_path: Path,
) -> None:
    result = _evaluate(tmp_path / "fixture")
    _assert_no_target_keys(result)
    output = tmp_path / "forbidden-controlled-oracle-output"
    assert not output.exists()
    with pytest.raises(OracleContractError, match="requires genuine inputs"):
        write_genuine_result(result, output)
    assert not output.exists()


def test_scientific_writer_validates_schema_status_and_emittable_fields(
    tmp_path: Path,
) -> None:
    controlled = _evaluate(tmp_path / "fixture")
    output = tmp_path / "never-written"
    authorized_shape = dict(controlled)
    authorized_shape.update(
        {
            "data_class": GENUINE_DATA_CLASS,
            "status": AUTHORIZED_GENUINE_RESULT_STATUS,
            "scientific_result_emittable": True,
            "scientific_factory_status": AUTHENTICATED_FACTORY_STATUS,
        }
    )

    bad_schema = dict(authorized_shape, schema="forged-schema")
    with pytest.raises(OracleContractError, match="result schema differs"):
        write_genuine_result(bad_schema, output)

    bad_status = dict(authorized_shape, status="complete_genuine")
    with pytest.raises(OracleContractError, match="result status is not authorized"):
        write_genuine_result(bad_status, output)

    not_emittable = dict(authorized_shape, scientific_result_emittable=False)
    with pytest.raises(OracleContractError, match="result is not emittable"):
        write_genuine_result(not_emittable, output)
    assert not output.exists()


def test_fully_caller_mutated_result_cannot_bypass_factory_writer(
    tmp_path: Path,
) -> None:
    forged = dict(_evaluate(tmp_path / "fixture"))
    forged.update(
        {
            "schema": RESULT_SCHEMA,
            "data_class": GENUINE_DATA_CLASS,
            "status": AUTHORIZED_GENUINE_RESULT_STATUS,
            "scientific_result_emittable": True,
            "scientific_factory_status": AUTHENTICATED_FACTORY_STATUS,
            "scientific_emission_blockers": [],
            "deployable": True,
            "complete_vocabulary_status": "forged_complete",
            "false_certificates": 0,
            "nominal_oracle_clearance_only": False,
        }
    )
    output = tmp_path / "forged-science"
    with pytest.raises(OracleContractError, match="writing is disabled"):
        write_genuine_result(forged, output)
    assert not output.exists()

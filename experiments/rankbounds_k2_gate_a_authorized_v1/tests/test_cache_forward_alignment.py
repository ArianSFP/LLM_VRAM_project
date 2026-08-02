from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

import cache_forward_alignment as alignment  # noqa: E402
import gate_a1  # noqa: E402
from common import ContractError, canonical_json_sha256  # noqa: E402


def _inputs() -> alignment.ControlledForwardInputs:
    rng = np.random.default_rng(2026080209)
    key = rng.normal(scale=0.4, size=(2, 5, 4)).astype(np.float16)
    value = rng.normal(scale=0.3, size=(2, 5, 4)).astype(np.float16)
    # These values are deliberately not binary16-exact.
    current_key = np.asarray(
        [
            [0.123456789, -0.333333333, 1.00031, -1.7777777],
            [0.9912345, -0.01234567, 0.55555555, 1.2345678],
        ],
        dtype=np.float64,
    )
    current_value = np.asarray(
        [
            [-0.9876543, 0.24681357, -1.1111111, 0.007654321],
            [0.43219876, -0.7654321, 1.3333333, -0.2222222],
        ],
        dtype=np.float64,
    )
    return alignment.ControlledForwardInputs(
        prior_key_cache=key,
        prior_value_cache=value,
        current_key=current_key,
        current_value=current_value,
        query_heads=rng.normal(size=(4, 4)),
        additive_mask=np.asarray([0.0, -0.25, -0.5]),
        attention_scale=0.5,
        query_gate_sigmoid=1.0 / (1.0 + np.exp(-rng.normal(size=(4, 4)))),
        output_weight=rng.normal(scale=0.2, size=(3, 16)),
        residual_input=rng.normal(size=3),
        post_attention_norm_weight=np.asarray([0.9, 1.1, 1.05]),
        moe_weight=rng.normal(scale=0.1, size=(3, 3)),
        final_norm_weight=np.asarray([1.0, 0.95, 1.15]),
        candidate_row=np.asarray([0.7, -0.2, 0.4]),
        competitor_row=np.asarray([-0.3, 0.5, 0.1]),
        write_index=3,
        active_cache_indices=(0, 1, 3),
    )


def _binding(f0: alignment.ForwardSnapshot) -> alignment.AlignmentBinding:
    hashes = {
        "F0_current_key": alignment.array_record(
            f0.boundaries["current_k_cache_row"]
        ),
        "F0_current_value": alignment.array_record(
            f0.boundaries["current_v_cache_row"]
        ),
    }
    return alignment.AlignmentBinding(
        sequence_id="controlled-cache-fixture-01",
        token_position=0,
        absolute_position=2,
        context_length=3,
        candidate=11,
        competitor=1528,
        cache_row_hashes=hashes,
        gate_a1_freeze_sha256="1" * 64,
        gate_a1_freeze_content_sha256="2" * 64,
        source_harness_sha256="3" * 64,
        source_harness_binding_sha256="4" * 64,
        implementation_sha256="5" * 64,
    )


def _artifact(
    *, offsets: dict[str, object] | None = None
) -> tuple[dict, alignment.ForwardSnapshot, alignment.ForwardSnapshot, alignment.ForwardSnapshot]:
    f0, f1, f2 = alignment.controlled_forward_triplet(
        _inputs(), f2_boundary_offsets=offsets
    )
    return alignment.build_alignment_artifact(f0, f1, f2, _binding(f0)), f0, f1, f2


def test_controlled_f0_f1_f2_decomposition_is_exact() -> None:
    artifact, _, _, _ = _artifact(
        offsets={
            "q_dot_k_scores": 2e-7,
            "attention_output": np.asarray([1e-8, -2e-8, 3e-8]),
            "selected_output_head_margin": 4e-9,
        }
    )
    assert artifact["schema"] == alignment.SCHEMA
    assert len(artifact["comparison_rows"]) == 2 * len(
        alignment.REQUIRED_BOUNDARIES
    )
    assert all(row["status"] == "pass" for row in artifact["decomposition_rows"])
    assert artifact["literal_float16_cast_derivative_claimed"] is False
    assert artifact["straight_through_estimator_used"] is False
    assert artifact["scientific_use_authorized"] is False
    assert artifact["heldout_opened"] is False


def test_f0_f1_difference_is_current_row_fp16_rounding() -> None:
    _, f0, f1, _ = _artifact()
    for role in ("current_k_cache_row", "current_v_cache_row"):
        expected = alignment.round_current_through_float16(f0.boundaries[role])
        assert np.array_equal(f1.boundaries[role], expected)
        assert np.any(f0.boundaries[role] != f1.boundaries[role])


def test_float16_conversion_is_round_to_nearest_ties_to_even() -> None:
    # At one, adjacent binary16 values are separated by 2^-10. The midpoint
    # rounds to one because its retained significand is even.
    halfway = np.asarray([1.0 + 2.0**-11], dtype=np.float64)
    rounded = alignment.round_current_through_float16(halfway)
    assert rounded[0] == 1.0


def test_f2_offset_is_not_misattributed_to_current_row_rounding() -> None:
    artifact, _, _, _ = _artifact(offsets={"final_hidden": 1e-4})
    rows = {
        (row["boundary"], row["comparison"]): row
        for row in artifact["comparison_rows"]
    }
    assert (
        rows[("final_hidden", "F1_minus_F2")]["absolute_error_max"]
        == pytest.approx(1e-4)
    )
    # The F0-F1 value is independent of the artificial empirical offset.
    baseline, _, _, _ = _artifact()
    baseline_rows = {
        (row["boundary"], row["comparison"]): row
        for row in baseline["comparison_rows"]
    }
    assert rows[("final_hidden", "F0_minus_F1")][
        "absolute_error_max"
    ] == baseline_rows[("final_hidden", "F0_minus_F1")]["absolute_error_max"]


def test_margin_effect_keeps_rounding_and_empirical_terms_separate() -> None:
    artifact, _, _, _ = _artifact(
        offsets={"selected_output_head_margin": np.asarray([0.125])}
    )
    margin = artifact["margin_effect"]
    assert margin["current_row_rounding_effect_F0_minus_F1"] == pytest.approx(
        margin["F0_margin"] - margin["F1_margin"]
    )
    assert margin["remaining_effect_F1_minus_F2"] == pytest.approx(-0.125)
    assert margin["total_effect_F0_minus_F2"] == pytest.approx(
        margin["current_row_rounding_effect_F0_minus_F1"] - 0.125
    )


def test_post_update_cache_accepts_only_authenticated_mapping() -> None:
    inputs = _inputs()
    key = inputs.prior_key_cache.copy()
    value = inputs.prior_value_cache.copy()
    key[:, inputs.write_index, :] = inputs.current_key.astype(np.float16)
    value[:, inputs.write_index, :] = inputs.current_value.astype(np.float16)
    state = alignment.CacheState(
        key,
        value,
        inputs.current_key,
        inputs.current_value,
        inputs.write_index,
        inputs.active_cache_indices,
    )
    alignment.validate_post_update_cache(state)


def test_wrong_cache_axis_mapping_fails() -> None:
    inputs = _inputs()
    state = alignment.CacheState(
        inputs.prior_key_cache,
        inputs.prior_value_cache,
        inputs.current_key,
        inputs.current_value,
        inputs.write_index,
        inputs.active_cache_indices,
        axis_contract="token,kv_head,head_width",
    )
    with pytest.raises(ContractError, match="axis mapping"):
        alignment.validate_post_update_cache(state)


def test_wrong_current_row_fails() -> None:
    inputs = _inputs()
    key = inputs.prior_key_cache.copy()
    value = inputs.prior_value_cache.copy()
    # Store at physical row 2 while claiming the authenticated write row is 3.
    key[:, 2, :] = inputs.current_key.astype(np.float16)
    value[:, 2, :] = inputs.current_value.astype(np.float16)
    with pytest.raises(ContractError, match="key cache"):
        alignment.validate_post_update_cache(
            alignment.CacheState(
                key,
                value,
                inputs.current_key,
                inputs.current_value,
                inputs.write_index,
                inputs.active_cache_indices,
            )
        )


def test_duplicated_and_omitted_current_cache_slot_fail() -> None:
    inputs = _inputs()
    key = inputs.prior_key_cache.copy()
    value = inputs.prior_value_cache.copy()
    key[:, inputs.write_index, :] = inputs.current_key.astype(np.float16)
    value[:, inputs.write_index, :] = inputs.current_value.astype(np.float16)
    with pytest.raises(ContractError, match="duplicated"):
        alignment.validate_post_update_cache(
            alignment.CacheState(
                key,
                value,
                inputs.current_key,
                inputs.current_value,
                inputs.write_index,
                (0, 3, 3),
            )
        )
    with pytest.raises(ContractError, match="inactive"):
        alignment.validate_post_update_cache(
            alignment.CacheState(
                key,
                value,
                inputs.current_key,
                inputs.current_value,
                inputs.write_index,
                (0, 1, 2),
            )
        )


def test_f1_replacement_that_skips_fp16_cast_fails() -> None:
    f0, f1, f2 = alignment.controlled_forward_triplet(_inputs())
    tampered = dict(f1.boundaries)
    tampered["current_k_cache_row"] = f0.boundaries["current_k_cache_row"]
    with pytest.raises(ContractError, match="RNE binary16"):
        alignment.build_alignment_artifact(
            f0,
            alignment.ForwardSnapshot("F1", tampered, alignment.F1_CONTRACT),
            f2,
            _binding(f0),
        )


def test_boundary_shape_mismatch_fails_closed() -> None:
    f0, f1, f2 = alignment.controlled_forward_triplet(_inputs())
    tampered = dict(f2.boundaries)
    tampered["q_dot_k_scores"] = tampered["q_dot_k_scores"][:, :-1]
    with pytest.raises(ContractError, match="shapes differ"):
        alignment.build_alignment_artifact(
            f0,
            f1,
            alignment.ForwardSnapshot("F2", tampered, alignment.F2_CONTRACT),
            _binding(f0),
        )


def test_nonfinite_boundary_fails_closed() -> None:
    f0, f1, f2 = alignment.controlled_forward_triplet(_inputs())
    tampered = dict(f2.boundaries)
    tampered["final_hidden"] = tampered["final_hidden"].copy()
    tampered["final_hidden"][0] = np.nan
    with pytest.raises(ContractError, match="nonfinite"):
        alignment.build_alignment_artifact(
            f0,
            f1,
            alignment.ForwardSnapshot("F2", tampered, alignment.F2_CONTRACT),
            _binding(f0),
        )


def test_array_hash_binds_dtype_and_shape() -> None:
    values = np.asarray([1.0, 2.0], dtype=np.float32)
    promoted = values.astype(np.float64)
    assert alignment.array_record(values)["content_sha256"] != alignment.array_record(
        promoted
    )["content_sha256"]


def test_metrics_include_requested_distribution_and_ulp_fields() -> None:
    reference = np.asarray([1.0, -2.0, 4.0], dtype=np.float64)
    compared = np.nextafter(reference.astype(np.float32), np.float32(np.inf)).astype(
        np.float64
    )
    metrics = alignment.comparison_metrics(reference, compared)
    for prefix in ("absolute_error", "relative_error"):
        assert {
            f"{prefix}_mean",
            f"{prefix}_p50",
            f"{prefix}_p90",
            f"{prefix}_p99",
            f"{prefix}_max",
        } <= set(metrics)
    assert metrics["relative_l2_error"] > 0.0
    assert metrics["normalized_rms_error"] > 0.0
    assert metrics["float32_ulp_max"] == 1


def test_missing_freeze_blocks_before_genuine_harness_access(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        alignment.authenticate_genuine_source_metadata(
            tmp_path / "missing-freeze.json",
            harness_path=tmp_path / "also-missing-harness.json",
        )


def test_tampered_freeze_blocks_before_genuine_harness_access(
    tmp_path: Path,
) -> None:
    payload = gate_a1._freeze_payload()
    payload["freeze_content_sha256"] = canonical_json_sha256(payload)
    payload["historical_run_07_metrics_used_to_select_or_modify_thresholds"] = True
    path = tmp_path / "tampered-freeze.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ContractError):
        alignment.authenticate_genuine_source_metadata(
            path,
            harness_path=tmp_path / "missing-harness.json",
        )


def test_binding_identity_change_fails_closed() -> None:
    f0, f1, f2 = alignment.controlled_forward_triplet(_inputs())
    binding = _binding(f0)
    payload = copy.copy(binding.__dict__)
    payload["model_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="model_sha256"):
        alignment.build_alignment_artifact(
            f0, f1, f2, alignment.AlignmentBinding(**payload)
        )


def test_artifact_binds_every_forward_array() -> None:
    artifact, _, _, _ = _artifact()
    assert set(artifact["array_hashes"]) == set(alignment.REQUIRED_BOUNDARIES)
    assert all(
        set(per_forward) == {"F0", "F1", "F2"}
        for per_forward in artifact["array_hashes"].values()
    )
    content = dict(artifact)
    observed = content.pop("artifact_content_sha256")
    assert observed == canonical_json_sha256(content)


def _field(
    role: str, digest_character: str, type_tag: str = "ndarray:<f8:1d"
) -> dict[str, str]:
    return {
        "role": role,
        "type_tag": type_tag,
        "content_sha256": digest_character * 64,
    }


def test_retained_harness_audit_allows_only_enumerated_derived_byte_drift() -> None:
    runtime = [
        _field("suffix.l38_output", "1"),
        _field("suffix.static.final_norm_weight", "2"),
        _field("suffix.attention.output", "3"),
    ]
    retained = copy.deepcopy(runtime)
    retained[2]["content_sha256"] = "4" * 64
    audit = alignment.audit_runtime_against_retained_harness_fields(
        runtime, retained
    )
    assert audit["field_inventory_exact"] is True
    assert audit["exact_content_required_fields_exact"] is True
    assert audit["all_numerical_leaf_fields_byte_exact"] is False
    assert audit["derived_numerical_leaf_mismatch_roles"] == [
        "suffix.attention.output"
    ]
    assert audit["derived_numerical_leaf_byte_equality_required"] is False


@pytest.mark.parametrize(
    "role",
    (
        "suffix.l38_output",
        "suffix.static.attention_static.captured_key_cache_after",
        "suffix.static.attention_static.additive_mask",
        "suffix.static.l39_authenticated_route_weights",
        "suffix.static.l39_authenticated_x_down",
        "suffix.static.l39_moe_weights.selected_experts[0].expert_id",
        "layer38_moe.experts[0].authenticated_x_down",
        "layer38_moe.route_order_expert_ids[0]",
    ),
)
def test_retained_harness_audit_rejects_direct_or_structural_drift(
    role: str,
) -> None:
    runtime = [
        _field("suffix.static.final_norm_weight", "1"),
        _field(role, "2"),
    ]
    retained = copy.deepcopy(runtime)
    retained[1]["content_sha256"] = "3" * 64
    with pytest.raises(ContractError, match="authenticated input fields differ"):
        alignment.audit_runtime_against_retained_harness_fields(runtime, retained)


def test_retained_harness_audit_defaults_unknown_role_to_exact_required() -> None:
    runtime = [
        _field("suffix.l38_output", "1"),
        _field("suffix.future_unreviewed_field", "2"),
    ]
    retained = copy.deepcopy(runtime)
    retained[1]["content_sha256"] = "3" * 64
    with pytest.raises(ContractError, match="authenticated input fields differ"):
        alignment.audit_runtime_against_retained_harness_fields(runtime, retained)


def test_retained_harness_audit_rejects_role_or_dtype_inventory_drift() -> None:
    runtime = [
        _field("suffix.l38_output", "1"),
        _field("suffix.static.final_norm_weight", "2"),
    ]
    retained = copy.deepcopy(runtime)
    retained[1]["type_tag"] = "ndarray:<f4:1d"
    with pytest.raises(ContractError, match="role/type inventory differs"):
        alignment.audit_runtime_against_retained_harness_fields(runtime, retained)


def test_retained_harness_audit_rejects_missing_or_duplicate_roles() -> None:
    runtime = [
        _field("suffix.l38_output", "1"),
        _field("suffix.static.final_norm_weight", "2"),
    ]
    with pytest.raises(ContractError, match="role/type inventory differs"):
        alignment.audit_runtime_against_retained_harness_fields(
            runtime, runtime[:-1]
        )
    with pytest.raises(ContractError, match="roles are duplicated"):
        alignment.audit_runtime_against_retained_harness_fields(
            runtime + [copy.deepcopy(runtime[-1])], runtime
        )

"""Controlled suffix-VJP tests; no genuine evidence or Gate-A pass is claimed."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pytest

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR))

from src.genuine_suffix_vjp import (  # noqa: E402
    CACHE_EDGE_CONTRACT,
    CONTROLLED_FACTORY_KIND,
    EVIDENCE_GRADE,
    EMPIRICAL_CACHE_FORWARD_CONTRACT,
    FROZEN_DISABLED_VALIDATION_THRESHOLDS,
    AttentionStaticInputs,
    AttentionWeights,
    ControlledSuffixVJPHarness,
    ExpertWeights,
    GenuineSuffixVJPBlocked,
    GenuineSuffixVJPError,
    GenuineSuffixVJPHarness,
    MoEWeights,
    SuffixStaticInputs,
    audit_bound_margin_vjp,
    bind_controlled_suffix_tapes,
    build_genuine_suffix_vjp_harness,
    build_moe_tape,
    build_suffix_tape,
    exact_b1_x_down,
    rebuild_moe_tape,
    rebuild_suffix_tape,
    required_vjp_inventory,
    reverse_margin,
    reverse_margin_batches,
    validate_harness_binding,
    validate_margin_inventory,
)
from src import genuine_suffix_vjp as vjp_module  # noqa: E402


def _expert(rng: np.random.Generator, expert_id: int) -> ExpertWeights:
    return ExpertWeights(
        expert_id=expert_id,
        gate=rng.normal(scale=0.18, size=(3, 4)),
        up=rng.normal(scale=0.16, size=(3, 4)),
        down=rng.normal(scale=0.14, size=(4, 3)),
    )


def _moe_weights(rng: np.random.Generator, *, selected=(1, 0)) -> MoEWeights:
    # For the positive first coordinate in the controlled fixture, experts 0
    # and 1 are separated cleanly from 2 and 3. The authenticated axis order
    # intentionally differs from continuous rank order.
    router = np.array(
        [[5.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0],
         [-4.0, 0.0, 0.0, 0.0], [-5.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    return MoEWeights(
        router=router,
        selected_experts=tuple(_expert(rng, expert_id) for expert_id in selected),
        shared_router=rng.normal(scale=0.12, size=4),
        shared_gate=rng.normal(scale=0.15, size=(3, 4)),
        shared_up=rng.normal(scale=0.13, size=(3, 4)),
        shared_down=rng.normal(scale=0.11, size=(4, 3)),
    )


def _fixture():
    rng = np.random.default_rng(20260730)
    l38_output = np.array([1.2, -0.7, 0.35, 0.9], dtype=np.float64)
    joint = rng.normal(scale=0.12, size=(8, 4))
    key = rng.normal(scale=0.11, size=(2, 4))
    value = rng.normal(scale=0.10, size=(2, 4))
    output = rng.normal(scale=0.09, size=(4, 4))
    key_cache = np.array(
        [[[0.2, -0.1], [0.05, 0.3], [0.0, 0.0]]], dtype=np.float16
    )
    value_cache = np.array(
        [[[0.4, 0.15], [-0.2, 0.1], [0.0, 0.0]]], dtype=np.float16
    )
    angle = 0.31
    attention_static = AttentionStaticInputs(
        query_heads=2,
        kv_heads=1,
        head_width=2,
        scale=1.0 / np.sqrt(2.0),
        captured_key_cache_after=key_cache,
        captured_value_cache_after=value_cache,
        write_index=2,
        active_cache_indices=(0, 1, 2),
        additive_mask=np.zeros(3, dtype=np.float64),
        rope_pair_indices=np.array([[0, 1]], dtype=np.int64),
        rope_cosine=np.array([np.cos(angle)]),
        rope_sine=np.array([np.sin(angle)]),
        authenticated_prior_cache_dtype="float16",
    )
    l39_moe_weights = _moe_weights(rng)
    static = SuffixStaticInputs(
        l39_attention_norm_weight=np.array([0.9, 1.1, 0.8, 1.2]),
        attention_weights=AttentionWeights(
            joint_q_gate=joint,
            key=key,
            value=value,
            query_norm=np.array([0.95, 1.05]),
            key_norm=np.array([1.1, 0.85]),
            output=output,
        ),
        attention_static=attention_static,
        l39_post_attention_norm_weight=np.array([1.0, 0.85, 1.15, 0.9]),
        l39_moe_weights=l39_moe_weights,
        l39_authenticated_route_weights=np.array([0.27, 0.73]),
        l39_authenticated_x_down=None,
        l39_authenticated_x_down_source=None,
        final_norm_weight=np.array([1.05, 0.95, 1.1, 0.8]),
        output_row_ids=np.array([5, 7, 9], dtype=np.int64),
        output_weight_rows=rng.normal(scale=0.2, size=(3, 4)),
        rms_epsilon=1e-6,
    )
    suffix = build_suffix_tape(l38_output, static)
    l38_moe_input = np.array([0.8, -0.4, 0.25, 1.1])
    layer38 = build_moe_tape(
        l38_moe_input,
        _moe_weights(rng, selected=(0, 1)),
        layer=38,
        authenticated_route_weights=np.array([0.6, 0.4]),
    )
    return suffix, layer38


def _harness(suffix=None, layer38=None, *, token_position=0):
    if suffix is None or layer38 is None:
        suffix, layer38 = _fixture()
    return bind_controlled_suffix_tapes(
        suffix,
        layer38,
        model_sha256="a" * 64,
        capture_manifest_sha256="b" * 64,
        graph_sha256="c" * 64,
        capture_map_sha256="d" * 64,
        llama_cpp_commit="controlled",
        implementation_sha256=sha256(Path(vjp_module.__file__).read_bytes()).hexdigest(),
        token_position=token_position,
    )


def _margin(suffix, candidate=5, competitor=7) -> float:
    ids = suffix.static.output_row_ids.tolist()
    return float(
        suffix.requested_logits[ids.index(candidate)]
        - suffix.requested_logits[ids.index(competitor)]
    )


def test_manual_suffix_vjp_inventory_and_selected_down_identity() -> None:
    suffix, layer38 = _fixture()
    harness = _harness(suffix, layer38)
    result = reverse_margin(harness, candidate=5, competitor=7)
    validate_margin_inventory(result, harness=harness)
    assert result.evidence_grade == EVIDENCE_GRADE
    assert result.scientific_use_authorized is False
    assert result.gate_a_replay_agreement_passed is False
    assert result.attention.cache_edge_contract == CACHE_EDGE_CONTRACT
    attention = suffix.attention
    assert np.array_equal(
        attention.active_key_cache[:, :2, :],
        np.asarray(attention.static.captured_key_cache_after, dtype=np.float64)[:, :2, :],
    )
    assert np.array_equal(
        attention.active_value_cache[:, :2, :],
        np.asarray(attention.static.captured_value_cache_after, dtype=np.float64)[:, :2, :],
    )
    assert np.array_equal(
        attention.active_key_cache[:, attention.active_write_index, :],
        attention.key_post_rope,
    )
    assert np.array_equal(
        attention.active_value_cache[:, attention.active_write_index, :],
        attention.value_current,
    )
    assert not np.array_equal(
        attention.key_post_rope,
        attention.key_post_rope.astype(np.float16).astype(np.float64),
    )
    assert result.q_layer39_moe_output.shape == (4,)
    assert result.q_layer39_moe_input.shape == (4,)
    assert result.q_layer38_layer_output.shape == (4,)
    assert result.q_layer38_moe_output.shape == (4,)
    assert result.q_layer38_moe_input.shape == (4,)
    for local, row in zip(
        result.layer39_moe.expert_local,
        result.layer39_moe.q_selected_down_output,
    ):
        assert np.array_equal(row, local.routing_weight * result.layer39_moe.q_moe_aggregate)
        assert local.q_gate_output.shape == (3,)
        assert local.q_up_output.shape == (3,)
        assert local.q_down_output.shape == (4,)
    inventory = required_vjp_inventory()
    assert "layer38_gdn_vjp" in inventory["explicitly_excluded"]
    assert "straight_through_estimator" in inventory["explicitly_excluded"]


def test_suffix_and_layer38_moe_vjps_match_directional_and_coordinate_differences() -> None:
    suffix, layer38 = _fixture()
    result = reverse_margin(_harness(suffix, layer38), candidate=5, competitor=7)
    rng = np.random.default_rng(991)
    direction = rng.normal(size=4)
    direction /= np.linalg.norm(direction)
    step = 2e-5
    plus = rebuild_suffix_tape(suffix, l38_output=suffix.l38_output + step * direction)
    minus = rebuild_suffix_tape(suffix, l38_output=suffix.l38_output - step * direction)
    numeric = (_margin(plus) - _margin(minus)) / (2.0 * step)
    analytic = float(result.q_layer38_layer_output @ direction)
    assert numeric == pytest.approx(analytic, rel=2e-7, abs=2e-9)

    for coordinate in range(4):
        basis = np.zeros(4)
        basis[coordinate] = 1.0
        plus = rebuild_suffix_tape(
            suffix, l38_output=suffix.l38_output + step * basis
        )
        minus = rebuild_suffix_tape(
            suffix, l38_output=suffix.l38_output - step * basis
        )
        numeric = (_margin(plus) - _margin(minus)) / (2.0 * step)
        assert numeric == pytest.approx(
            result.q_layer38_layer_output[coordinate], rel=3e-7, abs=3e-9
        )

    q38 = result.q_layer38_moe_output

    def local_scalar(value: np.ndarray) -> float:
        return float(q38 @ rebuild_moe_tape(layer38, input_value=value).output)

    local_direction = rng.normal(size=4)
    local_direction /= np.linalg.norm(local_direction)
    numeric_local = (
        local_scalar(layer38.input_value + step * local_direction)
        - local_scalar(layer38.input_value - step * local_direction)
    ) / (2.0 * step)
    analytic_local = float(result.q_layer38_moe_input @ local_direction)
    assert numeric_local == pytest.approx(analytic_local, rel=3e-7, abs=3e-9)


def test_bounded_competitor_batches_and_hash_binding_remain_non_authorizing() -> None:
    suffix, layer38 = _fixture()
    harness = _harness(suffix, layer38)
    batch_iterator = reverse_margin_batches(
        harness,
        candidate=5,
        competitors=(7, 9),
        competitor_batch_size=1,
    )
    assert iter(batch_iterator) is batch_iterator
    batches = tuple(batch_iterator)
    assert tuple(len(batch) for batch in batches) == (1, 1)
    validate_harness_binding(harness)
    mapping = harness.to_mapping()
    assert mapping["scientific_use_authorized"] is False
    assert mapping["gate_a_replay_agreement_passed"] is False
    assert mapping["vjp_validation_thresholds_enabled"] is False
    assert mapping["factory_kind"] == CONTROLLED_FACTORY_KIND
    assert mapping["vjp_cache_forward_contract"] == CACHE_EDGE_CONTRACT
    assert mapping["empirical_cache_forward_contract"] == EMPIRICAL_CACHE_FORWARD_CONTRACT
    assert mapping["cache_forward_alignment_status"] == "missing_not_evaluated"
    assert mapping["empirical_gate_a_reuse_authorized"] is False
    assert mapping["validation_thresholds"]["enabled"] is False
    assert dict(harness.validation_thresholds) == dict(FROZEN_DISABLED_VALIDATION_THRESHOLDS)
    with pytest.raises(GenuineSuffixVJPError, match="cannot authorize science"):
        validate_harness_binding(replace(harness, scientific_use_authorized=True))
    audit = audit_bound_margin_vjp(
        harness,
        batches[0][0],
        random_direction_count=2,
        sampled_coordinate_count=2,
        steps=(1e-4, 3e-5, 1e-5),
    )
    assert audit.thresholds_enabled is False
    assert audit.pass_status == "not_evaluated_thresholds_disabled"
    assert audit.scientific_use_authorized is False
    assert audit.gate_a_replay_agreement_passed is False
    assert audit.evidence_binding_sha256 == harness.evidence_binding.binding_sha256
    assert audit.suffix_directional_max_relative_error < 1e-8
    assert audit.suffix_coordinate_max_relative_error < 1e-8
    assert audit.layer38_moe_directional_max_relative_error < 1e-8
    assert audit.layer38_moe_coordinate_max_relative_error < 1e-8
    assert len(audit.step_records) == 24
    assert all(record.step in audit.steps for record in audit.step_records)
    assert all(
        record.true_relative_defined
        == (record.analytic_derivative != 0.0)
        for record in audit.step_records
    )
    grouped = {}
    for record in audit.step_records:
        key = (
            record.operation,
            record.check_kind,
            record.sample_index,
            record.coordinate,
        )
        grouped.setdefault(key, []).append(record)
    assert all(sum(item.selected_best_step for item in group) == 1 for group in grouped.values())
    assert all(sum(item.selected_worst_step for item in group) == 1 for group in grouped.values())
    assert audit.worst_operation in {
        "suffix_l38_output_to_margin",
        "layer38_moe_input_to_local_scalar",
    }
    assert audit.worst_step in audit.steps
    assert audit.maximum_step_sensitivity_absolute >= 0.0
    serialized_audit = audit.to_mapping()
    assert len(serialized_audit["step_records"]) == len(audit.step_records)

    tampered_suffix = replace(
        suffix, l38_output=np.array(suffix.l38_output, copy=True) + 1e-6
    )
    with pytest.raises(GenuineSuffixVJPError, match="typed tape field hash changed"):
        validate_harness_binding(replace(harness, suffix_tape=tampered_suffix))
    with pytest.raises(GenuineSuffixVJPError, match="competitor equals candidate"):
        next(reverse_margin_batches(
            harness,
            candidate=5,
            competitors=(5,),
            competitor_batch_size=1,
        ))


def test_typed_binding_detects_scalar_tuple_and_expert_id_tampering() -> None:
    suffix, layer38 = _fixture()
    harness = _harness(suffix, layer38)
    bound_roles = {item.role for item in harness.evidence_binding.field_hashes}
    assert "suffix.attention.static.scale" in bound_roles
    assert "suffix.attention.static.active_cache_indices" in bound_roles
    assert "layer38_moe.experts[0].expert_id" in bound_roles

    changed_scale_static = replace(
        suffix.attention.static, scale=suffix.attention.static.scale * 1.0001
    )
    changed_scale = replace(
        suffix,
        attention=replace(suffix.attention, static=changed_scale_static),
    )
    with pytest.raises(GenuineSuffixVJPError, match="typed tape field hash changed"):
        validate_harness_binding(replace(harness, suffix_tape=changed_scale))

    changed_indices_static = replace(
        suffix.attention.static, active_cache_indices=(1, 0, 2)
    )
    changed_indices = replace(
        suffix,
        attention=replace(suffix.attention, static=changed_indices_static),
    )
    with pytest.raises(GenuineSuffixVJPError, match="typed tape field hash changed"):
        validate_harness_binding(replace(harness, suffix_tape=changed_indices))

    changed_expert = replace(layer38.experts[0], expert_id=17)
    changed_layer38 = replace(
        layer38, experts=(changed_expert, *layer38.experts[1:])
    )
    with pytest.raises(GenuineSuffixVJPError, match="typed tape field hash changed"):
        validate_harness_binding(replace(harness, layer38_moe_tape=changed_layer38))

    first_dependency = harness.evidence_binding.dependency_hashes[0]
    changed_dependencies = (
        replace(first_dependency, content_sha256="0" * 64),
        *harness.evidence_binding.dependency_hashes[1:],
    )
    with pytest.raises(GenuineSuffixVJPError, match="transitive dependency SHA-256 changed"):
        validate_harness_binding(
            replace(
                harness,
                evidence_binding=replace(
                    harness.evidence_binding,
                    dependency_hashes=changed_dependencies,
                ),
            )
        )


def test_results_are_harness_bound_and_cross_harness_audit_is_rejected() -> None:
    suffix, layer38 = _fixture()
    first = _harness(suffix, layer38, token_position=0)
    second = _harness(suffix, layer38, token_position=1)
    result = reverse_margin(first, candidate=5, competitor=7)
    assert result.harness_binding_sha256 == first.evidence_binding.binding_sha256
    assert result.harness_binding_sha256 != second.evidence_binding.binding_sha256
    with pytest.raises(GenuineSuffixVJPError, match="different harness binding"):
        audit_bound_margin_vjp(
            second,
            result,
            random_direction_count=1,
            sampled_coordinate_count=1,
            steps=(1.0e-4,),
        )


def test_cache_forward_gate_a_reuse_and_controlled_promotion_are_blocked() -> None:
    harness = _harness()
    assert isinstance(harness, ControlledSuffixVJPHarness)
    assert not isinstance(harness, GenuineSuffixVJPHarness)
    with pytest.raises(GenuineSuffixVJPError, match="cannot be reused"):
        validate_harness_binding(
            replace(harness, empirical_gate_a_reuse_authorized=True)
        )
    with pytest.raises(GenuineSuffixVJPError, match="promoted or relabelled"):
        validate_harness_binding(
            replace(harness, factory_kind="sealed_authenticated_factory")
        )
    forged = GenuineSuffixVJPHarness(
        suffix_tape=harness.suffix_tape,
        layer38_moe_tape=harness.layer38_moe_tape,
        evidence_binding=replace(
            harness.evidence_binding,
            factory_kind="sealed_authenticated_factory",
            model_reverified_after_extraction=True,
        ),
        validation_thresholds=harness.validation_thresholds,
    )
    with pytest.raises(GenuineSuffixVJPError, match="sealed authenticated factory"):
        validate_harness_binding(forged)


def test_fd_true_relative_is_undefined_for_zero_analytic_derivative() -> None:
    records = vjp_module._finite_difference_records(
        operation="controlled_zero",
        check_kind="random_direction",
        sample_index=0,
        coordinate=None,
        steps=(1.0e-4, 1.0e-5),
        numeric=(0.0, 1.0e-12),
        analytic=0.0,
    )
    assert all(record.true_relative_defined is False for record in records)
    assert all(record.true_relative_error is None for record in records)


def test_route_weight_audit_and_captured_x_down_are_separate() -> None:
    suffix, layer38 = _fixture()
    assert layer38.route_order_expert_ids == tuple(
        expert.expert_id for expert in layer38.experts
    )
    assert layer38.continuous_ranked_selected_expert_ids == (0, 1)
    assert layer38.authenticated_route_order_matches_continuous_rank is True
    assert suffix.l39_moe.route_order_expert_ids == (1, 0)
    assert suffix.l39_moe.continuous_ranked_selected_expert_ids == (0, 1)
    assert suffix.l39_moe.authenticated_route_order_matches_continuous_rank is False
    assert layer38.continuous_route_weight_sum == pytest.approx(1.0)
    assert layer38.authenticated_route_weight_sum == pytest.approx(1.0)
    assert layer38.route_weight_max_absolute_discrepancy is not None
    assert layer38.route_weight_l2_discrepancy is not None
    with pytest.raises(GenuineSuffixVJPError, match="exact B1 x_down is unavailable"):
        exact_b1_x_down(layer38)

    weights = MoEWeights(
        router=layer38.router_weight,
        selected_experts=tuple(
            ExpertWeights(
                expert_id=expert.expert_id,
                gate=expert.gate_weight,
                up=expert.up_weight,
                down=expert.down_weight,
            )
            for expert in layer38.experts
        ),
        shared_router=layer38.shared_router,
        shared_gate=layer38.shared_gate_weight,
        shared_up=layer38.shared_up_weight,
        shared_down=layer38.shared_down_weight,
    )
    captured = np.stack([expert.swiglu_output for expert in layer38.experts]) + 0.125
    with_capture = build_moe_tape(
        layer38.input_value,
        weights,
        layer=38,
        authenticated_route_weights=layer38.authenticated_route_weights,
        authenticated_x_down=captured,
        authenticated_x_down_source="authenticated_capture_ordinal:3666:l38_routed_swiglu",
    )
    assert np.array_equal(exact_b1_x_down(with_capture), captured)
    assert not np.array_equal(
        exact_b1_x_down(with_capture),
        np.stack([expert.swiglu_output for expert in with_capture.experts]),
    )
    assert with_capture.authenticated_x_down_max_absolute_discrepancy == pytest.approx(0.125)
    with pytest.raises(GenuineSuffixVJPError, match="do not sum to one"):
        build_moe_tape(
            layer38.input_value,
            weights,
            layer=38,
            authenticated_route_weights=np.array([0.2, 0.2]),
        )


def test_genuine_factory_rejects_non_authenticated_inputs() -> None:
    with pytest.raises(TypeError, match="AssembledRawCapture"):
        build_genuine_suffix_vjp_harness(
            object(),
            object(),
            model_binding=object(),
            expected_capture_manifest_sha256="e" * 64,
            token_position=0,
            requested_output_rows=(5, 7),
        )


def _torch_moe(torch, x, tape):
    def tensor(value):
        # Some authenticated fixture arrays are deliberately immutable.
        # Copy before handing them to PyTorch so no operation can observe the
        # undefined-write aliasing warned about by ``torch.as_tensor``.
        return torch.as_tensor(np.asarray(value).copy(), dtype=torch.float64)

    logits = tensor(tape.router_weight) @ x
    selected = torch.as_tensor(np.asarray(tape.selected_experts).copy(), dtype=torch.long)
    route_weights = torch.softmax(logits[selected], dim=0)
    expert_nodes = []
    aggregate = torch.zeros_like(x)
    for weight, expert in zip(route_weights, tape.experts):
        gate = tensor(expert.gate_weight) @ x
        up = tensor(expert.up_weight) @ x
        swiglu = torch.nn.functional.silu(gate) * up
        down = tensor(expert.down_weight) @ swiglu
        aggregate = aggregate + weight * down
        expert_nodes.append((gate, up, down))
    shared_scalar = torch.sigmoid(tensor(tape.shared_router) @ x)
    shared_gate = tensor(tape.shared_gate_weight) @ x
    shared_up = tensor(tape.shared_up_weight) @ x
    shared_swiglu = torch.nn.functional.silu(shared_gate) * shared_up
    shared_down = tensor(tape.shared_down_weight) @ shared_swiglu
    return aggregate + shared_scalar * shared_down, expert_nodes


def test_manual_vjp_matches_suffix_only_torch_float64_autograd() -> None:
    torch = pytest.importorskip("torch", reason="PyTorch is required for independent autograd validation")
    suffix, layer38 = _fixture()
    manual = reverse_margin(_harness(suffix, layer38), candidate=5, competitor=7)

    def tensor(value):
        return torch.as_tensor(np.asarray(value).copy(), dtype=torch.float64)

    x = tensor(suffix.l38_output).clone().requires_grad_(True)
    eps = suffix.static.rms_epsilon

    def rms(value, gain):
        return value / torch.sqrt(torch.mean(value * value, dim=-1, keepdim=True) + eps) * tensor(gain)

    attn_input = rms(x, suffix.static.l39_attention_norm_weight)
    at = suffix.attention
    joint = tensor(at.weights.joint_q_gate) @ attn_input
    per_head = joint.reshape(at.static.query_heads, 2, at.static.head_width)
    q_raw, q_gate = per_head[:, 0, :], per_head[:, 1, :]
    q_pre = rms(q_raw, at.weights.query_norm)
    k_flat = tensor(at.weights.key) @ attn_input
    k_pre = rms(k_flat.reshape(at.static.kv_heads, at.static.head_width), at.weights.key_norm)
    value_current = (tensor(at.weights.value) @ attn_input).reshape(
        at.static.kv_heads, at.static.head_width
    )
    pairs = np.asarray(at.static.rope_pair_indices)

    def rope(value):
        result = value.clone()
        cosine = tensor(at.static.rope_cosine)
        sine = tensor(at.static.rope_sine)
        left, right = value[:, pairs[:, 0]], value[:, pairs[:, 1]]
        result[:, pairs[:, 0]] = left * cosine - right * sine
        result[:, pairs[:, 1]] = left * sine + right * cosine
        return result

    q_post, k_post = rope(q_pre), rope(k_pre)
    active = torch.as_tensor(at.static.active_cache_indices, dtype=torch.long)
    base_k = tensor(at.static.captured_key_cache_after)[:, active, :]
    base_v = tensor(at.static.captured_value_cache_after)[:, active, :]
    row = torch.zeros(base_k.shape[1], dtype=torch.float64)
    row[at.active_write_index] = 1.0
    key_cache = base_k * (1.0 - row[None, :, None]) + k_post[:, None, :] * row[None, :, None]
    value_cache = base_v * (1.0 - row[None, :, None]) + value_current[:, None, :] * row[None, :, None]
    group = at.static.query_heads // at.static.kv_heads
    probabilities, pregate = [], []
    raw_mask = tensor(at.static.additive_mask)
    mask = raw_mask[active] if raw_mask.ndim == 1 else raw_mask[:, active]
    for head in range(at.static.query_heads):
        kv = head // group
        logits = key_cache[kv] @ q_post[head] * at.static.scale
        head_mask = mask if mask.ndim == 1 else mask[head]
        probability = torch.softmax(logits + head_mask, dim=0)
        probabilities.append(probability)
        pregate.append(probability @ value_cache[kv])
    pregate_node = torch.stack(pregate)
    gated = pregate_node * torch.sigmoid(q_gate)
    attention_output = tensor(at.weights.output) @ gated.reshape(-1)
    residual = x + attention_output
    moe_input = rms(residual, suffix.static.l39_post_attention_norm_weight)
    moe_output, l39_experts = _torch_moe(torch, moe_input, suffix.l39_moe)
    final_hidden = residual + moe_output
    final_normalized = rms(final_hidden, suffix.static.final_norm_weight)
    logits = tensor(suffix.static.output_weight_rows) @ final_normalized
    margin = logits[0] - logits[1]
    nodes = (
        x,
        moe_input,
        k_post,
        value_current,
        *(item[2] for item in l39_experts),
        *(item[0] for item in l39_experts),
        *(item[1] for item in l39_experts),
    )
    gradients = torch.autograd.grad(margin, nodes, retain_graph=True)
    assert np.allclose(gradients[0].detach().numpy(), manual.q_layer38_layer_output, rtol=2e-10, atol=2e-11)
    assert np.allclose(gradients[1].detach().numpy(), manual.q_layer39_moe_input, rtol=2e-10, atol=2e-11)
    assert np.allclose(gradients[2].detach().numpy(), manual.attention.q_key_current_unrounded, rtol=2e-10, atol=2e-11)
    assert np.allclose(gradients[3].detach().numpy(), manual.attention.q_value_current_unrounded, rtol=2e-10, atol=2e-11)
    offset = 4
    for index, local in enumerate(manual.layer39_moe.expert_local):
        assert np.allclose(gradients[offset + index].detach().numpy(), local.q_down_output, rtol=2e-10, atol=2e-11)
        assert np.allclose(gradients[offset + 2 + index].detach().numpy(), local.q_gate_output, rtol=2e-10, atol=2e-11)
        assert np.allclose(gradients[offset + 4 + index].detach().numpy(), local.q_up_output, rtol=2e-10, atol=2e-11)

    x38 = tensor(layer38.input_value).clone().requires_grad_(True)
    local_output, local_nodes = _torch_moe(torch, x38, layer38)
    scalar = local_output @ tensor(manual.q_layer38_moe_output)
    local_gradients = torch.autograd.grad(
        scalar,
        (x38, *(item[2] for item in local_nodes), *(item[0] for item in local_nodes), *(item[1] for item in local_nodes)),
    )
    assert np.allclose(local_gradients[0].detach().numpy(), manual.q_layer38_moe_input, rtol=2e-10, atol=2e-11)
    for index, local in enumerate(manual.layer38_moe.expert_local):
        assert np.allclose(local_gradients[1 + index].detach().numpy(), local.q_down_output, rtol=2e-10, atol=2e-11)
        assert np.allclose(local_gradients[3 + index].detach().numpy(), local.q_gate_output, rtol=2e-10, atol=2e-11)
        assert np.allclose(local_gradients[5 + index].detach().numpy(), local.q_up_output, rtol=2e-10, atol=2e-11)

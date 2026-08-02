"""Controlled analytical-VJP tests; no genuine trace evidence is claimed."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.rankbounds_k2_signed_directional_v1.src.finite_difference_audit import (
    DEFAULT_STEPS,
    audit_vjp,
    central_difference_step_sweep,
    directional_derivative_step_sweep,
    summarize_operation_audits,
)
from experiments.rankbounds_k2_signed_directional_v1.src.reverse_vjp import (
    BoundaryRole,
    CONTROLLED_GRADE_B,
    UnsupportedExactVJPOperation,
    build_vjp_inventory,
    candidate_margin_hidden_vjp,
    candidate_margin_vjp,
    expert_local_vjp,
    linear_forward,
    linear_vjp,
    require_exact_vjp,
    residual_add_vjp,
    rmsnorm_forward,
    rmsnorm_vjp,
    routed_aggregation_forward,
    routed_aggregation_vjp,
    silu_vjp,
    softmax_forward,
    softmax_vjp,
    swiglu_forward,
    swiglu_vjp,
    unsupported_gdn_attention_vjp,
)
from experiments.rankbounds_k2_signed_directional_v1.src.swiglu_remainder import (
    silu_value,
)


def assert_accurate(summary, *, absolute: float = 2e-7, relative: float = 2e-6) -> None:
    assert summary.evidence_grade == CONTROLLED_GRADE_B
    assert summary.best_central_absolute_l2_error < absolute
    assert summary.best_central_relative_l2_error < relative
    assert summary.max_best_directional_absolute_error < absolute
    assert summary.max_best_directional_relative_error < relative


def test_candidate_margin_and_direct_final_head_identity() -> None:
    logits = np.array([0.5, -1.0, 3.0, 2.25, -0.3])
    result = candidate_margin_vjp(logits, 2, 3)
    assert result.margin == 0.75
    assert np.array_equal(result.logits_adjoint, np.array([0.0, 0.0, 1.0, -1.0, 0.0]))

    weight = np.array(
        [
            [0.1, -0.2, 0.4],
            [0.5, 0.3, -0.7],
            [1.0, -0.4, 0.2],
            [-0.8, 0.6, 0.9],
            [0.0, 0.2, -0.1],
        ]
    )
    hidden = np.array([0.7, -1.1, 0.2])
    analytic = candidate_margin_hidden_vjp(weight, 2, 3)
    assert np.array_equal(analytic, weight[2] - weight[3])
    summary = audit_vjp(
        "candidate_margin",
        lambda value: np.asarray((weight @ value)[2] - (weight @ value)[3]),
        hidden,
        np.asarray(1.0),
        analytic,
        direction_count=6,
    )
    assert_accurate(summary, absolute=2e-11, relative=2e-10)


def test_residual_add_and_linear_vjps_match_finite_differences() -> None:
    left = np.array([0.2, -0.5, 1.7])
    right = np.array([-1.0, 0.3, 0.8])
    cotangent = np.array([0.4, -0.9, 1.2])
    left_adj, right_adj = residual_add_vjp(left, right, cotangent)
    packed = np.concatenate([left, right])
    residual_summary = audit_vjp(
        "residual_add",
        lambda value: value[:3] + value[3:],
        packed,
        cotangent,
        np.concatenate([left_adj, right_adj]),
        direction_count=5,
    )
    assert_accurate(residual_summary, absolute=2e-11, relative=2e-10)

    x = np.array([0.3, -0.7, 1.1])
    weight = np.array([[0.2, -0.1, 0.6], [-0.8, 0.5, 0.4]])
    bias = np.array([0.1, -0.2])
    output_cotangent = np.array([0.7, -1.3])
    local = linear_vjp(x, weight, output_cotangent, has_bias=True)
    packed_linear = np.concatenate([x, weight.ravel(), bias])

    def linear_packed(value: np.ndarray) -> np.ndarray:
        input_value = value[:3]
        matrix = value[3:9].reshape(2, 3)
        offset = value[9:]
        return linear_forward(input_value, matrix, offset)

    analytic = np.concatenate(
        [local.input_adjoint, local.weight_adjoint.ravel(), local.bias_adjoint]
    )
    linear_summary = audit_vjp(
        "linear",
        linear_packed,
        packed_linear,
        output_cotangent,
        analytic,
        direction_count=6,
    )
    assert_accurate(linear_summary, absolute=2e-10, relative=2e-9)


def test_rmsnorm_input_and_weight_vjp_match_step_sweep() -> None:
    x = np.array([-1.2, 0.4, 2.0, -0.7, 0.3])
    weight = np.array([0.9, 1.1, -0.8, 0.6, 1.3])
    cotangent = np.array([0.2, -0.5, 0.7, 1.0, -0.3])
    epsilon = 1e-6
    local = rmsnorm_vjp(x, weight, cotangent, epsilon=epsilon)
    packed = np.concatenate([x, weight])

    def forward(value: np.ndarray) -> np.ndarray:
        return rmsnorm_forward(value[:5], value[5:], epsilon=epsilon)

    summary = audit_vjp(
        "rmsnorm",
        forward,
        packed,
        cotangent,
        np.concatenate([local.input_adjoint, local.weight_adjoint]),
        direction_count=8,
    )
    assert_accurate(summary, absolute=3e-8, relative=2e-7)


def test_silu_and_swiglu_product_vjps_match_step_sweeps() -> None:
    gate = np.array([-2.3, -0.4, 0.0, 0.8, 2.1])
    up = np.array([0.7, -1.2, 0.5, 2.0, -0.9])
    cotangent = np.array([0.3, -0.6, 1.1, 0.4, -0.2])
    silu_summary = audit_vjp(
        "silu",
        silu_value,
        gate,
        cotangent,
        silu_vjp(gate, cotangent),
        direction_count=7,
    )
    assert_accurate(silu_summary, absolute=3e-8, relative=2e-7)

    local = swiglu_vjp(gate, up, cotangent)
    packed = np.concatenate([gate, up])
    swiglu_summary = audit_vjp(
        "swiglu",
        lambda value: swiglu_forward(value[:5], value[5:]),
        packed,
        cotangent,
        np.concatenate([local.gate_adjoint, local.up_adjoint]),
        direction_count=7,
    )
    assert_accurate(swiglu_summary, absolute=8e-8, relative=5e-7)


def test_softmax_vjp_is_stable_and_matches_directional_checks() -> None:
    logits = np.array([-30.0, -1.0, 0.3, 2.2, 17.0])
    cotangent = np.array([0.2, -0.5, 0.8, 1.1, -0.4])
    probabilities = softmax_forward(logits)
    assert np.isclose(np.sum(probabilities), 1.0, rtol=0.0, atol=3e-16)
    analytic = softmax_vjp(logits, cotangent)
    assert abs(float(np.sum(analytic))) < 2e-16
    summary = audit_vjp(
        "softmax",
        softmax_forward,
        logits,
        cotangent,
        analytic,
        direction_count=8,
    )
    # Extremely small softmax coordinates make relative coordinate errors a
    # poor metric, but the scalar directional and absolute errors stay tight.
    assert summary.best_central_absolute_l2_error < 2e-10
    assert summary.max_best_directional_absolute_error < 2e-10


def test_routed_aggregation_exposes_expert_and_weight_adjoints() -> None:
    outputs = np.array(
        [[0.2, -1.0, 0.7], [1.3, 0.4, -0.2], [-0.5, 0.8, 1.1]]
    )
    weights = np.array([0.2, 0.5, 0.3])
    cotangent = np.array([0.7, -0.6, 0.9])
    local = routed_aggregation_vjp(outputs, weights, cotangent)
    assert np.allclose(local.expert_output_adjoints, weights[:, None] * cotangent)
    assert np.allclose(local.routing_weight_adjoint, outputs @ cotangent)
    packed = np.concatenate([outputs.ravel(), weights])

    def forward(value: np.ndarray) -> np.ndarray:
        return routed_aggregation_forward(value[:9].reshape(3, 3), value[9:])

    analytic = np.concatenate(
        [local.expert_output_adjoints.ravel(), local.routing_weight_adjoint]
    )
    summary = audit_vjp(
        "routed_aggregation",
        forward,
        packed,
        cotangent,
        analytic,
        direction_count=6,
    )
    assert_accurate(summary, absolute=2e-10, relative=2e-9)


def test_expert_local_gate_up_down_and_route_adjoints_end_to_end() -> None:
    x = np.array([0.5, -1.1, 0.7])
    gate_weight = np.array([[0.2, -0.8, 0.4], [1.0, 0.3, -0.5]])
    up_weight = np.array([[-0.4, 0.7, 0.1], [0.6, -0.2, 0.9]])
    down_weight = np.array([[0.8, -0.3], [-0.2, 1.1], [0.5, 0.4]])
    route = 0.63
    cotangent = np.array([0.7, -0.4, 1.2])
    local = expert_local_vjp(
        x, gate_weight, up_weight, down_weight, route, cotangent
    )
    assert np.allclose(local.down_output_adjoint, route * cotangent)
    assert np.allclose(local.swiglu_adjoint, down_weight.T @ local.down_output_adjoint)
    assert np.allclose(
        local.input_adjoint,
        gate_weight.T @ local.gate_output_adjoint
        + up_weight.T @ local.up_output_adjoint,
    )
    assert np.isclose(local.routing_weight_adjoint, cotangent @ local.down_output)

    packed = np.concatenate(
        [
            x,
            gate_weight.ravel(),
            up_weight.ravel(),
            down_weight.ravel(),
            np.array([route]),
        ]
    )

    def forward(value: np.ndarray) -> np.ndarray:
        input_value = value[:3]
        gate = value[3:9].reshape(2, 3)
        up = value[9:15].reshape(2, 3)
        down = value[15:21].reshape(3, 2)
        routing_weight = float(value[21])
        gate_output = gate @ input_value
        up_output = up @ input_value
        return routing_weight * (down @ swiglu_forward(gate_output, up_output))

    analytic = np.concatenate(
        [
            local.input_adjoint,
            local.gate_weight_adjoint.ravel(),
            local.up_weight_adjoint.ravel(),
            local.down_weight_adjoint.ravel(),
            np.array([local.routing_weight_adjoint]),
        ]
    )
    summary = audit_vjp(
        "expert_local_moe",
        forward,
        packed,
        cotangent,
        analytic,
        direction_count=10,
    )
    assert_accurate(summary, absolute=2e-7, relative=1e-6)


def test_inventory_attaches_layer38_39_roles_and_blocks_gdn_attention() -> None:
    roles = (
        BoundaryRole(38, "moe_output", "routed_aggregation"),
        BoundaryRole(39, "moe_input", "rmsnorm"),
        BoundaryRole(39, "observed_gdn_state_edge", "gdn_attention"),
    )
    inventory = build_vjp_inventory(roles)
    by_operation = {entry.operation: entry for entry in inventory}
    assert by_operation["routed_aggregation"].boundary_roles == (roles[0],)
    assert by_operation["rmsnorm"].boundary_roles == (roles[1],)
    assert by_operation["gdn_attention"].boundary_roles == (roles[2],)
    assert by_operation["gdn_attention"].exact_rule_available is False
    assert by_operation["gdn_attention"].blocked_reason is not None
    assert require_exact_vjp("RMSNorm") == "rmsnorm"
    with pytest.raises(UnsupportedExactVJPOperation, match="nominal Jacobian"):
        require_exact_vjp("attention")
    with pytest.raises(UnsupportedExactVJPOperation, match="refusing"):
        unsupported_gdn_attention_vjp(
            "gdn", observed_operation_name="blk.38.gdn_recurrent_fused"
        )
    with pytest.raises(ValueError, match="layers"):
        build_vjp_inventory((BoundaryRole(37, "moe_output", "linear"),))


def test_step_sweeps_report_absolute_relative_and_worst_operation() -> None:
    point = np.array([0.2, -0.7, 1.1])
    cotangent = np.array([0.4, -0.3, 0.8])
    analytic = 2.0 * point * cotangent
    central = central_difference_step_sweep(
        "square", lambda value: value * value, point, cotangent, analytic
    )
    directional = directional_derivative_step_sweep(
        "square",
        lambda value: value * value,
        point,
        cotangent,
        analytic,
        direction_count=4,
    )
    assert tuple(record.step for record in central) == DEFAULT_STEPS
    assert len(directional) == 4 * len(DEFAULT_STEPS)
    assert all(record.absolute_l2_error >= 0.0 for record in central)
    assert all(record.relative_error >= 0.0 for record in directional)

    correct = audit_vjp(
        "square", lambda value: value * value, point, cotangent, analytic
    )
    deliberately_wrong = audit_vjp(
        "wrong_square",
        lambda value: value * value,
        point,
        cotangent,
        analytic + 0.25,
    )
    aggregate = summarize_operation_audits((correct, deliberately_wrong))
    assert aggregate.worst_operation == "wrong_square"
    assert aggregate.operation_count == 2
    assert aggregate.worst_relative_error > 0.1


def test_vjp_and_audit_inputs_fail_closed() -> None:
    with pytest.raises(ValueError, match="broadcasting"):
        residual_add_vjp(np.ones(2), np.ones((1, 2)), np.ones(2))
    with pytest.raises(ValueError, match="epsilon"):
        rmsnorm_vjp(np.ones(3), np.ones(3), np.ones(3), epsilon=0.0)
    with pytest.raises(ValueError, match="finite"):
        softmax_vjp(np.array([0.0, np.nan]), np.ones(2))
    with pytest.raises(ValueError, match="down weight"):
        expert_local_vjp(
            np.ones(3), np.ones((2, 3)), np.ones((2, 3)), np.ones((2, 2)), 0.5, np.ones(3)
        )
    with pytest.raises(ValueError, match="strictly positive"):
        central_difference_step_sweep(
            "bad_step", lambda value: value, np.ones(2), np.ones(2), np.ones(2), steps=(0.0,)
        )
    with pytest.raises(ValueError, match="finite"):
        central_difference_step_sweep(
            "bad_forward",
            lambda value: np.full_like(value, np.nan),
            np.ones(2),
            np.ones(2),
            np.ones(2),
            steps=(1e-3,),
        )

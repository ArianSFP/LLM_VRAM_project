from __future__ import annotations

import itertools

import numpy as np
import pytest

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.adjoint_bases import (
    adjoint_residual_radius,
    certificate_greedy_basis,
    folded_expert_basis,
    orthonormal_pca,
    project_adjoint,
    signed_basis_identity,
)
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.adjoint_landmarks import assign_landmark, farthest_first, signed_landmark_interval
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.attention_bounds import (
    attention_value_box,
    require_captured_attention_graph,
    softmax_box_interval,
)
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.backward_affine import UnsupportedRigorousOperation, execute_fail_closed
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.exact_activation_oracle import exact_activation_sum, local_signed_effect
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.hybrid_uncertainty import HybridUncertainty, from_box
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.rmsnorm_bounds import exact_rmsnorm, rmsnorm_ball_bound, rmsnorm_box_interval
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.router_bounds import certify_topk, linear_router_intervals
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.state_continuity import periodic_replay_accounting
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.suffix_certificate import decide_capability
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.vocabulary_survivors import assert_conservative, complete_survivor_scan


def test_dynamic_adjoint_identity_and_radius() -> None:
    rng = np.random.default_rng(20260730)
    samples = rng.normal(size=(8, 5))
    basis = orthonormal_pca(samples, 3)
    q = rng.normal(size=5)
    residual = rng.normal(size=(5, 4))
    x = rng.normal(size=4)
    exact, centre, remainder = signed_basis_identity(q, residual, x, basis)
    assert exact == pytest.approx(centre + remainder, abs=2e-13)
    projection = project_adjoint(q, basis)
    radius = adjoint_residual_radius(projection.residual, residual, x)
    assert abs(remainder) <= radius
    assert np.allclose(folded_expert_basis(residual, basis), residual.T @ basis)


def test_normalized_pca_and_certificate_greedy_are_deterministic() -> None:
    samples = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 0.0]])
    normalized = orthonormal_pca(samples, 2, normalize_samples=True)
    assert np.allclose(normalized.T @ normalized, np.eye(2), atol=1e-12)
    operators = [np.diag([3.0, 1.0, 1.0])]
    first, selected_first, scores_first = certificate_greedy_basis(samples, operators, 2)
    second, selected_second, scores_second = certificate_greedy_basis(samples, operators, 2)
    assert selected_first == selected_second
    assert scores_first == pytest.approx(scores_second)
    assert np.allclose(first, second)
    assert np.allclose(first.T @ first, np.eye(first.shape[1]), atol=1e-12)


def test_wrong_landmark_is_loose_but_sound() -> None:
    landmarks, selected = farthest_first(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0]]), 2)
    assert selected[0] == 2
    q = np.array([0.9, 0.1])
    decomposition = assign_landmark(q, landmarks)
    assert np.allclose(decomposition.landmark + decomposition.residual, q)
    residual = np.array([[2.0, -1.0], [0.5, 3.0]])
    x = np.array([0.3, -0.8])
    wrong = landmarks[0]
    centre, radius, exact = signed_landmark_interval(q, residual, x, wrong)
    assert centre - radius <= exact <= centre + radius


def test_hybrid_linear_directional_and_fail_closed() -> None:
    uncertainty = HybridUncertainty(
        np.array([1.0, -2.0]), np.array([[0.2, 0.1], [-0.3, 0.4]]), 0.05
    )
    matrix = np.array([[2.0, -1.0], [0.5, 0.25]])
    transformed = uncertainty.linear(matrix)
    q = np.array([0.7, -1.2])
    centre, low, high = transformed.directional_interval(q)
    for signs in itertools.product((-1.0, 1.0), repeat=2):
        point = uncertainty.centre + np.asarray(signs) @ uncertainty.generators
        value = float(q @ (matrix @ point))
        assert low <= value <= high
    with pytest.raises(UnsupportedRigorousOperation):
        execute_fail_closed(uncertainty, [("linear", lambda item: item.linear(np.eye(2))), ("gdn", None)])


def test_rmsnorm_box_and_ball_contain_samples() -> None:
    low = np.array([-1.0, 0.2, -0.4])
    high = np.array([0.5, 1.0, 0.7])
    gamma = np.array([1.2, -0.8, 0.5])
    out_low, out_high, denominator = rmsnorm_box_interval(low, high, gamma, 1e-5)
    assert denominator.lower > 0.0
    rng = np.random.default_rng(7)
    for _ in range(500):
        point = rng.uniform(low, high)
        exact = exact_rmsnorm(point, gamma, 1e-5)
        assert np.all(exact >= out_low)
        assert np.all(exact <= out_high)
    uncertainty = from_box(np.array([0.9, -0.1]), np.array([1.1, 0.1]))
    result = rmsnorm_ball_bound(uncertainty, np.array([1.0, 0.5]), 1e-5)
    assert result.tail_l2 > 0.0
    centre, lower, upper = result.directional_interval(np.array([1.0, -1.0]))
    assert lower <= centre <= upper


def test_softmax_and_attention_boxes_contain_samples() -> None:
    low = np.array([-2.0, -0.2, 1.0])
    high = np.array([0.5, 0.7, 2.0])
    p_low, p_high = softmax_box_interval(low, high)
    rng = np.random.default_rng(11)
    for _ in range(300):
        logits = rng.uniform(low, high)
        shifted = logits - np.max(logits)
        probability = np.exp(shifted) / np.sum(np.exp(shifted))
        assert np.all(probability >= p_low)
        assert np.all(probability <= p_high)
    value_low = np.array([[-1.0, 0.0], [0.1, -2.0], [2.0, 0.5]])
    value_high = value_low + 0.5
    output_low, output_high = attention_value_box(p_low, p_high, value_low, value_high)
    assert np.all(output_low <= output_high)
    with pytest.raises(UnsupportedRigorousOperation):
        require_captured_attention_graph(
            internal_qkv_captured=False, operation_graph_authenticated=False, gdn=True
        )


def test_router_strict_topk_and_linear_interval() -> None:
    lower = np.array([3.0, 2.0, -1.0, 0.0])
    upper = np.array([3.1, 2.1, 1.0, 1.9])
    assert certify_topk(lower, upper, np.array([0, 1])).certified
    upper[3] = 2.0
    assert not certify_topk(lower, upper, np.array([0, 1])).certified
    weight = np.array([[1.0, -2.0], [-1.0, 0.5]])
    input_low = np.array([-1.0, 2.0])
    input_high = np.array([0.5, 3.0])
    out_low, out_high = linear_router_intervals(weight, input_low, input_high)
    for point in itertools.product(*zip(input_low, input_high)):
        value = weight @ np.asarray(point)
        assert np.all(value >= out_low)
        assert np.all(value <= out_high)


def test_complete_vocabulary_survivors_and_conservative_check() -> None:
    centre = np.array([0.0, 2.0, 0.5, -1.0, 3.0])
    radius = np.array([0.0, 0.5, 0.6, 0.0, 1.0])
    result = complete_survivor_scan(0, centre, radius, chunk_rows=2)
    assert result.complete_vocabulary
    assert result.chunks == 3
    assert result.survivors.tolist() == [2, 3]
    assert_conservative(result.survivors, [1, 2, 3])
    with pytest.raises(AssertionError):
        assert_conservative(result.survivors, [3])


def test_exact_activation_and_replay_arithmetic() -> None:
    q = np.array([1.0, -2.0])
    residual = np.array([[2.0, 0.0], [1.0, 3.0]])
    x = np.array([0.5, -1.0])
    effect = local_signed_effect(q, residual, x)
    assert exact_activation_sum([(q, residual, x), (q, residual, x)]) == pytest.approx(2 * effect)
    replay = periodic_replay_accounting(4.0, 20.0, 5)
    assert replay.average_bytes_per_token == 8.0


def test_suffix_capability_is_fail_closed() -> None:
    trace = {"captured_operator_layers": [39]}
    assert decide_capability(trace, 1, "down_only").available
    decision = decide_capability(trace, 2, "down_only")
    assert not decision.available
    assert "blocked" in decision.status

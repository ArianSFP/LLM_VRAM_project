from __future__ import annotations

import numpy as np
import pytest

from basis_methods import (
    CertificateDeficitSample,
    DirectionCandidate,
    activation_pca,
    audit_basis_sample_support,
    certificate_greedy_dictionary,
    deterministic_random_control,
    dual_pca,
    primal_dual_pca,
    residual_svd_shared,
    streaming_residual_covariance,
    streaming_sample_covariance,
)


def test_streaming_sample_covariance_matches_declared_order_direct_sum() -> None:
    chunks = (
        np.array([[1.0, 2.0, -1.0], [0.5, -3.0, 4.0]]),
        np.array([[2.0, 0.0, 1.0]]),
    )
    covariance, count, updates = streaming_sample_covariance(
        chunks, width=3
    )
    expected = sum((chunk.T @ chunk for chunk in chunks), np.zeros((3, 3)))
    np.testing.assert_allclose(covariance, expected, rtol=0.0, atol=1e-14)
    assert count == 3
    assert updates == 2


def test_streaming_residual_covariance_never_concatenates_experts() -> None:
    residuals = (
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        np.array([[5.0, -1.0]]),
    )
    covariance, experts, rows = streaming_residual_covariance(
        iter(residuals), input_width=2
    )
    expected = residuals[0].T @ residuals[0] + residuals[1].T @ residuals[1]
    np.testing.assert_allclose(covariance, expected, rtol=0.0, atol=1e-14)
    assert experts == 2
    assert rows == 3


def test_activation_pca_refuses_unsupported_completion() -> None:
    # All samples lie on one direction, so rank three cannot be called learned.
    samples = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    result = activation_pca(samples, 3)
    assert result.learned_rank == 1
    assert result.numerical_rank == 1
    assert not result.available_at_requested_rank
    assert result.unsupported_completion_count == 2
    assert result.basis.shape == (3, 1)


def test_residual_svd_shared_matches_direct_right_singular_direction() -> None:
    r1 = np.diag([4.0, 2.0, 1.0])
    r2 = np.diag([3.0, 1.0, 0.5])
    result = residual_svd_shared((r1, r2), 2, input_width=3)
    assert result.available_at_requested_rank
    np.testing.assert_allclose(
        np.abs(result.basis),
        np.eye(3)[:, :2],
        rtol=0.0,
        atol=1e-14,
    )
    assert result.parameters["support_kind"] == "weight_derived"


def test_dual_pca_supports_raw_and_normalized_contracts() -> None:
    duals = np.array([[10.0, 0.0], [0.0, 2.0], [0.0, 1.0]])
    raw = dual_pca(duals, 1, normalized=False)
    normalized = dual_pca(duals, 1, normalized=True)
    assert raw.method == "dual_pca_raw"
    assert normalized.method == "dual_pca_normalized"
    assert abs(raw.basis[0, 0]) == pytest.approx(1.0)
    assert abs(normalized.basis[1, 0]) == pytest.approx(1.0)


def test_primal_dual_alpha_one_reproduces_normalized_activation_pca() -> None:
    activations = np.array(
        [[8.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 1.0, 0.0]]
    )
    duals = np.array(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 3.0], [0.0, 1.0, 0.0]]
    )
    endpoint = primal_dual_pca(
        activations, duals, 2, alpha=1.0, width=3
    )
    expected = activation_pca(activations, 2, normalize=True)
    np.testing.assert_allclose(
        endpoint.basis,
        expected.basis,
        rtol=0.0,
        atol=1e-14,
    )


def test_random_control_is_repeatable_and_orthonormal() -> None:
    first = deterministic_random_control(9, 4, seed=20260730)
    second = deterministic_random_control(9, 4, seed=20260730)
    np.testing.assert_array_equal(first.basis, second.basis)
    np.testing.assert_allclose(
        first.basis.T @ first.basis,
        np.eye(4),
        rtol=0.0,
        atol=2e-15,
    )
    assert first.basis_hash == second.basis_hash


def test_certificate_greedy_has_prescribed_deterministic_tie_break() -> None:
    samples = (
        CertificateDeficitSample(
            activation=np.array([1.0, 0.0]),
            dual=np.array([1.0, 0.0]),
            shadow_margin=0.0,
        ),
        CertificateDeficitSample(
            activation=np.array([0.0, 1.0]),
            dual=np.array([0.0, 1.0]),
            shadow_margin=0.0,
        ),
    )
    # Both directions reduce the robust objective equally. Source "a" wins.
    candidates = (
        DirectionCandidate("z", 0, np.array([1.0, 0.0]), encoded_bytes=4),
        DirectionCandidate("a", 7, np.array([0.0, 1.0]), encoded_bytes=4),
    )
    first = certificate_greedy_dictionary(
        samples,
        candidates,
        2,
        lambda_p90=0.0,
        lambda_worst=0.0,
    )
    second = certificate_greedy_dictionary(
        samples,
        candidates,
        2,
        lambda_p90=0.0,
        lambda_worst=0.0,
    )
    assert first.directions[0].source == "a"
    assert first.directions == second.directions
    np.testing.assert_array_equal(
        first.basis_result.basis, second.basis_result.basis
    )
    assert first.final_objective == pytest.approx(0.0)


def test_sample_support_audit_labels_weight_and_activation_support() -> None:
    result = activation_pca(np.eye(4), 3, normalize=True)
    audit = audit_basis_sample_support(
        result,
        sequence_ids=["train_b", "train_a", "train_a"],
        token_positions=8,
        expert_occurrences=64,
        competitor_pairs=16,
        support_kind="activation_derived",
    )
    assert audit.independent_sequences == 2
    assert audit.token_positions == 8
    assert audit.learned_rank == 3
    assert audit.unsupported_completion_directions == 0
    assert audit.orthogonality_defect < 1e-14
    assert audit.basis_hash == result.basis_hash


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan")])
def test_primal_dual_rejects_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError):
        primal_dual_pca(
            np.eye(2), np.eye(2), 1, alpha=alpha, width=2
        )

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from expert_side_factor import (  # noqa: E402
    DeploymentInputError,
    audit_exact_folded_scores,
    audit_exact_residual_scores,
    build_expert_side_factor,
    candidate_pair_centres,
    deployed_score_centres,
    factor_folded_operators,
    folded_family,
    folded_operator,
    guard_deployment_inputs,
    is_forbidden_deployment_input,
    runtime_factor_query,
)


def fixture(seed: int = 20260730):
    rng = np.random.default_rng(seed)
    vocabulary, hidden, width, experts, rank = 19, 7, 5, 3, 4
    g = rng.normal(size=(vocabulary, hidden))
    down = tuple(rng.normal(size=(hidden, width)) for _ in range(experts))
    raw = rng.normal(size=(vocabulary, rank))
    basis, _ = np.linalg.qr(raw, mode="reduced")
    weights = np.asarray([0.2, -0.35, 0.55], dtype=np.float64)
    activations = rng.normal(size=(experts, width))
    base_hidden = rng.normal(size=hidden)
    return g, down, basis, weights, activations, base_hidden


def test_true_fold_is_G_times_R_for_every_expert() -> None:
    g, down, *_ = fixture()
    family = folded_family(g, down)
    assert len(family) == len(down)
    for operator, residual in zip(family, down, strict=True):
        np.testing.assert_allclose(operator, g @ residual, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(folded_operator(g, residual), operator, rtol=0.0, atol=0.0)


def test_explicit_T_equals_HC_plus_E() -> None:
    g, down, basis, *_ = fixture()
    operators = folded_family(g, down)
    factor = factor_folded_operators(operators, basis)
    assert factor.rank == basis.shape[1]
    assert factor.orthogonality_defect < 1e-12
    for operator, core, residual in zip(
        operators, factor.cores, factor.residuals, strict=True
    ):
        np.testing.assert_allclose(
            basis @ core + residual, operator, rtol=2e-15, atol=2e-15
        )


def test_runtime_query_is_sum_w_C_x() -> None:
    g, down, basis, weights, activations, _ = fixture()
    factor = build_expert_side_factor(g, down, basis)
    expected = sum(
        (
            weights[index] * (factor.cores[index] @ activations[index])
            for index in range(weights.size)
        ),
        start=np.zeros(factor.rank),
    )
    actual = runtime_factor_query(factor.cores, weights, activations)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-15)


def test_deployed_centre_plus_explicit_residual_reproduces_exact_scores() -> None:
    g, down, basis, weights, activations, base_hidden = fixture()
    factor = build_expert_side_factor(g, down, basis)
    centre, query = deployed_score_centres(
        g, base_hidden, factor, weights, activations
    )
    assert query.shape == (basis.shape[1],)
    exact_residual = audit_exact_residual_scores(
        factor.residuals, weights, activations
    )
    exact = audit_exact_folded_scores(
        g, base_hidden, down, weights, activations
    )
    np.testing.assert_allclose(centre + exact_residual, exact, rtol=3e-15, atol=4e-15)


def test_pair_centres_have_candidate_minus_competitor_sign() -> None:
    scores = np.asarray([2.0, -1.0, 4.0, 3.0])
    np.testing.assert_array_equal(
        candidate_pair_centres(scores, 2), np.asarray([2.0, 5.0, 0.0, 1.0])
    )


@pytest.mark.parametrize(
    "name",
    [
        "full_hidden",
        "direct_full_hidden",
        "correction_hidden",
        "exact correction hidden",
        "exact_aggregate_correction",
        "exact_runtime_correction_vector",
        "exact_final_residual_correction",
        "target_logits",
        "target_token_id",
    ],
)
def test_deployment_guard_rejects_unavailable_inputs(name: str) -> None:
    assert is_forbidden_deployment_input(name)
    with pytest.raises(DeploymentInputError, match="rejected"):
        guard_deployment_inputs({name: np.ones(3)})


def test_runtime_API_cannot_be_made_oracular_by_keyword() -> None:
    g, down, basis, weights, activations, base_hidden = fixture()
    factor = build_expert_side_factor(g, down, basis)
    with pytest.raises(DeploymentInputError):
        runtime_factor_query(
            factor.cores,
            weights,
            activations,
            correction_hidden=np.ones(g.shape[1]),
        )
    with pytest.raises(DeploymentInputError):
        deployed_score_centres(
            g,
            base_hidden,
            factor,
            weights,
            activations,
            direct_full_hidden=np.ones(g.shape[1]),
        )


def test_guard_allows_only_nonoracle_names_but_API_stays_narrow() -> None:
    guard_deployment_inputs({"database_hash": "abc", "selected_experts": [1, 2]})
    g, down, basis, weights, activations, _ = fixture()
    factor = build_expert_side_factor(g, down, basis)
    with pytest.raises(TypeError, match="unexpected"):
        runtime_factor_query(
            factor.cores, weights, activations, database_hash="abc"
        )


def test_rank_zero_is_valid_and_leaves_the_complete_operator_as_residual() -> None:
    g, down, _, weights, activations, base_hidden = fixture()
    operators = folded_family(g, down)
    factor = factor_folded_operators(operators, np.empty((g.shape[0], 0)))
    assert factor.rank == 0
    for operator, residual, core in zip(
        operators, factor.residuals, factor.cores, strict=True
    ):
        assert core.shape == (0, operator.shape[1])
        np.testing.assert_array_equal(residual, operator)
    centres, y = deployed_score_centres(g, base_hidden, factor, weights, activations)
    assert y.size == 0
    np.testing.assert_allclose(centres, g @ base_hidden, rtol=0.0, atol=0.0)


def test_nonorthogonal_basis_is_rejected_not_silently_pseudoinverted() -> None:
    g, down, basis, *_ = fixture()
    bad = basis.copy()
    bad[:, 1] = bad[:, 0]
    with pytest.raises(ValueError, match="not orthonormal"):
        build_expert_side_factor(g, down, bad)


def test_oracle_can_look_exact_but_is_not_a_deployment_argument() -> None:
    """Adversarial regression for the evidence-correction finding."""

    g, down, basis, weights, activations, base_hidden = fixture()
    factor = build_expert_side_factor(g, down, basis)
    centre, _ = deployed_score_centres(g, base_hidden, factor, weights, activations)
    exact_residual = audit_exact_residual_scores(factor.residuals, weights, activations)
    exact = audit_exact_folded_scores(g, base_hidden, down, weights, activations)
    np.testing.assert_allclose(centre + exact_residual, exact, rtol=3e-15, atol=4e-15)
    with pytest.raises(DeploymentInputError):
        deployed_score_centres(
            g,
            base_hidden,
            factor,
            weights,
            activations,
            exact_aggregate_correction=exact_residual,
        )

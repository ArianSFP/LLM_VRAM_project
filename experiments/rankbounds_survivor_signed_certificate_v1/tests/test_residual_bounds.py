from __future__ import annotations

from pathlib import Path
from fractions import Fraction
import math
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from expert_side_factor import DeploymentInputError  # noqa: E402
from holder_bounds import (  # noqa: E402
    HOLDER_PAIRS,
    best_holder_bound,
    best_pair_holder_bound,
    blockwise_holder_bound,
    holder_bound,
    holder_family_bounds,
    per_block_best_holder_bound,
)
from metric_library import (  # noqa: E402
    fit_profile_metric,
    metric_from_log,
    metric_library_bound,
    pair_metric_library_bound,
    validate_positive_metric,
    young_envelope_bound,
)
from residual_bounds import (  # noqa: E402
    audit_exact_expert_residual_margin,
    blockwise_pair_l2_bound,
    direct_pair,
    direct_pair_l2_bound,
    direct_pair_l2_norm_upper,
    dot_interval,
    expert_blockwise_l2_bound,
    expert_direct_pair_l2_bound,
    expert_rowwise_l2_bound,
    expert_width_one_bound,
    l2_norm_upper,
    margin_interval,
    minimum_valid_bounds,
    rowwise_l2_bound,
    rowwise_triangle_norm_upper,
    width_one_bound,
)


def _exact_pair_dot(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> float:
    return float(np.dot(a - b, x))


def test_direct_pair_l2_contains_exact_dot() -> None:
    rng = np.random.default_rng(11)
    for _ in range(100):
        candidate = rng.normal(size=37)
        competitor = rng.normal(size=37)
        activation = rng.normal(size=37)
        exact = abs(_exact_pair_dot(candidate, competitor, activation))
        assert direct_pair_l2_bound(candidate, competitor, activation) >= exact


def test_pair_subtraction_and_norm_enclose_high_cancellation() -> None:
    candidate = np.asarray([1e16, 1.0, -1e16, 4.0])
    competitor = np.asarray([1e16 - 2.0, 1.0, -1e16, -4.0])
    pair = direct_pair(candidate, competitor)
    exact = candidate - competitor
    assert np.all(pair.absolute_upper >= np.abs(exact))
    assert direct_pair_l2_norm_upper(candidate, competitor) >= np.linalg.norm(exact)


def test_direct_pair_is_much_tighter_than_rowwise_triangle() -> None:
    candidate = np.asarray([1000.0, -1000.0, 1000.0, -1000.0])
    competitor = candidate + np.asarray([0.01, -0.01, 0.01, -0.01])
    activation = np.ones(4)
    pair = direct_pair_l2_bound(candidate, competitor, activation)
    rowwise = rowwise_l2_bound(candidate, competitor, activation)
    assert pair < rowwise * 1e-4
    assert direct_pair_l2_norm_upper(candidate, competitor) < (
        rowwise_triangle_norm_upper(candidate, competitor) * 1e-4
    )


@pytest.mark.parametrize("width", [128, 64, 32, 16, 8, 4, 2, 1])
def test_every_blockwise_width_contains_exact_dot(width: int) -> None:
    rng = np.random.default_rng(99 + width)
    candidate = rng.normal(size=137)
    competitor = rng.normal(size=137)
    activation = rng.normal(size=137)
    bound = blockwise_pair_l2_bound(candidate, competitor, activation, width)
    assert bound >= abs(_exact_pair_dot(candidate, competitor, activation))


def test_width_one_equals_absolute_product_oracle_and_can_crush_l2() -> None:
    candidate = np.asarray([1000.0, 0.001])
    competitor = np.zeros(2)
    activation = np.asarray([0.001, 1000.0])
    width_one = width_one_bound(candidate, competitor, activation)
    l2 = direct_pair_l2_bound(candidate, competitor, activation)
    exact_absolute_products = float(np.sum(np.abs((candidate - competitor) * activation)))
    assert width_one >= exact_absolute_products
    assert width_one < exact_absolute_products * (1.0 + 1e-12)
    assert width_one < l2 * 1e-5


def test_all_holder_family_members_contain_exact_dot() -> None:
    rng = np.random.default_rng(31337)
    vector = rng.normal(size=41)
    activation = rng.normal(size=41)
    exact = abs(float(np.dot(vector, activation)))
    family = holder_family_bounds(vector, activation)
    assert {(p, q) for p, q, _ in family} == set(HOLDER_PAIRS)
    assert all(bound >= exact for _, _, bound in family)
    assert best_holder_bound(vector, activation).bound >= exact


def test_different_holder_extremes_win_on_adversarial_shapes() -> None:
    # Sparse v and dense x favors p=1, q=inf.
    sparse_v = np.asarray([1.0, 0.0, 0.0, 0.0])
    dense_x = np.ones(4)
    assert best_holder_bound(sparse_v, dense_x).p == 1.0

    # Dense v and sparse x favors p=inf, q=1.
    dense_v = np.ones(4)
    sparse_x = np.asarray([1.0, 0.0, 0.0, 0.0])
    assert math.isinf(best_holder_bound(dense_v, sparse_x).p)


def test_blockwise_and_per_block_holder_are_sound() -> None:
    vector = np.asarray([8.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    activation = np.asarray([1.0, 1.0, 1.0, 1.0, 4.0, 0.0, 0.0, 0.0])
    exact = abs(float(np.dot(vector, activation)))
    for p, q in HOLDER_PAIRS:
        assert blockwise_holder_bound(vector, activation, p, 4, q) >= exact
    selected = per_block_best_holder_bound(vector, activation, 4)
    assert selected.bound >= exact
    assert selected.winners[0][0] == 1.0
    assert math.isinf(selected.winners[1][0])


def test_pair_holder_uses_outward_pair_magnitudes() -> None:
    a = np.asarray([1e16, 2.0, -4.0])
    b = np.asarray([1e16 - 2.0, -3.0, 4.0])
    x = np.asarray([3.0, -7.0, 9.0])
    exact = abs(_exact_pair_dot(a, b, x))
    assert best_pair_holder_bound(a, b, x).bound >= exact


def test_young_bound_is_sound_and_optimal_coordinate_metric_matches_width_one() -> None:
    residual = np.asarray([2.0, -4.0, 0.5, -0.25])
    activation = np.asarray([-8.0, 1.0, 2.0, -4.0])
    alpha = np.abs(activation / residual)
    bound = young_envelope_bound(residual, activation, alpha).bound
    width_one = float(np.sum(np.abs(residual * activation)))
    assert bound >= abs(float(np.dot(residual, activation)))
    assert bound >= width_one
    assert bound < width_one * (1.0 + 2e-14)


def test_metric_dictionary_selection_is_sound_even_when_wrong_metric_is_loose() -> None:
    residual = np.asarray([1.0, 10.0, 0.1])
    activation = np.asarray([10.0, 1.0, 5.0])
    metrics = np.asarray(
        [
            [1e6, 1e-6, 1.0],  # deliberately poor
            np.abs(activation / residual),
            [1.0, 1.0, 1.0],
        ]
    )
    selected = metric_library_bound(residual, activation, metrics)
    exact = abs(float(np.dot(residual, activation)))
    assert all(result.bound >= exact for result in selected.per_metric)
    assert selected.bound >= exact
    assert selected.selected_index == 1


def test_positive_metric_validation_and_log_gauge() -> None:
    with pytest.raises(ValueError):
        validate_positive_metric([1.0, 0.0])
    with pytest.raises(ValueError):
        validate_positive_metric([1.0, -1.0])
    with pytest.raises(ValueError):
        validate_positive_metric([1.0, np.inf])
    metric = metric_from_log([2.0, -1.0, 4.0], metric_id="gauged")
    metric.validate(expected_width=3)
    assert np.all(metric.alpha > 0.0)
    assert abs(float(np.sum(metric.log_alpha))) < 1e-14


def test_pair_metric_library_contains_pair_dot() -> None:
    a = np.asarray([3.0, -2.0, 7.0])
    b = np.asarray([-1.0, 2.0, 6.0])
    x = np.asarray([9.0, 0.5, -3.0])
    result = pair_metric_library_bound(a, b, x, np.ones((2, 3)))
    assert result.bound >= abs(_exact_pair_dot(a, b, x))


def test_profile_metric_is_deterministic_positive_and_training_only() -> None:
    residuals = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    activations = np.asarray([[4.0, 3.0], [2.0, 1.0]])
    first = fit_profile_metric(residuals, activations)
    second = fit_profile_metric(residuals, activations)
    np.testing.assert_array_equal(first.alpha, second.alpha)
    first.validate(expected_width=2)


def test_minimum_of_valid_bounds_is_still_sound_and_deterministic() -> None:
    exact = 2.75
    selected = minimum_valid_bounds(
        {"l2": 8.0, "width_one": 3.0, "holder": 4.5, "metric": 3.0}
    )
    assert selected.bound == 3.0
    assert selected.bound >= exact
    assert selected.family == "metric"  # lexical tie break is deterministic
    assert selected.runner_up == "width_one"
    with pytest.raises(ValueError):
        minimum_valid_bounds({"invalid": -1.0})


def test_outward_dot_and_margin_intervals_contain_exact_real_references() -> None:
    a = np.asarray([1e16, 1.0, -1e16, 3.0])
    b = np.asarray([1.0, 1.0, 1.0, -2.0])
    exact = sum(
        (
            Fraction.from_float(float(first)) * Fraction.from_float(float(second))
            for first, second in zip(a, b, strict=True)
        ),
        Fraction(0),
    )
    lower, upper = dot_interval(a, b)
    assert Fraction.from_float(lower) <= exact <= Fraction.from_float(upper)
    margin_lower, margin_upper = margin_interval(1.25, 0.75)
    assert margin_lower <= 0.5
    assert margin_upper >= 2.0


def test_aggregate_expert_bounds_use_each_w_and_x_not_exact_hidden() -> None:
    residuals = (
        np.asarray([[1.0, 2.0], [2.0, 2.0], [-1.0, 4.0]]),
        np.asarray([[0.0, 3.0], [4.0, 1.0], [2.0, -2.0]]),
    )
    weights = np.asarray([0.25, -0.75])
    activations = np.asarray([[2.0, -3.0], [1.0, 4.0]])
    candidate, competitor = 2, 1
    exact = abs(
        audit_exact_expert_residual_margin(
            residuals, weights, activations, candidate, competitor
        )
    )
    direct = expert_direct_pair_l2_bound(
        residuals, weights, activations, candidate, competitor
    )
    rowwise = expert_rowwise_l2_bound(
        residuals, weights, activations, candidate, competitor
    )
    block = expert_blockwise_l2_bound(
        residuals, weights, activations, candidate, competitor, 1
    )
    width_one = expert_width_one_bound(
        residuals, weights, activations, candidate, competitor
    )
    assert all(bound >= exact for bound in (direct, rowwise, block, width_one))
    assert direct <= rowwise
    assert block == width_one


def test_aggregate_bound_rejects_exact_hidden_correction() -> None:
    residuals = (np.eye(2),)
    weights = np.ones(1)
    activations = np.ones((1, 2))
    with pytest.raises(DeploymentInputError):
        expert_direct_pair_l2_bound(
            residuals,
            weights,
            activations,
            0,
            1,
            deployment_inputs={"correction_hidden": np.ones(2)},
        )

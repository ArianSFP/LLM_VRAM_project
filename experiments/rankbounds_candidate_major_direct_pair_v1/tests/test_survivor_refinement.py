from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from multi_candidate import (  # noqa: E402
    certify_score_intervals,
    lowest_id_argmax,
    shadow_top_candidates,
)
from progressive_direct_d import (  # noqa: E402
    DirectDContainmentError,
    OracleInputError,
    build_nested_direct_d_row,
    evaluate_nested_direct_d,
)
from proof_cascade import (  # noqa: E402
    StageIntervals,
    final_outcome,
    run_proof_cascade,
)
from sparse_direct_d import (  # noqa: E402
    build_sparse_record,
    deterministic_coordinate_order,
    progressive_sparse_direct_d,
    remaining_tail_bound,
)


def _fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def _exact_dot(row: np.ndarray, activation: np.ndarray) -> Fraction:
    return sum(
        (
            _fraction(first) * _fraction(second)
            for first, second in zip(row, activation, strict=True)
        ),
        Fraction(0),
    )


def test_d4_d6_exact_are_nested_and_contain_exact_fraction_dot() -> None:
    row = np.array([1.25, -3.5, 2.0**-20, 0.125, 7.0])
    activation = np.array([-0.75, 2.0, 2.0**20, -4.0, 0.25])
    record = build_nested_direct_d_row(row)
    evaluations = evaluate_nested_direct_d(record, activation)
    exact = _exact_dot(row, activation)
    assert tuple(stage.name for stage in record.stages) == ("D4", "D6", "DEXACT")
    assert tuple(item.stage for item in evaluations) == ("D4", "D6", "DEXACT")
    for stage in record.stages:
        assert np.all(stage.lower <= row)
        assert np.all(row <= stage.upper)
    for item in evaluations:
        assert _fraction(item.lower) <= exact <= _fraction(item.upper)
    assert all(
        later.lower >= earlier.lower and later.upper <= earlier.upper
        for earlier, later in zip(evaluations, evaluations[1:])
    )
    assert evaluations[1].incremental_payload_bytes < evaluations[1].cumulative_payload_bytes


def test_interval_complete_nonzero_coefficient_radius_is_preserved() -> None:
    lower = np.array([0.9, -2.1])
    upper = np.array([1.1, -1.9])
    record = build_nested_direct_d_row(lower, upper)
    exact_stage = record.stage("DEXACT")
    np.testing.assert_array_equal(exact_stage.lower, lower)
    np.testing.assert_array_equal(exact_stage.upper, upper)
    evaluation = evaluate_nested_direct_d(record, [2.0, -3.0])[-1]
    assert evaluation.lower <= 7.5 <= evaluation.upper


def test_sparse_signed_corrections_preserve_tail_and_change_margin_sign() -> None:
    row = np.array([0.49, -0.49, 1.51, -1.51])
    activation = np.array([1.0, 1.0, 1.0, 1.0])
    direct = build_nested_direct_d_row(row)
    sparse = build_sparse_record(direct, order=(2, 3, 0, 1))
    steps = progressive_sparse_direct_d(
        sparse,
        activation,
        (0, 1, 2, 4),
        base_margin_interval=(0.05, 0.05),
    )
    exact_margin = _fraction(0.05) + _exact_dot(row, activation)
    for step in steps:
        assert _fraction(step.lower) <= exact_margin <= _fraction(step.upper)
    assert [step.incremental_payload_bytes for step in steps] == [0, 20, 20, 40]
    assert [step.cumulative_payload_bytes for step in steps] == [0, 20, 40, 80]
    assert steps[-1].tail_family == "exact"
    assert steps[-1].tail_radius == 0.0
    assert steps[0].lower <= 0.0
    assert steps[-1].lower > 0.0


def test_sparse_order_and_each_tail_family_are_deterministic_and_sound() -> None:
    magnitude = np.array([1.0, 2.0, 2.0, 1.0])
    activation = np.array([3.0, -4.0, 0.5, 2.0])
    np.testing.assert_array_equal(
        deterministic_coordinate_order(magnitude), np.array([1, 2, 0, 3])
    )
    actual = abs(sum((_fraction(magnitude[i]) * _fraction(activation[i]) for i in range(4)), Fraction(0)))
    width1, family = remaining_tail_bound(magnitude, activation, range(4), family="width1")
    assert family == "width1"
    assert _fraction(width1) >= actual
    l2, family = remaining_tail_bound(magnitude, activation, range(4), family="l2")
    assert family == "l2"
    assert _fraction(l2) >= abs(_exact_dot(magnitude, activation))


def test_cascade_survivors_are_monotone_and_costs_are_incremental() -> None:
    ids = (10, 20, 30)
    stages = (
        StageIntervals("COARSE", [-1.0, 0.1, -2.0], [2.0, 1.0, 3.0], 100, 0, 0),
        StageIntervals("D4", [0.2, 0.2, -1.0], [0.8, 0.8, 2.0], 0, 10, 5),
        StageIntervals("D6", [0.3, 0.3, 0.4], [0.7, 0.7, 1.0], 0, 20, 7),
        StageIntervals("DEXACT", [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 0, 999, 999),
    )
    steps = run_proof_cascade(ids, stages)
    assert [step.survivor_ids for step in steps] == [(10, 30), (30,), ()]
    # D4 charges two survivors entering it; D6 charges one. DEXACT is never read.
    assert [step.incremental_bytes for step in steps] == [100, 20, 20]
    assert [step.cumulative_bytes for step in steps] == [100, 120, 140]
    assert [step.incremental_macs for step in steps] == [0, 10, 7]
    assert final_outcome(steps) == "certified"


def test_equality_survives_exact_fallback_and_disjoint_intersection_blocks() -> None:
    steps = run_proof_cascade(
        (7,),
        (StageIntervals("D4", [-1.0], [1.0]), StageIntervals("DEXACT", [0.0], [0.0])),
    )
    assert steps[-1].survivor_ids == (7,)
    assert final_outcome(steps) == "uncertified_after_exact_D"
    with pytest.raises(DirectDContainmentError, match="negative-width"):
        run_proof_cascade(
            (7,),
            (StageIntervals("D4", [-2.0], [-1.0]), StageIntervals("D6", [1.0], [2.0])),
        )


def test_lowest_id_ties_are_preserved_and_top_two_can_correct_top_one() -> None:
    assert lowest_id_argmax([3.0, 3.0, 2.0]) == 0
    shadow = np.array([10.0, 9.9, 1.0, -3.0])
    assert shadow_top_candidates(shadow, 2) == (0, 1)
    lower = np.array([4.9, 5.9, 0.9, -3.1])
    upper = np.array([5.1, 6.1, 1.1, -2.9])
    assert certify_score_intervals(lower, upper, (0,), expected_vocabulary_size=4).certified_token is None
    assert certify_score_intervals(lower, upper, (0, 1), expected_vocabulary_size=4).certified_token == 1
    tied = certify_score_intervals([3.0, 3.0, 2.0], [3.0, 3.0, 2.0], (0, 1))
    assert tied.certified_token is None


@pytest.mark.parametrize(
    "function,kwargs",
    [
        (build_nested_direct_d_row, {"coefficient_lower": [1.0]}),
        (
            certify_score_intervals,
            {"lower_scores": [1.0, 0.0], "upper_scores": [1.0, 0.0], "candidate_ids": (0,)},
        ),
    ],
)
def test_deployable_entrypoints_reject_oracle_inputs(function, kwargs) -> None:
    with pytest.raises(OracleInputError):
        function(**kwargs, deployment_inputs={"nested": {"correction_hidden": [0.0]}})


def test_cascade_and_sparse_reject_target_or_exact_margin_inputs() -> None:
    direct = build_nested_direct_d_row([1.0, -1.0])
    sparse = build_sparse_record(direct)
    with pytest.raises(OracleInputError):
        progressive_sparse_direct_d(
            sparse,
            [1.0, 1.0],
            (0, 2),
            deployment_inputs={"target_logits": [1.0]},
        )
    with pytest.raises(OracleInputError):
        run_proof_cascade(
            (1,),
            (StageIntervals("D4", [-1.0], [1.0]),),
            deployment_inputs={"exact_margin": 0.5},
        )


@pytest.mark.parametrize(
    "oracle_key",
    (
        "full_hidden - base_hidden",
        "fullHidden",
        "target_label",
        "targetLabels",
        "exact runtime correction vector",
        "posthoc_exact_residual_dot",
    ),
)
def test_oracle_aliases_are_rejected_inside_nested_containers(oracle_key: str) -> None:
    with pytest.raises(OracleInputError):
        build_nested_direct_d_row(
            [1.0],
            deployment_inputs={"batches": [{"audit": {oracle_key: [0.0]}}]},
        )

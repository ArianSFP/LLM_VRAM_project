from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from progressive_direct_d import (  # noqa: E402
    DIRECT_D_BITS,
    DeploymentSealError,
    DirectDIdentity,
    build_authenticated_direct_d_row,
    build_nested_direct_d_row,
    canonical_array_sha256,
    dot_interval,
    evaluate_nested_direct_d,
    evaluate_survivor_stage,
    progressive_survivor_direct_d,
)
from sparse_direct_d import (  # noqa: E402
    build_sparse_record,
    build_sparse_record_from_nested,
    deterministic_coordinate_order,
    progressive_sparse_direct_d,
    remaining_tail_bound,
)


def _fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def _exact_dot(left: np.ndarray, right: np.ndarray) -> Fraction:
    return sum(
        (_fraction(a) * _fraction(b) for a, b in zip(left, right, strict=True)),
        Fraction(0),
    )


def _identity_with(
    identity: DirectDIdentity,
    *,
    candidate_id: int | None = None,
    competitor_id: int | None = None,
    expert_id: int | None = None,
    candidate_hash: str | None = None,
    competitor_hash: str | None = None,
) -> DirectDIdentity:
    return DirectDIdentity(
        model_sha256=identity.model_sha256,
        candidate_id=identity.candidate_id if candidate_id is None else candidate_id,
        competitor_id=identity.competitor_id if competitor_id is None else competitor_id,
        expert_id=identity.expert_id if expert_id is None else expert_id,
        candidate_row_sha256=(
            identity.candidate_row_sha256 if candidate_hash is None else candidate_hash
        ),
        competitor_row_sha256=(
            identity.competitor_row_sha256 if competitor_hash is None else competitor_hash
        ),
        residual_matrix_sha256=identity.residual_matrix_sha256,
    )


def test_nested_direct_d_all_precisions_contain_exact_dot_and_contract():
    rng = np.random.default_rng(19)
    row = rng.normal(size=512)
    activation = rng.normal(size=512)
    record = build_nested_direct_d_row(row, controlled=True)
    exact = _exact_dot(row, activation)
    intervals = evaluate_nested_direct_d(record, activation, controlled=True)
    assert tuple(item.stage for item in intervals) == (
        "D4",
        "D6",
        "D8",
        "D12",
        "D16",
        "DEXACT",
    )
    for bits in DIRECT_D_BITS:
        quantized = record.quantized[bits]
        assert np.all(np.abs(row - quantized.decoded) <= quantized.error_upper)
    for interval in intervals:
        assert _fraction(interval.lower) <= exact <= _fraction(interval.upper)
    assert all(
        later.lower >= earlier.lower and later.upper <= earlier.upper
        for earlier, later in zip(intervals, intervals[1:])
    )


def test_sparse_signed_corrections_preserve_identity_and_can_change_sign():
    rng = np.random.default_rng(2026)
    for _ in range(500):
        row = rng.normal(size=32)
        activation = rng.normal(size=32)
        nested = build_nested_direct_d_row(row, precisions=(4, 6), controlled=True)
        dense_dot = float(np.dot(nested.quantized[4].decoded, activation))
        exact_dot = float(np.dot(row, activation))
        if abs(exact_dot - dense_dot) > 0.2:
            break
    else:  # pragma: no cover - deterministic seed finds a row immediately
        raise AssertionError("failed to construct signed-correction adversary")
    base_margin = -0.5 * (dense_dot + exact_dot)
    sparse = build_sparse_record(row, nested.quantized[4], controlled=True)
    steps = progressive_sparse_direct_d(
        sparse,
        activation,
        (0, 4, 8, 16, 32),
        base_margin=base_margin,
        controlled=True,
    )
    exact_margin = base_margin + exact_dot
    assert all(step.lower <= exact_margin <= step.upper for step in steps)
    assert np.sign(steps[0].centre) != np.sign(steps[-1].centre)
    assert abs(steps[-1].centre - exact_margin) < 1e-12
    assert steps[-1].tail_family == "exact"


def test_sparse_order_is_deterministic_with_coordinate_id_ties():
    residual = np.array([1.0, -2.0, 2.0, -1.0])
    np.testing.assert_array_equal(
        deterministic_coordinate_order(residual), np.array([1, 2, 0, 3])
    )


def test_survivor_direct_d_stage_and_exact_fallback_use_all_experts():
    activations = np.array([[1.0, -2.0], [0.5, 1.0]])
    weights = np.array([0.75, -0.5])
    rows = [
        [
            build_nested_direct_d_row([0.5, -0.2], controlled=True),
            build_nested_direct_d_row([-0.1, 0.3], controlled=True),
        ],
        [
            build_nested_direct_d_row([-0.4, 0.1], controlled=True),
            build_nested_direct_d_row([0.2, -0.2], controlled=True),
        ],
    ]
    base = np.array([-0.1, 0.2])
    exact = np.array(
        [
            base[index]
            + sum(
                weights[expert] * np.dot(rows[index][expert].exact, activations[expert])
                for expert in range(2)
            )
            for index in range(2)
        ]
    )
    d4 = evaluate_survivor_stage(
        base,
        rows,
        weights,
        activations,
        "D4",
        competitor_ids=(101, 102),
        controlled=True,
    )
    assert np.all(d4.lower <= exact)
    assert np.all(exact <= d4.upper)
    cascade = progressive_survivor_direct_d(
        base,
        rows,
        weights,
        activations,
        competitor_ids=(101, 102),
        controlled=True,
    )
    assert np.all(cascade[-1].lower <= exact)
    assert np.all(exact <= cascade[-1].upper)
    assert all(
        set(later.survivors) <= set(earlier.survivors)
        for earlier, later in zip(cascade, cascade[1:])
    )


def test_directed_dot_contains_exact_fraction_under_catastrophic_cancellation():
    # A rounded centre or gamma_n radius based on that centre is fragile here:
    # the small exact term sits between two 2**53 terms that cancel.
    left = np.array([2.0**53, 1.0, -(2.0**53), 2.0**-1074])
    right = np.array([1.0, 1.0, 1.0, 0.5])
    exact = _exact_dot(left, right)
    lower, upper = dot_interval(left, right)
    assert _fraction(lower) <= exact <= _fraction(upper)
    assert exact > 0


def test_authenticated_direct_d_build_is_interval_complete_by_exact_fraction():
    candidate = np.array([1.0, -0.25, 2.0**-40, 3.0])
    competitor = np.array([-0.5, 0.75, -(2.0**-40), 2.5])
    residual = np.array(
        [
            [0.125, -2.0],
            [3.0, 2.0**-20],
            [2.0**30, -0.5],
            [-1.5, 0.25],
        ]
    )
    record = build_authenticated_direct_d_row(
        candidate,
        competitor,
        residual,
        model_sha256="ab" * 32,
        candidate_id=17,
        competitor_id=23,
        expert_id=5,
        expected_candidate_row_sha256=canonical_array_sha256(candidate),
        expected_competitor_row_sha256=canonical_array_sha256(competitor),
        expected_residual_matrix_sha256=canonical_array_sha256(residual),
        precisions=(4, 6),
    )
    assert record.sealed
    for output_coordinate in range(residual.shape[1]):
        exact = sum(
            (
                (_fraction(candidate[i]) - _fraction(competitor[i]))
                * _fraction(residual[i, output_coordinate])
                for i in range(candidate.size)
            ),
            Fraction(0),
        )
        assert _fraction(record.coefficient_lower[output_coordinate]) <= exact
        assert exact <= _fraction(record.coefficient_upper[output_coordinate])

    activation = np.array([1.25, -0.75])
    exact_dot = sum(
        (
            sum(
                (
                    (_fraction(candidate[i]) - _fraction(competitor[i]))
                    * _fraction(residual[i, output_coordinate])
                    for i in range(candidate.size)
                ),
                Fraction(0),
            )
            * _fraction(activation[output_coordinate])
            for output_coordinate in range(residual.shape[1])
        ),
        Fraction(0),
    )
    intervals = evaluate_nested_direct_d(
        record, activation, expected_identity=record.identity
    )
    assert all(_fraction(item.lower) <= exact_dot <= _fraction(item.upper) for item in intervals)
    assert all(item.deployment_eligible for item in intervals)


def test_authenticated_builder_and_evaluator_reject_candidate_competitor_swap():
    candidate = np.array([1.0, 2.0])
    competitor = np.array([-3.0, 4.0])
    residual = np.array([[0.5, 1.0], [-1.0, 0.25]])
    candidate_hash = canonical_array_sha256(candidate)
    competitor_hash = canonical_array_sha256(competitor)
    residual_hash = canonical_array_sha256(residual)
    with pytest.raises(DeploymentSealError, match="candidate folded-row"):
        build_authenticated_direct_d_row(
            competitor,
            candidate,
            residual,
            model_sha256="cd" * 32,
            candidate_id=10,
            competitor_id=11,
            expert_id=7,
            expected_candidate_row_sha256=candidate_hash,
            expected_competitor_row_sha256=competitor_hash,
            expected_residual_matrix_sha256=residual_hash,
            precisions=(4,),
        )
    record = build_authenticated_direct_d_row(
        candidate,
        competitor,
        residual,
        model_sha256="cd" * 32,
        candidate_id=10,
        competitor_id=11,
        expert_id=7,
        expected_candidate_row_sha256=candidate_hash,
        expected_competitor_row_sha256=competitor_hash,
        expected_residual_matrix_sha256=residual_hash,
        precisions=(4,),
    )
    swapped = _identity_with(
        record.identity,
        candidate_id=11,
        competitor_id=10,
        candidate_hash=competitor_hash,
        competitor_hash=candidate_hash,
    )
    with pytest.raises(DeploymentSealError, match="identity mismatch"):
        evaluate_nested_direct_d(record, [1.0, 1.0], expected_identity=swapped)


def test_unsealed_controlled_rows_cannot_issue_deployment_clearance():
    with pytest.raises(DeploymentSealError, match="controlled-only"):
        build_nested_direct_d_row([2.0, 3.0])
    record = build_nested_direct_d_row([2.0, 3.0], precisions=(4,), controlled=True)
    interval = evaluate_nested_direct_d(
        record, [1.0, 1.0], include_exact=False, controlled=True
    )[0]
    assert interval.lower > 0.0
    assert interval.positive_lower_margin
    assert not interval.clears
    with pytest.raises(DeploymentSealError, match="expected identity"):
        evaluate_nested_direct_d(record, [1.0, 1.0])


def test_sealed_survivor_stage_requires_outward_base_and_bound_identities():
    candidate = np.array([2.0, 1.0])
    competitor = np.array([0.0, -1.0])
    residual = np.eye(2)
    record = build_authenticated_direct_d_row(
        candidate,
        competitor,
        residual,
        model_sha256="ef" * 32,
        candidate_id=3,
        competitor_id=9,
        expert_id=4,
        expected_candidate_row_sha256=canonical_array_sha256(candidate),
        expected_competitor_row_sha256=canonical_array_sha256(competitor),
        expected_residual_matrix_sha256=canonical_array_sha256(residual),
        precisions=(4,),
    )
    with pytest.raises(DeploymentSealError, match="base-margin interval"):
        evaluate_survivor_stage(
            [0.0], [[record]], [1.0], [[1.0, 1.0]], "D4",
            competitor_ids=(9,), candidate_id=3, expert_ids=(4,), model_sha256="ef" * 32,
        )
    result = evaluate_survivor_stage(
        [0.0],
        [[record]],
        [1.0],
        [[1.0, 1.0]],
        "D4",
        competitor_ids=(9,),
        candidate_id=3,
        expert_ids=(4,),
        model_sha256="ef" * 32,
        base_margin_lower=[0.0],
        base_margin_upper=[0.0],
    )
    assert result.deployment_eligible
    assert result.certified
    with pytest.raises(DeploymentSealError, match="identity mismatch"):
        evaluate_survivor_stage(
            [0.0],
            [[record]],
            [1.0],
            [[1.0, 1.0]],
            "D4",
            competitor_ids=(8,),
            candidate_id=3,
            expert_ids=(4,),
            model_sha256="ef" * 32,
            base_margin_lower=[0.0],
            base_margin_upper=[0.0],
        )


def test_sparse_sealed_intervals_and_all_tail_families_contain_exact_fraction():
    candidate = np.array([1.125, -0.5, 3.0])
    competitor = np.array([-0.25, 0.75, 2.0])
    residual = np.array(
        [[0.125, -2.0, 0.5], [1.5, 0.25, -0.75], [-1.0, 4.0, 2.0**-30]]
    )
    activation = np.array([2.0**20, -0.75, 2.0**-20])
    direct = build_authenticated_direct_d_row(
        candidate,
        competitor,
        residual,
        model_sha256="12" * 32,
        candidate_id=101,
        competitor_id=202,
        expert_id=6,
        expected_candidate_row_sha256=canonical_array_sha256(candidate),
        expected_competitor_row_sha256=canonical_array_sha256(competitor),
        expected_residual_matrix_sha256=canonical_array_sha256(residual),
        precisions=(4,),
    )
    sparse = build_sparse_record_from_nested(direct, bits=4)
    exact_row = np.asarray(
        [
            sum(
                (
                    (_fraction(candidate[i]) - _fraction(competitor[i]))
                    * _fraction(residual[i, output])
                    for i in range(candidate.size)
                ),
                Fraction(0),
            )
            for output in range(residual.shape[1])
        ],
        dtype=object,
    )
    exact_dot = sum(
        (exact_row[i] * _fraction(activation[i]) for i in range(activation.size)),
        Fraction(0),
    )
    steps = progressive_sparse_direct_d(
        sparse,
        activation,
        (0, 1, 2, 3),
        base_margin=0.0,
        base_margin_interval=(0.0, 0.0),
        expected_identity=direct.identity,
    )
    assert all(_fraction(step.lower) <= exact_dot <= _fraction(step.upper) for step in steps)
    assert all(step.deployment_eligible for step in steps)
    assert steps[-1].tail_family == "exact"

    unseen = np.arange(activation.size)
    exact_abs_dot = abs(
        sum(
            (
                _fraction(sparse.magnitude_upper[i]) * _fraction(abs(activation[i]))
                for i in unseen
            ),
            Fraction(0),
        )
    )
    # Each family is independently valid.  This exact-Fraction check guards
    # the prior one-nextafter(np.linalg.norm(...)) under-enclosure pattern.
    for family in ("width1", "l2", "l1_linf", "linf_l1", "best"):
        bound, _ = remaining_tail_bound(
            sparse.magnitude_upper, activation, unseen, family=family
        )
        if family == "width1":
            assert _fraction(bound) >= exact_abs_dot
        else:
            # Holder families need only cover every possible signed residual,
            # checked here against the actual interval-centre residual dot.
            actual = abs(
                sum(
                    (
                        _fraction(sparse.signed_residual[i]) * _fraction(activation[i])
                        for i in unseen
                    ),
                    Fraction(0),
                )
            )
            assert _fraction(bound) >= actual


def test_reviewer_sparse_l1_linf_counterexample_is_rounded_outward():
    # Verbatim soundness-review regression.  The former
    # nextafter(np.linalg.norm(r, 1) * norm(x, inf), +inf) path remained about
    # 1.648e-8 below the exact rational sum on this input.
    r = np.array(
        [
            0.0026387423276901245,
            928029696.0,
            5.184647307032719e-7,
            0.000912119634449482,
        ]
    )
    x = np.ones(4)
    exact = sum((_fraction(value) for value in r), Fraction(0))
    bound, selected = remaining_tail_bound(r, x, np.arange(4), family="l1_linf")
    assert selected == "l1_linf"
    assert _fraction(bound) >= exact

    best, _ = remaining_tail_bound(r, x, np.arange(4), family="best")
    assert _fraction(best) >= exact

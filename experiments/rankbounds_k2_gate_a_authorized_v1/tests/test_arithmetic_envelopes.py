from __future__ import annotations

import math

import numpy as np
import pytest

from src.arithmetic_envelopes import (
    EnvelopeContractError,
    OperationEnvelope,
    binary16_cache_conversion_radius,
    build_controlled_fixture_envelope,
    compute_error_metrics,
    controlled_fixture_operation_envelope,
    dot_product_error_bound,
    elementwise_add_error_bound,
    elementwise_multiply_error_bound,
    evaluate_operation_envelope,
    float32_ulp_distances,
    gamma_n,
    matmul_error_bound,
    matvec_error_bound,
    q8_0_dequantized_values,
    q8_0_float32_dequantization_radius,
    softmax_exact_input_audit,
    stable_softmax_float64,
)


def _sequential_float32_dot(left: np.ndarray, right: np.ndarray) -> float:
    accumulator = np.float32(0.0)
    for lhs, rhs in zip(left, right, strict=True):
        product = np.float32(np.float32(lhs) * np.float32(rhs))
        accumulator = np.float32(accumulator + product)
    return float(accumulator)


def test_gamma_n_matches_formula_and_rejects_invalid_model() -> None:
    unit = 2.0**-24
    bound = gamma_n(31)
    assert bound >= (31 * unit) / (1.0 - 31 * unit)
    assert gamma_n(0) == 0.0
    with pytest.raises(EnvelopeContractError, match=r"n\*u"):
        gamma_n(2**24)
    with pytest.raises(EnvelopeContractError, match="integer"):
        gamma_n(True)
    with pytest.raises(EnvelopeContractError, match="unit roundoff"):
        gamma_n(3, unit_roundoff=float("nan"))


def test_dot_bound_contains_rounding_and_separated_operand_errors() -> None:
    left = np.array([1.25, -2.5, 0.75, 4.0], dtype=np.float64)
    right = np.array([-0.5, 3.0, 1.5, 0.125], dtype=np.float64)
    input_left = np.full(4, 2.0e-6)
    dequant_right = np.full(4, 3.0e-6)
    cache_right = np.full(4, 1.0e-6)
    delta_left = np.array([1.0, -1.0, 0.5, -0.25]) * input_left
    delta_right = np.array([-0.5, 1.0, -1.0, 0.75]) * (
        dequant_right + cache_right
    )
    observed = _sequential_float32_dot(left + delta_left, right + delta_right)
    nominal = float(np.dot(left, right))
    envelope = dot_product_error_bound(
        left,
        right,
        underflow_ftz_radius=0.0,
        left_input_radius=input_left,
        right_dequantization_radius=dequant_right,
        right_cache_radius=cache_right,
    )
    assert abs(observed - nominal) <= float(envelope.total_radius)
    assert float(envelope.input_radius) > 0.0
    assert float(envelope.dequantization_radius) > 0.0
    assert float(envelope.cache_conversion_radius) > 0.0
    assert float(envelope.rounding_radius) > 0.0
    assert envelope.rounded_operation_count == 7
    assert envelope.reduction_length == 4


def test_dot_gamma_bound_contains_deterministic_adversarial_fixture_sweep() -> None:
    rng = np.random.default_rng(0xA11CE)
    for length in (1, 2, 3, 8, 32, 64):
        for _ in range(20):
            # Materialize the operands as exact binary32 values, then interpret
            # those values as the real inputs to the declared dot contract.
            left = (rng.standard_normal(length) * 32.0).astype(np.float32).astype(
                np.float64
            )
            right = (rng.standard_normal(length) * 32.0).astype(np.float32).astype(
                np.float64
            )
            # Alternating signs exercise cancellation as well as reinforcement.
            right[1::2] *= -1.0
            observed = _sequential_float32_dot(left, right)
            exact = float(np.dot(left, right))
            bound = dot_product_error_bound(
                left, right, underflow_ftz_radius=0.0
            )
            assert abs(observed - exact) <= float(bound.total_radius)


def test_matvec_and_matmul_bounds_are_coordinatewise() -> None:
    matrix = np.array(
        [[1.0, 2.0, -3.0], [-4.0, 0.5, 2.25]], dtype=np.float64
    )
    vector = np.array([0.25, -2.0, 1.5], dtype=np.float64)
    matvec = matvec_error_bound(matrix, vector, underflow_ftz_radius=0.0)
    observed_vec = np.array(
        [_sequential_float32_dot(row, vector) for row in matrix], dtype=np.float64
    )
    exact_vec = matrix @ vector
    np.testing.assert_array_less(
        np.abs(observed_vec - exact_vec),
        np.nextafter(matvec.total_radius, np.inf),
    )
    assert matvec.total_radius.shape == (2,)

    right = np.array([[0.5, 2.0], [-1.0, 0.25], [3.0, -0.5]], dtype=np.float64)
    matmul = matmul_error_bound(matrix, right, underflow_ftz_radius=0.0)
    observed_matrix = np.empty((2, 2), dtype=np.float64)
    for row in range(2):
        for column in range(2):
            observed_matrix[row, column] = _sequential_float32_dot(
                matrix[row], right[:, column]
            )
    exact_matrix = matrix @ right
    assert np.all(np.abs(observed_matrix - exact_matrix) <= matmul.total_radius)
    assert matmul.total_radius.shape == (2, 2)


def test_elementwise_add_and_multiply_bounds_contain_float32_results() -> None:
    left = np.array([1.0e7, 1.25, -3.5, 0.125], dtype=np.float64)
    right = np.array([1.0, -0.75, 2.25, -7.0], dtype=np.float64)
    add_observed = (left.astype(np.float32) + right.astype(np.float32)).astype(
        np.float64
    )
    add = elementwise_add_error_bound(left, right, underflow_ftz_radius=0.0)
    assert np.all(np.abs(add_observed - (left + right)) <= add.total_radius)

    multiply_observed = (
        left.astype(np.float32) * right.astype(np.float32)
    ).astype(np.float64)
    multiply = elementwise_multiply_error_bound(
        left, right, underflow_ftz_radius=0.0
    )
    assert np.all(
        np.abs(multiply_observed - (left * right)) <= multiply.total_radius
    )

    uncertain = elementwise_multiply_error_bound(
        left,
        right,
        left_radius=1.0e-5,
        right_radius=2.0e-5,
        underflow_ftz_radius=1.0e-30,
    )
    assert np.all(uncertain.total_radius > multiply.total_radius)
    assert np.all(uncertain.propagated_input_radius > 0.0)


def test_q8_0_exact_code_scale_expansion_and_float32_radius() -> None:
    codes = np.arange(-16, 16, dtype=np.int8).reshape(1, 32)
    scales = np.array([0.5], dtype=np.float16)
    values = q8_0_dequantized_values(codes, scales)
    np.testing.assert_array_equal(values, codes.astype(np.float64) * 0.5)
    radius = q8_0_float32_dequantization_radius(codes, scales)
    np.testing.assert_array_equal(radius, np.zeros_like(values))

    with pytest.raises(EnvelopeContractError, match="int8"):
        q8_0_dequantized_values(codes.astype(np.int16), scales)
    with pytest.raises(EnvelopeContractError, match="float16"):
        q8_0_dequantized_values(codes, scales.astype(np.float32))
    with pytest.raises(EnvelopeContractError, match="block width"):
        q8_0_dequantized_values(np.zeros((1, 31), dtype=np.int8), scales)


def test_binary16_cache_conversion_and_declared_ftz_policy() -> None:
    values = np.array([1.0003, -2.0007, 2.0**-24], dtype=np.float64)
    ordinary = binary16_cache_conversion_radius(values)
    stored = values.astype(np.float16).astype(np.float64)
    assert np.all(np.abs(stored - values) <= ordinary)
    assert ordinary[2] == 0.0

    ftz = binary16_cache_conversion_radius(values, flush_subnormals=True)
    assert ftz[2] >= abs(values[2])
    assert ftz[2] > ordinary[2]
    with pytest.raises(EnvelopeContractError, match="overflowed"):
        binary16_cache_conversion_radius(np.array([1.0e100]))


def test_error_metrics_report_required_statistics_and_float32_ulps() -> None:
    reference = np.array([1.0, -0.0, 2.0, -4.0], dtype=np.float32)
    observed = reference.copy()
    observed[0] = np.nextafter(
        np.float32(1.0), np.float32(np.inf), dtype=np.float32
    )
    observed[1] = np.float32(0.0)
    metrics = compute_error_metrics(
        reference, observed, normalization_scale=2.0, relative_floor=1.0e-12
    )
    assert metrics.element_count == 4
    assert metrics.absolute_error_max > 0.0
    assert metrics.absolute_error_mean > 0.0
    assert metrics.relative_error_p99 > 0.0
    assert metrics.relative_l2_error is not None
    assert metrics.normalized_rms_error > 0.0
    assert metrics.float32_ulp_max == 1
    assert float32_ulp_distances(
        np.array([-0.0], dtype=np.float32), np.array([0.0], dtype=np.float32)
    )[0] == 0
    negative_tiny = np.nextafter(
        np.float32(-0.0), np.float32(-np.inf), dtype=np.float32
    )
    positive_tiny = np.nextafter(
        np.float32(0.0), np.float32(np.inf), dtype=np.float32
    )
    assert float32_ulp_distances(
        np.array([negative_tiny]), np.array([0.0], dtype=np.float32)
    )[0] == 1
    assert float32_ulp_distances(
        np.array([negative_tiny]), np.array([positive_tiny])
    )[0] == 2


def test_zero_reference_marks_relative_l2_unavailable_without_faking_zero() -> None:
    metrics = compute_error_metrics(
        np.zeros(2, dtype=np.float32),
        np.array([0.0, 1.0e-6], dtype=np.float32),
        normalization_scale=1.0,
    )
    assert metrics.relative_l2_error is None
    assert metrics.relative_l2_error_defined is False
    assert metrics.absolute_error_max > 0.0


def test_controlled_fixture_envelope_is_max_based_and_stays_labelled() -> None:
    fixture = build_controlled_fixture_envelope(
        "ssm_convolution_fixture",
        np.array([0.1, 0.2, 0.05]),
        np.array([1.0, 2.0, 0.5]),
        safety_factor=2.0,
        absolute_floor=0.01,
        minimum_fixture_count=3,
    )
    assert fixture.maximum_fixture_normalized_error == pytest.approx(0.1)
    assert fixture.normalized_limit >= 0.2
    assert fixture.authorization_scope == "empirical_alignment_only_not_universal_backend_bound"
    operation = controlled_fixture_operation_envelope(
        fixture,
        operation_scale=np.array([1.0, 2.0]),
        normalization_scale=1.0,
        assumptions=("fixtures frozen before genuine replay",),
    )
    assert operation.source == "controlled_fixture"
    passing = evaluate_operation_envelope(
        np.zeros(2, dtype=np.float32),
        np.array([0.2, 0.4], dtype=np.float32),
        operation,
    )
    assert passing.passed
    failing = evaluate_operation_envelope(
        np.zeros(2, dtype=np.float32),
        np.array([0.25, 0.5], dtype=np.float32),
        operation,
    )
    assert not failing.passed
    assert "coordinatewise_absolute_envelope_exceeded" in failing.failure_reasons


def test_operation_envelope_enforces_all_declared_criteria() -> None:
    reference = np.array([1.0, 2.0], dtype=np.float32)
    observed = np.array(
        [np.nextafter(np.float32(1.0), np.float32(np.inf)), 2.0],
        dtype=np.float32,
    )
    envelope = OperationEnvelope(
        operation_class="float32_add",
        absolute_radius=np.array([1.0e-6, 1.0e-6]),
        normalization_scale=1.0,
        source="analytical",
        assumptions=("round-to-nearest binary32", "no unmodelled FTZ"),
        relative_l2_limit=1.0e-5,
        normalized_rms_limit=1.0e-5,
        float32_ulp_limit=0,
    )
    result = evaluate_operation_envelope(reference, observed, envelope)
    assert not result.passed
    assert result.absolute_violation_count == 0
    assert result.failure_reasons == ("float32_ulp_limit_exceeded",)
    assert result.metrics.float32_ulp_max == 1


def test_zero_radius_violation_fails_without_emitting_infinite_ratio() -> None:
    envelope = OperationEnvelope(
        operation_class="exact_identity",
        absolute_radius=np.array([0.0]),
        normalization_scale=1.0,
        source="analytical",
        assumptions=("bit-exact identity required",),
    )
    result = evaluate_operation_envelope(
        np.array([0.0], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        envelope,
    )
    assert not result.passed
    assert result.zero_radius_violation_count == 1
    assert result.maximum_absolute_ratio is None


def test_softmax_exact_input_audit_separates_softmax_from_score_replay() -> None:
    scores = np.array([[1.0, 2.0, -1.0], [1000.0, 999.0, 998.0]])
    reference = stable_softmax_float64(scores, axis=1)
    observed = reference.astype(np.float32)
    envelope = OperationEnvelope(
        operation_class="softmax_exact_captured_score_input",
        absolute_radius=np.full(scores.shape, 1.0e-7),
        normalization_scale=1.0,
        source="analytical",
        assumptions=("exact captured scores are the only softmax inputs",),
        normalized_rms_limit=1.0e-7,
        float32_ulp_limit=1,
    )
    audit = softmax_exact_input_audit(scores, observed, axis=1, envelope=envelope)
    assert audit.exact_input
    assert audit.passed
    assert audit.full_replay_score_reset_authorized is False
    assert audit.reference_probability_sum_max_error <= 2.0 * np.finfo(float).eps

    bad = observed.copy()
    bad[0] = np.array([0.5, 0.25, 0.25], dtype=np.float32)
    failed = softmax_exact_input_audit(scores, bad, axis=1, envelope=envelope)
    assert failed.passed is False


@pytest.mark.parametrize(
    "call",
    [
        lambda: compute_error_metrics(
            np.array([1.0], dtype=np.float32),
            np.array([np.nan], dtype=np.float32),
        ),
        lambda: dot_product_error_bound(
            [1.0, math.inf], [1.0, 2.0], underflow_ftz_radius=0.0
        ),
        lambda: elementwise_add_error_bound(
            [1.0], [2.0], left_radius=-1.0, underflow_ftz_radius=0.0
        ),
        lambda: build_controlled_fixture_envelope(
            "fixture", [0.1], [0.0], safety_factor=2.0
        ),
        lambda: OperationEnvelope(
            operation_class="bad",
            absolute_radius=np.array([1.0]),
            normalization_scale=1.0,
            source="analytical",
            assumptions=(),
        ),
        lambda: stable_softmax_float64([0.0, np.inf]),
    ],
)
def test_invalid_or_nonfinite_assumptions_fail_closed(call: object) -> None:
    with pytest.raises(EnvelopeContractError):
        call()  # type: ignore[operator]

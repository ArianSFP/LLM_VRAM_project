from __future__ import annotations

from fractions import Fraction

import numpy as np

from activation_codebook import (
    ProductCodebookStage,
    ResidualVQModel,
    encode_activation,
)
from dual_reference import IntervalVector
from scalar_lookup import build_scalar_lookup_table, evaluate_scalar_lookup


def _exact_codeword_model() -> ResidualVQModel:
    stage = ProductCodebookStage(
        0,
        np.array(
            [[
                [0.0, 0.0, 0.0, 0.0],
                [1.0, -0.5, 0.25, 2.0],
            ]],
            dtype=np.float64,
        ),
    )
    return ResidualVQModel(4, 4, (stage,))


def test_precomputed_scalar_lookup_identity_for_exact_codeword() -> None:
    model = _exact_codeword_model()
    activation = np.array([1.0, -0.5, 0.25, 2.0], dtype=np.float64)
    coefficient = IntervalVector(
        np.array([2.0, -1.0, 0.5, 0.25], dtype=np.float64),
        np.zeros(4, dtype=np.float64),
        "exact_test_row",
    )
    table = build_scalar_lookup_table(coefficient, model)
    encoding = encode_activation(model, activation)
    result = evaluate_scalar_lookup(table, encoding)
    exact = sum(
        Fraction.from_float(float(left)) * Fraction.from_float(float(right))
        for left, right in zip(coefficient.center, activation, strict=True)
    )
    assert result.lookup_count == 1
    assert result.residual_absolute_bound == 0.0
    assert Fraction.from_float(result.lower) <= exact
    assert exact <= Fraction.from_float(result.upper)


def test_scalar_lookup_plus_residual_contains_interval_row_dot() -> None:
    first = ProductCodebookStage(
        0,
        np.array(
            [
                [[0.0, 0.0], [1.0, -1.0]],
                [[0.0, 0.0], [0.5, 0.25]],
            ],
            dtype=np.float64,
        ),
    )
    second = ProductCodebookStage(
        1,
        np.array(
            [
                [[0.0, 0.0], [0.25, 0.25]],
                [[0.0, 0.0], [-0.25, 0.125]],
            ],
            dtype=np.float64,
        ),
    )
    model = ResidualVQModel(4, 2, (first, second))
    activation = np.array([1.375, -0.75, 0.375, 0.5], dtype=np.float64)
    center = np.array([2.0, -1.0, 0.5, -0.25], dtype=np.float64)
    radius = np.array([0.125, 0.25, 0.0625, 0.125], dtype=np.float64)
    coefficient = IntervalVector(center, radius, "interval_test_row")
    true_coefficient = center + radius * 0.5

    table = build_scalar_lookup_table(coefficient, model)
    encoding = encode_activation(model, activation)
    one_stage = evaluate_scalar_lookup(table, encoding, depth=1)
    two_stage = evaluate_scalar_lookup(table, encoding, depth=2)
    exact = sum(
        Fraction.from_float(float(left)) * Fraction.from_float(float(right))
        for left, right in zip(true_coefficient, activation, strict=True)
    )
    assert Fraction.from_float(one_stage.lower) <= exact
    assert exact <= Fraction.from_float(one_stage.upper)
    assert Fraction.from_float(two_stage.lower) <= exact
    assert exact <= Fraction.from_float(two_stage.upper)
    assert one_stage.lookup_count == 2
    assert two_stage.lookup_count == 4


def test_wrong_codebook_hash_is_rejected() -> None:
    model = _exact_codeword_model()
    coefficient = IntervalVector(
        np.ones(4), np.zeros(4), "exact_test_row"
    )
    table = build_scalar_lookup_table(coefficient, model)
    other_stage = ProductCodebookStage(
        0, np.array([[[0.0] * 4, [2.0] * 4]], dtype=np.float64)
    )
    other_model = ResidualVQModel(4, 4, (other_stage,))
    encoding = encode_activation(other_model, np.ones(4))
    try:
        evaluate_scalar_lookup(table, encoding)
    except ValueError as error:
        assert "different codebooks" in str(error)
    else:
        raise AssertionError("mismatched codebook/table did not fail closed")

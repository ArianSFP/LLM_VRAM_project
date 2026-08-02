from __future__ import annotations

from pathlib import Path
from fractions import Fraction
import sys

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from signed_columns import (  # noqa: E402
    ColumnMetadataError,
    build_signed_column_record,
    column_checksum,
    initialize_refinement,
    load_signed_column,
    run_progressive_columns,
    runtime_coefficients,
    runtime_coefficient_intervals,
    schedule_by_runtime_magnitude,
)


MODEL_SHA = "1" * 64
CANDIDATE = 17


def _state(base, metadata, coefficients):
    return initialize_refinement(
        base,
        metadata,
        coefficients,
        coefficient_lower=np.nextafter(coefficients, -np.inf),
        coefficient_upper=np.nextafter(coefficients, np.inf),
        model_sha256=MODEL_SHA,
        candidate_id=CANDIDATE,
    )


def _record(values, expert, coordinate):
    return build_signed_column_record(
        values,
        values,
        values,
        model_sha256=MODEL_SHA,
        candidate_id=CANDIDATE,
        expert_id=expert,
        coordinate_id=coordinate,
    )


def _fixture():
    base = np.array([-0.10, 0.20, -0.35, 0.05])
    columns = np.array(
        [
            [
                [0.50, -0.10, 0.30, -0.20],
                [-0.40, 0.20, 0.05, 0.10],
                [0.10, -0.50, 0.25, 0.30],
            ],
            [
                [0.20, 0.30, -0.20, -0.10],
                [-0.10, 0.40, 0.10, -0.25],
                [0.35, -0.15, 0.20, 0.05],
            ],
        ],
        dtype=np.float64,
    )
    coefficients = np.array([[0.8, -0.7, 0.25], [-0.4, 0.5, 0.9]])
    metadata = np.nextafter(np.abs(columns), np.inf)
    return base, columns, coefficients, metadata


def test_progressive_signed_columns_and_remaining_tail_contain_exact_margin():
    base, columns, coefficients, metadata = _fixture()
    exact = base + np.einsum("ei,eiv->v", coefficients, columns)
    maxima = np.max(metadata, axis=2)
    order = schedule_by_runtime_magnitude(coefficients, maxima)
    state = _state(base, metadata, coefficients)
    assert np.all(state.lower <= exact)
    assert np.all(exact <= state.upper)
    previous_radius = state.remaining_radius.copy()
    for expert, coordinate in order:
        record = _record(columns[expert, coordinate], expert, coordinate)
        state = load_signed_column(
            state,
            expert,
            coordinate,
            record,
            expected_checksum=record.checksum,
        )
        assert np.all(state.lower <= exact)
        assert np.all(exact <= state.upper)
        assert np.all(state.remaining_radius <= previous_radius)
        previous_radius = state.remaining_radius
    assert np.max(state.upper - state.lower) < 1e-12
    np.testing.assert_allclose(state.centre, exact, rtol=0.0, atol=2e-15)


def test_runtime_coefficients_and_progression_eliminate_only_strict_margins():
    weights = np.array([0.5, -0.25])
    activations = np.array([[2.0, -1.0], [4.0, 2.0]])
    coefficients = runtime_coefficients(weights, activations)
    np.testing.assert_array_equal(coefficients, [[1.0, -0.5], [-1.0, -0.5]])
    columns = np.array(
        [
            [[1.0, 0.0, -1.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    metadata = np.nextafter(np.abs(columns), np.inf)
    _, steps = run_progressive_columns(
        np.zeros(3),
        columns,
        metadata,
        coefficients,
        ((0, 0), (1, 0), (0, 1), (1, 1)),
        competitor_ids=(11, 12, 13),
        checkpoints=(0, 1, 2, 4),
    )
    # Exact equality remains ambiguous; only a strictly positive lower clears.
    assert 12 in steps[-1].survivor_ids
    assert 11 not in steps[-1].survivor_ids


def test_loaded_column_must_match_authenticated_magnitude_and_checksum():
    base, columns, coefficients, metadata = _fixture()
    state = _state(base, metadata, coefficients)
    record = _record(columns[0, 0], 0, 0)
    with pytest.raises(ColumnMetadataError, match="checksum"):
        load_signed_column(state, 0, 0, record, expected_checksum="0" * 64)
    bad = columns[0, 0].copy()
    bad[2] = metadata[0, 0, 2] * 2.0
    bad_record = _record(bad, 0, 0)
    with pytest.raises(ColumnMetadataError, match="exceeds"):
        load_signed_column(state, 0, 0, bad_record, expected_checksum=bad_record.checksum)


def test_schedule_uses_signed_runtime_coefficient_magnitude_with_stable_ties():
    coefficients = np.array([[-2.0, 1.0], [1.0, -1.0]])
    maxima = np.array([[1.0, 3.0], [3.0, 0.5]])
    assert schedule_by_runtime_magnitude(coefficients, maxima) == (
        (0, 1),
        (1, 0),
        (0, 0),
        (1, 1),
    )


def test_runtime_coefficient_products_have_outward_intervals():
    weights = np.array([0.1, -0.3])
    activations = np.array([[0.2, -0.7], [0.6, 0.9]])
    nominal, lower, upper = runtime_coefficient_intervals(weights, activations)
    for expert, (weight, row) in enumerate(zip(weights, activations, strict=True)):
        for coordinate, value in enumerate(row):
            exact = Fraction.from_float(float(weight)) * Fraction.from_float(float(value))
            assert Fraction.from_float(float(lower[expert, coordinate])) <= exact
            assert exact <= Fraction.from_float(float(upper[expert, coordinate]))


def test_wrong_within_envelope_column_identity_is_rejected():
    base, columns, coefficients, metadata = _fixture()
    state = _state(base, metadata, coefficients)
    wrong = build_signed_column_record(
        -columns[0, 0],
        -columns[0, 0],
        -columns[0, 0],
        model_sha256=MODEL_SHA,
        candidate_id=CANDIDATE + 1,
        expert_id=0,
        coordinate_id=0,
    )
    with pytest.raises(ColumnMetadataError, match="identity"):
        load_signed_column(state, 0, 0, wrong, expected_checksum=wrong.checksum)

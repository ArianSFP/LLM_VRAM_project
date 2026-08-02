from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from src.progressive_directional_rows import (
    EXACT_STAGE,
    DirectionalAccountingError,
    DirectionalContainmentError,
    DirectionalReconstructionError,
    DirectionalRowError,
    build_progressive_directional_rows,
    directional_payload_bytes_per_row,
    evaluate_layer_directional_rows,
)


def _exact_rows() -> np.ndarray:
    return np.array(
        [
            [
                [1.0, -0.375, 0.125, 2.25, -1.75],
                [-0.5, 0.75, 1.25, -2.0, 0.0625],
            ],
            [
                [-1.125, 0.25, 0.5, 1.75, -0.875],
                [0.375, -1.5, 2.5, 0.125, -0.25],
            ],
        ],
        dtype=np.float64,
    )


def test_d4_d6_and_exact_rows_reconstruct_and_nest() -> None:
    exact = _exact_rows()
    rows = build_progressive_directional_rows(exact)

    for stage, bits in ((rows.d4, 4), (rows.d6, 6)):
        assert stage.bits == bits
        reconstructed = stage.codes.astype(np.float64) * stage.scales[..., None]
        assert np.array_equal(stage.decoded_values, reconstructed)
        assert np.all(stage.lower <= exact)
        assert np.all(exact <= stage.upper)
    assert np.all(rows.d4.lower <= rows.d6.lower)
    assert np.all(rows.d6.upper <= rows.d4.upper)
    assert np.array_equal(rows.exact.lower, exact)
    assert np.array_equal(rows.exact.upper, exact)
    assert rows.containment_audit() == {
        "D4_contains_exact": True,
        "D6_contains_exact": True,
        "D6_nested_in_D4": True,
        "exact_nested_in_D6": True,
        "exact_reconstruction": True,
        "stage_order": ("D4", "D6", EXACT_STAGE),
    }


def test_random_and_zero_rows_remain_nested() -> None:
    generator = np.random.default_rng(20260802)
    for exact in (
        np.zeros((3, 2, 17), dtype=np.float64),
        generator.normal(size=(4, 3, 31)).astype(np.float64),
        generator.uniform(-1.0e-8, 1.0e-8, size=(2, 4, 13)).astype(np.float64),
    ):
        rows = build_progressive_directional_rows(exact)
        assert np.all(rows.d4.lower <= exact)
        assert np.all(exact <= rows.d4.upper)
        assert np.all(rows.d4.lower <= rows.d6.lower)
        assert np.all(rows.d6.lower <= exact)
        assert np.all(exact <= rows.d6.upper)
        assert np.all(rows.d6.upper <= rows.d4.upper)


def test_inherited_complete_row_byte_accounting() -> None:
    assert directional_payload_bytes_per_row("D4", 512) == 264
    assert directional_payload_bytes_per_row("D6", 512) == 392
    assert directional_payload_bytes_per_row(EXACT_STAGE, 512) == 8192
    assert directional_payload_bytes_per_row("D4", 5) == math.ceil(20 / 8) + 8
    assert directional_payload_bytes_per_row("D6", 5) == math.ceil(30 / 8) + 8


def test_layer_signed_effect_applies_route_weight_exactly_once() -> None:
    exact = _exact_rows()
    rows = build_progressive_directional_rows(exact)
    x_down = np.array(
        [[0.25, -1.0, 2.0, 0.5, -0.75], [1.0, 2.0, -0.5, 0.25, 1.5]],
        dtype=np.float32,
    )
    route_weights = np.array([0.2, 0.8], dtype=np.float64)
    geometry = evaluate_layer_directional_rows(38, rows, x_down, route_weights)

    expert_dots = np.sum(exact * x_down[None, :, :], axis=-1)
    expected = np.sum(expert_dots * route_weights[None, :], axis=1)
    incorrectly_weighted_twice = np.sum(
        expert_dots * np.square(route_weights)[None, :], axis=1
    )
    assert np.array_equal(geometry.exact.exact_contribution, expected)
    assert not np.allclose(expected, incorrectly_weighted_twice)
    for stage in (geometry.d4, geometry.d6, geometry.exact):
        assert stage.route_weight_applications == 1
        assert np.all(stage.lower <= expected)
        assert np.all(expected <= stage.upper)
        assert stage.logical_bytes_per_competitor == (
            2 * directional_payload_bytes_per_row(stage.stage, 5)
        )
        assert stage.macs_per_competitor == 10
    assert np.all(geometry.d4.lower <= geometry.d6.lower)
    assert np.all(geometry.d6.upper <= geometry.d4.upper)
    assert np.array_equal(geometry.exact.lower, expected)
    assert np.array_equal(geometry.exact.upper, expected)
    assert np.array_equal(geometry.exact.radius, np.zeros_like(expected))


def test_exact_directional_fallback_collapses_every_interval() -> None:
    rows = build_progressive_directional_rows(_exact_rows())
    geometry = evaluate_layer_directional_rows(
        39,
        rows,
        np.ones((2, 5), dtype=np.float32),
        np.array([0.4, 0.6], dtype=np.float64),
    )
    assert np.array_equal(geometry.exact.centre, geometry.exact.exact_contribution)
    assert np.array_equal(geometry.exact.lower, geometry.exact.upper)
    assert np.count_nonzero(geometry.exact.radius) == 0


def test_code_scale_reconstruction_mismatch_fails_closed() -> None:
    rows = build_progressive_directional_rows(_exact_rows())
    tampered = np.array(rows.d4.decoded_values, copy=True)
    tampered.flat[0] = np.nextafter(tampered.flat[0], np.inf)
    with pytest.raises(DirectionalReconstructionError):
        replace(rows.d4, decoded_values=tampered)


def test_byte_or_mac_accounting_mismatch_fails_closed() -> None:
    rows = build_progressive_directional_rows(_exact_rows())
    with pytest.raises(DirectionalAccountingError):
        replace(
            rows.d4,
            incremental_payload_bytes_per_row=(
                rows.d4.incremental_payload_bytes_per_row + 1
            ),
        )
    with pytest.raises(DirectionalAccountingError):
        replace(rows.d6, macs_per_row=rows.d6.macs_per_row + 1)


def test_shape_nonfinite_and_negative_weight_inputs_fail_closed() -> None:
    rows = build_progressive_directional_rows(_exact_rows())
    with pytest.raises(DirectionalRowError):
        build_progressive_directional_rows(np.array([[1.0, np.nan]]))
    with pytest.raises(DirectionalRowError, match="dtype float64"):
        build_progressive_directional_rows(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(DirectionalRowError, match="dtype float32"):
        evaluate_layer_directional_rows(
            38,
            rows,
            np.ones((2, 5), dtype=np.float64),
            np.array([0.2, 0.8], dtype=np.float64),
        )
    with pytest.raises(DirectionalRowError):
        evaluate_layer_directional_rows(
            38,
            rows,
            np.ones((2, 4), dtype=np.float32),
            np.array([0.2, 0.8], dtype=np.float64),
        )
    with pytest.raises(DirectionalRowError):
        evaluate_layer_directional_rows(
            38,
            rows,
            np.ones((2, 5), dtype=np.float32),
            np.array([-0.2, 1.2], dtype=np.float64),
        )


def test_tampered_layer_radius_and_exact_interval_fail_closed() -> None:
    rows = build_progressive_directional_rows(_exact_rows())
    geometry = evaluate_layer_directional_rows(
        38,
        rows,
        np.ones((2, 5), dtype=np.float32),
        np.array([0.5, 0.5], dtype=np.float64),
    )
    with pytest.raises(DirectionalContainmentError):
        replace(geometry.d4, radius=np.zeros_like(geometry.d4.radius))
    widened = np.array(geometry.exact.upper, copy=True)
    widened[0] = np.nextafter(widened[0], np.inf)
    with pytest.raises((DirectionalContainmentError, DirectionalReconstructionError)):
        replace(geometry.exact, upper=widened)

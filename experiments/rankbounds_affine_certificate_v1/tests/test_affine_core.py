from __future__ import annotations

import numpy as np
import pytest

from affine_core import (
    evaluate_quantized_core,
    evaluate_shared_affine_core,
    exact_spectral_norm_upper,
    frobenius_norm_upper,
    power_iteration_upper_bound,
    quantize_int16_row_scaled,
    safe_operator_norm,
    shared_core_operators,
)


def _orthonormal(rng: np.random.Generator, rows: int, columns: int) -> np.ndarray:
    if columns == 0:
        return np.empty((rows, 0), dtype=np.float64)
    q, _ = np.linalg.qr(rng.standard_normal((rows, columns)), mode="reduced")
    return q


def test_safe_norm_methods_upper_bound_exact_spectral_norm() -> None:
    matrix = np.array([[3.0, 4.0], [-2.0, 5.0], [1.0, -7.0]])
    truth = np.linalg.svd(matrix, compute_uv=False)[0]
    exact = exact_spectral_norm_upper(matrix)
    frobenius = frobenius_norm_upper(matrix)
    small = safe_operator_norm(matrix, method="exact_small_matrix")
    assert exact.value >= truth
    assert small.value >= truth
    assert frobenius.value >= truth
    assert frobenius.value >= exact.raw_estimate


def test_ordinary_power_iteration_is_rejected_as_upper_bound() -> None:
    with pytest.raises(ValueError, match="lower estimate"):
        power_iteration_upper_bound(np.eye(3))
    with pytest.raises(ValueError, match="power iteration"):
        safe_operator_norm(np.eye(3), method="power_iteration")  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", range(8))
def test_shared_core_exact_decomposition_and_cross_containment(seed: int) -> None:
    rng = np.random.default_rng(seed)
    residual = rng.standard_normal((7, 5))
    p = _orthonormal(rng, 5, 3)
    g = _orthonormal(rng, 7, 2)
    x = rng.standard_normal(5)
    a = rng.standard_normal(7)
    result = evaluate_shared_affine_core(
        residual, x, a, p, g, norm_method="exact_svd"
    )
    reconstructed = (
        result.signed_core_centre
        + result.exact_cross_input
        + result.exact_cross_output
        + result.exact_cross_bilinear
    )
    assert reconstructed == pytest.approx(result.exact_scalar, abs=2e-12)
    assert abs(result.exact_cross_input) <= result.cross_input_radius
    assert abs(result.exact_cross_output) <= result.cross_output_radius
    assert abs(result.exact_cross_bilinear) <= result.cross_bilinear_radius
    assert (
        abs(result.exact_residual_from_centre)
        <= result.total_cross_radius
    )
    assert result.contained
    assert result.containment_slack >= -1e-12


def test_full_shared_bases_make_cross_radius_numerically_zero() -> None:
    rng = np.random.default_rng(10)
    residual = rng.standard_normal((4, 3))
    p = np.eye(3)
    g = np.eye(4)
    result = evaluate_shared_affine_core(
        residual,
        rng.standard_normal(3),
        rng.standard_normal(4),
        p,
        g,
        norm_method="frobenius",
    )
    assert result.signed_core_centre == pytest.approx(
        result.exact_scalar, abs=2e-14
    )
    assert result.total_cross_radius < 1e-12
    assert result.contained


def test_zero_rank_core_reduces_to_independent_full_tail_bound() -> None:
    residual = np.array([[1.0, 2.0], [-3.0, 4.0]])
    x = np.array([0.5, -2.0])
    a = np.array([1.5, 0.25])
    result = evaluate_shared_affine_core(
        residual,
        x,
        a,
        np.empty((2, 0)),
        np.empty((2, 0)),
        norm_method="exact_svd",
    )
    assert result.signed_core_centre == 0.0
    assert result.exact_cross_input == 0.0
    assert result.exact_cross_output == 0.0
    assert result.exact_cross_bilinear == pytest.approx(
        result.exact_scalar
    )
    assert result.contained


def test_shared_core_operator_shapes() -> None:
    residual = np.arange(24, dtype=np.float64).reshape(6, 4)
    p = np.eye(4)[:, :2]
    g = np.eye(6)[:, :3]
    operators = shared_core_operators(residual, p, g)
    assert operators.core.shape == (3, 2)
    assert operators.gtr_qp.shape == (3, 4)
    assert operators.qg_rp.shape == (6, 2)
    assert operators.qg_r_qp.shape == (6, 4)


def test_quantized_core_storage_error_is_contained() -> None:
    rng = np.random.default_rng(91)
    residual = 100.0 * rng.standard_normal((9, 6))
    p = _orthonormal(rng, 6, 4)
    g = _orthonormal(rng, 9, 5)
    x = rng.standard_normal(6)
    a = rng.standard_normal(9)
    result = evaluate_quantized_core(
        residual,
        x,
        a,
        p,
        g,
        norm_method="exact_svd",
        storage_norm_method="frobenius",
    )
    assert (
        abs(result.exact_core_storage_error)
        <= result.core_storage_error_radius
    )
    assert (
        abs(result.exact_residual_from_quantized_centre)
        <= result.total_radius
    )
    assert result.contained


def test_row_scaled_int16_is_exact_for_zero_rows_and_bounded_for_nonzero() -> None:
    matrix = np.array([[0.0, 0.0, 0.0], [1.0, -0.4, 0.2]])
    stored = quantize_int16_row_scaled(matrix)
    np.testing.assert_array_equal(stored.reconstructed[0], np.zeros(3))
    assert stored.scales[0] == 0.0
    assert stored.maximum_absolute_error <= stored.scales[1] / 2 + 1e-15


def test_nonorthonormal_basis_is_rejected() -> None:
    with pytest.raises(ValueError, match="orthogonality defect"):
        evaluate_shared_affine_core(
            np.eye(2),
            np.ones(2),
            np.ones(2),
            np.array([[1.0], [1.0]]),
            np.eye(2),
        )

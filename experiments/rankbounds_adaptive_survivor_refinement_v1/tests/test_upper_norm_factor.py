from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from upper_norm_factor import (  # noqa: E402
    UpperFactorError,
    build_upper_factor,
    composite_upper_radius,
    correction_envelope,
    evaluate_upper_factor,
    factor_positive_residual_again,
    fit_nonnegative_core,
    nonnegative_matvec_upper,
    upper_factor_radius,
    verify_elementwise_domination,
)


def _matrix() -> np.ndarray:
    return np.array(
        [
            [1.0, 0.0, 4.0, 0.5],
            [2.0, 3.0, 0.0, 1.0],
            [0.0, 0.25, 5.0, 2.0],
            [7.0, 1.0, 0.5, 0.0],
            [1.5, 2.5, 3.5, 4.5],
        ],
        dtype=np.float64,
    )


@pytest.mark.parametrize("sparse", [0, 1, 2, 4])
def test_upper_factor_dominates_entrywise_and_runtime_query(sparse: int) -> None:
    n = _matrix()
    factor = build_upper_factor(n, 2, sparse_corrections=sparse, iterations=15)
    verify_elementwise_domination(n, factor)
    result = evaluate_upper_factor(n, factor, [0.5, 2.0, 1.0, 3.0])
    assert result.containment_failures == 0
    assert np.all(result.inflation_ratio >= 1.0)


def test_sparse_corrections_repair_an_underestimating_core() -> None:
    n = _matrix()
    core = fit_nonnegative_core(n, 1, method="rank_one")
    assert np.any(core.product_lower < n)
    factor = build_upper_factor(n, 1, method="rank_one", sparse_corrections=2)
    envelope = correction_envelope(factor)
    assert np.all(core.product_lower + envelope >= n)


def test_row_remainder_max_is_loose_but_sound() -> None:
    n = _matrix()
    factor = build_upper_factor(n, 1, method="rank_one", sparse_corrections=0)
    bound = upper_factor_radius(factor, np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.all(bound >= n[:, 0])
    assert np.any(bound > n[:, 0])


def test_identity_core_has_only_arithmetic_violation_and_is_sound() -> None:
    n = _matrix()
    factor = build_upper_factor(
        n, n.shape[1], method="identity", sparse_corrections=4, iterations=0
    )
    result = evaluate_upper_factor(n, factor, np.ones(n.shape[1]))
    assert result.containment_failures == 0


def test_second_upper_factor_dominates_first_positive_residual() -> None:
    n = _matrix()
    first = fit_nonnegative_core(n, 1, method="rank_one")
    composite = factor_positive_residual_again(
        n, first, 1, sparse_corrections=1, iterations=10
    )
    query = np.array([0.5, 2.0, 1.0, 3.0])
    bound = composite_upper_radius(composite, query)
    assert np.all(bound >= n @ query)


def test_tampered_upper_factor_is_rejected() -> None:
    n = _matrix()
    factor = build_upper_factor(n, 1, method="rank_one", sparse_corrections=0)
    factor.row_remainder_max[:] = 0.0
    with pytest.raises(UpperFactorError, match="domination failed"):
        verify_elementwise_domination(n, factor)


def test_invalid_negative_matrix_and_query_fail_closed() -> None:
    with pytest.raises(UpperFactorError):
        build_upper_factor([[-1.0]], 1)
    factor = build_upper_factor([[1.0, 2.0]], 1, method="rank_one")
    with pytest.raises(UpperFactorError):
        upper_factor_radius(factor, [-1.0, 2.0])


def test_nonnegative_matvec_upper_accounts_for_product_underflow() -> None:
    eta = np.nextafter(np.float64(0.0), np.float64(np.inf))
    matrix = np.full((1, 8), eta, dtype=np.float64)
    query = np.full(8, 0.5, dtype=np.float64)
    # The real-valued dot is four minimum subnormals even if every individual
    # binary64 product underflows to zero.
    upper = nonnegative_matvec_upper(matrix, query)
    assert upper[0] >= 4.0 * eta

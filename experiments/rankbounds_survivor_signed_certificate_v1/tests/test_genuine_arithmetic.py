from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from genuine_validation import (  # noqa: E402
    nonnegative_matmul_upper,
    nonnegative_product_upper,
    nonnegative_sum_upper,
    signed_reduction_error_upper,
)


def _f(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def test_nonnegative_reductions_dominate_exact_binary64_reals() -> None:
    values = np.array(
        [0.0026387423276901245, 928029696.0, 5.184647307032719e-7, 0.000912119634449482]
    )
    exact = sum((_f(value) for value in values), Fraction(0))
    upper = float(nonnegative_sum_upper(values))
    assert _f(upper) >= exact

    tiny_product = _f(np.nextafter(0.0, 1.0)) * _f(0.5)
    product_upper = float(
        nonnegative_product_upper(np.nextafter(0.0, 1.0), 0.5)
    )
    assert _f(product_upper) >= tiny_product


def test_nonnegative_matmul_upper_contains_every_exact_entry() -> None:
    left = np.array([[0.1, 2.0**-1022, 3.0], [4.0, 5.0, 6.0]])
    right = np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    upper = nonnegative_matmul_upper(left, right)
    for row in range(left.shape[0]):
        for column in range(right.shape[1]):
            exact = sum(
                (
                    _f(left[row, coordinate]) * _f(right[coordinate, column])
                    for coordinate in range(left.shape[1])
                ),
                Fraction(0),
            )
            assert _f(upper[row, column]) >= exact


def test_signed_blas_error_budget_covers_exact_cancellation() -> None:
    left = np.array([2.0**53, 1.0, -(2.0**53), 2.0**-1074])
    right = np.array([1.0, 1.0, 1.0, 0.5])
    nominal = float(np.dot(left, right))
    exact = sum(
        (_f(a) * _f(b) for a, b in zip(left, right, strict=True)), Fraction(0)
    )
    magnitude = float(
        nonnegative_sum_upper(nonnegative_product_upper(np.abs(left), np.abs(right)))
    )
    error = float(signed_reduction_error_upper(magnitude, 2 * left.size + 1))
    nominal_fraction = _f(nominal)
    assert nominal_fraction - _f(error) <= exact <= nominal_fraction + _f(error)

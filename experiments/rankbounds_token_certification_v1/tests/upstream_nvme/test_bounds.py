from __future__ import annotations

from fractions import Fraction
import unittest

import numpy as np

from rankbounds_nvme.bounds import (
    _matrix_product_error,
    _matvec_rounding_error,
    evaluate_rank_bound,
    exact_residual_row_fallback,
    nonnegative_matrix_product_upper,
    nonnegative_matvec_upper,
    nonnegative_product_upper,
    nonnegative_sum_upper,
    orthogonality_defect_upper,
    orthonormalize,
    quantize_coefficients,
    row_norm_upper,
    routed_aggregate_bound,
    vector_norm_upper,
)


class BoundTests(unittest.TestCase):
    def test_rounding_error_is_zero_for_provably_zero_dot_products(self):
        matrix = np.array(
            [
                [0.0, -0.0, 0.0],
                [1.0, 0.0, -2.0],
                [0.0, 3.0, 0.0],
            ],
            dtype=np.float64,
        )
        vector = np.array([-7.0, 0.0, 5.0], dtype=np.float64)

        error = _matvec_rounding_error(matrix, vector)

        self.assertEqual(float(error[0]), 0.0)
        self.assertGreater(float(error[1]), 0.0)
        self.assertEqual(float(error[2]), 0.0)

    def test_product_error_is_zero_for_provably_zero_entries(self):
        left = np.array(
            [[0.0, -0.0], [2.0, 0.0]], dtype=np.float64
        )
        right = np.array(
            [[4.0, 0.0], [0.0, 3.0]], dtype=np.float64
        )

        error = _matrix_product_error(left, right)

        self.assertEqual(float(error[0, 0]), 0.0)
        self.assertEqual(float(error[0, 1]), 0.0)
        self.assertGreater(float(error[1, 0]), 0.0)
        self.assertEqual(float(error[1, 1]), 0.0)

    def setUp(self) -> None:
        rng = np.random.default_rng(20260729)
        self.w8 = rng.normal(scale=0.2, size=(9, 12))
        self.w0 = np.round(self.w8 * 4.0) / 4.0
        self.residual = self.w8 - self.w0
        self.x = rng.normal(size=12)
        self.full_basis = orthonormalize(rng.normal(size=(12, 12)))

    def test_quantized_metadata_error_contains_true_coefficients(self) -> None:
        coefficients = self.residual @ self.full_basis[:, :4]
        for bits in (4, 8, 16, 32):
            with self.subTest(bits=bits):
                quantized = quantize_coefficients(coefficients, bits)
                self.assertTrue(
                    np.all(
                        np.abs(coefficients - quantized.decoded)
                        <= quantized.error
                    )
                )

    def test_primitive_upward_sum_contains_exact_float_sum(self) -> None:
        values = [
            1.021164675764882,
            1.6970217783744206,
            1.4950089015693346,
            1.741294216281608,
        ]
        exact = sum((Fraction.from_float(value) for value in values), Fraction())
        upper = float(nonnegative_sum_upper(*values))
        self.assertGreaterEqual(Fraction.from_float(upper), exact)

    def test_primitive_upward_product_contains_exact_float_product(self) -> None:
        values = [1.0000000000000002, 1.9999999999999998, 3.141592653589793]
        exact = Fraction(1)
        for value in values:
            exact *= Fraction.from_float(value)
        upper = float(nonnegative_product_upper(*values))
        self.assertGreaterEqual(Fraction.from_float(upper), exact)

    def test_signed_beta_perturbations_use_absolute_matvec_bound(self) -> None:
        basis = np.array([[1.0, -9e-11], [0.0, 1.0]])
        component_error = np.ones(2)
        admissible_signed_error = np.array([1.0, -1.0])
        claimed = vector_norm_upper(
            nonnegative_matvec_upper(np.abs(basis), component_error)
        )
        actual = float(np.linalg.norm(basis @ admissible_signed_error))
        self.assertGreaterEqual(claimed, actual)

    def test_orthogonality_defect_upper_contains_exact_frobenius(self) -> None:
        basis = np.array([[1.0, -9e-11], [0.0, 1.0]])
        rank = basis.shape[1]
        exact_squared = Fraction()
        for row in range(rank):
            for column in range(rank):
                entry = sum(
                    (
                        Fraction.from_float(float(basis[index, row]))
                        * Fraction.from_float(float(basis[index, column]))
                        for index in range(basis.shape[0])
                    ),
                    Fraction(),
                )
                if row == column:
                    entry -= 1
                exact_squared += entry * entry
        upper = orthogonality_defect_upper(basis)
        self.assertGreaterEqual(
            Fraction.from_float(upper) ** 2, exact_squared
        )

    def test_subnormal_norm_and_dot_uppers_do_not_underflow(self) -> None:
        smallest = float(np.nextafter(0.0, 1.0))
        vector = np.full(4, smallest)
        exact_norm = Fraction.from_float(smallest) * 2
        self.assertGreaterEqual(
            Fraction.from_float(vector_norm_upper(vector)), exact_norm
        )
        self.assertGreaterEqual(
            Fraction.from_float(float(row_norm_upper(vector[None, :])[0])),
            exact_norm,
        )

        left = np.full((1, 8), smallest)
        right = np.full(8, 0.25)
        exact_dot = (
            Fraction.from_float(smallest)
            * Fraction.from_float(0.25)
            * 8
        )
        dot_upper = float(nonnegative_matvec_upper(left, right)[0])
        matrix_upper = float(
            nonnegative_matrix_product_upper(left, right[:, None])[0, 0]
        )
        self.assertGreaterEqual(Fraction.from_float(dot_upper), exact_dot)
        self.assertGreaterEqual(Fraction.from_float(matrix_upper), exact_dot)

    def test_underflowed_stored_metadata_scale_decodes_consistently(self) -> None:
        coefficients = np.array([[1e-320]], dtype=np.float64)
        quantized = quantize_coefficients(coefficients, 8)
        self.assertEqual(float(quantized.row_scales[0]), 0.0)
        self.assertEqual(float(quantized.decoded[0, 0]), 0.0)
        self.assertGreaterEqual(
            float(quantized.error[0, 0]), float(abs(coefficients[0, 0]))
        )

    def test_float32_metadata_overflow_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            quantize_coefficients(np.array([[1e54]]), 32)

    def test_intervals_contain_float64_reference(self) -> None:
        reference = self.w0 @ self.x + self.residual @ self.x
        previous_rho = None
        for rank in (0, 4, 8, 12):
            with self.subTest(rank=rank):
                result = evaluate_rank_bound(
                    self.w0,
                    self.residual,
                    self.x,
                    self.full_basis[:, :rank],
                    8,
                    target=np.float32,
                )
                self.assertTrue(np.all(result.seal.lower <= reference))
                self.assertTrue(np.all(reference <= result.seal.upper))
                if previous_rho is not None:
                    self.assertTrue(
                        np.all(result.rho <= previous_rho + 1e-12)
                    )
                previous_rho = result.rho

    def test_no_sealed_value_differs_from_reference_rounding(self) -> None:
        width = 8
        w0 = np.zeros((width, width))
        residual = np.diag(
            np.arange(1, width + 1, dtype=np.float64) / 16.0
        )
        activation = np.arange(1, width + 1, dtype=np.float64) / 8.0
        result = evaluate_rank_bound(
            w0,
            residual,
            activation,
            np.eye(width),
            32,
            target=np.float32,
        )
        reference = np.asarray(
            w0 @ activation + residual @ activation, dtype=np.float32
        )
        self.assertTrue(np.all(result.seal.sealed))
        np.testing.assert_array_equal(
            result.seal.rounded[result.seal.sealed],
            reference[result.seal.sealed],
        )

    def test_exact_fallback_matches_reference(self) -> None:
        result = evaluate_rank_bound(
            self.w0,
            self.residual,
            self.x,
            self.full_basis[:, :4],
            8,
            target=np.float32,
        )
        repaired = exact_residual_row_fallback(
            self.w0, self.residual, self.x, result, target=np.float32
        )
        reference = np.asarray(
            result.y0 + self.residual @ self.x, dtype=np.float32
        )
        np.testing.assert_array_equal(repaired, reference)

    def test_fallback_rejects_target_or_input_mismatch(self) -> None:
        result = evaluate_rank_bound(
            self.w0,
            self.residual,
            self.x,
            self.full_basis[:, :4],
            8,
            target=np.float16,
        )
        with self.assertRaises(ValueError):
            exact_residual_row_fallback(
                self.w0,
                self.residual,
                self.x,
                result,
                target=np.float32,
            )
        changed = self.x.copy()
        changed[0] += 1.0
        with self.assertRaises(ValueError):
            exact_residual_row_fallback(
                self.w0,
                self.residual,
                changed,
                result,
            )
        with self.assertRaises(ValueError):
            exact_residual_row_fallback(
                self.w0,
                self.residual * 2,
                self.x,
                result,
            )

        zero_w0 = np.zeros((2, 2), dtype=np.float64)
        identity = np.eye(2, dtype=np.float64)
        original_x = np.array([1.0, 2.0])
        identity_result = evaluate_rank_bound(
            zero_w0,
            identity,
            original_x,
            identity,
            32,
            target=np.float32,
        )
        with self.assertRaises(ValueError):
            exact_residual_row_fallback(
                zero_w0,
                identity,
                np.array([3.0, 4.0]),
                identity_result,
            )

    def test_fallback_merges_mixed_sealed_and_unresolved_rows(self) -> None:
        w0 = np.array([[1.0, 0.0], [0.0, 0.0]])
        residual = np.array([[0.0, 0.0], [1.0, 0.0]])
        activation = np.array([1.0, 0.0])
        result = evaluate_rank_bound(
            w0,
            residual,
            activation,
            np.empty((2, 0)),
            8,
            target=np.float32,
        )
        np.testing.assert_array_equal(result.seal.sealed, [True, False])
        repaired = exact_residual_row_fallback(
            w0, residual, activation, result
        )
        reference = np.asarray(w0 @ activation + residual @ activation, dtype=np.float32)
        np.testing.assert_array_equal(repaired, reference)

    def test_full_rank_has_negligible_tail(self) -> None:
        result = evaluate_rank_bound(
            self.w0,
            self.residual,
            self.x,
            self.full_basis,
            32,
            target=np.float32,
        )
        self.assertLess(float(np.max(result.tail_error)), 1e-10)

    def test_routed_aggregate_contains_exact_aggregate(self) -> None:
        rng = np.random.default_rng(7)
        centres = rng.normal(size=(8, 17))
        radii = rng.uniform(0.001, 0.01, size=centres.shape)
        perturbation = rng.uniform(-1, 1, size=centres.shape) * radii
        weights = rng.uniform(0, 1, size=8)
        weights /= weights.sum()
        exact = weights @ (centres + perturbation)
        result = routed_aggregate_bound(
            centres, radii, weights, target=np.float32
        )
        self.assertTrue(np.all(result.seal.lower <= exact))
        self.assertTrue(np.all(exact <= result.seal.upper))

    def test_routed_aggregate_rejects_nonfinite_bound_inputs(self) -> None:
        centres = np.ones((2, 3))
        radii = np.full((2, 3), 0.1)
        weights = np.array([0.4, 0.6])
        cases = (
            (np.full_like(centres, np.inf), radii, weights, 0.0),
            (centres, np.full_like(radii, np.inf), weights, 0.0),
            (centres, radii, np.array([np.inf, 0.0]), 0.0),
            (centres, radii, weights, np.inf),
        )
        for bad_centres, bad_radii, bad_weights, envelope in cases:
            with self.subTest(envelope=envelope):
                with self.assertRaises(ValueError):
                    routed_aggregate_bound(
                        bad_centres,
                        bad_radii,
                        bad_weights,
                        arithmetic_envelope=envelope,
                    )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

import numpy as np

from rankbounds_nvme.bounds import evaluate_rank_bound, quantize_coefficients


class NvmeBoundExtensionTests(unittest.TestCase):
    def test_exact_float64_coefficient_control_has_zero_storage_error(self):
        coefficients = np.array(
            [[1.25, -2.5, 3.0], [0.0, np.nextafter(1.0, 2.0), -4.0]],
            dtype=np.float64,
        )
        encoded = quantize_coefficients(coefficients, 64)
        np.testing.assert_array_equal(encoded.decoded, coefficients)
        np.testing.assert_array_equal(encoded.error, np.zeros_like(coefficients))
        self.assertEqual(encoded.payload_bytes, coefficients.size * 8)
        self.assertEqual(encoded.scale_bytes, 0)

    def test_backend_envelope_is_separate_and_included_once(self):
        w0 = np.array([[1.0, -2.0], [0.25, 0.5]])
        residual = np.array([[0.5, -0.25], [0.125, 0.75]])
        activation = np.array([0.6, -0.2])
        basis = np.eye(2)
        without = evaluate_rank_bound(
            w0, residual, activation, basis, 64, target=np.float32
        )
        envelope = np.array([1e-5, 2e-5])
        with_backend = evaluate_rank_bound(
            w0,
            residual,
            activation,
            basis,
            64,
            target=np.float32,
            backend_arithmetic_envelope=envelope,
        )
        np.testing.assert_array_equal(
            with_backend.arithmetic_error, without.arithmetic_error
        )
        np.testing.assert_array_equal(with_backend.backend_error, envelope)
        np.testing.assert_allclose(
            with_backend.radius - without.radius,
            envelope,
            rtol=1e-10,
            atol=np.finfo(np.float64).eps,
        )


if __name__ == "__main__":
    unittest.main()

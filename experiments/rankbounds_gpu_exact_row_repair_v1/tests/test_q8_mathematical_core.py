from __future__ import annotations

import unittest

import numpy as np

from src.lowbit_down import continuous_dense_row_dots, decompose_q8_weights
from src.q8_row_reconstruction import (
    PRECISION_ORDER,
    audit_nested_codebook,
    dequantize_q8,
    nested_code_stage,
    reconstruct_q8_codes,
    split_code_bands,
)


class Q8MathematicalCoreTests(unittest.TestCase):
    def test_complete_signed_codebook_is_nested_and_exact(self) -> None:
        audit = audit_nested_codebook()
        self.assertTrue(audit["complete_int8_codebook"])
        codes = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
        stages = [nested_code_stage(codes, precision) for precision in PRECISION_ORDER]
        self.assertEqual([stage.remaining_radius_units for stage in stages], [31.5, 7.5, 1.5, 0.0])
        for stage in stages:
            self.assertTrue(stage.contains_source())
        for parent, child in zip(stages, stages[1:]):
            self.assertTrue(np.all(parent.lower_units <= child.lower_units))
            self.assertTrue(np.all(child.upper_units <= parent.upper_units))
        np.testing.assert_array_equal(stages[-1].centre_units, codes.astype(np.float64))

    def test_two_bit_bands_reconstruct_negative_codes_and_carries(self) -> None:
        codes = np.asarray([-128, -127, -65, -64, -63, -1, 0, 63, 64, 127], dtype=np.int8)
        bands = split_code_bands(codes)
        rebuilt = reconstruct_q8_codes(
            bands.high2, bands.d4_band54, bands.d6_band32, bands.q8_band10
        )
        np.testing.assert_array_equal(rebuilt, codes)

    def test_source_decomposition_is_exact_for_every_stage(self) -> None:
        rng = np.random.default_rng(20260802)
        codes = rng.integers(-128, 128, size=(3, 16, 32), dtype=np.int16).astype(np.int8)
        scales = rng.choice(
            np.asarray([2.0**-9, 2.0**-5, 0.5, -2.0**-7], dtype=np.float16),
            size=(3, 16),
        ).astype(np.float16)
        scale_bits = scales.view(np.uint16)
        authoritative = dequantize_q8(codes, scale_bits)
        for precision in PRECISION_ORDER:
            decomposition = decompose_q8_weights(codes, scale_bits, precision)
            self.assertTrue(decomposition.exact_source_decomposition)
            np.testing.assert_array_equal(
                decomposition.resident_centre + decomposition.residual_tail,
                authoritative,
            )
        p8 = decompose_q8_weights(codes, scale_bits, "P8")
        self.assertTrue(np.all(p8.residual_tail == 0.0))

    def test_continuous_row_dots_have_expected_shape_and_value(self) -> None:
        weights = np.arange(2 * 16 * 32, dtype=np.float64).reshape(2, 16, 32) / 1024
        activation = np.linspace(-1.0, 1.0, 512, dtype=np.float64)
        actual = continuous_dense_row_dots(weights, activation)
        expected = np.asarray(
            [sum(float(a) * float(b) for a, b in zip(row.reshape(-1), activation)) for row in weights]
        )
        self.assertEqual(actual.shape, (2,))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-14)


if __name__ == "__main__":
    unittest.main()

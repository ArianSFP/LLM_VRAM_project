from __future__ import annotations

import unittest

import numpy as np

from rankbounds_nvme.codecs import CODECS, apply_scales


class CodecTests(unittest.TestCase):
    def setUp(self) -> None:
        self.codes = np.arange(-128, 128, dtype=np.int16).astype(np.int8)

    def test_all_codecs_reconstruct_every_q8_code(self) -> None:
        for name, codec in CODECS.items():
            with self.subTest(codec=name):
                split = codec.split_codes(self.codes)
                np.testing.assert_array_equal(
                    split.reconstructed_units(), self.codes.astype(np.float64)
                )
                self.assertTrue(np.all(split.prefix <= 3))
                self.assertTrue(np.all(split.residual_symbol <= 63))

    def test_real_binary16_scales_reconstruct_exactly(self) -> None:
        scale_bits = np.array(
            [0x0C41, 0x3400, 0xBC00, 0x0001, 0x7BFF], dtype="<u2"
        )
        scales = scale_bits.view("<f2").astype(np.float64)
        codes = np.tile(self.codes[:32], (scale_bits.size, 1))
        for name, codec in CODECS.items():
            with self.subTest(codec=name):
                split = codec.split_codes(codes)
                scaled = apply_scales(split, scales, codes)
                np.testing.assert_array_equal(scaled.reconstructed(), scaled.source)

    def test_packed_byte_accounting_matches_source_q8_0(self) -> None:
        weights = 1_048_576
        blocks = weights // 32
        source_bytes = blocks * 34
        for codec in CODECS.values():
            counts = codec.encoded_bytes(weights, blocks)
            self.assertEqual(counts.total, source_bytes)
            self.assertEqual(counts.base_total, weights // 4 + blocks * 2)
            self.assertEqual(counts.residual_total, weights * 3 // 4)

    def test_residual_ranges(self) -> None:
        trunc = CODECS["high2_trunc"].split_codes(self.codes)
        centred = CODECS["high2_centered"].split_codes(self.codes)
        four = CODECS["four_level_exact_residual"].split_codes(self.codes)
        self.assertEqual(float(trunc.residual_units.min()), 0.0)
        self.assertEqual(float(trunc.residual_units.max()), 63.0)
        self.assertEqual(float(centred.residual_units.min()), -31.5)
        self.assertEqual(float(centred.residual_units.max()), 31.5)
        self.assertEqual(float(four.residual_units.min()), -32.0)
        self.assertEqual(float(four.residual_units.max()), 31.0)


if __name__ == "__main__":
    unittest.main()


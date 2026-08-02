from __future__ import annotations

import unittest

import numpy as np

from src.ambiguity_mask import (
    AmbiguityMaskError,
    assert_survivors_do_not_grow,
    build_ambiguity_mask,
    unpack_ambiguity_mask,
)
from src.rounding_cells import (
    Float32StoreContract,
    float32_bits,
    rounding_cell,
    seal_centres,
    unique_rounding_cell,
)


class RoundingAndMaskTests(unittest.TestCase):
    def test_ties_to_even_midpoint_ownership(self) -> None:
        even = np.float32(1.0)
        odd = np.nextafter(even, np.float32(np.inf), dtype=np.float32)
        even_cell = rounding_cell(even)
        odd_cell = rounding_cell(odd)
        self.assertEqual(even_cell.upper, odd_cell.lower)
        self.assertTrue(even_cell.upper_closed)
        self.assertFalse(odd_cell.lower_closed)
        midpoint = even_cell.upper
        result = unique_rounding_cell(midpoint, midpoint)
        self.assertIsNotNone(result)
        self.assertEqual(float32_bits(result), float32_bits(even))

    def test_signed_zero_and_subnormal_cells(self) -> None:
        smallest = float(np.nextafter(np.float32(0.0), np.float32(np.inf), dtype=np.float32))
        positive = rounding_cell(np.float32(0.0))
        negative = rounding_cell(np.float32(-0.0))
        self.assertEqual(positive.lower, 0.0)
        self.assertEqual(positive.upper, smallest / 2)
        self.assertTrue(positive.upper_closed)
        self.assertEqual(negative.lower, -smallest / 2)
        self.assertFalse(negative.upper_closed)
        crossing = unique_rounding_cell(-smallest / 4, smallest / 4)
        self.assertIsNone(crossing)

    def test_ftz_zero_cell_expands_but_excludes_normal_midpoint(self) -> None:
        contract = Float32StoreContract(ftz=True)
        cell = rounding_cell(np.float32(0.0), contract)
        largest_subnormal = float(
            np.nextafter(np.float32(np.finfo(np.float32).tiny), np.float32(0.0), dtype=np.float32)
        )
        self.assertTrue(cell.contains_interval(0.0, largest_subnormal))
        self.assertFalse(cell.upper_closed)

    def test_infinity_cells_and_wide_finite_interval(self) -> None:
        positive = rounding_cell(np.float32(np.inf))
        negative = rounding_cell(np.float32(-np.inf))
        self.assertEqual(
            float32_bits(unique_rounding_cell(positive.lower, np.inf)),
            float32_bits(np.float32(np.inf)),
        )
        self.assertEqual(
            float32_bits(unique_rounding_cell(-np.inf, negative.upper)),
            float32_bits(np.float32(-np.inf)),
        )
        maximum = float(np.finfo(np.float32).max)
        self.assertIsNone(unique_rounding_cell(-maximum, maximum))

    def test_complete_outward_interval_required(self) -> None:
        cell = rounding_cell(np.float32(1.0))
        clearance = min(1.0 - cell.lower, cell.upper - 1.0)
        result = seal_centres(
            np.asarray([1.0, 1.0]),
            np.asarray([0.9 * clearance, 1.1 * clearance]),
        )
        self.assertTrue(bool(result.sealed[0]))
        self.assertFalse(bool(result.sealed[1]))

    def test_2048_bit_mask_roundtrip_and_growth_detection(self) -> None:
        ambiguous = np.zeros(2048, dtype=bool)
        ambiguous[[0, 7, 8, 1024, 2047]] = True
        mask = build_ambiguity_mask(ambiguous, require_rows=2048)
        self.assertEqual(len(mask.packed_little_endian), 256)
        restored = unpack_ambiguity_mask(mask.packed_little_endian, 2048)
        np.testing.assert_array_equal(restored.ambiguous, ambiguous)
        assert_survivors_do_not_grow(ambiguous, ambiguous & (np.arange(2048) != 7))
        with self.assertRaises(AmbiguityMaskError):
            assert_survivors_do_not_grow(ambiguous, ambiguous | (np.arange(2048) == 9))


if __name__ == "__main__":
    unittest.main()

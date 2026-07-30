from __future__ import annotations

import unittest

import numpy as np

from rankbounds.rounding import (
    local_ulp,
    rounding_cell,
    seal_intervals,
)


class RoundingTests(unittest.TestCase):
    def test_even_cell_includes_midpoint_and_odd_cell_excludes_it(self) -> None:
        even = np.float16(1.0)
        odd = np.nextafter(even, np.float16(np.inf), dtype=np.float16)
        even_cell = rounding_cell(even, np.float16)
        odd_cell = rounding_cell(odd, np.float16)
        self.assertTrue(even_cell.upper_closed)
        self.assertFalse(odd_cell.lower_closed)
        self.assertEqual(even_cell.upper, odd_cell.lower)
        self.assertTrue(
            even_cell.contains_interval(even_cell.upper, even_cell.upper)
        )
        self.assertFalse(
            odd_cell.contains_interval(odd_cell.lower, odd_cell.lower)
        )

    def test_zero_cell_handles_subnormal_ties(self) -> None:
        cell = rounding_cell(np.float32(0.0), np.float32)
        smallest = float(
            np.nextafter(
                np.float32(0.0), np.float32(np.inf), dtype=np.float32
            )
        )
        self.assertEqual(cell.lower, 0.0)
        self.assertEqual(cell.upper, smallest / 2)
        self.assertTrue(cell.upper_closed)
        self.assertTrue(cell.lower_closed)

        negative = rounding_cell(np.float32(-0.0), np.float32)
        self.assertEqual(negative.lower, -smallest / 2)
        self.assertEqual(negative.upper, -0.0)
        self.assertTrue(negative.lower_closed)
        self.assertFalse(negative.upper_closed)

    def test_seal_requires_whole_inclusive_interval(self) -> None:
        cell = rounding_cell(np.float32(1.0), np.float32)
        centre = np.array([1.0, 1.0], dtype=np.float64)
        nearest_boundary = min(1.0 - cell.lower, cell.upper - 1.0)
        inside_radius = nearest_boundary * 0.9
        outside_radius = nearest_boundary * 1.1
        result = seal_intervals(
            centre, np.array([inside_radius, outside_radius]), np.float32
        )
        self.assertTrue(bool(result.sealed[0]))
        self.assertFalse(bool(result.sealed[1]))

    def test_local_ulp_is_positive_for_finite_values(self) -> None:
        for value in (0.0, 1.0, -1.0, 1e-20):
            self.assertGreater(local_ulp(value, np.float32), 0)


if __name__ == "__main__":
    unittest.main()

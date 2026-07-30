from __future__ import annotations

import unittest
import warnings

import numpy as np

from rankbounds_nvme.rounding import (
    local_ulp,
    local_ulps,
    rounding_cell,
    rounding_cells,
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

    def test_exact_positive_zero_interval_seals_without_spurious_expansion(
        self,
    ) -> None:
        result = seal_intervals(
            np.array([0.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.float32,
        )
        self.assertTrue(bool(result.sealed[0]))
        self.assertEqual(float(result.lower[0]), 0.0)
        self.assertEqual(float(result.upper[0]), 0.0)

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

    def test_vectorized_cells_match_scalar_reference(self) -> None:
        # Cover the float16 bit space at a co-prime stride, then add both
        # signed zeros and finite overflow cases explicitly.
        raw = np.arange(0, 1 << 16, 37, dtype=np.uint16)
        targets = raw.view(np.float16)
        targets = targets[np.isfinite(targets)].astype(np.float64)
        centres = np.concatenate(
            (
                targets,
                targets,
                np.array(
                    [
                        0.0,
                        -0.0,
                        float(np.finfo(np.float16).max) * 1.1,
                        -float(np.finfo(np.float16).max) * 1.1,
                    ]
                ),
            )
        )
        ulps = np.asarray(
            [local_ulp(value, np.float16) for value in targets]
        )
        radii = np.concatenate(
            (np.zeros_like(targets), ulps * 0.499, np.zeros(4))
        )
        lower = np.nextafter(centres - radii, -np.inf)
        upper = np.nextafter(centres + radii, np.inf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vectorized = seal_intervals(
                centres,
                radii,
                np.float16,
                lower=lower,
                upper=upper,
            )
        expected_sealed = np.zeros(centres.shape, dtype=bool)
        expected_clearance = np.full(
            centres.shape, -np.inf, dtype=np.float64
        )
        expected_radius_ulps = np.full(
            centres.shape, np.inf, dtype=np.float64
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rounded = np.asarray(centres, dtype=np.float16)
        for index in range(centres.size):
            cell = rounding_cell(rounded[index], np.float16)
            expected_sealed[index] = cell.contains_interval(
                float(lower[index]), float(upper[index])
            )
            expected_clearance[index] = (
                min(
                    centres[index] - cell.lower,
                    cell.upper - centres[index],
                )
                - radii[index]
            )
            ulp = local_ulp(rounded[index], np.float16)
            if np.isfinite(ulp) and ulp > 0:
                expected_radius_ulps[index] = radii[index] / ulp
        np.testing.assert_array_equal(
            vectorized.sealed, expected_sealed
        )
        np.testing.assert_array_equal(
            vectorized.clearance, expected_clearance
        )
        np.testing.assert_array_equal(
            vectorized.radius_ulps, expected_radius_ulps
        )

    def test_rounding_cell_arrays_match_scalar_cells_and_local_ulps(
        self,
    ) -> None:
        raw = np.arange(0, 1 << 16, 41, dtype=np.uint16)
        targets = raw.view(np.float16)
        targets = targets[~np.isnan(targets)]
        cells = rounding_cells(targets, np.float16)
        ulps = local_ulps(targets, np.float16)
        for index, target in enumerate(targets):
            scalar = rounding_cell(target, np.float16)
            self.assertEqual(float(cells.value[index]), scalar.value)
            self.assertEqual(float(cells.lower[index]), scalar.lower)
            self.assertEqual(float(cells.upper[index]), scalar.upper)
            self.assertEqual(
                bool(cells.lower_closed[index]), scalar.lower_closed
            )
            self.assertEqual(
                bool(cells.upper_closed[index]), scalar.upper_closed
            )
            expected_ulp = local_ulp(target, np.float16)
            if np.isfinite(expected_ulp):
                self.assertEqual(float(ulps[index]), expected_ulp)
            else:
                self.assertTrue(np.isinf(ulps[index]))


if __name__ == "__main__":
    unittest.main()

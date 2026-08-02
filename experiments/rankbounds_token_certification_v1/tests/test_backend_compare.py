from __future__ import annotations

import unittest

import numpy as np

from rankbounds_nvme.backend_compare import (
    array_sha256,
    compare_arrays,
    compare_instrumented_runs,
    ulp_distances,
)


class BackendCompareTests(unittest.TestCase):
    def test_adjacent_values_are_one_ulp_across_signs(self):
        for dtype in (np.float16, np.float32):
            values = np.array([-1.0, -0.0, 0.0, 1.0], dtype=dtype)
            toward_positive = np.nextafter(
                values, np.array(np.inf, dtype=dtype)
            )
            distance = ulp_distances(values, toward_positive)
            np.testing.assert_array_equal(distance, np.ones(4, np.uint64))

    def test_array_metrics_and_checksum(self):
        left = np.array([1.0, 2.0, -3.0], dtype=np.float32)
        right = left.copy()
        right[1] = np.nextafter(right[1], np.float32(np.inf))
        result = compare_arrays(left, right)
        self.assertEqual(result.values, 3)
        self.assertEqual(result.max_ulp, 1)
        self.assertAlmostEqual(result.exact_match_fraction, 2 / 3)
        self.assertNotEqual(array_sha256(left), array_sha256(right))

    def test_equivalence_requires_zero_drops_and_matching_output(self):
        values = np.array([0.25, -2.0], dtype=np.float32)
        checksum = array_sha256(values)
        passed = compare_instrumented_runs(
            callback_disabled_token_ids=[1, 2],
            callback_enabled_token_ids=[1, 2],
            callback_disabled_output=values,
            callback_enabled_output=values.copy(),
            callback_disabled_checksum=checksum,
            callback_enabled_checksum=checksum,
            queue_stalls=3,
            dropped_records=0,
        )
        self.assertEqual(passed.status, "pass")
        failed = compare_instrumented_runs(
            callback_disabled_token_ids=[1, 2],
            callback_enabled_token_ids=[1, 2],
            callback_disabled_output=values,
            callback_enabled_output=values.copy(),
            callback_disabled_checksum=checksum,
            callback_enabled_checksum=checksum,
            queue_stalls=0,
            dropped_records=1,
        )
        self.assertEqual(failed.status, "fail")


if __name__ == "__main__":
    unittest.main()

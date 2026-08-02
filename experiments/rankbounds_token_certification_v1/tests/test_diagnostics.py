from __future__ import annotations

import unittest

from rankbounds_nvme.diagnostics import t20_reference_unit_rows


class DiagnosticAuditTests(unittest.TestCase):
    def test_reference_audit_runs_all_mandatory_non_q8_checks(self) -> None:
        rows = t20_reference_unit_rows(seed=20260729)
        by_check = {row["check"]: row for row in rows}
        required = {
            "interval_contains_reference",
            "sealed_value_equals_reference",
            "fallback_equals_reference",
            "aggregate_interval_contains_reference",
            "orthogonality",
            "nonfinite_values",
            "rounding_midpoint_cases",
        }
        self.assertTrue(required <= by_check.keys())
        for check in required:
            self.assertGreater(int(by_check[check]["cases"]), 0)
            self.assertEqual(int(by_check[check]["failures"]), 0)
            self.assertEqual(by_check[check]["status"], "pass")


if __name__ == "__main__":
    unittest.main()


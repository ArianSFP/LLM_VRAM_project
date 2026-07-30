"""Tests for the independent baseline reproducer."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


WORK_DIR = Path(
    r"C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_affine_certificate_v1"
)
SOURCE_DIR = Path(
    r"C:\Users\arian\LLM_VRAM_project\experiments\rankbounds_token_certification_v1"
)
sys.path.insert(0, str(WORK_DIR / "src"))

import baseline_reproduction as br  # noqa: E402


class FailClosedValidatorTests(unittest.TestCase):
    def assert_rejected(self, function, *args, **kwargs) -> None:
        with self.assertRaises(br.ReproductionError):
            function(*args, **kwargs)

    def test_exact_equality_rejects_a_discrepancy(self) -> None:
        self.assert_rejected(br.require_equal, "fact", 31, 32)

    def test_float_tolerance_rejects_a_material_discrepancy(self) -> None:
        self.assert_rejected(br.require_close, "metric", 6.12, 6.119176215231819)

    def test_split_counts_accept_exact_contract(self) -> None:
        sets = {
            "train": {f"tr{i}" for i in range(8)},
            "validation": {f"va{i}" for i in range(4)},
            "test": {f"te{i}" for i in range(4)},
        }
        br.validate_split_counts(sets, br.SPLIT_TOKEN_COUNTS)

    def test_split_overlap_is_rejected(self) -> None:
        sets = {
            "train": {f"tr{i}" for i in range(8)},
            "validation": {"tr0", "va1", "va2", "va3"},
            "test": {f"te{i}" for i in range(4)},
        }
        self.assert_rejected(br.validate_split_counts, sets, br.SPLIT_TOKEN_COUNTS)

    def test_missing_rank_is_rejected(self) -> None:
        self.assert_rejected(br.validate_rank_schedule, (0, 2, 4, 8, 16, 32))

    def test_wrong_scope_is_rejected(self) -> None:
        self.assert_rejected(
            br.validate_scope_contract_values,
            {"final_moe_gate_up_down"},
            {br.EXPECTED_ROUTER_MODE},
            "",
            "",
            br.EXPECTED_FINAL_DOWN_SHA256,
        )

    def test_candidate_error_is_rejected(self) -> None:
        values = {
            (split, rank): (32, 32)
            for split in ("validation", "test")
            for rank in br.RANKS
        }
        values[("test", 64)] = (31, 32)
        self.assert_rejected(br.validate_candidate_stats, values)

    def test_nominal_clearance_error_is_rejected(self) -> None:
        self.assert_rejected(
            br.validate_nominal_stats,
            {0: 2, 64: 3},
            br.EXPECTED_NOMINAL_RANK64,
        )

    def test_nominal_metric_error_is_rejected(self) -> None:
        metrics = dict(br.EXPECTED_NOMINAL_RANK64)
        metrics["mean_nominal_bound"] += 1.0e-6
        self.assert_rejected(br.validate_nominal_stats, {0: 3, 64: 3}, metrics)

    def test_grade_c_presence_is_rejected(self) -> None:
        self.assert_rejected(br.validate_absence, "Grade-C rows", 1)

    def test_cpu_relay_presence_is_rejected(self) -> None:
        self.assert_rejected(br.validate_absence, "CPU relay rows", 1)

    def test_greedy_tie_uses_lowest_token_id(self) -> None:
        logits = np.asarray([1.0, 3.0, 3.0, -2.0], dtype="<f4")
        target, runner, target_value, runner_value, tied = (
            br.greedy_target_and_runner(logits)
        )
        self.assertEqual((target, runner), (1, 2))
        self.assertEqual((target_value, runner_value), (3.0, 3.0))
        self.assertEqual(tied, [1, 2])

    def test_greedy_scan_rejects_non_finite_values(self) -> None:
        self.assert_rejected(
            br.greedy_target_and_runner,
            np.asarray([0.0, np.nan], dtype="<f4"),
        )

    def test_strict_json_rejects_duplicate_keys(self) -> None:
        with tempfile.TemporaryDirectory(dir=WORK_DIR / "tmp") as temporary:
            path = Path(temporary) / "duplicate.json"
            path.write_text('{"x":1,"x":2}\n', encoding="utf-8")
            self.assert_rejected(br.load_json, path)


class GenuineBaselineIntegrationTest(unittest.TestCase):
    def test_real_raw_source_reproduces_all_ten_facts(self) -> None:
        watched = [
            SOURCE_DIR / br.CAPTURE_SET_REL,
            SOURCE_DIR / br.NOMINAL_REL,
            SOURCE_DIR / br.ROOT_SUMMARY_REL,
        ]
        before = {str(path): br.sha256_file(path) for path in watched}
        with tempfile.TemporaryDirectory(dir=WORK_DIR / "tmp") as temporary:
            root = Path(temporary)
            result = br.reproduce(
                source_dir=SOURCE_DIR,
                work_dir=WORK_DIR,
                source_snapshot=WORK_DIR / "provenance/source_before.json",
                run_dir=root / "run",
                artifact_path=root / "artifact.json",
                verify_full_snapshot=False,
            )
            self.assertEqual(result["status"], "pass")
            summary = json.loads((root / "run/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["ten_required_facts_passed"], 10)
            self.assertEqual(summary["ten_required_facts_failed"], 0)
            self.assertEqual(summary["raw_logit_replay"]["positions"], 128)
            self.assertEqual(summary["grade_c_certificate_rows"], 0)
            self.assertEqual(summary["cpu_repair_relay_rows"], 0)
            self.assertTrue(
                all(fact["status"] == "pass" for fact in summary["facts"])
            )
        after = {str(path): br.sha256_file(path) for path in watched}
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from rankbounds_nvme.study_tables import (
    COMMON_KEYS,
    STUDY_TABLE_SCHEMAS,
    create_study_tables,
    write_study_rows,
)


class StudyTableTests(unittest.TestCase):
    def test_required_tables_all_have_operating_point_keys(self):
        required = {
            "trace_coverage.csv",
            "backend_calibration.csv",
            "instrumentation_equivalence.csv",
            "layer_rank_requirements.csv",
            "row_sealing_by_rank.csv",
            "first_seal_waterfall.csv",
            "complete_vector_sealing.csv",
            "gate_up_joint_sealing.csv",
            "down_expert_sealing.csv",
            "down_aggregate_sealing.csv",
            "fallback_distribution.csv",
            "error_budget.csv",
            "traffic_pareto.csv",
            "codec_comparison.csv",
            "basis_comparison.csv",
            "precision_comparison.csv",
            "hard_layers.csv",
            "hard_experts.csv",
            "routing_weight_strata.csv",
            "activation_norm_strata.csv",
            "context_strata.csv",
            "domain_generalisation.csv",
            "expert_balanced_results.csv",
            "oracle_actions.csv",
            "memory_footprint.csv",
            "nvme_io.csv",
            "resource_usage.csv",
            "soundness_audit.csv",
            "failure_reproductions.csv",
            "resume_manifest.csv",
        }
        self.assertEqual(set(STUDY_TABLE_SCHEMAS), required)
        for columns in STUDY_TABLE_SCHEMAS.values():
            self.assertEqual(columns[: len(COMMON_KEYS)], COMMON_KEYS)

    def test_header_only_means_unavailable_and_is_preserved(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            create_study_tables(root)
            for name, columns in STUDY_TABLE_SCHEMAS.items():
                with (root / name).open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.reader(stream))
                self.assertEqual(rows, [list(columns)])
            create_study_tables(root)

    def test_writer_rejects_partial_configuration_key(self):
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "soundness_audit.csv"
            columns = STUDY_TABLE_SCHEMAS[path.name]
            row = {column: "" for column in columns}
            write_study_rows(path, [row])
            row.pop("model_sha256")
            with self.assertRaisesRegex(ValueError, "columns differ"):
                write_study_rows(path, [row])


if __name__ == "__main__":
    unittest.main()

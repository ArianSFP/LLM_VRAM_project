from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from rankbounds_nvme.statistics import (
    CONFIGURATION_KEYS,
    DEFAULT_BOOTSTRAP_REPLICATES,
    StatisticsInputError,
    fallback_concentration_summary,
    first_seal_ranks,
    first_seal_waterfall,
    hard_expert_concentration,
    hard_layer_concentration,
    mark_pareto_frontier,
    occurrence_and_expert_balanced_metrics,
    percentile_summary,
    ranks_for_sealing_targets,
    sequence_cluster_bootstrap,
    validate_configuration_groups,
)


CONFIG = {
    "split": "test",
    "evidence_grade": "genuine_activation_nvme_screening",
    "codec": "high2_centered",
    "basis_method": "activation_pca",
    "coefficient_precision": "float32",
    "target_dtype": "float32",
}


def configured(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame([{**CONFIG, **row} for row in rows])


class ClusterBootstrapTests(unittest.TestCase):
    def test_default_is_deterministic_whole_sequence_bootstrap(self) -> None:
        frame = pd.DataFrame(
            {
                "sequence_id": ["long"] * 100 + ["short"],
                "value": [0.0] * 100 + [1.0],
            }
        )
        first = sequence_cluster_bootstrap(frame, value_col="value")
        second = sequence_cluster_bootstrap(frame, value_col="value")
        self.assertEqual(first, second)
        self.assertEqual(first.replicates, DEFAULT_BOOTSTRAP_REPLICATES)
        self.assertEqual(first.clusters, 2)
        self.assertAlmostEqual(first.estimate, 1.0 / 101.0)
        # Sampling whole clusters admits the all-short and all-long replicates.
        self.assertEqual(first.low, 0.0)
        self.assertEqual(first.high, 1.0)

    def test_ratio_bootstrap_and_single_sequence_interval(self) -> None:
        frame = pd.DataFrame(
            {
                "sequence_id": ["a", "a"],
                "unresolved": [1, 2],
                "rows": [4, 6],
            }
        )
        result = sequence_cluster_bootstrap(
            frame,
            numerator_col="unresolved",
            denominator_col="rows",
            seed=7,
        )
        self.assertEqual(result.estimate, 0.3)
        self.assertEqual(result.low, result.estimate)
        self.assertEqual(result.high, result.estimate)

    def test_rejects_token_level_ambiguity_and_empty_input(self) -> None:
        with self.assertRaisesRegex(StatisticsInputError, "exactly one"):
            sequence_cluster_bootstrap(
                pd.DataFrame({"sequence_id": ["a"], "v": [1.0]}),
                value_col="v",
                statistic=lambda frame: float(frame["v"].mean()),
            )
        with self.assertRaisesRegex(StatisticsInputError, "at least one"):
            sequence_cluster_bootstrap(
                pd.DataFrame(columns=["sequence_id", "v"]),
                value_col="v",
            )


class ConfigurationAndMetricTests(unittest.TestCase):
    def test_mixed_configuration_requires_explicit_label(self) -> None:
        frame = configured([{"value": 1}, {"value": 2}])
        frame.loc[1, "codec"] = "four_level_exact_residual"
        with self.assertRaisesRegex(StatisticsInputError, "explicit label"):
            validate_configuration_groups(frame)
        values = validate_configuration_groups(frame, labeled_by=("codec",))
        self.assertEqual(len(values["codec"]), 2)
        self.assertEqual(tuple(values), CONFIGURATION_KEYS)

    def test_occurrence_weighted_and_expert_balanced_are_distinct(self) -> None:
        frame = configured(
            [
                {
                    "layer": 0,
                    "expert": 1,
                    "rows_unresolved": 100,
                    "rows_evaluated": 100,
                    "total_repair_bytes": 1000,
                    "occurrences": 10,
                },
                {
                    "layer": 0,
                    "expert": 2,
                    "rows_unresolved": 0,
                    "rows_evaluated": 1,
                    "total_repair_bytes": 10,
                    "occurrences": 1,
                },
            ]
        )
        result = occurrence_and_expert_balanced_metrics(
            frame, occurrences_col="occurrences"
        )
        self.assertEqual(result["experts_observed"], 2)
        self.assertAlmostEqual(
            result["occurrence_weighted_unresolved_fraction"], 100 / 101
        )
        self.assertEqual(result["expert_balanced_unresolved_fraction"], 0.5)
        self.assertAlmostEqual(
            result["occurrence_weighted_bytes_per_occurrence"], 1010 / 11
        )
        self.assertEqual(result["expert_balanced_bytes_per_occurrence"], 55.0)

    def test_standard_percentiles(self) -> None:
        summary = percentile_summary(np.arange(101, dtype=np.float64))
        self.assertEqual(summary["count"], 101)
        self.assertEqual(summary["p50"], 50.0)
        self.assertEqual(summary["p90"], 90.0)
        self.assertEqual(summary["p95"], 95.0)
        self.assertEqual(summary["p99"], 99.0)
        self.assertEqual(summary["maximum"], 100.0)


class FirstSealTests(unittest.TestCase):
    def _rows(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for row_index, flags in ((0, (False, True, True)), (1, (False,) * 3)):
            for rank, sealed in zip((0, 4, 8), flags, strict=True):
                rows.append(
                    {
                        "sequence_id": "s1",
                        "token_position": 0,
                        "layer": 0,
                        "expert": 3,
                        "projection": "gate",
                        "row_index": row_index,
                        "rank": rank,
                        "sealed": sealed,
                    }
                )
        return configured(rows)

    def test_first_ranks_and_disjoint_waterfall(self) -> None:
        first = first_seal_ranks(self._rows())
        self.assertEqual(first.loc[0, "first_seal_rank"], 4)
        self.assertTrue(pd.isna(first.loc[1, "first_seal_rank"]))
        waterfall = first_seal_waterfall(self._rows())
        self.assertEqual(waterfall["rows"].tolist(), [0, 1, 0, 1])
        self.assertEqual(waterfall["fraction_of_rows"].sum(), 1.0)
        self.assertEqual(waterfall.iloc[-1]["cumulative_fraction"], 1.0)
        self.assertEqual(
            waterfall.iloc[-1]["first_seal_rank"], "exact_residual_row"
        )

    def test_duplicate_rank_and_nonmonotone_diagnostic_rejected(self) -> None:
        frame = self._rows()
        duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(StatisticsInputError, "duplicate"):
            first_seal_ranks(duplicate)
        frame.loc[
            (frame["row_index"] == 0) & (frame["rank"] == 8), "sealed"
        ] = False
        with self.assertRaisesRegex(StatisticsInputError, "not cumulative"):
            first_seal_ranks(frame, require_monotone=True)

    def test_rank_requirements(self) -> None:
        frame = configured(
            [
                {"rank": 0, "sealed_fraction": 0.0},
                {"rank": 4, "sealed_fraction": 0.5},
                {"rank": 8, "sealed_fraction": 1.0},
            ]
        )
        result = ranks_for_sealing_targets(frame)
        self.assertEqual(result.loc[0, "rank_for_90_percent"], 8)
        self.assertEqual(result.loc[0, "rank_for_99_percent"], 8)
        self.assertEqual(result.loc[0, "rank_for_99_9_percent"], 8)


class ConcentrationAndParetoTests(unittest.TestCase):
    def test_hard_layer_and_expert_concentration(self) -> None:
        frame = configured(
            [
                {
                    "projection": "gate",
                    "layer": 0,
                    "expert": 1,
                    "occurrences": 2,
                    "fallback_bytes": 70,
                },
                {
                    "projection": "gate",
                    "layer": 1,
                    "expert": 2,
                    "occurrences": 1,
                    "fallback_bytes": 20,
                },
                {
                    "projection": "gate",
                    "layer": 2,
                    "expert": 3,
                    "occurrences": 1,
                    "fallback_bytes": 10,
                },
            ]
        )
        layers = hard_layer_concentration(frame)
        self.assertEqual(layers["layer"].tolist(), [0, 1, 2])
        self.assertEqual(layers["difficulty_rank"].tolist(), [1, 2, 3])
        self.assertEqual(
            layers["cumulative_fallback_fraction"].tolist(), [0.7, 0.9, 1.0]
        )
        experts = hard_expert_concentration(frame)
        summary = fallback_concentration_summary(
            experts, top_counts=(1,), top_fractions=(0.10,)
        )
        self.assertEqual(summary["hardest_1_share"], 0.7)
        self.assertEqual(summary["hardest_10_percent_share"], 0.7)

    def test_pareto_frontier_marks_only_nondominated_rows(self) -> None:
        frame = configured(
            [
                {"name": "a", "total_repair_bytes": 10, "sealed_fraction": 0.5},
                {"name": "b", "total_repair_bytes": 20, "sealed_fraction": 0.7},
                {"name": "c", "total_repair_bytes": 15, "sealed_fraction": 0.4},
                {"name": "d", "total_repair_bytes": 20, "sealed_fraction": 0.7},
                {"name": "e", "total_repair_bytes": 30, "sealed_fraction": 0.6},
            ]
        )
        marked = mark_pareto_frontier(frame)
        selected = marked.loc[marked["pareto_optimal"], "name"].tolist()
        self.assertEqual(selected, ["a", "b", "d"])


if __name__ == "__main__":
    unittest.main()

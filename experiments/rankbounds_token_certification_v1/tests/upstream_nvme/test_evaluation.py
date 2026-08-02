from __future__ import annotations

import unittest

import numpy as np

from rankbounds_nvme.bounds import orthonormalize
from rankbounds_nvme.evaluation import (
    bootstrap_unresolved_fraction,
    evaluate_aggregate_occurrence,
    evaluate_projection_occurrence,
    expert_balanced_unresolved_fraction,
    first_seal_stage_rows,
    unresolved_t06_row,
)


class EvaluationTests(unittest.TestCase):
    def _occurrences(self):
        rng = np.random.default_rng(42)
        occurrences = []
        for index, sequence in enumerate(("a", "a", "b", "c")):
            w8 = rng.normal(scale=0.1, size=(6, 8))
            w0 = np.round(w8 * 4) / 4
            residual = w8 - w0
            activation = rng.normal(size=8)
            basis = orthonormalize(rng.normal(size=(8, 4)))
            occurrences.append(
                evaluate_projection_occurrence(
                    sequence_id=sequence,
                    layer=index % 2,
                    expert=index,
                    projection_metric="gate",
                    w0=w0,
                    residual=residual,
                    activation=activation,
                    basis=basis,
                    coefficient_precision=8,
                    target=np.float32,
                )
            )
        return occurrences

    def test_occurrence_audits_and_t06_aggregation(self) -> None:
        occurrences = self._occurrences()
        self.assertTrue(all(item.interval_failures == 0 for item in occurrences))
        self.assertTrue(all(item.sealed_failures == 0 for item in occurrences))
        self.assertTrue(all(item.fallback_failures == 0 for item in occurrences))
        low, high = bootstrap_unresolved_fraction(
            occurrences, seed=9, replicates=100
        )
        self.assertLessEqual(low, high)
        row = unresolved_t06_row(
            occurrences,
            split="test",
            method="activation_pca",
            selector="fixed",
            codec="high2_centered",
            projection_metric="gate",
            cumulative_rank=4,
            coefficient_precision=8,
            seed=9,
            bootstrap_replicates=100,
        )
        self.assertEqual(row["rows_total"], 24)
        self.assertGreaterEqual(row["unresolved_fraction"], 0)
        self.assertLessEqual(row["unresolved_fraction"], 1)
        balanced = expert_balanced_unresolved_fraction(occurrences)
        self.assertGreaterEqual(balanced, 0)
        self.assertLessEqual(balanced, 1)

    def test_aggregate_audit(self) -> None:
        occurrences = self._occurrences()[:2]
        weights = np.array([0.4, 0.6])
        reference = weights @ np.stack(
            [item.reference_float64 for item in occurrences]
        )
        aggregate = evaluate_aggregate_occurrence(
            sequence_id="a",
            layer=0,
            expert_occurrences=occurrences,
            routing_weights=weights,
            reference_float64=reference,
            target=np.float32,
        )
        self.assertEqual(aggregate.interval_failures, 0)
        self.assertEqual(aggregate.sealed_failures, 0)

    def test_signed_zero_fallback_is_compared_by_target_bits(self) -> None:
        occurrence = evaluate_projection_occurrence(
            sequence_id="signed-zero",
            layer=0,
            expert=0,
            projection_metric="gate",
            w0=np.zeros((1, 1)),
            residual=np.zeros((1, 1)),
            activation=np.ones(1),
            basis=np.empty((1, 0)),
            coefficient_precision=8,
            reference_float64=np.array([-0.0]),
            target=np.float32,
        )
        self.assertEqual(occurrence.fallback_failures, 1)
        self.assertFalse(np.signbit(occurrence.result.y0[0]))
        self.assertTrue(np.signbit(occurrence.reference_rounded[0]))

    def test_nonfinite_projection_and_aggregate_references_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_projection_occurrence(
                sequence_id="nan",
                layer=0,
                expert=0,
                projection_metric="gate",
                w0=np.zeros((1, 1)),
                residual=np.zeros((1, 1)),
                activation=np.ones(1),
                basis=np.empty((1, 0)),
                coefficient_precision=8,
                reference_float64=np.array([np.nan]),
                target=np.float32,
            )

        occurrences = self._occurrences()[:2]
        with self.assertRaises(ValueError):
            evaluate_aggregate_occurrence(
                sequence_id="nan",
                layer=0,
                expert_occurrences=occurrences,
                routing_weights=np.array([0.4, 0.6]),
                reference_float64=np.full(6, np.nan),
                target=np.float32,
            )

        with self.assertRaises(ValueError):
            evaluate_aggregate_occurrence(
                sequence_id="infinite-routing",
                layer=0,
                expert_occurrences=occurrences,
                routing_weights=np.array([np.inf, 0.0]),
                reference_float64=np.ones(6),
                target=np.float32,
            )

    def test_first_seal_waterfall_is_disjoint_and_complete(self) -> None:
        masks = {
            "base_only": np.array([True, False, False, False]),
            "rank4_q8": np.array([True, True, False, False]),
            "rank8_q8": np.array([True, True, True, False]),
        }
        rows = first_seal_stage_rows(
            masks,
            projection_metric="gate",
            codec="high2_centered",
            method="tree",
            selector="oracle",
            stage_order=("base_only", "rank4_q8", "rank8_q8"),
        )
        self.assertEqual([row["rows"] for row in rows], [1, 1, 1, 1])
        self.assertEqual(rows[-1]["cumulative_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()

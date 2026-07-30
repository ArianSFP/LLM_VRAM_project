from __future__ import annotations

import unittest

from rankbounds_nvme.verdict import (
    PrimaryVerdict,
    VerdictInputs,
    choose_primary_verdict,
    should_extend_to_64_tokens,
)


def valid(**changes):
    values = dict(
        genuine_committed_tokens=64,
        test_sequences=2,
        all_layers_captured=True,
        all_selected_experts_captured=True,
        instrumentation_equivalence_passed=True,
        semantic_validation_passed=True,
        soundness_failures=0,
        best_test_byte_reduction_fraction=0.35,
        best_test_ci95_low=0.22,
        improvement_highly_concentrated=False,
        optimistic_residency_required=False,
    )
    values.update(changes)
    return VerdictInputs(**values)


class VerdictTests(unittest.TestCase):
    def test_missing_genuine_evidence_is_scientifically_blocked(self):
        self.assertEqual(
            choose_primary_verdict(valid(genuine_committed_tokens=0)),
            PrimaryVerdict.SCIENTIFICALLY_BLOCKED,
        )
        self.assertEqual(
            choose_primary_verdict(valid(soundness_failures=1)),
            PrimaryVerdict.SCIENTIFICALLY_BLOCKED,
        )

    def test_economic_and_uncertainty_rules(self):
        self.assertEqual(
            choose_primary_verdict(
                valid(best_test_byte_reduction_fraction=-0.01)
            ),
            PrimaryVerdict.ECONOMICALLY_INEFFECTIVE,
        )
        self.assertEqual(
            choose_primary_verdict(valid(best_test_ci95_low=-0.01)),
            PrimaryVerdict.MARGINAL,
        )
        self.assertEqual(
            choose_primary_verdict(valid()),
            PrimaryVerdict.PROMISING,
        )

    def test_progressive_extension_rule(self):
        self.assertTrue(
            should_extend_to_64_tokens(
                soundness_failures=0,
                paging_tolerable=True,
                material_byte_reduction_observed=True,
                driven_by_one_or_two_sequences=False,
            )
        )
        self.assertFalse(
            should_extend_to_64_tokens(
                soundness_failures=0,
                paging_tolerable=True,
                material_byte_reduction_observed=False,
                driven_by_one_or_two_sequences=False,
            )
        )


if __name__ == "__main__":
    unittest.main()

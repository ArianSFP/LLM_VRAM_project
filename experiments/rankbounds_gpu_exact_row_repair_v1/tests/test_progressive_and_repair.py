from __future__ import annotations

import unittest

import numpy as np

from src.exact_block_repair import refine_exact_blocks
from src.exact_row_repair import repair_q8_rows_continuous
from src.mixed_vector import MixedVectorError, merge_sealed_and_repaired
from src.progressive_residual import (
    exact_continuous_hidden_reference,
    run_progressive_cascade,
)


class ProgressiveRepairTests(unittest.TestCase):
    @staticmethod
    def fixture() -> tuple[np.ndarray, ...]:
        rng = np.random.default_rng(20260802)
        codes = rng.integers(-128, 128, size=(2, 12, 16, 32), dtype=np.int16).astype(np.int8)
        scale_values = np.full((2, 12, 16), np.float16(2.0**-9), dtype=np.float16)
        scale_bits = scale_values.view(np.uint16)
        activations = rng.normal(0.0, 0.15, size=(2, 512)).astype(np.float64)
        routing = np.asarray([0.625, 0.375], dtype=np.float64)
        z = rng.normal(0.0, 0.1, size=12).astype(np.float64)
        return codes, scale_bits, activations, routing, z

    def test_signed_stages_contain_reference_and_survivors_never_grow(self) -> None:
        codes, scales, activations, routing, z = self.fixture()
        reference = exact_continuous_hidden_reference(codes, scales, activations, routing, z)
        authoritative = reference.astype(np.float32)
        r0, d4, d6 = run_progressive_cascade(
            codes,
            scales,
            activations,
            routing,
            z,
            block_width=32,
            exact_continuous_reference=reference,
            authoritative_stored_words=authoritative,
        )
        for stage in (r0, d4, d6):
            self.assertTrue(np.all(stage.containment))
            self.assertFalse(np.any(stage.false_seals))
        self.assertTrue(np.all(d4.ambiguity.ambiguous <= r0.ambiguity.ambiguous))
        self.assertTrue(np.all(d6.ambiguity.ambiguous <= d4.ambiguity.ambiguous))
        self.assertTrue(np.all(r0.post_residual.interval.lower <= d4.post_residual.interval.lower))
        self.assertTrue(np.all(d4.post_residual.interval.upper <= r0.post_residual.interval.upper))
        self.assertTrue(np.all(d4.post_residual.interval.lower <= d6.post_residual.interval.lower))
        self.assertTrue(np.all(d6.post_residual.interval.upper <= d4.post_residual.interval.upper))

    def test_complete_q8_fallback_and_mixed_vector_match(self) -> None:
        codes, scales, activations, routing, z = self.fixture()
        reference = exact_continuous_hidden_reference(codes, scales, activations, routing, z)
        authoritative = reference.astype(np.float32)
        _r0, _d4, d6 = run_progressive_cascade(
            codes,
            scales,
            activations,
            routing,
            z,
            block_width=16,
            exact_continuous_reference=reference,
            authoritative_stored_words=authoritative,
        )
        repair_rows = d6.ambiguity.compacted_rows
        repair = repair_q8_rows_continuous(
            codes, scales, activations, routing, z, repair_rows
        )
        audit = merge_sealed_and_repaired(
            ~d6.ambiguity.ambiguous,
            d6.post_residual.sealing.predicted_words,
            repair.rows,
            repair.stored_words,
            authoritative_words=authoritative,
        )
        self.assertTrue(audit.all_rows_accounted)
        self.assertTrue(audit.exact_stored_match)
        self.assertEqual(audit.mismatch_rows.size, 0)
        self.assertFalse(repair.backend_bit_exact)

    def test_adversarial_rows_require_d4_then_d6_without_survivor_growth(self) -> None:
        # Sparse activation makes width-one Cauchy exact.  Row 0's P2 centre
        # crosses a float32 boundary but D4 moves inside the authoritative
        # 1.0 cell.  Row 1 remains ambiguous at D4 and seals only at D6.
        codes = np.zeros((1, 2, 16, 32), dtype=np.int8)
        codes[0, 0, 0, 0] = 7
        scale_values = np.empty((1, 2, 16), dtype=np.float16)
        scale_values[:, 0, :] = np.float16(2.0**-10)
        scale_values[:, 1, :] = np.float16(2.0**-8)
        scale_bits = scale_values.view(np.uint16)
        activation = np.zeros((1, 512), dtype=np.float64)
        activation[0, 0] = 2.048e-6
        routing = np.ones(1, dtype=np.float64)
        z = np.ones(2, dtype=np.float64)
        reference = exact_continuous_hidden_reference(
            codes, scale_bits, activation, routing, z
        )
        r0, d4, d6 = run_progressive_cascade(
            codes,
            scale_bits,
            activation,
            routing,
            z,
            block_width=1,
            exact_continuous_reference=reference,
            authoritative_stored_words=reference.astype(np.float32),
        )
        np.testing.assert_array_equal(r0.ambiguity.ambiguous, [True, True])
        np.testing.assert_array_equal(d4.ambiguity.ambiguous, [False, True])
        np.testing.assert_array_equal(d6.ambiguity.ambiguous, [False, False])
        for stage in (r0, d4, d6):
            self.assertTrue(np.all(stage.containment))
            self.assertFalse(np.any(stage.false_seals))

    def test_exact_block_refinement_stops_after_seal(self) -> None:
        residual = np.full((1, 512), 1.0e-7, dtype=np.float64)
        activation = np.ones((1, 512), dtype=np.float64)
        routing = np.ones(1, dtype=np.float64)
        result = refine_exact_blocks(
            1.0,
            residual,
            activation,
            routing,
            32,
            policy="largest_bound_contribution",
        )
        self.assertTrue(result.steps[-1].sealed)
        self.assertTrue(result.stopped_after_seal)
        self.assertLessEqual(result.steps[-1].fetched_blocks, 16)
        self.assertTrue(
            all(
                later.fetched_blocks >= earlier.fetched_blocks
                for earlier, later in zip(result.steps, result.steps[1:])
            )
        )

    def test_exact_block_refinement_preserves_base_uncertainty(self) -> None:
        residual = np.zeros((1, 512), dtype=np.float64)
        activation = np.ones((1, 512), dtype=np.float64)
        routing = np.ones(1, dtype=np.float64)
        result = refine_exact_blocks(
            1.0,
            residual,
            activation,
            routing,
            32,
            base_radius=1.0e-6,
        )
        self.assertFalse(result.steps[0].sealed)
        self.assertFalse(result.steps[-1].sealed)
        self.assertLessEqual(result.steps[-1].lower, 1.0 - 1.0e-6)
        self.assertGreaterEqual(result.steps[-1].upper, 1.0 + 1.0e-6)

    def test_mixed_merge_rejects_omitted_rows(self) -> None:
        with self.assertRaises(MixedVectorError):
            merge_sealed_and_repaired(
                np.asarray([True, False, False]),
                np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
                np.asarray([1]),
                np.asarray([2.0], dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from blockwise_bounds import (  # noqa: E402
    BlockPartition,
    UnsafeBoundMethodError,
    certified_spectral_upper,
    coordinate_bound,
    directional_bound,
    output_l2_bound,
    power_iteration_estimate,
    require_certified_upper,
    vector_l2_upper,
)


class BlockwiseBoundsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = np.array(
            [
                [2.0, -1.0, 0.5, 3.0],
                [-4.0, 0.25, 2.0, -0.5],
                [1.5, 2.0, -3.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.partition = BlockPartition.from_sizes((2, 2))
        self.radii = np.array([0.7, 1.25])

    def test_partition_rejects_gaps_overlaps_and_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            BlockPartition((1, 4))
        with self.assertRaises(ValueError):
            BlockPartition((0, 2, 2, 4))
        with self.assertRaises(ValueError):
            BlockPartition((0, 3, 2, 4))
        with self.assertRaises(ValueError):
            coordinate_bound(self.matrix, (0, 2, 3), (1.0, 1.0))
        with self.assertRaises(ValueError):
            coordinate_bound(self.matrix, self.partition, (1.0,))
        with self.assertRaises(ValueError):
            coordinate_bound(self.matrix, self.partition, (1.0, -1.0))

    def test_coordinate_bound_contains_adversarial_block_samples(self) -> None:
        result = coordinate_bound(
            self.matrix, self.partition, self.radii
        )
        rng = np.random.default_rng(20260730)
        samples = []
        for _ in range(100):
            pieces = []
            for radius in self.radii:
                vector = rng.normal(size=2)
                vector /= np.linalg.norm(vector)
                pieces.append(vector * radius * rng.random())
            samples.append(np.concatenate(pieces))
        # Include exact axis and sign attacks.
        for axis in range(4):
            for sign in (-1.0, 1.0):
                sample = np.zeros(4)
                sample[axis] = sign * self.radii[axis // 2]
                samples.append(sample)
        for delta in samples:
            actual = np.abs(self.matrix @ delta)
            self.assertTrue(np.all(actual <= result.radius))

    def test_directional_formula_and_singleton_identity(self) -> None:
        direction = np.array([1.0, -2.0, 0.75])
        result = directional_bound(
            self.matrix, direction, self.partition, self.radii
        )
        # Construct the exact worst L2 direction independently in each block.
        delta = np.zeros(4)
        expected = 0.0
        for radius, block_slice in zip(
            self.radii, self.partition.slices
        ):
            projected = self.matrix[:, block_slice].T @ direction
            norm = np.linalg.norm(projected)
            if norm:
                delta[block_slice] = radius * projected / norm
                expected += radius * norm
        actual = abs(direction @ self.matrix @ delta)
        self.assertLessEqual(actual, result.total)
        self.assertLessEqual(expected, result.total)

        singleton = directional_bound(
            self.matrix,
            direction,
            BlockPartition((0, 4)),
            (2.0,),
        )
        expected_single = 2.0 * np.linalg.norm(
            self.matrix.T @ direction
        )
        self.assertGreaterEqual(singleton.total, expected_single)

    def test_output_l2_bound_contains_samples(self) -> None:
        result = output_l2_bound(
            self.matrix, self.partition, self.radii
        )
        rng = np.random.default_rng(4)
        for _ in range(100):
            delta = np.zeros(4)
            for radius, block_slice in zip(
                self.radii, self.partition.slices
            ):
                value = rng.normal(size=2)
                value /= max(np.linalg.norm(value), 1e-300)
                delta[block_slice] = value * radius * rng.random()
            self.assertLessEqual(
                np.linalg.norm(self.matrix @ delta), result.total
            )

    def test_power_iteration_attack_is_diagnostic_only(self) -> None:
        matrix = np.diag([1.0e6, 1.0])
        estimate = power_iteration_estimate(
            matrix, iterations=5, start=np.array([0.0, 1.0])
        )
        self.assertEqual(estimate.value, 1.0)
        self.assertFalse(estimate.certified)
        with self.assertRaises(UnsafeBoundMethodError):
            require_certified_upper(matrix, estimate)  # type: ignore[arg-type]
        with self.assertRaises(UnsafeBoundMethodError):
            require_certified_upper(matrix, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(UnsafeBoundMethodError):
            certified_spectral_upper(matrix, method="power_iteration")
        proof = certified_spectral_upper(matrix)
        self.assertGreaterEqual(proof.value, 1.0e6)

    def test_spectral_proof_is_bound_to_matrix_hash(self) -> None:
        proof = certified_spectral_upper(self.matrix[:, :2])
        self.assertEqual(
            require_certified_upper(self.matrix[:, :2], proof),
            proof.value,
        )
        changed = self.matrix[:, :2].copy()
        changed[0, 0] += 1.0
        with self.assertRaises(ValueError):
            require_certified_upper(changed, proof)
        with self.assertRaises(ValueError):
            output_l2_bound(
                self.matrix,
                self.partition,
                self.radii,
                spectral_bounds=(proof, proof),
            )

    def test_exact_norm_reference_handles_zero_and_scale(self) -> None:
        self.assertEqual(vector_l2_upper(np.zeros(5)), 0.0)
        vector = np.array([1.0e150, -1.0e150, 1.0e-150])
        bound = vector_l2_upper(vector)
        self.assertTrue(np.isfinite(bound))
        self.assertGreaterEqual(bound, np.linalg.norm(vector))


if __name__ == "__main__":
    unittest.main()

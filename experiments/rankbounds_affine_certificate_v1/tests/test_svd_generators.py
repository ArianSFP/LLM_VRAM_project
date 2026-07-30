from __future__ import annotations

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from signed_blocks import SymbolBlockId  # noqa: E402
from svd_generators import (  # noqa: E402
    UnsafeSVDMethodError,
    box_to_l2_relaxation,
    svd_generator_enclosure,
)


class SVDGeneratorTests(unittest.TestCase):
    def test_rank_zero_full_rank_zero_and_rank_deficient_cases(self) -> None:
        matrix = np.array(
            [[3.0, 1.0, 0.0], [0.0, 2.0, -1.0]], dtype=np.float64
        )
        zero_rank = svd_generator_enclosure(matrix, 0)
        np.testing.assert_array_equal(
            zero_rank.retained_generator, np.zeros_like(matrix)
        )
        self.assertGreaterEqual(
            zero_rank.residual_operator_upper,
            np.linalg.norm(matrix, ord=2),
        )

        full = svd_generator_enclosure(matrix, 2)
        self.assertEqual(full.left_factor.shape, (2, 2))
        self.assertEqual(full.right_factor.shape, (2, 3))
        self.assertGreaterEqual(
            full.residual_operator_upper,
            np.linalg.norm(matrix - full.retained_generator, ord=2),
        )

        rank_deficient = np.outer(
            np.array([1.0, -2.0, 0.5]), np.array([3.0, 1.0])
        )
        rank_one = svd_generator_enclosure(rank_deficient, 1)
        self.assertGreaterEqual(
            rank_one.residual_operator_upper,
            np.linalg.norm(
                rank_deficient - rank_one.retained_generator, ord=2
            ),
        )

        zero = svd_generator_enclosure(np.zeros((3, 2)), 0)
        self.assertEqual(zero.residual_operator_upper, 0.0)
        self.assertEqual(zero.residual_l2_radius, 0.0)

    def test_repeated_singular_values_are_deterministic_and_canonical(self) -> None:
        matrix = np.diag([2.0, 2.0, 1.0])
        first = svd_generator_enclosure(matrix, 2)
        second = svd_generator_enclosure(matrix, 2)
        np.testing.assert_array_equal(first.left_factor, second.left_factor)
        np.testing.assert_array_equal(first.right_factor, second.right_factor)
        for column in range(first.left_factor.shape[1]):
            pivot = np.argmax(np.abs(first.left_factor[:, column]))
            self.assertGreaterEqual(first.left_factor[pivot, column], 0.0)

    def test_l2_directional_support_contains_original_map(self) -> None:
        matrix = np.array(
            [
                [2.0, -1.0, 0.5],
                [0.25, 3.0, -2.0],
                [-1.0, 0.5, 1.25],
            ]
        )
        enclosure = svd_generator_enclosure(
            matrix, 1, factor_dtype=np.float32
        )
        rng = np.random.default_rng(19)
        for _ in range(100):
            direction = rng.normal(size=3)
            exact_support = np.linalg.norm(matrix.T @ direction)
            self.assertGreaterEqual(
                enclosure.support_upper(direction), exact_support
            )
        affine = enclosure.as_affine_set(SymbolBlockId("source", 0))
        self.assertEqual(affine.isotropic_l2_radius, enclosure.residual_l2_radius)

    def test_box_source_rejects_implicit_or_small_relaxation(self) -> None:
        matrix = np.array([[1.0, 2.0], [-3.0, 0.5]])
        with self.assertRaises(ValueError):
            svd_generator_enclosure(
                matrix, 1, source_domain="box"
            )
        with self.assertRaises(ValueError):
            svd_generator_enclosure(
                matrix,
                1,
                source_domain="box",
                box_l2_relaxation=1.0,
            )
        relaxation = box_to_l2_relaxation(2)
        enclosure = svd_generator_enclosure(
            matrix,
            1,
            source_domain="box",
            box_l2_relaxation=relaxation,
        )
        for direction in (
            np.array([1.0, 0.0]),
            np.array([0.5, -2.0]),
        ):
            exact = max(
                abs(direction @ matrix @ np.asarray(corner))
                for corner in itertools.product((-1.0, 1.0), repeat=2)
            )
            self.assertGreaterEqual(enclosure.support_upper(direction), exact)

    def test_quantized_factors_recompute_residual_not_nominal_tail(self) -> None:
        # A near-rank-one matrix whose large retained factors incur visible
        # float16 decoding error.  The original next singular value alone is
        # not a sound post-quantization residual bound.
        matrix = np.array(
            [
                [1000.3, 333.41, -271.37],
                [201.17, 67.08, -54.56],
                [-77.31, -25.73, 20.98],
            ],
            dtype=np.float64,
        )
        enclosure = svd_generator_enclosure(
            matrix, 1, factor_dtype=np.float16
        )
        actual_residual = np.linalg.norm(
            matrix - enclosure.retained_generator, ord=2
        )
        self.assertGreaterEqual(
            enclosure.residual_operator_upper, actual_residual
        )
        self.assertGreater(
            enclosure.residual_operator_upper,
            enclosure.nominal_next_singular_value,
        )
        for direction in (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.2, -0.7, 1.3]),
        ):
            self.assertGreaterEqual(
                enclosure.support_upper(direction),
                np.linalg.norm(matrix.T @ direction),
            )

    def test_power_or_randomized_methods_are_rejected(self) -> None:
        matrix = np.eye(2)
        for method in ("power_iteration", "randomized_svd"):
            with self.assertRaises(UnsafeSVDMethodError):
                svd_generator_enclosure(matrix, 1, method=method)

    def test_invalid_rank_nonfinite_and_factor_overflow_reject(self) -> None:
        with self.assertRaises(ValueError):
            svd_generator_enclosure(np.eye(2), 3)
        with self.assertRaises(ValueError):
            svd_generator_enclosure(
                np.array([[np.nan]]), 1
            )
        with self.assertRaises(ValueError):
            svd_generator_enclosure(
                np.array([[1.0e100]]),
                1,
                factor_dtype=np.float16,
            )


if __name__ == "__main__":
    unittest.main()

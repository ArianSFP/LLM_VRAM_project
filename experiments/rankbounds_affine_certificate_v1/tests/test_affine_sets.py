from __future__ import annotations

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from affine_sets import AffineSet  # noqa: E402
from blockwise_bounds import (  # noqa: E402
    UnsafeBoundMethodError,
    power_iteration_estimate,
)
from signed_blocks import SignedBlock, SymbolBlockId  # noqa: E402


class AffineSetTests(unittest.TestCase):
    def test_point_hull_identity_and_zero_maps(self) -> None:
        point = AffineSet.point(np.array([1.25, -2.5]))
        lower, upper = point.interval_hull()
        np.testing.assert_array_equal(lower, point.centre)
        np.testing.assert_array_equal(upper, point.centre)
        support = point.support_interval(np.array([2.0, -1.0]))
        self.assertEqual(support.lower, 5.0)
        self.assertEqual(support.upper, 5.0)

        symbol = SymbolBlockId("x", 0)
        affine = AffineSet(
            np.array([0.5, -0.25]),
            (SignedBlock(symbol, np.array([[1.0], [-2.0]]), "box"),),
            np.array([0.1, 0.2]),
            0.3,
        )
        identity = affine.linear_map_certified(np.eye(2))
        original_hull = affine.interval_hull()
        identity_hull = identity.interval_hull()
        self.assertTrue(np.all(identity_hull[0] <= original_hull[0]))
        self.assertTrue(np.all(identity_hull[1] >= original_hull[1]))

        zero = affine.linear_map_certified(np.zeros((3, 2)))
        np.testing.assert_array_equal(zero.centre, np.zeros(3))
        np.testing.assert_array_equal(zero.coordinate_radius, np.zeros(3))
        self.assertEqual(zero.isotropic_l2_radius, 0.0)
        self.assertEqual(zero.blocks, ())

    def test_shared_cancellation_and_independent_minkowski_sum(self) -> None:
        symbol = SymbolBlockId("same", 0)
        generator = np.array([[1.0], [-3.0]])
        value = AffineSet(
            np.zeros(2),
            (SignedBlock(symbol, generator, "box"),),
        )
        cancelled = value.subtract_shared(value)
        self.assertEqual(cancelled.blocks, ())
        np.testing.assert_array_equal(
            cancelled.coordinate_radius, np.zeros(2)
        )
        np.testing.assert_array_equal(cancelled.interval_hull()[0], np.zeros(2))
        np.testing.assert_array_equal(cancelled.interval_hull()[1], np.zeros(2))

        independent = value.add_independent(
            value.negated(), namespace="fresh"
        )
        self.assertEqual(len(independent.blocks), 2)
        lower, upper = independent.interval_hull()
        np.testing.assert_array_equal(lower, -2.0 * np.abs(generator[:, 0]))
        np.testing.assert_array_equal(upper, 2.0 * np.abs(generator[:, 0]))

    def test_box_corners_and_l2_worst_direction_are_contained(self) -> None:
        box_id = SymbolBlockId("box", 0)
        l2_id = SymbolBlockId("l2", 0)
        box_generator = np.array([[1.0, -2.0], [0.5, 1.5]])
        l2_generator = np.array([[0.25, 2.0], [-1.0, 0.75]])
        affine = AffineSet(
            np.array([0.2, -0.4]),
            (
                SignedBlock(box_id, box_generator, "box"),
                SignedBlock(l2_id, l2_generator, "l2"),
            ),
            np.array([0.05, 0.1]),
            0.2,
        )
        lower, upper = affine.interval_hull()
        direction = np.array([0.75, -1.25])
        interval = affine.support_interval(direction)
        projected = l2_generator.T @ direction
        worst_l2 = 0.999 * projected / np.linalg.norm(projected)
        for corner in itertools.product((-1.0, 1.0), repeat=2):
            point = affine.sample(
                {
                    box_id: np.asarray(corner),
                    l2_id: worst_l2,
                },
                coordinate_offset=np.array([0.05, -0.1]),
                l2_offset=0.2 * direction / np.linalg.norm(direction),
            )
            self.assertTrue(np.all(point >= lower))
            self.assertTrue(np.all(point <= upper))
            self.assertTrue(interval.contains(float(direction @ point)))

    def test_shared_symbol_order_is_invariant(self) -> None:
        first = SignedBlock(
            SymbolBlockId("s", 1), np.array([[1.0], [2.0]]), "l2"
        )
        second = SignedBlock(
            SymbolBlockId("s", 0), np.array([[-3.0], [0.5]]), "box"
        )
        left = AffineSet(np.zeros(2), (first, second))
        right = AffineSet(np.zeros(2), (second, first))
        self.assertEqual(
            tuple(block.symbol_id for block in left.blocks),
            tuple(block.symbol_id for block in right.blocks),
        )
        np.testing.assert_array_equal(
            left.interval_hull()[0], right.interval_hull()[0]
        )
        np.testing.assert_array_equal(
            left.interval_hull()[1], right.interval_hull()[1]
        )

    def test_quantized_enclosure_contains_centre_and_generator_errors(self) -> None:
        symbol = SymbolBlockId("tiny", 0)
        original = AffineSet(
            np.array([1.0001, 1.0e-10]),
            (
                SignedBlock(
                    symbol,
                    np.array([[0.3333, -0.1111], [2.0e-10, -1.0e-10]]),
                    "box",
                ),
            ),
        )
        quantized = original.quantized_enclosure(np.float16)
        lower, upper = quantized.interval_hull()
        for corner in itertools.product((-1.0, 1.0), repeat=2):
            point = original.sample({symbol: np.asarray(corner)})
            self.assertTrue(np.all(point >= lower))
            self.assertTrue(np.all(point <= upper))
        self.assertTrue(np.any(quantized.coordinate_radius > 0))

        exact = AffineSet(
            np.array([1.0, -2.0]),
            (
                SignedBlock(
                    SymbolBlockId("exact", 0),
                    np.array([[0.5], [0.25]]),
                    "box",
                ),
            ),
        ).quantized_enclosure(np.float16)
        np.testing.assert_array_equal(exact.coordinate_radius, np.zeros(2))

    def test_quantization_overflow_and_invalid_data_reject(self) -> None:
        huge = AffineSet.point(np.array([1.0e100]))
        with self.assertRaises(ValueError):
            huge.quantized_enclosure(np.float16)
        with self.assertRaises(ValueError):
            AffineSet(np.array([0.0]), coordinate_radius=-1.0)
        with self.assertRaises(ValueError):
            AffineSet(np.array([np.inf]))
        symbol = SymbolBlockId("duplicate", 0)
        block = SignedBlock(symbol, np.ones((1, 1)), "box")
        with self.assertRaises(ValueError):
            AffineSet(np.zeros(1), (block, block))

    def test_linear_map_rejects_diagnostic_power_estimate(self) -> None:
        affine = AffineSet.point(np.array([1.0, 2.0]))
        matrix = np.diag([100.0, 1.0])
        estimate = power_iteration_estimate(
            matrix, start=np.array([0.0, 1.0])
        )
        with self.assertRaises(UnsafeBoundMethodError):
            affine.linear_map_certified(
                matrix,
                spectral_bound=estimate,  # type: ignore[arg-type]
            )

    def test_constructor_copies_inputs_and_sample_rejects_bad_symbols(self) -> None:
        centre = np.array([1.0])
        generator = np.array([[2.0]])
        symbol = SymbolBlockId("copy", 0)
        affine = AffineSet(
            centre, (SignedBlock(symbol, generator, "box"),)
        )
        centre[:] = 99.0
        generator[:] = 99.0
        np.testing.assert_array_equal(affine.centre, [1.0])
        with self.assertRaises(ValueError):
            affine.centre[0] = 0.0
        with self.assertRaises(ValueError):
            affine.sample({})
        with self.assertRaises(ValueError):
            affine.sample({symbol: np.array([2.0])})


if __name__ == "__main__":
    unittest.main()

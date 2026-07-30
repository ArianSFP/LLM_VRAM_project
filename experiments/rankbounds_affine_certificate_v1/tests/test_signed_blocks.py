from __future__ import annotations

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from signed_blocks import (  # noqa: E402
    SignedBlock,
    SymbolBlockId,
    SymbolFactory,
    coordinate_radius_upper,
    freshen_blocks,
    merge_shared_blocks,
    quantize_block,
    quantized_signed_matvec_interval,
    signed_linear_form_interval,
    signed_matvec_interval,
    split_signed,
    support_upper,
)


class SignedBlocksTests(unittest.TestCase):
    def test_positive_negative_split_identity(self) -> None:
        matrix = np.array([[0.0, -2.0, 3.0], [-0.0, 4.0, -5.0]])
        positive, negative = split_signed(matrix)
        np.testing.assert_array_equal(positive - negative, matrix)
        self.assertTrue(np.all(positive >= 0))
        self.assertTrue(np.all(negative >= 0))
        self.assertTrue(np.all((positive == 0) | (negative == 0)))

    def test_box_and_l2_support_match_extreme_points(self) -> None:
        generator = np.array([[1.0, -2.0], [3.0, 0.5]])
        direction = np.array([0.75, -1.25])
        box = SignedBlock(
            SymbolBlockId("shared", 0), generator, "box"
        )
        box_values = [
            abs(direction @ generator @ np.array(corner))
            for corner in itertools.product((-1.0, 1.0), repeat=2)
        ]
        self.assertGreaterEqual(support_upper(box, direction), max(box_values))
        expected_box = np.sum(np.abs(generator.T @ direction))
        self.assertGreaterEqual(support_upper(box, direction), expected_box)

        l2 = SignedBlock(SymbolBlockId("shared", 1), generator, "l2")
        projected = generator.T @ direction
        worst = projected / np.linalg.norm(projected)
        self.assertGreaterEqual(
            support_upper(l2, direction),
            abs(direction @ generator @ worst),
        )
        np.testing.assert_array_less(
            np.max(np.abs(generator), axis=1) - 1e-15,
            coordinate_radius_upper(l2) + 1e-15,
        )

    def test_shared_symbols_cancel_but_fresh_symbols_do_not(self) -> None:
        generator = np.array([[1.0, -2.0], [0.25, 4.0]])
        block = SignedBlock(SymbolBlockId("x", 0), generator, "box")
        merged = merge_shared_blocks((block, block.negated()))
        self.assertEqual(merged.blocks, ())
        np.testing.assert_array_equal(
            merged.coordinate_rounding_radius, np.zeros(2)
        )

        fresh = freshen_blocks(
            (block.negated(),), SymbolFactory("independent")
        )[0]
        independent = merge_shared_blocks((block, fresh))
        self.assertEqual(len(independent.blocks), 2)
        direction = np.array([1.0, -0.5])
        total = sum(support_upper(item, direction) for item in independent.blocks)
        self.assertGreater(total, 0)
        self.assertGreaterEqual(
            total, 2.0 * abs(direction @ generator @ np.ones(2))
            if abs(direction @ generator @ np.ones(2)) > 0
            else 0.0,
        )

    def test_incompatible_shared_reuse_rejects(self) -> None:
        symbol = SymbolBlockId("bad", 0)
        first = SignedBlock(symbol, np.ones((2, 2)), "box")
        with self.assertRaises(ValueError):
            merge_shared_blocks(
                (first, SignedBlock(symbol, np.ones((2, 2)), "l2"))
            )
        with self.assertRaises(ValueError):
            merge_shared_blocks(
                (first, SignedBlock(symbol, np.ones((2, 3)), "box"))
            )
        with self.assertRaises(ValueError):
            SignedBlock(symbol, np.array([[np.nan]]), "box")

    def test_signed_matvec_contains_every_box_corner(self) -> None:
        matrix = np.array([[2.0, -3.0], [-4.0, 0.5]])
        lower = np.array([-1.0, -2.0])
        upper = np.array([0.25, 3.0])
        interval = signed_matvec_interval(matrix, lower, upper)
        for corner in itertools.product(*zip(lower, upper)):
            self.assertTrue(interval.contains(matrix @ np.asarray(corner)))
        direction = np.array([1.5, -0.25])
        scalar = signed_linear_form_interval(
            direction, matrix, lower, upper
        )
        for corner in itertools.product(*zip(lower, upper)):
            value = direction @ matrix @ np.asarray(corner)
            self.assertLessEqual(scalar[0], value)
            self.assertLessEqual(value, scalar[1])

    def test_quantized_interval_contains_all_matrix_and_input_corners(self) -> None:
        centre = np.array([[0.5, -1.0], [2.0, 0.25]])
        radius = np.array([[0.1, 0.2], [0.3, 0.05]])
        lower = np.array([-1.0, -0.5])
        upper = np.array([2.0, 1.5])
        interval = quantized_signed_matvec_interval(
            centre, radius, lower, upper
        )
        entry_indices = list(np.ndindex(centre.shape))
        for signs in itertools.product((-1.0, 1.0), repeat=centre.size):
            matrix = centre.copy()
            for index, sign in zip(entry_indices, signs):
                matrix[index] += sign * radius[index]
            for corner in itertools.product(*zip(lower, upper)):
                self.assertTrue(interval.contains(matrix @ np.asarray(corner)))
        with self.assertRaises(ValueError):
            quantized_signed_matvec_interval(
                centre, -radius, lower, upper
            )

    def test_quantized_block_contains_underflow_and_exact_values(self) -> None:
        exact = SignedBlock(
            SymbolBlockId("q", 0),
            np.array([[1.0, -2.0], [0.5, 0.25]]),
            "box",
        )
        exact_q = quantize_block(exact, np.float16)
        np.testing.assert_array_equal(
            exact_q.coordinate_error_radius, np.zeros(2)
        )

        tiny = SignedBlock(
            SymbolBlockId("q", 1),
            np.array([[1.0e-10, -2.0e-10]]),
            "box",
        )
        tiny_q = quantize_block(tiny, np.float16)
        np.testing.assert_array_equal(
            tiny_q.block.generator, np.zeros((1, 2))
        )
        for corner in itertools.product((-1.0, 1.0), repeat=2):
            original = float((tiny.generator @ np.asarray(corner))[0])
            decoded = float((tiny_q.block.generator @ np.asarray(corner))[0])
            self.assertLessEqual(
                abs(original - decoded),
                tiny_q.coordinate_error_radius[0],
            )

    def test_constructor_copies_and_freezes_input(self) -> None:
        source = np.array([[1.0, 2.0]])
        block = SignedBlock(SymbolBlockId("frozen", 0), source, "l2")
        source[:] = 99.0
        np.testing.assert_array_equal(block.generator, [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            block.generator[0, 0] = 3.0


if __name__ == "__main__":
    unittest.main()

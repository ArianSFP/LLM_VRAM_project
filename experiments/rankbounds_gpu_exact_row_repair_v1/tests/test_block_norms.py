from __future__ import annotations

import math
import unittest

import numpy as np

from src.block_norms import (
    SUPPORTED_BLOCK_WIDTHS,
    block_l2_norms_upper,
    encode_norms_upward,
    residual_block_bound,
    signed_dot_interval,
)


class BlockNormTests(unittest.TestCase):
    def test_every_width_contains_exact_routed_signed_residual(self) -> None:
        rng = np.random.default_rng(1138)
        residual = rng.normal(0.0, 0.02, size=(2, 3, 512))
        activation = rng.normal(0.0, 0.4, size=(2, 512))
        routing = np.asarray([0.65, -0.35], dtype=np.float64)
        exact = np.asarray(
            [
                math.fsum(
                    float(routing[e])
                    * math.fsum(float(a) * float(b) for a, b in zip(residual[e, row], activation[e]))
                    for e in range(2)
                )
                for row in range(3)
            ]
        )
        bounds = {}
        for width in SUPPORTED_BLOCK_WIDTHS:
            result = residual_block_bound(residual, activation, routing, width)
            bounds[width] = result.aggregate_row_radii
            self.assertTrue(np.all(np.abs(exact) <= result.aggregate_row_radii))
        # Refining a Cauchy partition cannot materially loosen its real bound;
        # directed-rounding noise is allowed at a few binary64 ulps.
        self.assertTrue(np.all(bounds[1] <= bounds[512] * (1.0 + 1e-12)))

    def test_upward_norm_encodings_never_underestimate(self) -> None:
        reference = np.asarray([0.0, 1e-8, 0.1, 1.00000001, 123.456], dtype=np.float64)
        for dtype in (np.float16, np.float32, np.float64):
            encoded = encode_norms_upward(reference, dtype)
            self.assertTrue(np.all(encoded.astype(np.float64) >= reference))

    def test_signed_dot_directed_interval_contains_fsum(self) -> None:
        rng = np.random.default_rng(7)
        left = rng.normal(size=512)
        right = rng.normal(size=512)
        lower, upper = signed_dot_interval(left, right)
        exact_reference = math.fsum(float(a) * float(b) for a, b in zip(left, right))
        self.assertLessEqual(lower, exact_reference)
        self.assertGreaterEqual(upper, exact_reference)

    def test_block_norm_shape(self) -> None:
        norms = block_l2_norms_upper(np.ones((2, 3, 512)), 32)
        self.assertEqual(norms.shape, (2, 3, 16))
        self.assertTrue(np.all(norms >= math.sqrt(32.0)))


if __name__ == "__main__":
    unittest.main()

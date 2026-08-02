from __future__ import annotations

import numpy as np

from src.block_norms import residual_block_bound
from src.smoke_runner import _fast_residual_block_bound


def test_gamma_vectorized_bound_dominates_directed_reference() -> None:
    rng = np.random.default_rng(20260802)
    residual = rng.normal(0.0, 0.02, size=(2, 5, 512)).astype(np.float64)
    activation = rng.normal(0.0, 0.5, size=(2, 512)).astype(np.float64)
    routing = np.asarray([0.37, -0.63], dtype=np.float64)
    for block_width in (512, 32, 1):
        fast = _fast_residual_block_bound(
            residual, activation, routing, block_width
        )
        directed = residual_block_bound(
            residual, activation, routing, block_width
        )
        assert np.all(fast.row_block_norms >= directed.row_block_norms)
        assert np.all(
            fast.activation_block_norms >= directed.activation_block_norms
        )
        assert np.all(fast.expert_row_radii >= directed.expert_row_radii)
        assert np.all(fast.aggregate_row_radii >= directed.aggregate_row_radii)


from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from cancellation_diagnostics import cancellation_decomposition


def test_cross_expert_cancellation_is_oracle_and_undefined_total_is_nan() -> None:
    residual = np.zeros((2, 1, 512), dtype=np.float64)
    activation = np.ones((2, 512), dtype=np.float64)
    residual[0, 0] = 1.0
    residual[1, 0] = -1.0
    result = cancellation_decomposition(residual, activation, np.ones(2), 32)
    assert result.b0[0] >= result.b1[0] >= result.b2[0] >= result.b3[0]
    assert result.b3[0] == 0.0
    assert np.isnan(result.g_cross_expert[0])
    assert np.isnan(result.g_total[0])


def test_reinforcement_has_no_cross_expert_gain() -> None:
    residual = np.ones((2, 3, 512), dtype=np.float64)
    activation = np.ones((2, 512), dtype=np.float64)
    result = cancellation_decomposition(residual, activation, np.asarray([0.25, 0.75]), 1)
    np.testing.assert_allclose(result.g_within_block, 1.0)
    np.testing.assert_allclose(result.g_cross_block, 1.0)
    np.testing.assert_allclose(result.g_cross_expert, 1.0)
    np.testing.assert_allclose(result.g_total, 1.0)


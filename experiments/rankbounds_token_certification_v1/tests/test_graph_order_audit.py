from __future__ import annotations

import numpy as np

from graph_order_audit import _compare


def test_compare_is_bitwise_and_detects_signed_zero() -> None:
    equal = _compare(
        "controlled",
        0,
        "add",
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
    )
    assert equal.bitwise_equal
    assert equal.mismatch_count == 0

    signed_zero = _compare(
        "controlled",
        0,
        "add",
        np.array([0.0], dtype=np.float32),
        np.array([-0.0], dtype=np.float32),
    )
    assert not signed_zero.bitwise_equal
    assert signed_zero.mismatch_count == 1
    assert signed_zero.max_abs_error == 0.0

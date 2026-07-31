from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from accounting import candidate_major_pair_norm_projection  # noqa: E402
from proof_cascade import CascadeRecord, validate_cascade  # noqa: E402
from sparse_direct_d import (  # noqa: E402
    deterministic_coordinate_order,
    exact_interval_dot,
    progressive_signed_refinement,
)


def test_sparse_signed_correction_identity_and_sign_change():
    residual = np.asarray([4.0, -3.0, 0.25, -0.125])
    x = np.asarray([-1.0, -1.0, 2.0, 4.0])
    order = deterministic_coordinate_order(residual)
    steps = progressive_signed_refinement(
        3.0, residual, x, order, [0, 1, 2, 4], tail_family="best"
    )
    exact = 3.0 + float(np.dot(residual, x))
    assert steps[-1].radius > 0.0  # one outward ulp even for an empty tail
    assert steps[-1].lower <= exact
    assert steps[0].centre == 3.0
    assert steps[1].centre < steps[0].centre  # first signed correction is negative.


def test_exact_d_interval_required_contains_reference():
    rng = np.random.default_rng(12)
    row = rng.normal(size=512)
    x = rng.normal(size=512)
    lo, hi = exact_interval_dot(row, x)
    exact = float(np.dot(row, x))
    assert lo <= exact <= hi


def test_cascade_monotone_and_storage_accounting():
    records = [
        CascadeRecord("rank_zero_shadow", 10, -1, 2, 0, 0, 0, 0, "continue"),
        CascadeRecord(
            "shared_signed_factor", 3, -0.5, 1, 100, 1, 20, 0.1, "continue"
        ),
        CascadeRecord(
            "exact_interval_complete_d", 0, 0.1, -0.1, 200, 2, 40, 0.2, "certified"
        ),
    ]
    assert validate_cascade(records) == tuple(records)
    projection = candidate_major_pair_norm_projection(248_320, 31, 256, 1, 4)
    assert projection.total_bytes > 7_800_000_000
    assert projection.pages_4k * 4096 >= projection.total_bytes


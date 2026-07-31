from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from signed_nmf_tail import (  # noqa: E402
    build_signed_low_rank_tail,
    evaluate_signed_low_rank_tail,
)
from upper_nonnegative_factor import (  # noqa: E402
    DominationError,
    audit_domination,
    build_upper_nonnegative_factor,
    evaluate_upper_factor,
)


def test_uncorrected_approximate_nmf_underestimate_is_rejected():
    target = np.array([[1.0, 2.0], [3.0, 4.0]])
    p = np.array([[1.0], [3.0]])
    q = np.array([[1.0, 1.0]])  # underestimates target[0,1] and target[1,1]
    with pytest.raises(DominationError, match="underestimates"):
        build_upper_nonnegative_factor(target, p, q, correction_mode="none")


def test_sparse_positive_correction_seals_every_entry_and_runtime_query():
    target = np.array([[1.0, 2.0, 0.5], [3.0, 4.0, 1.0]])
    p = np.array([[1.0], [2.5]])
    q = np.array([[1.0, 1.0, 0.25]])
    factor = build_upper_nonnegative_factor(target, p, q, correction_mode="sparse")
    slack = audit_domination(factor, target)
    assert np.all(slack >= 0.0)
    assert factor.sparse_correction is not None
    assert factor.sparse_correction.nnz > 0
    query = np.array([0.2, 1.5, 2.0])
    upper = evaluate_upper_factor(
        factor, query, expected_target_sha256=factor.target_sha256
    )
    exact = target @ query
    assert np.all(upper >= exact)


def test_signed_low_rank_plus_nonnegative_tail_contains_signed_exact_rows():
    direct = np.array(
        [[2.0, -1.0, 0.5], [-0.5, 1.5, -2.0], [0.4, 0.1, -0.7]]
    )
    left = np.array([[1.0], [-0.5], [0.2]])
    right = np.array([[1.5, -0.8, 0.3]])
    # Deliberately crude rank-one tail factor; sparse correction makes it sound.
    tail_p = np.ones((3, 1)) * 0.2
    tail_q = np.ones((1, 3)) * 0.2
    model = build_signed_low_rank_tail(
        direct, left, right, tail_p, tail_q, correction_mode="sparse"
    )
    activation = np.array([-1.0, 0.7, 2.0])
    base = np.array([0.1, -0.2, 0.3])
    interval = evaluate_signed_low_rank_tail(model, activation, base_margin=base)
    exact = base + direct @ activation
    assert np.all(interval.contains(exact))
    assert np.all(interval.radius >= 0.0)


def test_row_max_correction_is_sound_even_when_loose():
    target = np.array([[0.1, 4.0], [3.0, 0.2]])
    factor = build_upper_nonnegative_factor(
        target, np.ones((2, 1)), np.ones((1, 2)), correction_mode="row_max"
    )
    audit_domination(factor, target)
    query = np.array([2.0, 3.0])
    assert np.all(
        evaluate_upper_factor(
            factor, query, expected_target_sha256=factor.target_sha256
        )
        >= target @ query
    )


def test_upper_factor_rejects_wrong_runtime_target_identity():
    target = np.array([[1.0, 2.0], [3.0, 4.0]])
    factor = build_upper_nonnegative_factor(
        target, np.ones((2, 1)), np.ones((1, 2)), correction_mode="sparse"
    )
    with pytest.raises(DominationError, match="identity"):
        evaluate_upper_factor(
            factor, np.ones(2), expected_target_sha256="0" * 64
        )

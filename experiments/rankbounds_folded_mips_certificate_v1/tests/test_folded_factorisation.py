from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from folded_operators import (  # noqa: E402
    correction_only_scores,
    exact_correction_scores,
    explicit_residual,
    factor_operator,
    folded_family,
    lowest_id_argmax,
    pair_margins,
    strict_margin_certifies,
)
from matrix_free_factorisation import (  # noqa: E402
    horizontal_family_factor,
    matrix_free_range,
    minimax_greedy_basis,
    orthogonality_defect,
    randomized_dense_factor,
)


def fixture(seed: int = 7):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(17, 6))
    residuals = [rng.normal(size=(6, 4)) for _ in range(3)]
    weights = np.asarray([0.2, 0.3, 0.5])
    x = rng.normal(size=(3, 4))
    h0 = rng.normal(size=6)
    return g, residuals, weights, x, h0


def test_t_identity_and_correction_score_identity():
    g, residuals, weights, x, h0 = fixture()
    family = folded_family(g, residuals)
    direct = exact_correction_scores(g, residuals, weights, x)
    materialized = sum(w * (t @ a) for w, t, a in zip(weights, family, x))
    np.testing.assert_allclose(direct, materialized, rtol=1e-13, atol=1e-13)

    joined = np.concatenate(family, axis=1)
    factor = randomized_dense_factor(joined, rank=6, oversampling=0)
    cores = []
    offset = 0
    for t in family:
        cores.append(factor.core[:, offset : offset + t.shape[1]])
        offset += t.shape[1]
    centre, _ = correction_only_scores(g, h0, factor.h, cores, weights, x)
    exact = g @ h0 + direct
    residual = sum(
        w * (e @ a)
        for w, e, a in zip(
            weights,
            np.split(factor.residual, 3, axis=1),
            x,
        )
    )
    np.testing.assert_allclose(exact, centre + residual, rtol=2e-13, atol=2e-13)


def test_explicit_reconstruction_and_orthonormality():
    rng = np.random.default_rng(8)
    operator = rng.normal(size=(31, 9))
    factor = randomized_dense_factor(operator, rank=7, oversampling=2)
    np.testing.assert_allclose(
        operator,
        factor.h @ factor.core + factor.residual,
        rtol=1e-13,
        atol=1e-13,
    )
    assert orthogonality_defect(factor.h) < 1e-12
    core, residual = factor_operator(operator, factor.h)
    np.testing.assert_allclose(residual, explicit_residual(operator, factor.h, core))


def test_horizontal_weighted_factor_and_matrix_free_coverage():
    rng = np.random.default_rng(9)
    family = [rng.normal(size=(20, 5)), rng.normal(size=(20, 7))]
    factor = horizontal_family_factor(family, rank=4, weights=[4.0, 1.0])
    assert factor.h.shape == (20, 4)
    a = rng.normal(size=(11, 6))
    z = rng.normal(size=(6, 3))
    chunks = [(0, 4, a[:4]), (4, 11, a[4:])]
    np.testing.assert_allclose(matrix_free_range(chunks, z, 11), a @ z)
    with pytest.raises(ValueError, match="cover"):
        matrix_free_range(chunks[:1], z, 11)


def test_minimax_is_deterministic_and_uses_lowest_tie():
    directions = np.eye(4)
    deficits = np.ones(4)
    h, selected = minimax_greedy_basis(directions, deficits, 3)
    assert selected == (0, 1, 2)
    np.testing.assert_allclose(h.T @ h, np.eye(3), atol=1e-14)


def test_strict_argmax_and_lowest_id_ties():
    scores = np.asarray([1.0, 3.0, 3.0, 2.0])
    assert lowest_id_argmax(scores) == 1
    margins = pair_margins(scores, 1)
    assert not strict_margin_certifies(margins, 1)
    scores[2] = np.nextafter(3.0, -np.inf)
    assert strict_margin_certifies(pair_margins(scores, 1), 1)


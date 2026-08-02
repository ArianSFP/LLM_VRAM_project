from __future__ import annotations

import numpy as np

from src.activation_codebooks import certified_lookup_interval, nearest_codeword_proposals


def test_nearest_codeword_is_deterministic_and_ties_choose_first() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    codewords = np.array([[0.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    assert nearest_codeword_proposals(vectors, codewords).tolist() == [0, 0]


def test_exact_codeword_residual_interval_contains_true_dot() -> None:
    row = np.array([2.0, -3.0, 4.0], dtype=np.float64)
    vector = np.array([0.9, -1.8, 0.1], dtype=np.float64)
    codeword = np.array([1.0, -2.0, 0.0], dtype=np.float64)
    lookup = float(row @ codeword)
    row_norm = float(np.nextafter(np.linalg.norm(row), np.inf))
    lower, upper = certified_lookup_interval(
        vector=vector,
        codeword=codeword,
        signed_lookup=lookup,
        row_norm_upward=row_norm,
    )
    exact = float(row @ vector)
    assert lower <= exact <= upper

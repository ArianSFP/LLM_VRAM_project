from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from activation_covers import (  # noqa: E402
    ActivationCoverAuthenticationError,
    ActivationDominationError,
    BlockCodeword,
    DominatingCodeword,
    audit_codeword,
    build_dominating_codeword,
    compose_blockwise_codeword,
    evaluate_codeword,
    select_first_dominating_codeword,
    training_envelope_codeword,
)


def test_training_envelope_and_stored_upper_bound_dominate_query():
    matrix = np.array([[1.0, 2.0, 0.5], [0.2, 1.0, 4.0]])
    training = np.array([[1.0, 0.5, 2.0], [0.8, 0.9, 1.5]])
    codeword = training_envelope_codeword(training)
    record = build_dominating_codeword(
        matrix, codeword, codeword_id="global-0", expert_id=-1, candidate_id=-1
    )
    query = np.array([0.9, 0.7, 1.7])
    upper = evaluate_codeword(
        record,
        query,
        expected_matrix_sha256=record.matrix_sha256,
        expected_expert_id=-1,
        expected_candidate_id=-1,
    )
    assert np.all(upper >= matrix @ query)
    assert audit_codeword(record, matrix)


def test_wrong_codeword_proposal_fails_closed_on_one_coordinate():
    matrix = np.array([[1.0, 1.0, 1.0]])
    wrong = build_dominating_codeword(
        matrix, [1.0, 0.4, 1.0], codeword_id="wrong", expert_id=3, candidate_id=9
    )
    right = build_dominating_codeword(
        matrix, [1.0, 0.6, 1.0], codeword_id="right", expert_id=3, candidate_id=9
    )
    query = np.array([0.8, 0.5, 0.9])
    with pytest.raises(ActivationDominationError, match="coordinate 1"):
        evaluate_codeword(
            wrong,
            query,
            expected_matrix_sha256=wrong.matrix_sha256,
            expected_expert_id=3,
            expected_candidate_id=9,
        )
    assert select_first_dominating_codeword(
        query,
        [wrong, right],
        expected_matrix_sha256=right.matrix_sha256,
        expected_expert_id=3,
        expected_candidate_id=9,
    ) is right


def test_corrupted_stored_upper_vector_is_rejected_by_audit():
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    valid = build_dominating_codeword(
        matrix, [2.0, 2.0], codeword_id="valid", expert_id=1, candidate_id=4
    )
    corrupted = DominatingCodeword(
        "bad",
        valid.value,
        valid.stored_upper - 1.0,
        valid.matrix_sha256,
        valid.expert_id,
        valid.candidate_id,
    )
    with pytest.raises(ActivationCoverAuthenticationError, match="underestimates"):
        audit_codeword(corrupted, matrix)


def test_wrong_matrix_or_identity_cannot_be_retrieved_even_if_it_dominates():
    matrix = np.array([[1.0, 2.0]])
    other = np.array([[2.0, 1.0]])
    record = build_dominating_codeword(
        matrix, [10.0, 10.0], codeword_id="bound", expert_id=7, candidate_id=11
    )
    query = np.array([1.0, 1.0])
    with pytest.raises(ActivationCoverAuthenticationError):
        evaluate_codeword(
            record,
            query,
            expected_matrix_sha256=build_dominating_codeword(
                other, [10.0, 10.0], codeword_id="other", expert_id=7, candidate_id=11
            ).matrix_sha256,
            expected_expert_id=7,
            expected_candidate_id=11,
        )
    assert select_first_dominating_codeword(
        query,
        [record],
        expected_matrix_sha256=record.matrix_sha256,
        expected_expert_id=8,
        expected_candidate_id=11,
    ) is None


def test_blockwise_codewords_require_exact_complete_nonoverlapping_cover():
    composed = compose_blockwise_codeword(
        [BlockCodeword(0, 2, [1.0, 2.0]), BlockCodeword(2, 4, [3.0, 4.0])],
        4,
    )
    np.testing.assert_array_equal(composed, [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="omit"):
        compose_blockwise_codeword([BlockCodeword(0, 2, [1.0, 2.0])], 4)

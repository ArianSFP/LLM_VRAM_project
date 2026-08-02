"""Deterministic complete-coverage screen tests using a tiny controlled vocabulary."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from experiments.rankbounds_k2_signed_directional_v1.src.vocabulary_survivors import (
    EXPECTED_MODEL_SHA256,
    EXPECTED_SOURCE_EXPERIMENT_HEAD,
    EXPECTED_SOURCE_PARENT_COMMIT,
    VocabularyBlock,
    VocabularyCoverageError,
    VocabularyStageContext,
    authorize_complete_vocabulary_component,
    refine_materialized_survivors,
    screen_complete_vocabulary,
)


def controlled_blocks() -> tuple[VocabularyBlock, ...]:
    nominal = np.array([8.0, 9.4, 10.0, 9.5, 1.0, 8.0], dtype=np.float64)
    lower = np.array([-0.2, -0.2, -0.5, 0.0, -1.0, -1.0], dtype=np.float64)
    upper = np.array([0.2, 0.2, 0.5, 0.0, 1.0, 1.0], dtype=np.float64)
    return (
        VocabularyBlock(0, nominal[:2], lower[:2], upper[:2]),
        VocabularyBlock(2, nominal[2:5], lower[2:5], upper[2:5]),
        VocabularyBlock(5, nominal[5:], lower[5:], upper[5:]),
    )


def test_streaming_screen_accounts_for_every_row_and_keeps_equality() -> None:
    account = screen_complete_vocabulary(
        candidate_id=2,
        candidate_nominal_logit=np.float64(10.0),
        candidate_correction_lower=np.float64(-0.5),
        candidate_correction_upper=np.float64(0.5),
        blocks=controlled_blocks(),
        expected_rows=6,
        max_materialized_survivors=8,
    )
    assert account.compared_rows == 5
    assert account.eliminated_rows == 3
    assert account.survivor_count == 2
    assert account.survivor_ids == (1, 3)
    expected_hash = hashlib.sha256(
        (1).to_bytes(4, "little") + (3).to_bytes(4, "little")
    ).hexdigest()
    assert account.survivor_ids_sha256 == expected_hash
    assert account.maximum_survivor_lower_margin <= 0.0
    assert account.minimum_eliminated_lower_margin > 0.0


def test_refinement_requires_exact_survivor_identity_and_strict_positive_margins() -> None:
    account = screen_complete_vocabulary(
        candidate_id=2,
        candidate_nominal_logit=np.float64(10.0),
        candidate_correction_lower=np.float64(-0.5),
        candidate_correction_upper=np.float64(0.5),
        blocks=controlled_blocks(),
        expected_rows=6,
    )
    ambiguous = refine_materialized_survivors(
        account, np.array([1, 3], dtype=np.int64), np.array([0.2, 0.0])
    )
    assert not ambiguous.all_strictly_positive
    cleared = refine_materialized_survivors(
        account, np.array([1, 3], dtype=np.int64), np.array([0.2, 0.1])
    )
    assert cleared.all_strictly_positive
    with pytest.raises(VocabularyCoverageError, match="differ"):
        refine_materialized_survivors(
            account, np.array([3, 1], dtype=np.int64), np.array([0.2, 0.1])
        )


def test_gap_overlap_short_stream_and_candidate_mismatch_fail_closed() -> None:
    blocks = controlled_blocks()
    with pytest.raises(VocabularyCoverageError, match="gap or overlap"):
        screen_complete_vocabulary(
            candidate_id=2,
            candidate_nominal_logit=np.float64(10.0),
            candidate_correction_lower=np.float64(-0.5),
            candidate_correction_upper=np.float64(0.5),
            blocks=(blocks[0], VocabularyBlock(3, np.ones(3), np.zeros(3), np.zeros(3))),
            expected_rows=6,
        )
    with pytest.raises(VocabularyCoverageError, match="ended"):
        screen_complete_vocabulary(
            candidate_id=2,
            candidate_nominal_logit=np.float64(10.0),
            candidate_correction_lower=np.float64(-0.5),
            candidate_correction_upper=np.float64(0.5),
            blocks=blocks[:2],
            expected_rows=6,
        )
    with pytest.raises(VocabularyCoverageError, match="candidate scalar"):
        screen_complete_vocabulary(
            candidate_id=2,
            candidate_nominal_logit=np.float64(10.1),
            candidate_correction_lower=np.float64(-0.5),
            candidate_correction_upper=np.float64(0.5),
            blocks=blocks,
            expected_rows=6,
        )


def test_survivor_materialization_is_bounded_without_losing_counts_or_hash() -> None:
    account = screen_complete_vocabulary(
        candidate_id=2,
        candidate_nominal_logit=np.float64(10.0),
        candidate_correction_lower=np.float64(-0.5),
        candidate_correction_upper=np.float64(0.5),
        blocks=controlled_blocks(),
        expected_rows=6,
        max_materialized_survivors=1,
    )
    assert account.survivor_count == 2
    assert account.survivor_ids == ()
    assert account.materialization_status == "not_materialized_survivor_limit_exceeded"
    with pytest.raises(VocabularyCoverageError, match="not materialized"):
        refine_materialized_survivors(account, np.array([], dtype=np.int64), np.array([]))


def test_status_strings_cannot_authorize_complete_vocabulary_component() -> None:
    account = screen_complete_vocabulary(
        candidate_id=2,
        candidate_nominal_logit=np.float64(10.0),
        candidate_correction_lower=np.float64(-0.5),
        candidate_correction_upper=np.float64(0.5),
        blocks=controlled_blocks(),
        expected_rows=6,
    )
    refinement = refine_materialized_survivors(
        account, np.array([1, 3], dtype=np.int64), np.array([0.2, 0.1])
    )
    context = VocabularyStageContext(
        source_parent_commit=EXPECTED_SOURCE_PARENT_COMMIT,
        source_experiment_head=EXPECTED_SOURCE_EXPERIMENT_HEAD,
        new_experiment_head="a" * 40,
        model_sha256=EXPECTED_MODEL_SHA256,
        route_status="router_boundary_certified_component_only",
        fixed_route_status="gate_f_passed_grade_b2_fr",
        containment_failures=0,
        false_certificates=0,
        heldout_opened=False,
    )
    with pytest.raises(VocabularyCoverageError, match="authenticated router"):
        authorize_complete_vocabulary_component(account, refinement, context)


def test_block_rejects_integer_bounds_nonfinite_and_negative_width() -> None:
    with pytest.raises(ValueError, match="floating"):
        VocabularyBlock(0, np.array([1]), np.array([0]), np.array([0]))
    with pytest.raises(ValueError, match="finite"):
        VocabularyBlock(
            0,
            np.array([1.0, np.nan]),
            np.zeros(2),
            np.zeros(2),
        )
    with pytest.raises(ValueError, match="exceeds"):
        VocabularyBlock(0, np.ones(2), np.ones(2), np.zeros(2))

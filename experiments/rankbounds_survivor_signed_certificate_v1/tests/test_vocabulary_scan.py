from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from expert_side_factor import DeploymentInputError  # noqa: E402
from vocabulary_scan import (  # noqa: E402
    AUTHORITATIVE_VOCABULARY_ROWS,
    ScoreCentreEnclosure,
    complete_vocabulary_scan as _complete_vocabulary_scan,
    lowest_id_argmax,
    strict_candidate_from_exact_scores,
    seal_score_centres,
)


def complete_vocabulary_scan(*args, **kwargs):
    """Exercise scan mechanics without ever producing a Grade-B2 result."""

    kwargs.setdefault("allow_controlled_partial", True)
    return _complete_vocabulary_scan(*args, **kwargs)


def test_lowest_token_id_wins_exact_argmax_ties() -> None:
    scores = np.asarray([1.0, 7.0, 3.0, 7.0, 6.0])
    assert lowest_id_argmax(scores) == 1
    assert strict_candidate_from_exact_scores(scores, 1)
    assert not strict_candidate_from_exact_scores(scores, 3)


def test_complete_scan_covers_each_row_once_and_emits_all_survivors() -> None:
    centers = np.asarray([1.0, 9.0, 10.0, 10.0, 7.0])
    radii = np.asarray([0.0, 0.5, 0.0, 0.0, 4.0])
    result = complete_vocabulary_scan(
        centers, radii, candidate_id=2, chunk_rows=2
    )
    assert not result.complete_vocabulary_covered
    assert result.rows_covered == 5
    assert result.competitor_rows_covered == 4
    assert result.chunks == 3
    assert sum(chunk.rows_covered for chunk in result.chunk_checksums) == 5
    assert tuple(
        token
        for chunk in result.chunk_checksums
        for token in range(chunk.first_token_id, chunk.last_token_id + 1)
    ) == tuple(range(5))
    assert result.surviving_competitors == (3, 4)
    assert result.survivor_count == 2
    assert not result.certified


def test_candidate_is_excluded_only_after_its_zero_margin_is_processed() -> None:
    result = complete_vocabulary_scan(
        [5.0, 1.0, 0.0], [1000.0, 0.0, 0.0], candidate_id=0, chunk_rows=1
    )
    # Candidate radius is intentionally huge; the candidate never appears as
    # its own competitor, while both true competitors clear strictly.
    assert result.surviving_competitors == ()
    assert not result.certified
    assert result.rows_covered == 3


def test_strict_positive_margin_required_equality_always_survives() -> None:
    # Even though candidate 0 would win an exact tie under lowest-ID argmax,
    # the certificate contract requires strict lower margin > 0.
    result = complete_vocabulary_scan(
        [4.0, 4.0, 1.0], [0.0, 0.0, 0.0], candidate_id=0
    )
    assert result.surviving_competitors == (1,)
    assert not result.certified


def test_outward_boundary_rounding_fails_closed() -> None:
    # Nominal candidate advantage equals radius.  Subtraction is rounded down,
    # so the exact-zero lower endpoint is never treated as positive.
    result = complete_vocabulary_scan(
        [1.0, 0.5], [0.0, 0.5], candidate_id=0
    )
    assert result.surviving_competitors == (1,)


def test_infinite_valid_radius_survives_instead_of_becoming_zero() -> None:
    result = complete_vocabulary_scan(
        [10.0, -1000.0], [0.0, np.inf], candidate_id=0
    )
    assert result.surviving_competitors == (1,)
    assert not result.certified


def test_scan_is_deterministic_across_repeated_resume() -> None:
    rng = np.random.default_rng(20260730)
    centers = rng.normal(size=101)
    radii = np.abs(rng.normal(size=101))
    candidate = int(np.argmax(centers))
    first = complete_vocabulary_scan(
        centers, radii, candidate_id=candidate, chunk_rows=17
    )
    second = complete_vocabulary_scan(
        centers, radii, candidate_id=candidate, chunk_rows=17
    )
    assert first == second
    assert all(len(chunk.sha256) == 64 for chunk in first.chunk_checksums)


def test_chunking_changes_checksums_not_semantic_survivors() -> None:
    centers = np.linspace(-2.0, 2.0, 31)
    radii = np.linspace(0.0, 1.0, 31)
    candidate = 30
    small = complete_vocabulary_scan(
        centers, radii, candidate_id=candidate, chunk_rows=3
    )
    large = complete_vocabulary_scan(
        centers, radii, candidate_id=candidate, chunk_rows=31
    )
    assert small.surviving_competitors == large.surviving_competitors
    assert small.certified == large.certified
    assert small.rows_covered == large.rows_covered == 31
    assert small.chunk_checksums != large.chunk_checksums


@pytest.mark.parametrize(
    "bad_ids",
    [
        [0, 2, 1],
        [1, 2, 3],
        [0, 1, 1],
        [0, 1],
    ],
)
def test_scan_rejects_any_noncanonical_or_incomplete_vocabulary_ids(bad_ids) -> None:
    with pytest.raises(ValueError, match="exactly"):
        complete_vocabulary_scan(
            [3.0, 2.0, 1.0],
            [0.0, 0.0, 0.0],
            candidate_id=0,
            token_ids=bad_ids,
        )


def test_scan_rejects_oracle_deployment_inputs() -> None:
    with pytest.raises(DeploymentInputError):
        complete_vocabulary_scan(
            [3.0, 2.0],
            [0.0, 0.0],
            candidate_id=0,
            deployment_inputs={"full_hidden": np.ones(4)},
        )
    with pytest.raises(DeploymentInputError):
        complete_vocabulary_scan(
            [3.0, 2.0],
            [0.0, 0.0],
            candidate_id=0,
            deployment_inputs={"target_logits": [3.0, 2.0]},
        )


def test_candidate_center_override_is_not_a_deployment_API() -> None:
    with pytest.raises(TypeError, match="candidate_center"):
        complete_vocabulary_scan(
            [3.0, 2.0],
            [0.0, 0.0],
            candidate_id=0,
            candidate_center=np.inf,
        )


def test_partial_scan_cannot_claim_grade_b2_without_controlled_marker() -> None:
    with pytest.raises(ValueError, match="248320"):
        _complete_vocabulary_scan([3.0, 2.0], [0.0, 0.0], candidate_id=0)
    controlled = complete_vocabulary_scan(
        [3.0, 2.0], [0.0, 0.0], candidate_id=0
    )
    assert controlled.surviving_competitors == ()
    assert not controlled.certified
    assert not controlled.complete_vocabulary_covered


def test_production_scan_requires_authenticated_interval_complete_centres() -> None:
    centers = np.zeros(AUTHORITATIVE_VOCABULARY_ROWS)
    centers[0] = 10.0
    radii = np.zeros_like(centers)
    with pytest.raises(ValueError, match="authenticated"):
        _complete_vocabulary_scan(centers, radii, candidate_id=0)
    enclosure = seal_score_centres(
        centers, np.zeros_like(centers), model_sha256="1" * 64
    )
    result = _complete_vocabulary_scan(
        enclosure, radii, candidate_id=0, chunk_rows=16384
    )
    assert result.complete_vocabulary_covered
    assert result.certified
    assert result.competitor_rows_covered == AUTHORITATIVE_VOCABULARY_ROWS - 1


def test_every_competitor_above_candidate_survives() -> None:
    centers = np.asarray([0.0, 1.0, 2.0, 3.0])
    result = complete_vocabulary_scan(
        centers, np.zeros(4), candidate_id=0, chunk_rows=2
    )
    assert result.surviving_competitors == (1, 2, 3)
    assert result.worst_competitor == 3

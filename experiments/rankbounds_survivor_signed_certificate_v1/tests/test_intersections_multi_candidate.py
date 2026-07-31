from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from interval_intersection import (  # noqa: E402
    EmptyIntersectionError,
    MarginInterval,
    intersect_interval_arrays,
    intersect_intervals,
    strict_survivors,
)
from multi_candidate import (  # noqa: E402
    AUTHORITATIVE_VOCABULARY_ROWS,
    certify_margin_families,
    certify_score_intervals,
    lowest_id_argmax,
    shadow_top_candidates,
)
from proof_cascade import final_outcome, run_margin_cascade  # noqa: E402


def test_sound_intersection_can_supply_strict_lower_and_catch_competitor():
    result = intersect_intervals(
        [MarginInterval(-1.0, 5.0, "l2"), MarginInterval(2.0, 4.0, "width1")]
    )
    assert result.interval.lower == 2.0
    assert result.active_lower_source == "width1"
    assert strict_survivors([result.interval.lower], [91]) == ()


def test_negative_width_intersection_is_blocking():
    with pytest.raises(EmptyIntersectionError):
        intersect_intervals(
            [MarginInterval(2.0, 3.0, "first"), MarginInterval(-1.0, 1.0, "second")]
        )
    with pytest.raises(EmptyIntersectionError):
        intersect_interval_arrays(
            {"first": (np.array([2.0]), np.array([3.0])), "second": ([-1.0], [1.0])}
        )


def test_array_intersection_tracks_active_sources_and_contains_exact():
    exact = np.array([1.5, -0.2])
    result = intersect_interval_arrays(
        {
            "l2": (np.array([-2.0, -1.0]), np.array([4.0, 2.0])),
            "width1": (np.array([1.0, -0.5]), np.array([2.0, 0.5])),
        }
    )
    assert np.all(result.contains(exact))
    assert tuple(result.active_lower_source) == ("width1", "width1")


def test_top_two_can_recover_wrong_shadow_top_one_without_target_selection():
    shadow = np.full(AUTHORITATIVE_VOCABULARY_ROWS, -100.0)
    shadow[:3] = [10.0, 9.9, 1.0]
    candidates1 = shadow_top_candidates(shadow, 1)
    candidates2 = shadow_top_candidates(shadow, 2)
    assert candidates1 == (0,)
    assert candidates2 == (0, 1)
    # The continuous interval proof says token 1 is strictly best.
    lower = np.full(AUTHORITATIVE_VOCABULARY_ROWS, -100.1)
    upper = np.full(AUTHORITATIVE_VOCABULARY_ROWS, -99.9)
    lower[:3] = [4.9, 5.9, 0.9]
    upper[:3] = [5.1, 6.1, 1.1]
    assert certify_score_intervals(lower, upper, candidates1).certified_token is None
    assert certify_score_intervals(lower, upper, candidates2).certified_token == 1


def test_lowest_id_exact_tie_is_preserved_but_strict_certificate_fails_closed():
    scores = np.full(AUTHORITATIVE_VOCABULARY_ROWS, -100.0)
    scores[:3] = [3.0, 3.0, 2.0]
    assert lowest_id_argmax(scores[:3]) == 0
    result = certify_score_intervals(scores, scores, (0, 1))
    assert result.certified_token is None


def test_incomplete_candidate_margin_family_cannot_certify():
    with pytest.raises(ValueError, match="invalid"):
        certify_margin_families({0: ((1, 2), np.array([1.0, 1.0]))})


def test_cascade_never_reintroduces_survivors_and_records_exact_ambiguity():
    ids = (10, 20, 30)
    intervals = {
        "COARSE": (np.array([-1.0, 0.2, -0.4]), np.array([2.0, 1.0, 1.0])),
        "D4": (np.array([0.1, 0.5, -0.2]), np.array([0.5, 0.8, 0.2])),
        "D6": (np.array([0.2, 0.6, 0.0]), np.array([0.4, 0.7, 0.0])),
        "DEXACT": (np.array([0.3, 0.65, 0.0]), np.array([0.3, 0.65, 0.0])),
    }
    steps = run_margin_cascade(ids, intervals)
    assert [step.survivor_ids for step in steps] == [(10, 30), (30,), (30,), (30,)]
    assert final_outcome(steps) == "uncertified_after_exact_D"


def test_cascade_rejects_disjoint_claims_for_same_margin():
    with pytest.raises(ArithmeticError, match="negative-width"):
        run_margin_cascade(
            (7,),
            {
                "COARSE": (np.array([-2.0]), np.array([-1.0])),
                "D4": (np.array([1.0]), np.array([2.0])),
            },
        )

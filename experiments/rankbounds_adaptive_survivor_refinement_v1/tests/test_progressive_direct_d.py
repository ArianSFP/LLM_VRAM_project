from __future__ import annotations

import sys
from pathlib import Path

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from progressive_direct_d import (  # noqa: E402
    CascadeContainmentError,
    StageInterval,
    assert_monotone,
    intersect_interval,
    replay_direct_d,
)


def observation(competitor: int, stage: str, lower: float, upper: float, cost: int) -> StageInterval:
    return StageInterval(competitor, stage, lower, upper, cost, 8, 512, "a" * 64)


def test_interval_intersection_tightens_and_negative_width_fails_closed() -> None:
    assert intersect_interval((-2.0, 4.0), (1.0, 5.0)) == (1.0, 4.0)
    with pytest.raises(CascadeContainmentError):
        intersect_interval((-2.0, -1.0), (1.0, 2.0))


def test_replay_charges_only_unresolved_rows_and_stops_early() -> None:
    observations = {
        (7, "D4"): observation(7, "D4", 1.0, 2.0, 10),
        (8, "D4"): observation(8, "D4", -1.0, 2.0, 10),
        (8, "D6"): observation(8, "D6", 0.2, 0.4, 20),
    }
    replay = replay_direct_d([8, 7], observations)
    assert replay.initial == (7, 8)
    assert replay.after_d4 == (8,)
    assert replay.after_d6 == ()
    assert replay.after_exact == ()
    assert replay.logical_bytes == 40  # two D4 rows, one D6 row
    assert [row["stage"] for row in replay.stage_rows] == ["D4", "D6"]


def test_exact_stage_is_required_and_survivors_never_grow() -> None:
    observations = {
        (3, "D4"): observation(3, "D4", -2.0, 2.0, 1),
        (3, "D6"): observation(3, "D6", -1.0, 1.0, 1),
        (3, "DEXACT"): observation(3, "DEXACT", 0.1, 0.1, 1),
    }
    replay = replay_direct_d([3], observations)
    assert replay.after_d4 == replay.after_d6 == (3,)
    assert replay.after_exact == ()
    assert_monotone([replay.initial, replay.after_d4, replay.after_d6, replay.after_exact])
    with pytest.raises(CascadeContainmentError):
        assert_monotone([{1}, {1, 2}])


def test_equality_remains_ambiguous() -> None:
    observations = {
        (1, "D4"): observation(1, "D4", 0.0, 1.0, 1),
        (1, "D6"): observation(1, "D6", 0.0, 0.5, 1),
        (1, "DEXACT"): observation(1, "DEXACT", 0.0, 0.0, 1),
    }
    replay = replay_direct_d([1], observations)
    assert replay.after_exact == (1,)
    assert not replay.certified


"""Fail-closed helpers for replaying authenticated D4/D6/DEXACT rows.

This module is deliberately independent of target labels.  The genuine runner
builds the stage intervals from authenticated direct-D records, then hands the
small immutable observations here for survivor and traffic accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence


STAGES = ("D4", "D6", "DEXACT")


class CascadeContainmentError(ArithmeticError):
    """A refinement failed to preserve a nonempty interval."""


@dataclass(frozen=True)
class StageInterval:
    competitor: int
    stage: str
    lower: float
    upper: float
    logical_bytes: int
    pages_4k: int
    macs: int
    checksum: str

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"unknown direct-D stage: {self.stage}")
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError("direct-D interval endpoints must be finite")
        if self.lower > self.upper:
            raise CascadeContainmentError("negative-width direct-D interval")
        if min(self.logical_bytes, self.pages_4k, self.macs) < 0:
            raise ValueError("direct-D costs cannot be negative")

    @property
    def clears(self) -> bool:
        return self.lower > 0.0


@dataclass(frozen=True)
class CascadeReplay:
    initial: tuple[int, ...]
    after_d4: tuple[int, ...]
    after_d6: tuple[int, ...]
    after_exact: tuple[int, ...]
    logical_bytes: int
    pages_4k: int
    macs: int
    stage_rows: tuple[dict[str, object], ...]

    @property
    def certified(self) -> bool:
        return not self.after_exact


def intersect_interval(
    current: tuple[float, float], refinement: tuple[float, float]
) -> tuple[float, float]:
    """Intersect two sound intervals, failing closed on negative width."""

    if current[0] > current[1] or refinement[0] > refinement[1]:
        raise CascadeContainmentError("cannot intersect an invalid interval")
    result = (max(current[0], refinement[0]), min(current[1], refinement[1]))
    if result[0] > result[1]:
        raise CascadeContainmentError("sound interval intersection has negative width")
    return result


def replay_direct_d(
    survivors: Iterable[int],
    observations: Mapping[tuple[int, str], StageInterval],
) -> CascadeReplay:
    """Replay D4 -> D6 -> DEXACT with incremental, early-stop accounting."""

    initial = tuple(sorted(map(int, survivors)))
    if len(set(initial)) != len(initial):
        raise ValueError("survivor IDs duplicate")
    active = set(initial)
    intervals = {competitor: (-math.inf, math.inf) for competitor in initial}
    total_bytes = total_pages = total_macs = 0
    snapshots: dict[str, tuple[int, ...]] = {}
    rows: list[dict[str, object]] = []
    for stage in STAGES:
        entering = tuple(sorted(active))
        eliminated: list[int] = []
        stage_bytes = stage_pages = stage_macs = 0
        for competitor in entering:
            try:
                observation = observations[(competitor, stage)]
            except KeyError as error:
                raise KeyError(
                    f"missing {stage} observation for competitor {competitor}"
                ) from error
            current = intersect_interval(
                intervals[competitor], (observation.lower, observation.upper)
            )
            intervals[competitor] = current
            if current[0] > 0.0:
                eliminated.append(competitor)
            stage_bytes += observation.logical_bytes
            stage_pages += observation.pages_4k
            stage_macs += observation.macs
        active.difference_update(eliminated)
        total_bytes += stage_bytes
        total_pages += stage_pages
        total_macs += stage_macs
        snapshots[stage] = tuple(sorted(active))
        rows.append(
            {
                "stage": stage,
                "survivors_entering": len(entering),
                "eliminated": len(eliminated),
                "survivors_remaining": len(active),
                "incremental_logical_bytes": stage_bytes,
                "incremental_pages_4k": stage_pages,
                "incremental_macs": stage_macs,
                "cumulative_logical_bytes": total_bytes,
                "cumulative_pages_4k": total_pages,
                "cumulative_macs": total_macs,
            }
        )
        if not active:
            for omitted in STAGES[STAGES.index(stage) + 1 :]:
                snapshots[omitted] = ()
            break
    return CascadeReplay(
        initial=initial,
        after_d4=snapshots.get("D4", initial),
        after_d6=snapshots.get("D6", snapshots.get("D4", initial)),
        after_exact=snapshots.get(
            "DEXACT", snapshots.get("D6", snapshots.get("D4", initial))
        ),
        logical_bytes=total_bytes,
        pages_4k=total_pages,
        macs=total_macs,
        stage_rows=tuple(rows),
    )


def assert_monotone(sequence: Sequence[Iterable[int]]) -> None:
    """Require each survivor set to be a subset of its predecessor."""

    previous: set[int] | None = None
    for values in sequence:
        current = set(map(int, values))
        if previous is not None and not current.issubset(previous):
            raise CascadeContainmentError("survivor set grew during refinement")
        previous = current

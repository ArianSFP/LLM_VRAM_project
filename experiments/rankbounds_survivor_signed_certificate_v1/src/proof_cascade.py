"""Fail-closed survivor bookkeeping for the complete mathematical cascade."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


CASCADE_STAGES = (
    "COARSE",
    "COLUMNS",
    "D0",
    "D4",
    "DS",
    "D6",
    "D8",
    "D12",
    "D16",
    "DEXACT",
)


@dataclass(frozen=True)
class CascadeStep:
    stage: str
    survivor_ids: tuple[int, ...]
    eliminated_ids: tuple[int, ...]
    lower: np.ndarray
    upper: np.ndarray
    logical_bytes: int = 0
    pages_4k: int = 0
    macs: int = 0

    def __post_init__(self) -> None:
        if self.stage not in CASCADE_STAGES:
            raise ValueError("unknown certificate cascade stage")
        survivors = tuple(map(int, self.survivor_ids))
        eliminated = tuple(map(int, self.eliminated_ids))
        if len(set(survivors)) != len(survivors) or len(set(eliminated)) != len(eliminated):
            raise ValueError("cascade token IDs must be unique")
        if set(survivors) & set(eliminated):
            raise ValueError("a row cannot be both surviving and eliminated")
        lower = np.asarray(self.lower, dtype=np.float64)
        upper = np.asarray(self.upper, dtype=np.float64)
        if lower.ndim != 1 or lower.shape != upper.shape or np.any(np.isnan(lower)):
            raise ValueError("cascade interval arrays are invalid")
        if np.any(np.isnan(upper)) or np.any(lower > upper):
            raise ValueError("cascade interval arrays are invalid")
        if min(int(self.logical_bytes), int(self.pages_4k), int(self.macs)) < 0:
            raise ValueError("cascade counters must be nonnegative")
        object.__setattr__(self, "survivor_ids", survivors)
        object.__setattr__(self, "eliminated_ids", eliminated)
        object.__setattr__(self, "lower", np.ascontiguousarray(lower))
        object.__setattr__(self, "upper", np.ascontiguousarray(upper))

    @property
    def certified(self) -> bool:
        return len(self.survivor_ids) == 0


def validate_cascade(steps: Sequence[CascadeStep]) -> tuple[CascadeStep, ...]:
    values = tuple(steps)
    indices = [CASCADE_STAGES.index(step.stage) for step in values]
    if indices != sorted(indices) or len(indices) != len(set(indices)):
        raise ValueError("cascade stages must be unique and ordered")
    previous: set[int] | None = None
    terminal = False
    for step in values:
        current = set(step.survivor_ids)
        if terminal:
            raise ValueError("cascade continued after every competitor was eliminated")
        if previous is not None and not current <= previous:
            returned = sorted(current - previous)
            raise ValueError(f"eliminated competitors reappeared: {returned[:4]}")
        if previous is not None and set(step.eliminated_ids) != previous - current:
            raise ValueError("cascade eliminated_ids do not match the survivor transition")
        previous = current
        terminal = not current
    return values


def run_margin_cascade(
    competitor_ids: Sequence[int],
    stage_intervals: Mapping[str, tuple[object, object]],
    *,
    stage_costs: Mapping[str, tuple[int, int, int]] | None = None,
) -> tuple[CascadeStep, ...]:
    """Apply strict positive lower-margin elimination stage by stage."""

    ids = tuple(map(int, competitor_ids))
    if len(set(ids)) != len(ids):
        raise ValueError("competitor IDs must be unique")
    costs = {} if stage_costs is None else dict(stage_costs)
    order = [stage for stage in CASCADE_STAGES if stage in stage_intervals]
    unknown = set(stage_intervals) - set(CASCADE_STAGES)
    if unknown:
        raise ValueError(f"unknown cascade stages: {sorted(unknown)}")
    active = np.ones(len(ids), dtype=bool)
    active_lower = np.full(len(ids), -np.inf, dtype=np.float64)
    active_upper = np.full(len(ids), np.inf, dtype=np.float64)
    output: list[CascadeStep] = []
    previous_ids = set(ids)
    for stage in order:
        lower = np.asarray(stage_intervals[stage][0], dtype=np.float64)
        upper = np.asarray(stage_intervals[stage][1], dtype=np.float64)
        if lower.shape != (len(ids),) or upper.shape != lower.shape:
            raise ValueError(f"stage {stage} interval shape is invalid")
        if np.any(np.isnan(lower)) or np.any(np.isnan(upper)) or np.any(lower > upper):
            raise ValueError(f"stage {stage} intervals are invalid")
        # Every stage claims to enclose the same exact margin.  Intersect all
        # such claims before using them.  Disjoint intervals are a blocking
        # soundness error, including for a row eliminated at an earlier stage.
        active_lower = np.maximum(active_lower, lower)
        active_upper = np.minimum(active_upper, upper)
        invalid = active_lower > active_upper
        if np.any(invalid):
            first = int(np.flatnonzero(invalid)[0])
            raise ArithmeticError(
                f"negative-width cascade intersection at stage {stage}, "
                f"competitor {ids[first]}: {active_lower[first]} > "
                f"{active_upper[first]}"
            )
        # Only active rows are considered; a proof row can never re-enter.
        active &= active_lower <= 0.0
        survivor_ids = tuple(ids[index] for index in np.flatnonzero(active))
        survivor_set = set(survivor_ids)
        eliminated = tuple(sorted(previous_ids - survivor_set))
        logical_bytes, pages, macs = costs.get(stage, (0, 0, 0))
        output.append(
            CascadeStep(
                stage,
                survivor_ids,
                eliminated,
                active_lower.copy(),
                active_upper.copy(),
                int(logical_bytes),
                int(pages),
                int(macs),
            )
        )
        previous_ids = survivor_set
        if not survivor_ids:
            break
    return validate_cascade(output)


def final_outcome(steps: Sequence[CascadeStep]) -> str:
    values = validate_cascade(steps)
    if not values:
        return "not_run"
    if values[-1].certified:
        return "certified"
    if values[-1].stage == "DEXACT":
        return "uncertified_after_exact_D"
    return "continue"


__all__ = [
    "CASCADE_STAGES",
    "CascadeStep",
    "final_outcome",
    "run_margin_cascade",
    "validate_cascade",
]

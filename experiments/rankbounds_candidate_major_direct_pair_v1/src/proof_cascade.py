"""Monotone survivor bookkeeping with incremental runtime accounting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from progressive_direct_d import DirectDContainmentError, ensure_deployable_inputs


CASCADE_STAGES = ("COARSE", "D4", "DS", "D6", "DEXACT")


def _interval_vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or np.any(np.isnan(result)):
        raise ValueError(f"{name} must be a one-dimensional non-NaN vector")
    return np.ascontiguousarray(result)


@dataclass(frozen=True)
class StageIntervals:
    stage: str
    lower: np.ndarray
    upper: np.ndarray
    fixed_incremental_bytes: int = 0
    bytes_per_active_survivor: int = 0
    macs_per_active_survivor: int = 0

    def __post_init__(self) -> None:
        if self.stage not in CASCADE_STAGES:
            raise ValueError("unknown proof-cascade stage")
        lower = _interval_vector(self.lower, name="lower")
        upper = _interval_vector(self.upper, name="upper")
        if lower.shape != upper.shape or np.any(lower > upper):
            raise DirectDContainmentError("stage interval is invalid")
        counters = (
            int(self.fixed_incremental_bytes),
            int(self.bytes_per_active_survivor),
            int(self.macs_per_active_survivor),
        )
        if min(counters) < 0:
            raise ValueError("stage costs cannot be negative")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)


@dataclass(frozen=True)
class CascadeStep:
    stage: str
    survivor_ids: tuple[int, ...]
    eliminated_ids: tuple[int, ...]
    lower: np.ndarray
    upper: np.ndarray
    incremental_bytes: int
    cumulative_bytes: int
    incremental_macs: int
    cumulative_macs: int

    @property
    def certified(self) -> bool:
        return not self.survivor_ids


def validate_cascade(steps: Sequence[CascadeStep]) -> tuple[CascadeStep, ...]:
    values = tuple(steps)
    stage_indices = [CASCADE_STAGES.index(step.stage) for step in values]
    if stage_indices != sorted(stage_indices) or len(stage_indices) != len(set(stage_indices)):
        raise ValueError("cascade stages must be unique and ordered")
    previous: set[int] | None = None
    cumulative_bytes = 0
    cumulative_macs = 0
    for index, step in enumerate(values):
        current = set(step.survivor_ids)
        if previous is not None:
            if not current <= previous:
                raise ValueError("an eliminated survivor reappeared")
            if set(step.eliminated_ids) != previous - current:
                raise ValueError("eliminated IDs do not match the survivor transition")
        cumulative_bytes += int(step.incremental_bytes)
        cumulative_macs += int(step.incremental_macs)
        if step.cumulative_bytes != cumulative_bytes or step.cumulative_macs != cumulative_macs:
            raise ValueError("cascade cumulative accounting is inconsistent")
        if not current and index != len(values) - 1:
            raise ValueError("cascade continued after token certification")
        previous = current
    return values


def run_proof_cascade(
    competitor_ids: Sequence[int],
    stages: Sequence[StageIntervals],
    *,
    deployment_inputs: Mapping[str, Any] | None = None,
) -> tuple[CascadeStep, ...]:
    """Intersect sound margins, eliminate strictly positive rows, stop early."""

    ensure_deployable_inputs(deployment_inputs)
    ids = tuple(map(int, competitor_ids))
    if len(set(ids)) != len(ids):
        raise ValueError("competitor IDs must be unique")
    values = tuple(stages)
    indices = [CASCADE_STAGES.index(stage.stage) for stage in values]
    if indices != sorted(indices) or len(indices) != len(set(indices)):
        raise ValueError("cascade stages must be unique and ordered")
    if any(stage.lower.shape != (len(ids),) for stage in values):
        raise ValueError("stage intervals do not cover every declared competitor")
    active = np.ones(len(ids), dtype=bool)
    lower = np.full(len(ids), -np.inf, dtype=np.float64)
    upper = np.full(len(ids), np.inf, dtype=np.float64)
    previous_ids = set(ids)
    cumulative_bytes = 0
    cumulative_macs = 0
    output: list[CascadeStep] = []
    for stage in values:
        if not np.any(active):
            break
        entering = int(np.count_nonzero(active))
        next_lower = np.maximum(lower, stage.lower)
        next_upper = np.minimum(upper, stage.upper)
        invalid = active & (next_lower > next_upper)
        if np.any(invalid):
            first = int(np.flatnonzero(invalid)[0])
            raise DirectDContainmentError(
                f"negative-width intersection at {stage.stage} for competitor {ids[first]}"
            )
        lower, upper = next_lower, next_upper
        active &= lower <= 0.0  # strict positive only; equality survives
        survivors = tuple(ids[index] for index in np.flatnonzero(active))
        survivor_set = set(survivors)
        eliminated = tuple(sorted(previous_ids - survivor_set))
        incremental_bytes = (
            int(stage.fixed_incremental_bytes)
            + entering * int(stage.bytes_per_active_survivor)
        )
        incremental_macs = entering * int(stage.macs_per_active_survivor)
        cumulative_bytes += incremental_bytes
        cumulative_macs += incremental_macs
        output.append(
            CascadeStep(
                stage.stage,
                survivors,
                eliminated,
                lower.copy(),
                upper.copy(),
                incremental_bytes,
                cumulative_bytes,
                incremental_macs,
                cumulative_macs,
            )
        )
        previous_ids = survivor_set
    return validate_cascade(output)


def run_margin_cascade(
    competitor_ids: Sequence[int],
    stage_intervals: Mapping[str, tuple[object, object]],
    *,
    stage_costs: Mapping[str, tuple[int, int, int]] | None = None,
    deployment_inputs: Mapping[str, Any] | None = None,
) -> tuple[CascadeStep, ...]:
    """Mapping convenience wrapper; costs are fixed bytes, bytes/row, MACs/row."""

    costs = {} if stage_costs is None else dict(stage_costs)
    unknown = set(stage_intervals) - set(CASCADE_STAGES)
    if unknown:
        raise ValueError(f"unknown cascade stages: {sorted(unknown)}")
    stages: list[StageIntervals] = []
    for name in CASCADE_STAGES:
        if name not in stage_intervals:
            continue
        fixed, per_row, macs = costs.get(name, (0, 0, 0))
        stages.append(
            StageIntervals(
                name,
                stage_intervals[name][0],
                stage_intervals[name][1],
                fixed,
                per_row,
                macs,
            )
        )
    return run_proof_cascade(
        competitor_ids, stages, deployment_inputs=deployment_inputs
    )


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
    "StageIntervals",
    "final_outcome",
    "run_margin_cascade",
    "run_proof_cascade",
    "validate_cascade",
]

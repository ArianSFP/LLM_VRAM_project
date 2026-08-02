"""Fail-closed bookkeeping for the mathematical proof cascade."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


STAGES = (
    "rank_zero_shadow",
    "shared_signed_factor",
    "complete_sequential_screen",
    "multi_factor_intersection",
    "exact_indexed_search",
    "direct_d_4bit",
    "sparse_signed_d",
    "direct_d_6bit",
    "higher_proof_row_precision",
    "exact_interval_complete_d",
)


@dataclass(frozen=True)
class CascadeRecord:
    stage: str
    surviving_competitors: int
    lower_candidate_margin: float
    largest_competitor_upper_margin: float
    logical_bytes: int
    pages_4k: int
    macs: int
    elapsed_seconds: float
    outcome: str

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError("unknown proof stage")
        if min(
            self.surviving_competitors,
            self.logical_bytes,
            self.pages_4k,
            self.macs,
        ) < 0:
            raise ValueError("cascade counters must be nonnegative")
        if self.outcome not in {"continue", "certified", "uncertified", "not_run"}:
            raise ValueError("invalid cascade outcome")


def validate_cascade(records: Iterable[CascadeRecord]) -> tuple[CascadeRecord, ...]:
    rows = tuple(records)
    indices = [STAGES.index(row.stage) for row in rows]
    if indices != sorted(indices) or len(indices) != len(set(indices)):
        raise ValueError("cascade stages must be unique and ordered")
    previous = None
    terminal = False
    for row in rows:
        if terminal and row.outcome != "not_run":
            raise ValueError("work continued after a terminal stage")
        if previous is not None and row.surviving_competitors > previous:
            raise ValueError("survivor set grew across a refinement")
        previous = row.surviving_competitors
        terminal = row.outcome in {"certified", "uncertified"}
    return rows


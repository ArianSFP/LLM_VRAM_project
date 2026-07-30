"""Fail-closed cost-aware action selection.

The selector chooses what diagnostic to evaluate next.  It never authorizes a
certificate; callers must independently recompute the applicable bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Action:
    name: str
    predicted_deficit_after: float
    encoded_bytes: int
    macs: int
    latency_seconds: float
    stable_index: int


def choose_action(
    current_deficit: float,
    actions: Iterable[Action],
    *,
    lambda_macs: float,
    lambda_latency: float,
) -> Action:
    candidates = list(actions)
    if not candidates:
        raise ValueError("at least one action is required")

    def score(action: Action) -> tuple[float, str, int]:
        gain = max(current_deficit - action.predicted_deficit_after, 0.0)
        cost = (
            action.encoded_bytes
            + lambda_macs * action.macs
            + lambda_latency * action.latency_seconds
        )
        ratio = float("inf") if cost == 0.0 and gain > 0.0 else (
            gain / cost if cost > 0.0 else 0.0
        )
        return (-ratio, action.name, action.stable_index)

    return min(candidates, key=score)

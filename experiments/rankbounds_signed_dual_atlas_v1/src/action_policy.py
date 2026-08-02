"""Proposal-only scheduling policies for proof refinement actions.

Policies choose work; they never alter an interval or authorize a
certificate.  Callers must apply the selected action through a proof module
and independently recompute strict mathematical containment afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping


@dataclass(frozen=True)
class RefinementCandidate:
    action_id: str
    action_type: str
    predicted_radius_reduction: float
    predicted_signed_contribution: float
    bytes: int
    pages: int
    macs: int
    latency_seconds: float
    expert_id: int | None = None
    block_id: int | None = None

    def __post_init__(self) -> None:
        if not self.action_id or not self.action_type:
            raise ValueError("refinement action identifiers must be nonempty")
        for name in (
            "predicted_radius_reduction",
            "predicted_signed_contribution",
            "latency_seconds",
        ):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if self.predicted_radius_reduction < 0.0:
            raise ValueError("predicted radius reduction must be nonnegative")
        if self.bytes < 0 or self.pages < 0 or self.macs < 0:
            raise ValueError("action costs must be nonnegative")
        if self.latency_seconds < 0.0:
            raise ValueError("latency must be nonnegative")


@dataclass(frozen=True)
class PolicyWeights:
    lambda_macs: float = 0.0
    lambda_pages: float = 4096.0
    lambda_latency: float = 0.0

    def __post_init__(self) -> None:
        for name in ("lambda_macs", "lambda_pages", "lambda_latency"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("policy weights must be finite and nonnegative")


@dataclass(frozen=True)
class ActionProposal:
    policy: str
    selected: RefinementCandidate
    score: float
    candidates_considered: int


def _denominator(
    action: RefinementCandidate,
    weights: PolicyWeights,
) -> float:
    cost = (
        float(action.bytes)
        + weights.lambda_macs * float(action.macs)
        + weights.lambda_pages * float(action.pages)
        + weights.lambda_latency * float(action.latency_seconds)
    )
    return max(cost, 1.0)


def propose_action(
    actions: Iterable[RefinementCandidate],
    *,
    policy: str,
    weights: PolicyWeights = PolicyWeights(),
) -> ActionProposal:
    """Return one deterministic proposal without changing proof state."""

    candidates = tuple(actions)
    if not candidates:
        raise ValueError("no refinement action is available")
    supported = {
        "largest_radius",
        "largest_signed_contribution",
        "reduction_per_byte",
        "reduction_per_page",
        "reduction_per_mac",
        "weighted_deficit_reduction",
    }
    if policy not in supported:
        raise ValueError(f"unsupported action policy {policy!r}")

    def score(action: RefinementCandidate) -> float:
        if policy == "largest_radius":
            return action.predicted_radius_reduction
        if policy == "largest_signed_contribution":
            return abs(action.predicted_signed_contribution)
        if policy == "reduction_per_byte":
            return action.predicted_radius_reduction / max(action.bytes, 1)
        if policy == "reduction_per_page":
            return action.predicted_radius_reduction / max(action.pages, 1)
        if policy == "reduction_per_mac":
            return action.predicted_radius_reduction / max(action.macs, 1)
        return action.predicted_radius_reduction / _denominator(
            action, weights
        )

    ranked = sorted(
        ((score(action), action) for action in candidates),
        key=lambda item: (
            -item[0],
            item[1].bytes,
            item[1].pages,
            item[1].macs,
            item[1].action_id,
        ),
    )
    selected_score, selected = ranked[0]
    return ActionProposal(
        policy,
        selected,
        float(selected_score),
        len(candidates),
    )


def oracle_action_regret(
    proposal: ActionProposal,
    observed_radius_reductions: Mapping[str, float],
    *,
    normalize_by: str = "none",
) -> float:
    """Compare a proposal with the best observed action.

    This is an evaluation statistic only; observed outcomes must never be
    used retroactively to certify or to tune held-out data.
    """

    if proposal.selected.action_id not in observed_radius_reductions:
        raise ValueError("selected action lacks an observed outcome")
    prepared: dict[str, float] = {}
    for action_id, value_raw in observed_radius_reductions.items():
        value = float(value_raw)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("observed reductions must be finite/nonnegative")
        prepared[str(action_id)] = value
    chosen = prepared[proposal.selected.action_id]
    best = max(prepared.values())
    regret = best - chosen
    if normalize_by == "none":
        return regret
    if normalize_by == "best":
        return 0.0 if best == 0.0 else regret / best
    raise ValueError("normalize_by must be 'none' or 'best'")


__all__ = [
    "ActionProposal",
    "PolicyWeights",
    "RefinementCandidate",
    "oracle_action_regret",
    "propose_action",
]

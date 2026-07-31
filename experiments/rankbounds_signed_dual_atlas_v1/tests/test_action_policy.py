from __future__ import annotations

import pytest

from action_policy import (
    PolicyWeights,
    RefinementCandidate,
    oracle_action_regret,
    propose_action,
)


def _actions() -> tuple[RefinementCandidate, ...]:
    return (
        RefinementCandidate("a", "bitplane", 4.0, -1.0, 4096, 1, 512, 1e-4),
        RefinementCandidate("b", "split", 6.0, 0.5, 12288, 3, 64, 2e-4),
        RefinementCandidate("c", "exact_block", 2.0, 3.0, 1024, 1, 2048, 5e-5),
    )


def test_policies_are_deterministic_proposals_only() -> None:
    actions = _actions()
    assert propose_action(actions, policy="largest_radius").selected.action_id == "b"
    assert (
        propose_action(actions, policy="largest_signed_contribution")
        .selected.action_id
        == "c"
    )
    assert (
        propose_action(actions, policy="reduction_per_byte")
        .selected.action_id
        == "c"
    )
    assert (
        propose_action(actions, policy="reduction_per_page")
        .selected.action_id
        == "a"
    )
    # Inputs are immutable and no proof state/certificate is returned.
    assert [action.action_id for action in actions] == ["a", "b", "c"]


def test_weighted_policy_and_oracle_regret() -> None:
    proposal = propose_action(
        _actions(),
        policy="weighted_deficit_reduction",
        weights=PolicyWeights(
            lambda_macs=2.0,
            lambda_pages=4096.0,
            lambda_latency=1e6,
        ),
    )
    observed = {"a": 3.0, "b": 8.0, "c": 1.0}
    assert oracle_action_regret(proposal, observed) >= 0.0
    assert 0.0 <= oracle_action_regret(
        proposal, observed, normalize_by="best"
    ) <= 1.0


def test_invalid_costs_and_missing_outcome_fail_closed() -> None:
    with pytest.raises(ValueError):
        RefinementCandidate("x", "bad", -1.0, 0.0, 0, 0, 0, 0.0)
    proposal = propose_action(_actions(), policy="largest_radius")
    with pytest.raises(ValueError):
        oracle_action_regret(proposal, {"a": 1.0})

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import sys
from pathlib import Path

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from signed_block_study import (  # noqa: E402
    AuthenticationFailure,
    BlockAction,
    ContainmentFailure,
    Endpoints,
    _block_actions,
    evaluate_refinement_policy,
    exact_dyadic_dot_endpoints,
    exact_weighted_interval,
)
from dual_database import (  # noqa: E402
    DualRowIdentity,
    DualRowProvenance,
    StoredDualRow,
)
from dual_reference import IntervalVector  # noqa: E402
from folded_head import MODEL_SHA256  # noqa: E402


def _action(
    action_id: str,
    coarse: tuple[int, int],
    exact: tuple[int, int],
    *,
    block: int,
) -> BlockAction:
    return BlockAction(
        action_id,
        0,
        7,
        block,
        block,
        block + 1,
        Endpoints(Fraction(coarse[0]), Fraction(coarse[1])),
        Endpoints(Fraction(exact[0]), Fraction(exact[1])),
        16,
        1,
        1,
    )


def test_endpoint_dot_handles_sign_changes_exactly() -> None:
    lower = np.asarray([-2.0, 1.0, -4.0])
    upper = np.asarray([-1.0, 3.0, 0.0])
    activation = np.asarray([-3.0, 2.0, -0.5])
    interval = exact_dyadic_dot_endpoints(lower, upper, activation)
    # [-2,-1]*-3 + [1,3]*2 + [-4,0]*-.5 = [5, 14].
    assert interval == Endpoints(Fraction(5), Fraction(14))
    weighted = exact_weighted_interval(interval, -0.5)
    assert weighted == Endpoints(Fraction(-7), Fraction(-5, 2))


def test_refinement_is_nested_contains_nominal_and_exactifies() -> None:
    actions = (
        _action("a", (-5, 5), (2, 3), block=0),
        _action("b", (-4, 4), (1, 2), block=1),
    )
    result = evaluate_refinement_policy(
        Endpoints(Fraction(-1), Fraction(1)),
        actions,
        policy="largest_radius_contribution",
        nominal_margin=4.0,
    )
    assert result.initial == Endpoints(Fraction(-10), Fraction(10))
    assert result.certified_positive
    assert result.final.contains(Fraction(4))
    assert all(row["nested"] for row in result.action_rows)
    assert all(row["nominal_margin_contained"] for row in result.action_rows)
    assert result.containment_failures == 0


def test_oracle_regret_is_zero_for_oracle_policy() -> None:
    actions = (
        _action("small", (-5, 5), (-4, 5), block=0),
        _action("large", (-5, 5), (2, 5), block=1),
    )
    result = evaluate_refinement_policy(
        Endpoints(Fraction(-1), Fraction(1)),
        actions,
        policy="oracle_lower_gain",
        nominal_margin=7.0,
    )
    assert result.regret_rows
    assert all(row["absolute_lower_gain_regret"] == 0.0 for row in result.regret_rows)


def test_noncontained_exact_block_fails_closed() -> None:
    with pytest.raises(ContainmentFailure, match="not contained"):
        _action("bad", (-1, 1), (-2, 0), block=0)


def test_block_builder_uses_both_authenticated_endpoints() -> None:
    reference = IntervalVector(
        np.linspace(-1.0, 1.0, 512),
        np.full(512, 2.0**-40),
        "contained_test_reference",
    )
    identity = DualRowIdentity("D", 7, None, 11, 13)
    provenance = DualRowProvenance(
        MODEL_SHA256,
        "1" * 64,
        "2" * 64,
        "test",
        "test",
    )
    record = StoredDualRow(
        Path("unused.dual"),
        identity,
        provenance,
        reference,
        {"record_checksum_sha256": "3" * 64},
    )
    actions = _block_actions(
        [record] * 8,
        expert_ids=[7] * 8,
        routing_weights=np.ones(8),
        activations=np.ones((8, 512)),
        block_width=64,
    )
    assert len(actions) == 64
    assert all(action.exact.subset_of(action.coarse) for action in actions)
    assert any(action.exact.width > 0 for action in actions)


def test_block_builder_refuses_route_order_mismatch() -> None:
    reference = IntervalVector(
        np.zeros(512),
        np.zeros(512),
        "zero",
    )
    record = StoredDualRow(
        Path("unused.dual"),
        DualRowIdentity("D", 7, None, 11, 13),
        DualRowProvenance(MODEL_SHA256, "1" * 64, "2" * 64, "test", "test"),
        reference,
        {"record_checksum_sha256": "3" * 64},
    )
    with pytest.raises(AuthenticationFailure, match="order"):
        _block_actions(
            [record] * 8,
            expert_ids=[8] * 8,
            routing_weights=np.ones(8),
            activations=np.ones((8, 512)),
            block_width=64,
        )

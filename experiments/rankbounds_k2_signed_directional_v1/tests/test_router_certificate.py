"""Controlled strict-router tests; no test authorizes genuine Grade B2."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.rankbounds_k2_signed_directional_v1.src.router_certificate import (
    EXPECTED_MODEL_SHA256,
    EXPECTED_SOURCE_EXPERIMENT_HEAD,
    EXPECTED_SOURCE_PARENT_COMMIT,
    FIXED_ROUTE_GRADE,
    RouterCertificateError,
    RouterStageContext,
    authorize_router_component,
    certify_top_k_intervals,
    top_k_lowest_id_tie,
)


def test_nominal_topk_resolves_exact_ties_by_lowest_expert_id() -> None:
    logits = np.array([1.0, 3.0, 3.0, 2.0, 3.0])
    assert top_k_lowest_id_tie(logits, 3) == (1, 2, 4)


def test_strict_router_boundary_certifies_only_the_selected_set() -> None:
    nominal = np.array([9.0, 8.0, 2.0, 1.0])
    lower = nominal - np.array([0.1, 0.2, 0.1, 0.1])
    upper = nominal + np.array([0.1, 0.2, 0.1, 0.1])
    result = certify_top_k_intervals(lower, upper, nominal, (0, 1))
    assert result.certified
    assert result.status == "certified_fixed_top_k_set"
    assert result.strict_boundary_margin > 0.0
    assert result.order_status == "selected_set_only_internal_order_not_interval_certified"


def test_boundary_equality_and_overlap_are_ambiguous_and_never_keep_shadow_route() -> None:
    nominal = np.array([5.0, 4.0, 3.0])
    equality = certify_top_k_intervals(
        np.array([5.0, 3.0, 3.0]),
        np.array([5.0, 4.0, 3.0]),
        nominal,
        (0, 1),
    )
    assert not equality.certified
    assert equality.strict_boundary_margin == 0.0
    assert equality.status == "ambiguous_do_not_retain_shadow_route"
    overlap = certify_top_k_intervals(
        np.array([4.0, 2.5, 2.0]),
        np.array([6.0, 4.5, 3.5]),
        nominal,
        (0, 1),
    )
    assert not overlap.certified


def test_shadow_set_must_match_deterministic_nominal_topk() -> None:
    nominal = np.array([5.0, 4.0, 3.0])
    with pytest.raises(RouterCertificateError, match="differs"):
        certify_top_k_intervals(nominal, nominal, nominal, (0, 2))


def test_router_component_cannot_be_authorized_from_status_strings_or_controlled_result() -> None:
    nominal = np.arange(256, dtype=np.float64)
    selected = top_k_lowest_id_tie(nominal, 8)
    result = certify_top_k_intervals(nominal, nominal, nominal, selected)
    context = RouterStageContext(
        source_parent_commit=EXPECTED_SOURCE_PARENT_COMMIT,
        source_experiment_head=EXPECTED_SOURCE_EXPERIMENT_HEAD,
        new_experiment_head="a" * 40,
        model_sha256=EXPECTED_MODEL_SHA256,
        fixed_route_evidence_grade=FIXED_ROUTE_GRADE,
        fixed_route_gate_passed=True,
        containment_failures=0,
        false_certificates=0,
        route_layer=39,
        total_experts=256,
        selected_experts=8,
        heldout_opened=False,
    )
    with pytest.raises(RouterCertificateError, match="authenticated"):
        authorize_router_component(result, context)


def test_router_inputs_reject_nonfinite_duplicate_or_negative_width_data() -> None:
    with pytest.raises(ValueError, match="finite"):
        top_k_lowest_id_tie(np.array([1.0, np.nan]), 1)
    with pytest.raises(ValueError, match="unique"):
        certify_top_k_intervals(
            np.array([2.0, 1.0, 0.0]),
            np.array([2.0, 1.0, 0.0]),
            np.array([2.0, 1.0, 0.0]),
            (0, 0),
        )
    with pytest.raises(ValueError, match="exceed"):
        certify_top_k_intervals(
            np.array([2.0, 2.0, 0.0]),
            np.array([1.0, 3.0, 0.0]),
            np.array([2.0, 1.0, 0.0]),
            (0,),
        )

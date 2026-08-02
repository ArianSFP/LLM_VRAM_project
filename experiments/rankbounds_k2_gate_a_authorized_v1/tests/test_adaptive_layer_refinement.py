from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.adaptive_layer_refinement import (
    BASE_ONLY_CLEARANCE_STATUS,
    REQUESTED_ACTION_SEQUENCES,
    AdaptiveRefinementError,
    CalibrationPolicyObservation,
    RefinementAccountingError,
    RefinementStageError,
    RuntimeObservableFeatures,
    classify_layer_interactions,
    evaluate_action_sequence,
    evaluate_requested_action_sequences,
    minimum_byte_diagnostic_path,
    train_runtime_observable_policy,
    unavailable_base_only_clearance,
)
from src.progressive_directional_rows import (
    EXACT_STAGE,
    DirectionalAccountingError,
    DirectionalContainmentError,
    DirectionalRowError,
    LayerDirectionalGeometry,
    LayerStageContribution,
    directional_payload_bytes_per_row,
)


WIDTH = 4
EXPERTS = 1


def _contribution(
    layer: int,
    stage: str,
    exact: np.ndarray,
    radius: np.ndarray,
) -> LayerStageContribution:
    exact = np.asarray(exact, dtype=np.float64)
    radius = np.asarray(radius, dtype=np.float64)
    lower = exact - radius
    upper = exact + radius
    required_radius = np.maximum(exact - lower, upper - exact)
    declared_radius = np.where(
        required_radius == 0.0,
        0.0,
        np.nextafter(required_radius, np.inf),
    )
    return LayerStageContribution(
        layer=layer,
        stage=stage,
        centre=exact,
        radius=declared_radius,
        lower=lower,
        upper=upper,
        exact_contribution=exact,
        logical_bytes_per_competitor=(
            EXPERTS * directional_payload_bytes_per_row(stage, WIDTH)
        ),
        macs_per_competitor=EXPERTS * WIDTH,
        selected_experts=EXPERTS,
        width=WIDTH,
    )


def _geometries() -> tuple[LayerDirectionalGeometry, LayerDirectionalGeometry]:
    exact38 = np.array([0.5, -0.2], dtype=np.float64)
    exact39 = np.array([0.3, 0.4], dtype=np.float64)
    layer38 = LayerDirectionalGeometry(
        layer=38,
        d4=_contribution(38, "D4", exact38, np.array([0.3, 0.3])),
        d6=_contribution(38, "D6", exact38, np.array([0.1, 0.1])),
        exact=_contribution(38, EXACT_STAGE, exact38, np.zeros(2)),
    )
    layer39 = LayerDirectionalGeometry(
        layer=39,
        d4=_contribution(39, "D4", exact39, np.array([0.25, 0.25])),
        d6=_contribution(39, "D6", exact39, np.array([0.1, 0.1])),
        exact=_contribution(39, EXACT_STAGE, exact39, np.zeros(2)),
    )
    return layer38, layer39


def _runtime_feature_mapping(**updates: object) -> dict[str, object]:
    values: dict[str, object] = {
        "current_margin": 0.25,
        "current_radius": 0.8,
        "layer38_activation_norm": 2.0,
        "layer39_activation_norm": 1.0,
        "layer38_route_weights": [0.25, 0.75],
        "layer39_route_weights": [0.4, 0.6],
        "layer38_d4_residual_radius": 0.8,
        "layer38_d6_residual_radius": 0.2,
        "layer39_d4_residual_radius": 0.2,
        "layer39_d6_residual_radius": 0.05,
        "estimated_action_bytes": {
            "L38_D4": 10,
            "L39_D4": 10,
            "L38_D6": 11,
            "L39_D6": 11,
            "L38_EXACT": 64,
            "L39_EXACT": 64,
        },
        "layer38_stage": None,
        "layer39_stage": None,
    }
    values.update(updates)
    return values


def test_all_required_asymmetric_action_sequences_are_evaluated() -> None:
    layer38, layer39 = _geometries()
    evaluations = evaluate_requested_action_sequences(
        base_margins=np.array([0.4, 0.2]),
        layer38=layer38,
        layer39=layer39,
    )
    assert set(evaluations) == set(REQUESTED_ACTION_SEQUENCES)
    assert evaluations["L38_D4"].executed_actions == ("L38_D4",)
    assert evaluations["L39_D4"].executed_actions == ("L39_D4",)
    assert evaluations["exact_both_directional"].executed_actions == (
        "L38_EXACT",
        "L39_EXACT",
    )


def test_one_layer_state_keeps_clearance_and_radius_unavailable() -> None:
    layer38, layer39 = _geometries()
    result = evaluate_action_sequence(
        "only_layer_38",
        ("L38_D4",),
        base_margins=[0.4, 0.2],
        layer38=layer38,
        layer39=layer39,
    )
    snapshot = result.snapshots[-1]
    assert snapshot.layer38_signed_contribution == (0.5, -0.2)
    assert snapshot.layer39_signed_contribution == (None, None)
    assert snapshot.nominal_margin_lower == (None, None)
    assert snapshot.nominal_margin_upper == (None, None)
    assert snapshot.remaining_uncertainty == (None, None)
    assert snapshot.competitor_clearance == (None, None)
    assert result.final_clearance == (None, None)
    assert result.base_only_status == BASE_ONLY_CLEARANCE_STATUS


def test_signed_joint_updates_prune_and_charge_only_survivors() -> None:
    layer38, layer39 = _geometries()
    result = evaluate_action_sequence(
        "both_d4_then_l38_d6",
        ("L38_D4", "L39_D4", "L38_D6"),
        base_margins=[0.4, 0.2],
        layer38=layer38,
        layer39=layer39,
    )
    d4_snapshot = result.snapshots[1]
    assert d4_snapshot.competitor_clearance == (True, False)
    assert d4_snapshot.newly_cleared == (0,)
    assert d4_snapshot.active_after == (1,)
    assert d4_snapshot.signed_centre == pytest.approx((1.2, 0.4))
    assert d4_snapshot.remaining_uncertainty == pytest.approx((0.55, 0.55))

    d6_snapshot = result.snapshots[2]
    assert d6_snapshot.active_before == (1,)
    assert d6_snapshot.incremental_bytes == directional_payload_bytes_per_row(
        "D6", WIDTH
    )
    assert d6_snapshot.incremental_macs == WIDTH
    assert d6_snapshot.competitor_clearance == (True, True)
    assert d6_snapshot.newly_cleared == (1,)
    assert d6_snapshot.remaining_uncertainty[1] == pytest.approx(0.35)
    assert result.all_nominally_clear is True
    assert result.total_bytes == 51
    assert result.total_macs == 20
    assert result.proof_decision_authorized is False


def test_d6_transition_requires_prior_d4() -> None:
    layer38, layer39 = _geometries()
    with pytest.raises(RefinementStageError):
        evaluate_action_sequence(
            "invalid",
            ("L38_D6",),
            base_margins=[0.4, 0.2],
            layer38=layer38,
            layer39=layer39,
        )


def test_minimum_byte_path_is_deterministic_and_not_a_proof_decision() -> None:
    layer38, layer39 = _geometries()
    evaluations = evaluate_requested_action_sequences(
        base_margins=[0.4, 0.2],
        layer38=layer38,
        layer39=layer39,
    )
    chosen = minimum_byte_diagnostic_path(evaluations)
    assert chosen.path_name == "both_D4_to_L38_D6"
    assert chosen.total_bytes == 51
    assert chosen.total_macs == 20
    assert chosen.all_nominally_clear is True
    assert chosen.selection_status == "minimum_bytes_all_nominally_clear"
    assert chosen.proof_decision is None
    assert chosen.proof_decision_authorized is False


def test_exact_directional_fallback_is_available_but_not_base_only() -> None:
    layer38, layer39 = _geometries()
    result = evaluate_action_sequence(
        "exact",
        ("L38_EXACT", "L39_EXACT"),
        base_margins=[0.4, 0.2],
        layer38=layer38,
        layer39=layer39,
    )
    final = result.snapshots[-1]
    assert final.remaining_uncertainty == pytest.approx((0.0, 0.0), abs=1e-14)
    assert final.nominal_margin_lower == pytest.approx((1.2, 0.4))
    assert final.competitor_clearance == (True, True)
    unavailable = unavailable_base_only_clearance([0.4, 0.2])
    assert unavailable.status == BASE_ONLY_CLEARANCE_STATUS
    assert unavailable.lower_bounds is None
    assert unavailable.upper_bounds is None
    assert unavailable.nominal_clearance is None


def test_cancellation_reinforcement_and_perfect_cancellation() -> None:
    records = classify_layer_interactions(
        [1.0, 2.0, 1.0, 0.0],
        [3.0, -0.5, -1.0, 0.0],
    )
    assert records[0].interaction == "reinforcement"
    assert records[0].cancellation_ratio == pytest.approx(1.0)
    assert records[1].interaction == "cancellation"
    assert records[1].signed_sum == pytest.approx(1.5)
    assert records[1].cancellation_ratio == pytest.approx(2.5 / 1.5)
    assert records[2].perfect_cancellation is True
    assert records[2].cancellation_ratio is None
    assert records[3].interaction == "neutral"
    assert records[3].cancellation_ratio == pytest.approx(1.0)


def test_geometry_containment_and_accounting_tampering_fail_closed() -> None:
    layer38, _ = _geometries()
    with pytest.raises(DirectionalContainmentError):
        replace(layer38.d4, radius=np.zeros(2))
    with pytest.raises(DirectionalAccountingError):
        replace(
            layer38.d4,
            logical_bytes_per_competitor=(
                layer38.d4.logical_bytes_per_competitor + 1
            ),
        )
    with pytest.raises((DirectionalContainmentError, DirectionalRowError)):
        LayerDirectionalGeometry(
            layer=38,
            d4=layer38.d6,
            d6=layer38.d4,
            exact=layer38.exact,
        )


def test_nonfinite_and_bad_geometry_order_fail_closed() -> None:
    layer38, layer39 = _geometries()
    with pytest.raises(AdaptiveRefinementError):
        evaluate_action_sequence(
            "bad",
            ("L38_D4",),
            base_margins=[np.nan, 0.2],
            layer38=layer38,
            layer39=layer39,
        )
    with pytest.raises(AdaptiveRefinementError):
        evaluate_action_sequence(
            "bad-order",
            ("L38_D4",),
            base_margins=[0.4, 0.2],
            layer38=layer39,
            layer39=layer38,
        )


def test_runtime_feature_schema_rejects_target_or_proof_fields() -> None:
    values = _runtime_feature_mapping(target_label=11)
    with pytest.raises(AdaptiveRefinementError, match="unexpected"):
        RuntimeObservableFeatures.from_mapping(values)
    values = _runtime_feature_mapping(proof_outcome=True)
    with pytest.raises(AdaptiveRefinementError, match="unexpected"):
        RuntimeObservableFeatures.from_mapping(values)


def test_calibration_policy_requires_four_distinct_sequences() -> None:
    features = RuntimeObservableFeatures.from_mapping(_runtime_feature_mapping())
    observations = [
        CalibrationPolicyObservation("same-sequence", features) for _ in range(4)
    ]
    with pytest.raises(AdaptiveRefinementError, match="distinct"):
        train_runtime_observable_policy(observations)


def test_calibration_policy_selects_work_only_from_runtime_observables() -> None:
    features = RuntimeObservableFeatures.from_mapping(_runtime_feature_mapping())
    observations = [
        CalibrationPolicyObservation(f"sequence-{index}", features)
        for index in range(4)
    ]
    policy = train_runtime_observable_policy(observations)
    selection = policy.select_work(features, ("L39_D4", "L38_D4"))
    assert selection.selected_action == "L38_D4"
    assert selection.estimated_bytes == 10
    assert selection.proof_decision is None
    assert selection.proof_decision_authorized is False
    assert selection.evidence == "calibration_only_work_selection"


def test_policy_fails_on_missing_cost_and_incompatible_actions() -> None:
    features = RuntimeObservableFeatures.from_mapping(_runtime_feature_mapping())
    observations = [
        CalibrationPolicyObservation(f"sequence-{index}", features)
        for index in range(4)
    ]
    policy = train_runtime_observable_policy(observations)
    with pytest.raises(RefinementStageError):
        policy.select_work(features, ("L38_D6", "L39_D6"))

    d4_features = RuntimeObservableFeatures.from_mapping(
        _runtime_feature_mapping(
            layer38_stage="D4",
            estimated_action_bytes={
                "L38_D4": 10,
                "L39_D4": 10,
            },
        )
    )
    with pytest.raises(RefinementAccountingError):
        policy.select_work(d4_features, ("L38_D6",))

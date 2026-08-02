from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.gate_a0 import (
    GDN_STATE_ORIENTATION,
    K_CACHE_AXIS_MAPPING,
    LAYER39_CAPTURED_ORDER,
    LAYER39_CONTINUOUS_RANKING,
    NEGATIVE_CONTROL_IDS,
    REQUIRED_EXACT_CHECKS,
    V_CACHE_AXIS_MAPPING,
    ExactObservation,
    GateA0Error,
    RouteBundle,
    array_fingerprint,
    audit_layer39_observed_order,
    audit_route_permutation,
    canonicalize_route_tuples,
    evaluate_exact_checklist,
    evaluate_gate_a0,
    exact_equal,
    make_controlled_semantic_fixture,
    make_passing_controlled_observations,
    rank_token_ids,
    run_required_negative_controls,
    validate_semantic_fixture,
)


def _route_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = np.asarray(LAYER39_CAPTURED_ORDER, dtype=np.int32)
    weights = np.asarray([0.21, 0.19, 0.17, 0.14, 0.11, 0.08, 0.06, 0.04], dtype=np.float32)
    x_down = np.arange(8 * 5, dtype=np.float32).reshape(8, 5)
    down = (1000.0 + np.arange(8 * 7, dtype=np.float32)).reshape(8, 7)
    return ids, weights, x_down, down


def _bundle() -> RouteBundle:
    ids, weights, x_down, down = _route_arrays()
    return RouteBundle.from_arrays(
        layer=39,
        expert_ids=ids,
        routing_weights=weights,
        selected_x_down=x_down,
        selected_down_output=down,
    )


def test_frozen_exact_checklist_passes_only_when_complete() -> None:
    observations = make_passing_controlled_observations()
    rows = evaluate_exact_checklist(observations)
    assert len(rows) == len(REQUIRED_EXACT_CHECKS)
    assert all(row.passed for row in rows)

    missing = dict(observations)
    del missing["tensor_source_edges"]
    missing_rows = evaluate_exact_checklist(missing)
    assert not next(row for row in missing_rows if row.check_id == "tensor_source_edges").passed

    mismatch = dict(observations)
    mismatch["context_length"] = ExactObservation(expected=23, observed=24)
    mismatch_rows = evaluate_exact_checklist(mismatch)
    assert not next(row for row in mismatch_rows if row.check_id == "context_length").passed

    unexpected = dict(observations)
    unexpected["unfrozen_identity"] = ExactObservation(expected=1, observed=1)
    unexpected_rows = evaluate_exact_checklist(unexpected)
    assert not next(row for row in unexpected_rows if row.check_id == "unfrozen_identity").passed


def test_exact_equality_and_array_fingerprint_bind_dtype_shape_and_bytes() -> None:
    f32 = np.asarray([0.0, -0.0, 1.0], dtype=np.float32)
    same = f32.copy()
    f64 = f32.astype(np.float64)
    reshaped = f32.reshape(3, 1)
    assert exact_equal(f32, same)
    assert not exact_equal(f32, f64)
    assert not exact_equal(f32, reshaped)
    assert array_fingerprint(f32)["identity_sha256"] == array_fingerprint(same)["identity_sha256"]
    assert array_fingerprint(f32)["identity_sha256"] != array_fingerprint(f64)["identity_sha256"]


def test_full_route_tuple_canonicalization_preserves_all_associated_arrays() -> None:
    captured = _bundle()
    observed = captured.reordered(LAYER39_CONTINUOUS_RANKING)
    audit = audit_route_permutation(captured, observed)
    assert audit.passed
    assert captured.canonical_digest == observed.canonical_digest
    assert captured.slot_association_digest != observed.slot_association_digest

    captured_by_id = {item.expert_id: item for item in captured.tuples}
    for item in observed.tuples:
        original = captured_by_id[item.expert_id]
        assert item.routing_weight is original.routing_weight
        assert item.selected_x_down is original.selected_x_down
        assert item.selected_down_output is original.selected_down_output
        assert item.semantic_digest == original.semantic_digest


def test_public_canonicalizer_sorts_complete_tuples_by_expert_id() -> None:
    ids, weights, x_down, down = _route_arrays()
    canonical = canonicalize_route_tuples(
        layer=39,
        expert_ids=ids,
        routing_weights=weights,
        selected_x_down=x_down,
        selected_down_output=down,
    )
    assert tuple(item.expert_id for item in canonical) == tuple(sorted(int(item) for item in ids))
    original_slot = {int(expert): slot for slot, expert in enumerate(ids)}
    for item in canonical:
        slot = original_slot[item.expert_id]
        assert np.array_equal(item.routing_weight, weights[slot : slot + 1])
        assert np.array_equal(item.selected_x_down, x_down[slot])
        assert np.array_equal(item.selected_down_output, down[slot])


def test_layer39_observed_order_is_a_harmless_complete_tuple_permutation() -> None:
    audit = audit_layer39_observed_order(_bundle())
    assert audit.passed
    assert audit.captured_order == LAYER39_CAPTURED_ORDER
    assert audit.observed_order == LAYER39_CONTINUOUS_RANKING
    assert audit.source_slot_mapping == (
        (0, 0, 250),
        (1, 2, 9),
        (2, 1, 248),
        (3, 3, 246),
        (4, 4, 1),
        (5, 5, 92),
        (6, 6, 75),
        (7, 7, 241),
    )


def test_id_only_swap_is_not_misclassified_as_harmless_permutation() -> None:
    captured = _bundle()
    corrupted = captured.swap_expert_ids_only()
    audit = audit_route_permutation(captured, corrupted)
    assert not audit.passed
    assert captured.expert_set == corrupted.expert_set
    assert captured.canonical_digest != corrupted.canonical_digest
    assert "association differs" in audit.detail


@pytest.mark.parametrize(
    ("field", "bad_value", "error_code"),
    (
        ("k_cache_axis_mapping", V_CACHE_AXIS_MAPPING, "k_cache_axis_mapping"),
        ("v_cache_axis_mapping", K_CACHE_AXIS_MAPPING, "v_cache_axis_mapping"),
        ("k_current_row_occurrences", 2, "post_update_cache_contract"),
        ("v_current_row_occurrences", 0, "post_update_cache_contract"),
        ("route_weight_application_count", 2, "route_weight_application_count"),
    ),
)
def test_core_semantic_mutations_fail_closed(field: str, bad_value: object, error_code: str) -> None:
    fixture = make_controlled_semantic_fixture()
    assert fixture.k_cache_axis_mapping == K_CACHE_AXIS_MAPPING
    assert fixture.v_cache_axis_mapping == V_CACHE_AXIS_MAPPING
    assert fixture.gdn_orientation == GDN_STATE_ORIENTATION
    with pytest.raises(GateA0Error) as caught:
        validate_semantic_fixture(replace(fixture, **{field: bad_value}))
    assert caught.value.code == error_code


def test_all_ten_required_negative_controls_are_rejected_by_expected_invariant() -> None:
    rows = run_required_negative_controls(make_controlled_semantic_fixture())
    assert tuple(row.control_id for row in rows) == NEGATIVE_CONTROL_IDS
    assert len(rows) == 10
    assert all(row.rejected for row in rows)
    assert all(row.passed for row in rows)
    assert {row.control_id: row.observed_error_code for row in rows} == {
        "wrong_k_cache_mapping": "k_cache_axis_mapping",
        "wrong_v_cache_mapping": "v_cache_axis_mapping",
        "duplicated_current_kv_row": "post_update_cache_contract",
        "omitted_current_kv_row": "post_update_cache_contract",
        "zero_attention_mask": "attention_mask",
        "wrong_active_cache_length": "active_cache_length",
        "wrong_rope_position": "rope_position",
        "swapped_expert_ids_without_associated_arrays": "route_association",
        "transposed_gdn_state": "gdn_state_orientation",
        "route_weight_applied_twice": "route_weight_application_count",
    }


def test_invalid_baseline_fixture_cannot_manufacture_negative_control_passes() -> None:
    fixture = replace(make_controlled_semantic_fixture(), route_weight_application_count=2)
    with pytest.raises(GateA0Error) as caught:
        run_required_negative_controls(fixture)
    assert caught.value.code == "route_weight_application_count"


def test_route_factory_rejects_wrong_dtypes_and_substitution_shapes() -> None:
    ids, weights, x_down, down = _route_arrays()
    with pytest.raises(GateA0Error) as caught_ids:
        RouteBundle.from_arrays(
            layer=39,
            expert_ids=ids.astype(np.int64),
            routing_weights=weights,
            selected_x_down=x_down,
            selected_down_output=down,
        )
    assert caught_ids.value.code == "route_dtype"

    with pytest.raises(GateA0Error) as caught_x:
        RouteBundle.from_arrays(
            layer=39,
            expert_ids=ids,
            routing_weights=weights,
            selected_x_down=x_down.astype(np.float64),
            selected_down_output=down,
        )
    assert caught_x.value.code == "route_dtype"

    with pytest.raises(GateA0Error) as caught_shape:
        RouteBundle.from_arrays(
            layer=39,
            expert_ids=ids,
            routing_weights=weights,
            selected_x_down=x_down[:-1],
            selected_down_output=down,
        )
    assert caught_shape.value.code == "route_shape"


def test_lowest_token_id_tie_rule_is_deterministic() -> None:
    logits = np.asarray([2.0, 3.0, 3.0, 3.0, -1.0], dtype=np.float64)
    ranking = rank_token_ids(logits)
    assert ranking.tolist() == [1, 2, 3, 0, 4]


def test_gate_a0_result_requires_every_check_control_and_route_audit() -> None:
    fixture = make_controlled_semantic_fixture()
    audit = audit_layer39_observed_order(fixture.layer39_routes)
    passing = evaluate_gate_a0(
        observations=make_passing_controlled_observations(),
        semantic_fixture=fixture,
        route_audits=(audit,),
    )
    assert passing.passed
    assert passing.require_pass() is passing

    observations = make_passing_controlled_observations()
    observations["zero_dropped_records"] = ExactObservation(expected=0, observed=1)
    failing = evaluate_gate_a0(
        observations=observations,
        semantic_fixture=fixture,
        route_audits=(audit,),
    )
    assert not failing.passed
    with pytest.raises(GateA0Error) as caught:
        failing.require_pass()
    assert caught.value.code == "gate_a0"


def test_semantic_fixture_binds_active_and_inactive_cache_slots() -> None:
    fixture = make_controlled_semantic_fixture()
    validate_semantic_fixture(fixture)

    wrong_active = replace(fixture, active_cache_slots=fixture.active_cache_slots + (5,))
    with pytest.raises(GateA0Error) as caught_active:
        validate_semantic_fixture(wrong_active)
    assert caught_active.value.code == "active_cache_length"

    wrong_inactive = replace(fixture, inactive_cache_slots=fixture.inactive_cache_slots[1:])
    with pytest.raises(GateA0Error) as caught_inactive:
        validate_semantic_fixture(wrong_inactive)
    assert caught_inactive.value.code == "active_cache_length"


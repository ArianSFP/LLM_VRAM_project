from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.rankbounds_candidate_major_direct_pair_v1.src import (
    progressive_direct_d,
)
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.final_moe_survivor_direct_d import (
    RefinementPolicy,
    SurvivorDirectDError,
    authenticate_survivor_set,
    audit_endpoint_rows,
    bind_derived_activation_interval,
    build_route_stage_database,
    coefficient_activation_dot,
    execute_refinement,
    initial_refinement_decision,
    load_route_stage_database,
    persist_route_stage_database,
    persist_survivor_set,
    select_runtime_b5_scenario,
    stage_pages_per_route,
    stage_payload_per_route,
)
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.swiglu_bounds import (
    Interval,
)


MODEL = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
G = "b51a0e348b5a87bd1bbc9896f9583c92797193cdf92f7376043ee3299e0efc6e"


def test_interval_coefficient_dot_contains_coefficient_input_cross_uncertainty() -> None:
    coefficient = Interval(
        np.asarray([[1.0, -3.0], [-2.0, 0.5]]),
        np.asarray([[2.0, -1.0], [4.0, 1.5]]),
    )
    activation = Interval(np.asarray([-2.0, 0.25]), np.asarray([3.0, 2.0]))
    result = coefficient_activation_dot(
        coefficient.lower, coefficient.upper, activation
    )
    rng = np.random.default_rng(20260801)
    for _ in range(5000):
        c = rng.uniform(coefficient.lower, coefficient.upper)
        x = rng.uniform(activation.lower, activation.upper)
        exact = np.sum(c.astype(np.longdouble) * x, axis=1)
        assert np.all(result.lower <= exact)
        assert np.all(exact <= result.upper)


def test_runtime_b5_selection_has_no_target_inputs() -> None:
    scenarios = [
        (0, "B5", "coordinate_interval", "B2"),
        (1, "B5", "coordinate_interval", "B2"),
        (0, "B5", "first_order_plus_remainder_intersection", "B2"),
        (1, "B5", "first_order_plus_remainder_intersection", "B2"),
    ]
    counts = {
        "hidden_coordinate_rowwise_scores": np.asarray([9, 8, 4, 3]),
        "candidate_competitor_scalar_directional": np.asarray([7, 6, 2, 2]),
        "rowwise_directional_intersection": np.asarray([6, 5, 1, 0]),
    }
    selected = select_runtime_b5_scenario(scenarios, counts)
    assert selected["nonlinear_method"] == "first_order_plus_remainder_intersection"
    assert selected["margin_bound_mode"] == "rowwise_directional_intersection"
    assert selected["selection_inputs"] == "runtime_survivor_counts_only"
    assert "candidate_correct" not in json.dumps(selected)
    assert "target" not in json.dumps(selected)


def test_survivor_set_is_persisted_even_when_refinement_will_stop(tmp_path: Path) -> None:
    ids = np.arange(1, 601, dtype=np.int64)
    manifest = persist_survivor_set(
        tmp_path,
        sequence="validation_prose",
        token_position=3,
        candidate=0,
        survivor_ids=ids,
        complete_scan_checksum="a" * 64,
        method="taylor",
        margin_mode="intersection",
        source_commit="b" * 40,
        model_sha=MODEL,
        trace_sha="c" * 64,
    )
    reopened, authenticated = authenticate_survivor_set(
        tmp_path, str(manifest["manifest_file"])
    )
    assert np.array_equal(reopened, ids)
    assert authenticated["complete_vocabulary_status"].startswith("complete_0")
    decision = initial_refinement_decision(len(ids))
    assert decision["execute"] is False
    assert decision["status"] == "NOT_EXECUTED_PROJECTED"
    assert any("six_bit" in reason for reason in decision["reasons"])


def _route_database(slot: int, ids: np.ndarray):
    pair_center = np.zeros((ids.size, 512), dtype=np.float64)
    pair_center[0, :] = 0.01
    pair_radius = np.zeros_like(pair_center)
    return build_route_stage_database(
        survivor_ids=ids,
        pair_center=pair_center,
        pair_radius=pair_radius,
        candidate=0,
        expert=slot,
        slot=slot,
        source_tensor_sha256=f"{slot:064x}",
        pair_record_checksum=f"{slot + 100:064x}",
        progressive_module=progressive_direct_d,
    )


def _activation(slot: int, lower: float = 0.9, upper: float = 1.1):
    return bind_derived_activation_interval(
        Interval(np.full(512, lower), np.full(512, upper)),
        sequence="validation_math",
        token_position=0,
        slot=slot,
        nonlinear_method="coordinate_interval",
    )


def test_uncertain_x_progressive_cascade_is_nested_and_fail_closed() -> None:
    ids = np.asarray([1, 2], dtype=np.int64)
    routes = tuple(_route_database(slot, ids) for slot in range(8))
    activations = tuple(_activation(slot) for slot in range(8))
    output = execute_refinement(
        survivor_ids=ids,
        coarse_lower=np.asarray([-100.0, -100.0]),
        coarse_upper=np.asarray([100.0, 100.0]),
        base_interval=Interval(np.asarray([-1.0, -1.0]), np.asarray([-1.0, -1.0])),
        route_databases=routes,
        activation_intervals=activations,
        routing_weights=np.full(8, 0.125),
    )
    assert output.status == "UNCERTIFIED_AFTER_EXACT_D"
    assert output.final_survivors == (2,)
    assert output.stage_rows[0]["stage"] == "D4"
    assert output.stage_rows[0]["eliminated"] == 1
    assert all(row["status"] == "EXECUTED" for row in output.stage_rows)
    by_competitor: dict[int, list[tuple[float, float]]] = {}
    for row in output.endpoint_rows:
        by_competitor.setdefault(int(row["competitor"]), []).append(
            (float(row["lower"]), float(row["upper"]))
        )
    for intervals in by_competitor.values():
        for previous, current in zip(intervals, intervals[1:]):
            assert current[0] >= previous[0]
            assert current[1] <= previous[1]
    audit = audit_endpoint_rows(
        output.endpoint_rows,
        {1: 4.12, 2: -1.0},
        {1: 4.12, 2: -1.0},
    )
    assert audit["endpoint_containment_failures"] == 0


def test_stopped_refinement_uses_explicit_not_executed_values() -> None:
    count = 600
    ids = np.arange(1, count + 1, dtype=np.int64)
    output = execute_refinement(
        survivor_ids=ids,
        coarse_lower=np.full(count, -1.0),
        coarse_upper=np.full(count, 1.0),
        base_interval=Interval(np.full(count, -1.0), np.full(count, 1.0)),
        route_databases=(),
        activation_intervals=(),
        routing_weights=np.empty(0),
    )
    assert output.status == "NOT_EXECUTED_PROJECTED"
    assert output.logical_bytes == 0  # Aggregate actually-read bytes is a genuine zero.
    assert all(row["status"] == "NOT_EXECUTED_PROJECTED" for row in output.stage_rows)
    assert all(row["incremental_logical_bytes"] == "NOT_EXECUTED" for row in output.stage_rows)
    assert all(int(row["projected_logical_bytes"]) > 0 for row in output.stage_rows)


def test_implemented_endpoint_payload_and_page_threshold_are_charged() -> None:
    assert {stage_payload_per_route(stage) for stage in ("D4", "D6", "DEXACT")} == {
        8192
    }
    assert {stage_pages_per_route(stage) for stage in ("D4", "D6", "DEXACT")} == {4}
    assert initial_refinement_decision(144)["execute"] is True
    stopped = initial_refinement_decision(145)
    assert stopped["execute"] is False
    assert any("six_bit" in reason for reason in stopped["reasons"])


def test_route_database_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    ids = np.asarray([1, 2], dtype=np.int64)
    database = _route_database(0, ids)
    manifest = persist_route_stage_database(
        tmp_path,
        database,
        sequence="validation_math",
        token_position=0,
        candidate=0,
        model_sha=MODEL,
        trace_sha="d" * 64,
        folded_g_sha=G,
    )
    reopened, reopened_manifest = load_route_stage_database(
        tmp_path,
        str(manifest["manifest_file"]),
        expected_candidate=0,
        expected_expert=0,
        expected_slot=0,
        expected_survivor_ids=ids,
        expected_model_sha=MODEL,
        expected_trace_sha="d" * 64,
        expected_folded_g_sha=G,
        expected_source_tensor_sha256="0" * 64,
    )
    assert reopened.record_checksum == database.record_checksum
    assert set(reopened.incremental_payload_bytes.values()) == {8192}
    assert set(reopened_manifest["incremental_payload_bytes"].values()) == {8192}
    assert reopened_manifest["manifest_sha256"]
    payload = tmp_path / str(manifest["payload_file"])
    with payload.open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(SurvivorDirectDError, match="payload checksum"):
        load_route_stage_database(
            tmp_path,
            str(manifest["manifest_file"]),
            expected_candidate=0,
            expected_expert=0,
            expected_slot=0,
            expected_survivor_ids=ids,
            expected_model_sha=MODEL,
            expected_trace_sha="d" * 64,
            expected_folded_g_sha=G,
            expected_source_tensor_sha256="0" * 64,
        )


def test_exact_x_or_target_fields_are_not_accepted_by_refinement_api() -> None:
    # The runner-facing API requires a bound gate/up-derived record and has no
    # target/correction-hidden parameter.  Bare arrays and bare point
    # Intervals are rejected.  This is an API guard, not proof of real-world
    # numeric provenance (documented in EVIDENCE_BOUNDARY.md).
    ids = np.asarray([1], dtype=np.int64)
    routes = tuple(_route_database(slot, ids) for slot in range(8))
    with pytest.raises((AttributeError, ValueError)):
        execute_refinement(
            survivor_ids=ids,
            coarse_lower=np.asarray([-1.0]),
            coarse_upper=np.asarray([1.0]),
            base_interval=Interval(np.asarray([-1.0]), np.asarray([1.0])),
            route_databases=routes,
            activation_intervals=tuple(np.ones(512) for _ in range(8)),  # type: ignore[arg-type]
            routing_weights=np.full(8, 0.125),
            policy=RefinementPolicy(page_budget_bytes=10**9),
        )
    with pytest.raises(ValueError, match="exactly eight routes"):
        execute_refinement(
            survivor_ids=ids,
            coarse_lower=np.asarray([-1.0]),
            coarse_upper=np.asarray([1.0]),
            base_interval=Interval(np.asarray([-1.0]), np.asarray([1.0])),
            route_databases=routes,
            activation_intervals=tuple(
                Interval.point(np.ones(512)) for _ in range(8)
            ),  # type: ignore[arg-type]
            routing_weights=np.full(8, 0.125),
            policy=RefinementPolicy(page_budget_bytes=10**9),
        )

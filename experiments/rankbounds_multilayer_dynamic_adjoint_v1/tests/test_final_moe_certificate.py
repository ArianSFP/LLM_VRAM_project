from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.final_moe_certificate import (
    MARGIN_BOUND_MODES,
    FinalMoeScope,
    complete_margin_chunk_intervals,
    direct_margin_chunk_interval,
    exact_projection_q8_dependency,
    final_moe_expert_directional_enclosure,
    low_memory_complete_scan_traffic,
    nonlinear_summary_rows,
    proof_metadata_traffic,
    residual_directional_identity,
    score_row_interval,
    select_b5_operating_point,
    stage_a_scope_rows,
    sum_routed_expert_intervals,
    validate_deployment_payload,
)
from experiments.rankbounds_multilayer_dynamic_adjoint_v1.src.swiglu_bounds import (
    Interval,
)
from experiments.rankbounds_candidate_major_direct_pair_v1.src import (
    candidate_major_builder,
)


def _silu(value: np.ndarray) -> np.ndarray:
    return value / (1.0 + np.exp(-value))


def test_gate_up_down_residual_directional_identity() -> None:
    rng = np.random.default_rng(20260730)
    for output_width, input_width in ((7, 5), (5, 7), (8, 8)):
        q = rng.normal(size=output_width)
        residual = rng.normal(size=(output_width, input_width))
        x = rng.normal(size=input_width)
        audit = residual_directional_identity(q, residual, x)
        high_precision = float(
            np.sum(
                q.astype(np.longdouble)
                * (
                    residual.astype(np.longdouble)
                    @ x.astype(np.longdouble)
                ),
                dtype=np.longdouble,
            )
        )
        assert bool(audit.left_interval.contains(high_precision))
        assert bool(audit.right_interval.contains(high_precision))
        assert bool(audit.intersection.contains(high_precision))


def test_complete_final_moe_b5_encloses_sampled_residuals() -> None:
    rng = np.random.default_rng(811)
    residual_width = 6
    intermediate_width = 4
    q = rng.normal(size=residual_width)
    h = rng.normal(scale=0.5, size=residual_width)
    gate_center = rng.normal(scale=0.3, size=(intermediate_width, residual_width))
    up_center = rng.normal(scale=0.3, size=(intermediate_width, residual_width))
    down_center = rng.normal(scale=0.3, size=(residual_width, intermediate_width))
    gate_radius = rng.uniform(0.001, 0.04, size=gate_center.shape)
    up_radius = rng.uniform(0.001, 0.04, size=up_center.shape)
    down_radius = rng.uniform(0.001, 0.04, size=down_center.shape)
    route_weight = 0.37

    result = final_moe_expert_directional_enclosure(
        scope=FinalMoeScope.B5_GATE_UP_DOWN_RESIDUAL,
        direction=q,
        routing_weight=route_weight,
        moe_input=h,
        gate_center_weight=gate_center,
        gate_weight_error=Interval.from_center_radius(
            np.zeros_like(gate_center), gate_radius
        ),
        up_center_weight=up_center,
        up_weight_error=Interval.from_center_radius(
            np.zeros_like(up_center), up_radius
        ),
        down_center_weight=down_center,
        down_weight_error=Interval.from_center_radius(
            np.zeros_like(down_center), down_radius
        ),
        derivative_subdivisions=64,
    )

    for _ in range(5000):
        gate = gate_center + rng.uniform(-gate_radius, gate_radius)
        up = up_center + rng.uniform(-up_radius, up_radius)
        down = down_center + rng.uniform(-down_radius, down_radius)
        x = _silu(gate @ h) * (up @ h)
        exact = float(route_weight * (q @ (down @ x)))
        assert bool(result.routed_directional_interval.contains(exact))

    assert np.any(result.swiglu.remainder_radius > 0.0)
    assert float(result.down.weight_input_interaction.lower) <= 0.0
    assert float(result.down.weight_input_interaction.upper) >= 0.0


@pytest.mark.parametrize(
    "scope",
    [
        FinalMoeScope.B0_DOWN_RESIDUAL_ONLY,
        FinalMoeScope.B1_GATE_RESIDUAL_ONLY,
        FinalMoeScope.B2_UP_RESIDUAL_ONLY,
        FinalMoeScope.B3_GATE_UP_RESIDUAL_EXACT_DOWN,
        FinalMoeScope.B4_EXACT_GATE_UP_DOWN_RESIDUAL,
        FinalMoeScope.B5_GATE_UP_DOWN_RESIDUAL,
    ],
)
def test_each_declared_scope_contains_its_exact_sample(scope: FinalMoeScope) -> None:
    rng = np.random.default_rng(90 + list(FinalMoeScope).index(scope))
    residual_width, intermediate_width = 4, 3
    q = rng.normal(size=residual_width)
    h = rng.normal(size=residual_width)
    gate_center = rng.normal(scale=0.2, size=(intermediate_width, residual_width))
    up_center = rng.normal(scale=0.2, size=(intermediate_width, residual_width))
    down_center = rng.normal(scale=0.2, size=(residual_width, intermediate_width))
    gate_delta = rng.normal(scale=0.01, size=gate_center.shape)
    up_delta = rng.normal(scale=0.01, size=up_center.shape)
    down_delta = rng.normal(scale=0.01, size=down_center.shape)
    gate_error = Interval.from_center_radius(
        np.zeros_like(gate_center), np.abs(gate_delta)
    )
    up_error = Interval.from_center_radius(
        np.zeros_like(up_center), np.abs(up_delta)
    )
    down_error = Interval.from_center_radius(
        np.zeros_like(down_center), np.abs(down_delta)
    )

    result = final_moe_expert_directional_enclosure(
        scope=scope,
        direction=q,
        routing_weight=-0.2,
        moe_input=h,
        gate_center_weight=gate_center,
        gate_weight_error=gate_error,
        up_center_weight=up_center,
        up_weight_error=up_error,
        down_center_weight=down_center,
        down_weight_error=down_error,
        derivative_subdivisions=48,
    )
    gate_actual = gate_center + (
        gate_delta
        if scope
        in {
            FinalMoeScope.B1_GATE_RESIDUAL_ONLY,
            FinalMoeScope.B3_GATE_UP_RESIDUAL_EXACT_DOWN,
            FinalMoeScope.B5_GATE_UP_DOWN_RESIDUAL,
        }
        else 0.0
    )
    up_actual = up_center + (
        up_delta
        if scope
        in {
            FinalMoeScope.B2_UP_RESIDUAL_ONLY,
            FinalMoeScope.B3_GATE_UP_RESIDUAL_EXACT_DOWN,
            FinalMoeScope.B5_GATE_UP_DOWN_RESIDUAL,
        }
        else 0.0
    )
    down_actual = down_center + (
        down_delta
        if scope
        in {
            FinalMoeScope.B0_DOWN_RESIDUAL_ONLY,
            FinalMoeScope.B4_EXACT_GATE_UP_DOWN_RESIDUAL,
            FinalMoeScope.B5_GATE_UP_DOWN_RESIDUAL,
        }
        else 0.0
    )
    exact = float(
        -0.2
        * q
        @ (
            down_actual
            @ (_silu(gate_actual @ h) * (up_actual @ h))
        )
    )
    assert bool(result.routed_directional_interval.contains(exact))


def test_routed_expert_interval_sum_contains_cancellation() -> None:
    intervals = [Interval(-2.0, 1.0), Interval(0.5, 3.0), Interval(-1.0, -0.25)]
    total = sum_routed_expert_intervals(intervals)
    assert bool(total.contains(-2.5))
    assert bool(total.contains(3.75))


@pytest.mark.parametrize(
    "payload",
    [
        {"h0": [1.0], "full_hidden": [2.0]},
        {"full_hidden - base_hidden": [1.0]},
        {"runtime": {"correction_hidden": [1.0]}},
        {"proof": {"target_logits": [1.0, 2.0]}},
        {"candidate": 7, "validation_label": 7},
    ],
)
def test_deployment_payload_rejects_unavailable_or_posthoc_fields(payload: dict) -> None:
    with pytest.raises(ValueError):
        validate_deployment_payload(payload)


def test_deployment_payload_accepts_only_runtime_observables() -> None:
    validate_deployment_payload(
        {
            "h0": [1.0, 2.0],
            "selected_expert_ids": [2, 5],
            "routing_weights": [0.7, 0.3],
            "x_e": [[1.0], [2.0]],
            "shadow_candidate_id": 42,
            "proof_metadata_hash": "abc",
        }
    )


def test_row_norm_traffic_charges_every_record_header_and_page() -> None:
    traffic = proof_metadata_traffic("B5")
    assert traffic["gate_metadata_payload_bytes"] == 8 * 512 * 2
    assert traffic["up_metadata_payload_bytes"] == 8 * 512 * 2
    assert traffic["down_metadata_payload_bytes"] == 8 * 2048 * 2
    assert traffic["gate_metadata_header_bytes"] == 8 * 96
    assert traffic["up_metadata_header_bytes"] == 8 * 96
    assert traffic["down_metadata_header_bytes"] == 8 * 96
    # Gate and up each fit one page per expert.  A 4,096-byte down payload
    # plus its header occupies two pages per expert.
    assert traffic["gate_metadata_pages_4k"] == 8
    assert traffic["up_metadata_pages_4k"] == 8
    assert traffic["down_metadata_pages_4k"] == 16
    assert traffic["pages_4k"] == 32
    assert traffic["logical_proof_bytes"] == 51_456


def test_low_memory_gate_charges_complete_folded_g_interval_pass() -> None:
    metadata = proof_metadata_traffic("B5")
    traffic = low_memory_complete_scan_traffic("B5")
    folded_g_bytes = 248_320 * 2_048 * 8
    assert traffic["metadata_logical_proof_bytes"] == metadata["logical_proof_bytes"]
    assert traffic["folded_g_interval_pass_logical_bytes"] == folded_g_bytes
    assert traffic["logical_proof_bytes"] == metadata["logical_proof_bytes"] + folded_g_bytes
    assert traffic["hypothetical_fused_resident_logical_bytes"] == metadata[
        "logical_proof_bytes"
    ]
    assert traffic["gate_traffic_contract"] == (
        "low_memory_actual_full_folded_G_interval_pass"
    )


def test_scope_discloses_exact_q8_projection_dependencies() -> None:
    assert exact_projection_q8_dependency("B1") == (
        "up+down",
        2 * 8 * 1_114_112,
    )
    assert exact_projection_q8_dependency("B3") == ("down", 8 * 1_114_112)
    assert exact_projection_q8_dependency("B5") == ("none", 0)


def test_nonlinear_summary_rows_use_aggregate_identity_not_stale_token_row() -> None:
    traces = [
        SimpleNamespace(
            trace_manifest_sha256=f"sha-{index}",
            sequence_id=f"sequence-{index}",
            token_position=index,
        )
        for index in range(2)
    ]
    budgets = {}
    for index in range(2):
        for method in (
            "coordinate_interval",
            "first_order_plus_remainder_intersection",
        ):
            budgets[(index, "B5", method)] = {
                "cross_radius_sum": float(index + 1),
                "curvature_radius_sum": float(2 * (index + 1)),
                "remainder_radius_sum": float(3 * (index + 1)),
            }
    rows = nonlinear_summary_rows(traces=traces, nonlinear_budget=budgets)
    assert len(rows) == 3
    assert all(row["sequence"] == "aggregate_4_sequences" for row in rows)
    assert all(row["token_position"] == "aggregate_32_positions" for row in rows)
    assert all(row["candidate"] == "runtime_shadow" for row in rows)
    assert all(row["positions"] == 2 for row in rows)
    implemented = [row for row in rows if row["method_status"].startswith("implemented")]
    unavailable = [row for row in rows if row["method_status"].startswith("unavailable")]
    assert len(implemented) == 2
    assert all(row["cross_radius_sum"] == 3.0 for row in implemented)
    assert all(
        row["directional_full_vocabulary_implementation"].startswith("complete_q")
        for row in implemented
    )
    assert len(unavailable) == 1
    assert unavailable[0]["nonlinear_method"] == "affine_generator_directional"
    assert unavailable[0]["cross_radius_sum"] == "unavailable"


def test_stage_a_reference_populates_b0_and_b4_without_relabelling_scope() -> None:
    summary = {
        "status": "complete",
        "selected_encoding": "FLOAT16_UPWARD",
        "selected_metrics": {
            "positions": 32,
            "correct_candidates": 31,
            "conditional_certification": 1.0,
            "unconditional_certification": 31 / 32,
            "coarse_survivor_p50": 9.0,
            "coarse_survivor_p95": 270.0,
            "coarse_survivor_max": 3532,
            "median_logical_bytes": 4_000_000.0,
            "p95_logical_bytes": 4_500_000.0,
            "containment_failures": 0,
            "false_certificates": 0,
        },
    }
    rows = stage_a_scope_rows(summary)
    assert [row["uncertainty_scope"] for row in rows] == ["B0", "B4"]
    assert all(row["evidence_grade"].startswith("GRADE_B2") for row in rows)
    assert all(row["projection"] == "down" for row in rows)
    assert all("partial scope" in row["scope_contract_note"] for row in rows)


def test_stage_a_reference_rejects_incomplete_or_wrong_corpus() -> None:
    with pytest.raises(Exception, match="not complete"):
        stage_a_scope_rows({"status": "running"})
    with pytest.raises(Exception, match="corpus differs"):
        stage_a_scope_rows(
            {
                "status": "complete",
                "selected_metrics": {
                    "positions": 31,
                    "correct_candidates": 31,
                    "conditional_certification": 1.0,
                    "unconditional_certification": 1.0,
                    "median_logical_bytes": 1.0,
                    "p95_logical_bytes": 1.0,
                    "containment_failures": 0,
                    "false_certificates": 0,
                },
            }
        )


def test_single_vocabulary_row_score_uses_valid_two_dimensional_builder_input() -> None:
    row = np.asarray([1.5, -2.0, 0.25], dtype=np.float64)
    center = np.asarray([0.5, 1.0, -4.0], dtype=np.float64)
    radius = np.asarray([0.1, 0.2, 0.3], dtype=np.float64)
    score_center, score_radius = score_row_interval(
        row, center, radius, builder=candidate_major_builder
    )
    exact_center = float(row @ center)
    exact_radius = float(np.abs(row) @ radius)
    assert score_center == exact_center
    assert score_radius >= exact_radius
    with pytest.raises(ValueError, match="geometry"):
        score_row_interval(row, center[:2], radius, builder=candidate_major_builder)


def test_direct_q_margin_contains_interval_samples_and_is_tighter_than_rowwise() -> None:
    # Candidate/competitor rows share a large common component.  Direct q
    # contraction cancels it before applying the hidden radius, whereas the
    # independent score-row construction necessarily pays for it twice.
    g = np.asarray(
        [
            [1000.0, -900.0, 2.0],
            [999.0, -901.0, 1.5],
            [-3.0, 2.0, 1.0],
            [4.0, 1.0, -2.0],
        ],
        dtype=np.float64,
    )
    hidden_center = np.asarray([[0.5], [-0.25], [2.0]], dtype=np.float64)
    hidden_radius = np.asarray([[0.1], [0.2], [0.05]], dtype=np.float64)
    candidates = np.asarray([0], dtype=np.int64)
    candidate_rows = g[candidates]
    candidate_center, candidate_radius = score_row_interval(
        candidate_rows[0],
        hidden_center[:, 0],
        hidden_radius[:, 0],
        builder=candidate_major_builder,
    )
    endpoints = complete_margin_chunk_intervals(
        candidate_rows=candidate_rows,
        competitor_rows=g,
        hidden_centres=hidden_center,
        hidden_radii=hidden_radius,
        candidates=candidates,
        candidate_score_centres=np.asarray([candidate_center]),
        candidate_score_radii=np.asarray([candidate_radius]),
        builder=candidate_major_builder,
        directional_row_batch=2,
    )
    assert tuple(endpoints) == MARGIN_BOUND_MODES
    row_lo, row_hi = endpoints["hidden_coordinate_rowwise_scores"]
    direct_lo, direct_hi = endpoints["candidate_competitor_scalar_directional"]
    intersection_lo, intersection_hi = endpoints[
        "rowwise_directional_intersection"
    ]
    assert np.all(intersection_lo >= row_lo)
    assert np.all(intersection_lo >= direct_lo)
    assert np.all(intersection_hi <= row_hi)
    assert np.all(intersection_hi <= direct_hi)
    assert (direct_hi[1, 0] - direct_lo[1, 0]) < (
        row_hi[1, 0] - row_lo[1, 0]
    )

    rng = np.random.default_rng(71)
    for _ in range(2000):
        h = hidden_center[:, 0] + rng.uniform(
            -hidden_radius[:, 0], hidden_radius[:, 0]
        )
        exact = np.asarray(
            (g[0].astype(np.longdouble) - g.astype(np.longdouble))
            @ h.astype(np.longdouble),
            dtype=np.longdouble,
        )
        assert np.all(direct_lo[:, 0] <= exact)
        assert np.all(exact <= direct_hi[:, 0])
        assert np.all(intersection_lo[:, 0] <= exact)
        assert np.all(exact <= intersection_hi[:, 0])


def test_direct_margin_groups_shared_candidates_without_cross_scenario_mixup() -> None:
    rng = np.random.default_rng(20260801)
    g = rng.normal(size=(9, 5))
    candidates = np.asarray([2, 2, 7], dtype=np.int64)
    candidate_rows = g[candidates]
    centres = rng.normal(size=(5, 3))
    radii = rng.uniform(0.0, 0.2, size=(5, 3))
    direct_center, direct_radius = direct_margin_chunk_interval(
        candidate_rows=candidate_rows,
        competitor_rows=g,
        hidden_centres=centres,
        hidden_radii=radii,
        candidates=candidates,
        builder=candidate_major_builder,
        row_batch=3,
    )
    for column, candidate in enumerate(candidates):
        for _ in range(300):
            hidden = centres[:, column] + rng.uniform(
                -radii[:, column], radii[:, column]
            )
            exact = np.asarray(
                (
                    g[int(candidate)].astype(np.longdouble)
                    - g.astype(np.longdouble)
                )
                @ hidden.astype(np.longdouble),
                dtype=np.longdouble,
            )
            assert np.all(direct_center[:, column] - direct_radius[:, column] <= exact)
            assert np.all(exact <= direct_center[:, column] + direct_radius[:, column])


def test_direct_margin_rejects_mismatched_candidate_rows() -> None:
    with pytest.raises(ValueError, match="candidate-row mismatch"):
        direct_margin_chunk_interval(
            candidate_rows=np.asarray([[1.0, 2.0], [1.0, 3.0]]),
            competitor_rows=np.asarray([[0.0, 0.0]]),
            hidden_centres=np.asarray([[1.0, 1.0], [1.0, 1.0]]),
            hidden_radii=np.zeros((2, 2)),
            candidates=np.asarray([4, 4]),
            builder=candidate_major_builder,
        )


def test_synthetic_complete_vocabulary_mode_scan_is_fail_closed() -> None:
    # Tiny end-to-end analogue of the genuine chunked scan.  Row 1 ties the
    # candidate and therefore remains ambiguous under the experiment's strict
    # positive-margin rule; the candidate itself is excluded only afterwards.
    g = np.asarray(
        [
            [2.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
            [-2.0, -1.0, 0.0],
        ]
    )
    center = np.asarray([[1.0], [0.5], [0.1]])
    radius = np.asarray([[0.01], [0.01], [0.01]])
    candidates = np.asarray([0], dtype=np.int64)
    candidate_center, candidate_radius = score_row_interval(
        g[0], center[:, 0], radius[:, 0], builder=candidate_major_builder
    )
    survivors = {mode: [] for mode in MARGIN_BOUND_MODES}
    covered: list[int] = []
    for start in range(0, len(g), 3):
        stop = min(len(g), start + 3)
        covered.extend(range(start, stop))
        endpoints = complete_margin_chunk_intervals(
            candidate_rows=g[candidates],
            competitor_rows=g[start:stop],
            hidden_centres=center,
            hidden_radii=radius,
            candidates=candidates,
            candidate_score_centres=np.asarray([candidate_center]),
            candidate_score_radii=np.asarray([candidate_radius]),
            builder=candidate_major_builder,
            directional_row_batch=2,
        )
        for mode, (lower, _upper) in endpoints.items():
            ids = np.arange(start, stop)
            keep = lower[:, 0] <= 0.0
            if start <= 0 < stop:
                keep[0 - start] = False
            survivors[mode].extend(ids[keep].tolist())
    assert covered == list(range(len(g)))
    assert 0 not in survivors["hidden_coordinate_rowwise_scores"]
    assert 1 in survivors["hidden_coordinate_rowwise_scores"]
    assert 1 in survivors["candidate_competitor_scalar_directional"]
    assert set(survivors["rowwise_directional_intersection"]).issubset(
        survivors["hidden_coordinate_rowwise_scores"]
    )
    assert set(survivors["rowwise_directional_intersection"]).issubset(
        survivors["candidate_competitor_scalar_directional"]
    )


def test_b5_selection_compares_every_margin_mode() -> None:
    rows = []
    for mode, certificates, p50 in (
        ("hidden_coordinate_rowwise_scores", 1, 20.0),
        ("candidate_competitor_scalar_directional", 2, 10.0),
        ("rowwise_directional_intersection", 2, 4.0),
    ):
        rows.append(
            {
                "uncertainty_scope": "B5",
                "margin_bound_mode": mode,
                "nonlinear_method": "coordinate_interval",
                "certificates": certificates,
                "survivor_p50": p50,
                "survivor_p95": p50 + 1.0,
                "survivor_max": int(p50 + 2),
            }
        )
    selected = select_b5_operating_point(rows)
    assert selected["margin_bound_mode"] == "rowwise_directional_intersection"
    with pytest.raises(Exception, match="lacks margin modes"):
        select_b5_operating_point(rows[:-1])

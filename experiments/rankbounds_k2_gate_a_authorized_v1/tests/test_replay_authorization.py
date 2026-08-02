from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from src import cache_forward_alignment as cache
from src.common import canonical_json_sha256, write_json
from src.replay_authorization import (
    CACHE_DECISION_SCHEMA,
    authorize_cache_alignment,
    cache_freeze_payload,
    verify_cache_freeze,
)


def _inputs() -> cache.ControlledForwardInputs:
    rng = np.random.default_rng(2026080210)
    return cache.ControlledForwardInputs(
        prior_key_cache=rng.normal(size=(2, 5, 4)).astype(np.float16),
        prior_value_cache=rng.normal(size=(2, 5, 4)).astype(np.float16),
        current_key=rng.normal(size=(2, 4)).astype(np.float64),
        current_value=rng.normal(size=(2, 4)).astype(np.float64),
        query_heads=rng.normal(size=(4, 4)),
        additive_mask=np.asarray([0.0, -0.25, -0.5]),
        attention_scale=0.5,
        query_gate_sigmoid=1.0 / (1.0 + np.exp(-rng.normal(size=(4, 4)))),
        output_weight=rng.normal(scale=0.2, size=(3, 16)),
        residual_input=rng.normal(size=3),
        post_attention_norm_weight=np.asarray([0.9, 1.1, 1.05]),
        moe_weight=rng.normal(scale=0.1, size=(3, 3)),
        final_norm_weight=np.asarray([1.0, 0.95, 1.15]),
        candidate_row=np.asarray([0.7, -0.2, 0.4]),
        competitor_row=np.asarray([-0.3, 0.5, 0.1]),
        write_index=3,
        active_cache_indices=(0, 1, 3),
    )


def _measurement() -> dict[str, object]:
    f0, f1, f2 = cache.controlled_forward_triplet(_inputs())
    binding = cache.AlignmentBinding(
        sequence_id="k2-smoke-replay-inputs-20260802-01",
        token_position=0,
        absolute_position=2,
        context_length=3,
        candidate=11,
        competitor=1528,
        cache_row_hashes={
            "F0_current_key": cache.array_record(f0.boundaries["current_k_cache_row"]),
            "F0_current_value": cache.array_record(f0.boundaries["current_v_cache_row"]),
        },
        gate_a1_freeze_sha256="1" * 64,
        gate_a1_freeze_content_sha256="2" * 64,
        source_harness_sha256="3" * 64,
        source_harness_binding_sha256="4" * 64,
        implementation_sha256="5" * 64,
    )
    artifact = cache.build_alignment_artifact(f0, f1, f2, binding)
    return artifact


def _write_payload(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_cache_rule_is_self_hashed_and_observation_independent() -> None:
    freeze = cache_freeze_payload(implementation_commit="1" * 40)
    verify_cache_freeze(freeze)
    assert freeze["decision_rule_frozen_before_genuine_alignment_access"] is True
    assert freeze["decision_rule_selected_from_genuine_observations"] is False
    assert freeze["historical_run_07_metrics_used"] is False
    assert freeze["selected_margin_f0_f1_fraction_of_max_one_f1"] == 0.01


def test_controlled_cache_measurement_can_be_authorized_by_frozen_rule(tmp_path: Path) -> None:
    measurement = _measurement()
    freeze = cache_freeze_payload(implementation_commit="1" * 40)
    # Bind the controlled measurement to the real Gate-A1 freeze identity used
    # by the materiality rule.
    measurement["binding"]["gate_a1_freeze_sha256"] = freeze[
        "gate_a1_freeze_file_sha256"
    ]
    measurement["binding"]["gate_a1_freeze_content_sha256"] = freeze[
        "gate_a1_freeze_content_sha256"
    ]
    measurement["binding_sha256"] = canonical_json_sha256(measurement["binding"])
    measurement.pop("artifact_content_sha256")
    measurement["artifact_content_sha256"] = canonical_json_sha256(measurement)
    measurement_path = tmp_path / "measurement.json"
    freeze_path = tmp_path / "freeze.json"
    _write_payload(measurement_path, measurement)
    _write_payload(freeze_path, freeze)
    decision = authorize_cache_alignment(measurement_path, freeze_path)
    assert decision["schema"] == CACHE_DECISION_SCHEMA
    assert decision["cache_forward_vjp_authorization_pass"] is True
    assert decision["f0_nominal_surrogate_aligned_for_vjp"] is True
    assert decision["literal_float16_cast_derivative_claimed"] is False
    assert decision["straight_through_estimator_used"] is False


def test_broad_or_corrupted_observed_error_cannot_be_hidden(tmp_path: Path) -> None:
    measurement = _measurement()
    freeze = cache_freeze_payload(implementation_commit="1" * 40)
    measurement["binding"]["gate_a1_freeze_sha256"] = freeze[
        "gate_a1_freeze_file_sha256"
    ]
    measurement["binding"]["gate_a1_freeze_content_sha256"] = freeze[
        "gate_a1_freeze_content_sha256"
    ]
    measurement["binding_sha256"] = canonical_json_sha256(measurement["binding"])
    target = next(
        row
        for row in measurement["comparison_rows"]
        if row["boundary"] == "q_dot_k_scores"
        and row["comparison"] == "F1_minus_F2"
    )
    target["absolute_error_max"] = 1.0e9
    target["normalized_rms_error"] = 1.0e9
    target["relative_l2_error"] = 1.0e9
    measurement.pop("artifact_content_sha256")
    measurement["artifact_content_sha256"] = canonical_json_sha256(measurement)
    measurement_path = tmp_path / "measurement.json"
    freeze_path = tmp_path / "freeze.json"
    _write_payload(measurement_path, measurement)
    _write_payload(freeze_path, freeze)
    decision = authorize_cache_alignment(measurement_path, freeze_path)
    assert decision["status"] == "fail"
    assert decision["cache_forward_vjp_authorization_pass"] is False
    assert decision["f0_nominal_surrogate_aligned_for_vjp"] is False

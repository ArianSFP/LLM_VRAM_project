from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path

import numpy as np
import pytest

from token_certification.basis import (
    BASIS_METHODS,
    CertificateTrainingPair,
    train_basis,
)
from token_certification.final_down import (
    BackendEnvelope,
    FinalDownToken,
    SoundnessError,
    _routed_graph_aggregate,
    certify_final_down_token,
    nominal_final_down_vjp,
    validate_rmsnorm_margin_vjp,
)
from token_certification.intervals import (
    ArrayRows,
    CoordinateInterval,
    certify_vocabulary_l2,
    greedy_argmax,
    rmsnorm,
    rmsnorm_coordinate_interval,
    rmsnorm_l2_bound,
)
from token_certification.traces import load_raw_final_layer


def test_rmsnorm_l2_ball_exhaustive_controlled_samples() -> None:
    rng = np.random.default_rng(71)
    centre = rng.normal(size=7)
    gamma = rng.uniform(0.5, 1.5, size=7)
    radius = 0.35
    epsilon = 1e-5
    result = rmsnorm_l2_bound(centre, radius, gamma, epsilon)
    assert result.denominator_lower > 0
    for _ in range(10_000):
        direction = rng.normal(size=7)
        direction /= np.linalg.norm(direction)
        point = centre + direction * radius * rng.random() ** (1 / 7)
        actual = rmsnorm(point, gamma, epsilon)
        assert np.linalg.norm(actual - result.centre) <= result.radius


def test_rmsnorm_coordinate_interval_positive_and_negative_coordinates() -> None:
    hidden = CoordinateInterval(
        np.array([-2.0, -0.4, 0.2, 1.0]),
        np.array([-1.0, 0.7, 0.9, 2.0]),
    )
    gamma = np.array([0.7, -1.2, 1.0, 2.0])
    interval = rmsnorm_coordinate_interval(hidden, gamma, 1e-4)
    grids = [
        np.linspace(lo, hi, 7)
        for lo, hi in zip(hidden.lower, hidden.upper, strict=True)
    ]
    for a in grids[0]:
        for b in grids[1]:
            for c in grids[2]:
                for d in grids[3]:
                    actual = rmsnorm(np.array([a, b, c, d]), gamma, 1e-4)
                    assert interval.contains(actual)


def test_vocabulary_tail_is_not_assumed_safe() -> None:
    # Token 3 is outside K=1 and its coarse bound cannot eliminate it. The
    # helper must automatically expand tight treatment instead of certifying
    # from top-1 alone.
    unembedding = np.array(
        [
            [2.0, 0.0],
            [1.97, 0.0],
            [-1.0, 0.0],
            [1.95, 0.01],
            [-2.0, 0.0],
        ]
    )
    centre = np.array([1.0, 0.0])
    logits = unembedding @ centre
    result = certify_vocabulary_l2(
        logits,
        unembedding,
        1.1,
        competitor_k=1,
    )
    assert result.coarse_tail_blocked_initially
    assert result.expanded_tight_count >= 1
    assert not result.certified


def test_greedy_exact_tie_uses_lowest_id_and_strict_certificate() -> None:
    logits = np.array([3.0, 3.0, 1.0])
    assert greedy_argmax(logits) == 0
    result = certify_vocabulary_l2(
        logits,
        np.eye(3),
        0.0,
        competitor_k=2,
    )
    assert result.candidate == 0
    assert result.certificate_slack <= 0.0
    assert not result.certified


def test_nominal_margin_vjp_matches_central_finite_difference() -> None:
    rng = np.random.default_rng(991)
    hidden = rng.normal(size=16)
    gamma = rng.uniform(0.3, 1.7, size=16)
    difference = rng.normal(size=16)
    direction = rng.normal(size=16)
    result = validate_rmsnorm_margin_vjp(
        hidden,
        gamma,
        difference,
        direction,
        1e-6,
        step=2e-6,
    )
    assert result.absolute_error < 2e-8
    assert result.relative_error < 2e-7


def test_graph_order_float32_routed_aggregate_bound_contains_samples() -> None:
    rng = np.random.default_rng(713)
    centres = rng.normal(size=(8, 17))
    radii = rng.uniform(1e-6, 0.2, size=(8, 17))
    weights = rng.uniform(-0.5, 0.5, size=8).astype(np.float32)
    aggregate_centre, aggregate_radius = _routed_graph_aggregate(
        centres, radii, weights, np.zeros(17)
    )
    for _ in range(2_000):
        exact_experts = (
            centres + rng.uniform(-1.0, 1.0, size=centres.shape) * radii
        ).astype(np.float32)
        weighted = [
            np.multiply(
                exact_experts[slot], weights[slot], dtype=np.float32
            )
            for slot in range(8)
        ]
        exact = weighted[0]
        for next_weighted in weighted[1:]:
            exact = np.add(exact, next_weighted, dtype=np.float32)
        assert np.all(
            np.abs(exact.astype(np.float64) - aggregate_centre)
            <= aggregate_radius
        )


def test_all_basis_methods_are_cumulative_or_honestly_unavailable() -> None:
    rng = np.random.default_rng(82)
    x = rng.normal(size=(20, 8))
    residuals = [rng.normal(size=(12, 8)), rng.normal(size=(7, 8))]
    duals = rng.normal(size=(20, 8))
    pairs = [
        CertificateTrainingPair(x[index], duals[index], 0.1 + index / 100)
        for index in range(20)
    ]
    for method in BASIS_METHODS:
        result = train_basis(
            method,
            4,
            x,
            training_sequences=("train_a", "train_b"),
            residuals=residuals,
            dual_vectors=duals,
            certificate_pairs=pairs,
        )
        assert result.available, (method, result.reason)
        assert result.basis.shape == (8, 4)
        np.testing.assert_allclose(
            result.basis.T @ result.basis, np.eye(4), atol=1e-10
        )

    unavailable = train_basis(
        "dual_pca",
        2,
        x,
        training_sequences=("train_a",),
    )
    assert not unavailable.available
    assert "requires" in unavailable.reason


class _FakeExpertStore:
    def __init__(self, base: dict[int, np.ndarray], residual: dict[int, np.ndarray]):
        self.base = base
        self.residual = residual

    def base_and_residual(
        self, layer: int, expert: int, projection: str, codec: str
    ) -> tuple[np.ndarray, np.ndarray]:
        assert layer == 39 and projection == "down"
        return self.base[expert].copy(), self.residual[expert].copy()


@dataclass
class _FakeGGUF:
    metadata: dict[str, int]


@dataclass
class _FakeModel:
    experts: _FakeExpertStore
    output_norm: np.ndarray
    unembedding: ArrayRows
    epsilon: float
    gguf: _FakeGGUF


def _controlled_final_down_problem(
    *, wrong_exact_logits: bool = False
) -> tuple[FinalDownToken, _FakeModel]:
    base = {
        0: np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0, 0, 1, 0]]
        ),
        1: np.array(
            [[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0, 1, 0, 0]]
        ),
    }
    residual = {0: np.zeros((3, 4)), 1: np.zeros((3, 4))}
    store = _FakeExpertStore(base, residual)
    unembedding = np.array(
        [
            [4.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -2.0, 0.0],
            [-3.0, 0.0, 0.0],
        ]
    )
    model = _FakeModel(
        experts=store,
        output_norm=np.ones(3),
        unembedding=ArrayRows(unembedding),
        epsilon=1e-5,
        gguf=_FakeGGUF({"qwen35moe.expert_count": 2}),
    )
    x_down = np.array([[2.0, 0.5, 0.1, -0.2], [0.2, 0.1, 0.0, 1.0]])
    weights = np.array([0.7, 0.3])
    down = np.stack(
        [
            (base[0] + residual[0]) @ x_down[0],
            (base[1] + residual[1]) @ x_down[1],
        ]
    )
    weighted = [
        np.multiply(
            down[slot].astype(np.float32),
            np.float32(weights[slot]),
            dtype=np.float32,
        )
        for slot in range(len(weights))
    ]
    aggregate = weighted[0]
    for next_weighted in weighted[1:]:
        aggregate = np.add(aggregate, next_weighted, dtype=np.float32)
    residual_pre = np.array([1.0, -0.2, 0.1], dtype=np.float32)
    shared_gated = np.zeros(3, dtype=np.float32)
    ffn_out = np.add(
        aggregate, shared_gated, dtype=np.float32
    )
    final_hidden = np.add(residual_pre, ffn_out, dtype=np.float32)
    normalized = rmsnorm(
        final_hidden, model.output_norm, model.epsilon
    )
    logits = unembedding @ normalized
    if wrong_exact_logits:
        logits = logits.copy()
        logits[1] = logits[0] + 10.0
    token = FinalDownToken(
        sequence_id="controlled",
        token_position=0,
        prompt_domain="controlled",
        x_down=x_down,
        selected_experts=np.array([0, 1], dtype=np.int32),
        routing_weights=weights,
        exact_down_outputs=down,
        exact_routed_aggregate=aggregate,
        final_residual_pre_moe=residual_pre,
        shared_expert_gated=shared_gated,
        final_residual_exact=final_hidden,
        final_normalized_exact=normalized,
        exact_logits=logits,
        trace_sha256="0" * 64,
    )
    return token, model


def test_controlled_rank_zero_final_down_certificate_has_no_false_certificate() -> None:
    token, model = _controlled_final_down_problem()
    result = certify_final_down_token(
        token,
        model,  # type: ignore[arg-type]
        np.empty((4, 0)),
        basis_method="activation_pca",
        competitor_k=2,
        backend=BackendEnvelope(
            "real_arithmetic_control", "controlled exact-real target"
        ),
    )
    assert result.certificate_authorized
    assert result.soundness.passed
    assert result.l2_certificate is not None
    assert result.coordinate_certificate is not None
    assert result.l2_certificate.certified
    assert result.coordinate_certificate.certified
    assert result.exact_target_token == result.l2_certificate.candidate


def test_shadow_graph_centre_never_reads_exact_audit_arrays() -> None:
    token, model = _controlled_final_down_problem()
    baseline = certify_final_down_token(
        token,
        model,  # type: ignore[arg-type]
        np.empty((4, 0)),
        basis_method="activation_pca",
        competitor_k=2,
        backend=BackendEnvelope(
            "real_arithmetic_control", "controlled exact-real target"
        ),
        fail_closed=False,
    )
    assert baseline.final_hidden_centre is not None
    assert baseline.shadow_logits is not None
    assert baseline.l2_certificate is not None

    # These two captured exact arrays are audit witnesses only. Deliberately
    # corrupting them must change containment, never the computed shadow.
    perturbed = replace(
        token,
        exact_routed_aggregate=np.asarray(token.exact_routed_aggregate)
        + np.float32(10_000.0),
        final_residual_exact=np.asarray(token.final_residual_exact)
        - np.float32(10_000.0),
    )
    changed_audit = certify_final_down_token(
        perturbed,
        model,  # type: ignore[arg-type]
        np.empty((4, 0)),
        basis_method="activation_pca",
        competitor_k=2,
        backend=BackendEnvelope(
            "real_arithmetic_control", "controlled exact-real target"
        ),
        fail_closed=False,
    )
    np.testing.assert_array_equal(
        changed_audit.shadow_routed_aggregate,
        baseline.shadow_routed_aggregate,
    )
    np.testing.assert_array_equal(
        changed_audit.final_hidden_centre, baseline.final_hidden_centre
    )
    np.testing.assert_array_equal(
        changed_audit.shadow_logits, baseline.shadow_logits
    )
    assert changed_audit.l2_certificate is not None
    assert (
        changed_audit.l2_certificate.candidate
        == baseline.l2_certificate.candidate
    )
    assert baseline.soundness.hidden_interval_contains_exact
    assert baseline.soundness.aggregate_interval_contains_exact
    assert changed_audit.soundness.hidden_interval_contains_exact is False
    assert (
        changed_audit.soundness.aggregate_interval_contains_exact is False
    )


def test_full_exact_down_reconstructs_captured_graph_order_f32_l_out() -> None:
    token, model = _controlled_final_down_problem()
    result = certify_final_down_token(
        token,
        model,  # type: ignore[arg-type]
        np.empty((4, 0)),
        basis_method="activation_pca",
        competitor_k=2,
        backend=BackendEnvelope(
            "real_arithmetic_control", "controlled exact-real target"
        ),
    )
    assert result.final_hidden_centre is not None
    np.testing.assert_array_equal(
        result.shadow_routed_aggregate,
        np.asarray(token.exact_routed_aggregate, dtype=np.float32).astype(
            np.float64
        ),
    )
    np.testing.assert_array_equal(
        result.final_hidden_centre,
        np.asarray(token.final_residual_exact, dtype=np.float32).astype(
            np.float64
        ),
    )


def test_nominal_final_down_uses_shadow_only_path() -> None:
    token, model = _controlled_final_down_problem()
    records = nominal_final_down_vjp(
        token,
        model,  # type: ignore[arg-type]
        np.empty((4, 0)),
        basis_method="activation_pca",
        codec="high2_centered",
        coefficient_precision=16,
        competitors=(1,),
        backend=BackendEnvelope(
            "real_arithmetic_control", "controlled exact-real target"
        ),
    )
    assert len(records) == 1
    assert records[0].competitor_token == 1
    assert records[0].rank == 0
    assert np.isfinite(records[0].nominal_bound)
    assert np.isfinite(records[0].shadow_margin)


def test_false_certificate_or_margin_exclusion_is_rejected() -> None:
    token, model = _controlled_final_down_problem(wrong_exact_logits=True)
    with pytest.raises(SoundnessError):
        certify_final_down_token(
            token,
            model,  # type: ignore[arg-type]
            np.empty((4, 0)),
            basis_method="activation_pca",
            competitor_k=2,
            backend=BackendEnvelope(
                "real_arithmetic_control", "deliberately inconsistent target"
            ),
        )


def test_existing_raw_calibration_is_lossless_level2_only() -> None:
    repository = Path(__file__).resolve().parents[3]
    capture = (
        repository
        / "experiments"
        / "rankbounds_nvme_sealing_v1"
        / "traces"
        / "stage_c_calibration_prose_train_01_2tok"
    )
    records = load_raw_final_layer(capture)
    assert len(records) == 2
    assert all(record.level2_available for record in records)
    assert all(not record.level3_available for record in records)
    assert all(record.x_down.dtype == np.dtype("<f4") for record in records)
    assert all(record.exact_logits is not None for record in records)

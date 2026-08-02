"""Deterministic controlled tests; these are not genuine-model evidence."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.rankbounds_k2_signed_directional_v1.src.adjoint_bases import (
    CONTROLLED_EVIDENCE,
    SUPPORTED_RANKS,
    audit_residual_containment,
    decompose_adjoint,
    fit_basis,
    residual_induced_radius,
    validate_supported_rank,
)
from experiments.rankbounds_k2_signed_directional_v1.src.adjoint_landmarks import (
    assign_landmark,
    audit_landmark_containment,
    kcentre_landmarks,
    medoid_landmarks,
    residual_induced_distances,
    residual_induced_landmarks,
)
from experiments.rankbounds_k2_signed_directional_v1.src.expert_basis_database import (
    ExpertBasisRecord,
    ModelGeometry,
    all_projection_coefficient_count,
    basis_coefficient_count,
    precompute_expert_basis,
    projection_coefficient_count,
    signed_basis_center,
    validate_bounded_records,
)
from experiments.rankbounds_k2_signed_directional_v1.src.storage_accounting import (
    AUTHENTICATED_Q8_MODEL_BYTES,
    RecordLayout,
    StaticStorageAccount,
    StorageComponent,
    align_up,
    runtime_traffic_account,
    static_storage_account,
    storage_budgets,
    supported_rank_inventory,
)


def controlled_problem() -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    rng = np.random.default_rng(20260730)
    samples = rng.normal(size=(32, 16))
    operators = (rng.normal(size=(16, 11)), rng.normal(size=(16, 7)))
    return samples, operators


def test_supported_ranks_are_exactly_the_declared_operating_points() -> None:
    assert SUPPORTED_RANKS == (8, 16, 32, 64)
    assert [validate_supported_rank(rank) for rank in SUPPORTED_RANKS] == [8, 16, 32, 64]
    for invalid in (0, 4, 12, 128, True, 8.0):
        with pytest.raises((TypeError, ValueError)):
            validate_supported_rank(invalid)  # type: ignore[arg-type]


@pytest.mark.parametrize("rank", SUPPORTED_RANKS)
def test_pca_and_decomposition_execute_at_every_supported_rank(rank: int) -> None:
    # A diagonal controlled corpus avoids interpreting this as model evidence.
    scales = np.linspace(2.0, 1.0, rank)
    samples = np.diag(scales)
    basis = fit_basis(samples, rank, family="pca").basis
    decomposition = decompose_adjoint(samples[-1], basis)
    assert basis.shape == (rank, rank)
    assert np.allclose(basis.T @ basis, np.eye(rank), rtol=0.0, atol=1e-14)
    assert np.allclose(
        decomposition.reconstruction + decomposition.residual,
        samples[-1],
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "family", ["pca", "normalized_pca", "residual_induced_pca", "certificate_greedy"]
)
def test_basis_families_produce_deterministic_orthonormal_rank8_hooks(family: str) -> None:
    samples, operators = controlled_problem()
    kwargs = {} if family in ("pca", "normalized_pca") else {"residual_operators": operators}
    first = fit_basis(samples, 8, family=family, **kwargs)
    second = fit_basis(samples, 8, family=family, **kwargs)
    assert first.evidence == CONTROLLED_EVIDENCE
    assert first.basis.shape == (16, 8)
    assert np.allclose(first.basis.T @ first.basis, np.eye(8), rtol=0.0, atol=2e-10)
    assert np.allclose(first.basis, second.basis, rtol=0.0, atol=2e-13)


def test_adjoint_decomposition_and_rtb_signed_center_identity() -> None:
    samples, _ = controlled_problem()
    basis = fit_basis(samples, 8, family="pca").basis
    q = samples[13]
    decomposition = decompose_adjoint(q, basis)
    assert np.allclose(
        decomposition.reconstruction + decomposition.residual, q, rtol=0.0, atol=2e-15
    )
    rng = np.random.default_rng(113)
    residual_operator = rng.normal(size=(16, 12))
    activation = rng.normal(size=12)
    folded = precompute_expert_basis(residual_operator, basis)
    assert folded.shape == (12, 8)
    center = signed_basis_center(decomposition.coefficients, folded, activation)
    expected = float(decomposition.reconstruction @ (residual_operator @ activation))
    assert np.isclose(center, expected, rtol=2e-14, atol=2e-14)


def test_residual_induced_l2_bound_contains_exact_scalar() -> None:
    samples, _ = controlled_problem()
    basis = fit_basis(samples, 8, family="normalized_pca").basis
    decomposition = decompose_adjoint(samples[4], basis)
    rng = np.random.default_rng(999)
    residual_operator = rng.normal(size=(16, 9))
    activation = rng.normal(size=9)
    audit = audit_residual_containment(
        decomposition.residual, residual_operator, activation
    )
    assert audit.contained
    assert abs(audit.exact_residual_scalar) <= audit.radius
    assert -audit.radius <= audit.exact_interval_lower
    assert audit.exact_interval_upper <= audit.radius
    assert audit.radius == residual_induced_radius(
        decomposition.residual, residual_operator, activation
    )


def test_basis_kernels_fail_closed_on_shapes_nonfinite_and_rank_deficiency() -> None:
    samples, operators = controlled_problem()
    with pytest.raises(ValueError, match="finite"):
        fit_basis(np.where(np.eye(32, 16) == 1.0, np.nan, samples), 8, family="pca")
    with pytest.raises(ValueError, match="rank"):
        fit_basis(np.ones((16, 16)), 8, family="pca")
    basis = fit_basis(samples, 8, family="pca").basis
    with pytest.raises(ValueError, match="dimensions differ"):
        precompute_expert_basis(np.ones((15, 3)), basis)
    bad_operator = operators[0].copy()
    bad_operator[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        precompute_expert_basis(bad_operator, basis)


def test_medoid_kcentre_and_induced_landmark_hooks_are_deterministic() -> None:
    samples, operators = controlled_problem()
    medoids = medoid_landmarks(samples, 4)
    centres = kcentre_landmarks(samples, 4)
    induced = residual_induced_landmarks(samples, 4, operators)
    assert medoids.indices == medoid_landmarks(samples, 4).indices
    assert centres.indices == kcentre_landmarks(samples, 4).indices
    assert induced.indices == residual_induced_landmarks(samples, 4, operators).indices
    assert len(set(medoids.indices)) == len(set(centres.indices)) == len(set(induced.indices)) == 4
    assert np.array_equal(medoids.landmarks, samples[list(medoids.indices)])
    distances = residual_induced_distances(samples, induced.landmarks[0], operators)
    assert distances.shape == (32,)
    assert np.all(distances >= 0.0)


def test_landmark_signed_center_plus_residual_contains_exact_scalar() -> None:
    samples, operators = controlled_problem()
    selected = residual_induced_landmarks(samples[:16], 4, operators)
    decomposition = assign_landmark(
        samples[20], selected.landmarks, residual_operators=operators
    )
    activation = np.linspace(-1.0, 1.0, operators[0].shape[1])
    audit = audit_landmark_containment(
        samples[20], decomposition, operators[0], activation
    )
    assert audit.contained
    assert audit.lower <= audit.exact_scalar <= audit.upper
    assert decomposition.metric == "residual_induced"


def test_authenticated_geometry_coefficient_counts_for_all_supported_ranks() -> None:
    geometry = ModelGeometry()
    for rank in SUPPORTED_RANKS:
        gate = 40 * 256 * 2048 * rank
        up = 40 * 256 * 2048 * rank
        down = 40 * 256 * 512 * rank
        assert projection_coefficient_count(geometry, "gate", rank) == gate
        assert projection_coefficient_count(geometry, "up", rank) == up
        assert projection_coefficient_count(geometry, "down", rank) == down
        assert all_projection_coefficient_count(geometry, rank) == gate + up + down
        assert basis_coefficient_count(geometry, "gate", rank) == 40 * 512 * rank
        assert basis_coefficient_count(geometry, "down", rank) == 40 * 2048 * rank


def test_static_accounting_charges_per_record_alignment_and_all_metadata() -> None:
    layout = RecordLayout(header_bytes=64, checksum_bytes=32, index_bytes=16, alignment=4096)
    account = static_storage_account(
        8, folded_scalar_bytes=2, basis_scalar_bytes=4, layout=layout
    )
    by_name = {component.name: component for component in account.components}
    gate = by_name["rtb_gate"]
    assert gate.record_count == 40 * 256
    assert gate.payload_per_record == 2048 * 8 * 2
    assert gate.logical_bytes == gate.record_count * (2048 * 8 * 2 + 112)
    assert gate.allocated_bytes == gate.record_count * align_up(2048 * 8 * 2 + 112, 4096)
    basis_down = by_name["basis_down"]
    assert basis_down.record_count == 40
    assert basis_down.payload_per_record == 2048 * 8 * 4
    assert account.logical_bytes == sum(item.logical_bytes for item in account.components)
    assert account.allocated_bytes == sum(item.allocated_bytes for item in account.components)


def test_supported_rank_inventory_and_model_multiple_budgets_are_exact() -> None:
    inventory = supported_rank_inventory()
    assert tuple(account.rank for account in inventory) == SUPPORTED_RANKS
    assert all(
        left.allocated_bytes < right.allocated_bytes
        for left, right in zip(inventory, inventory[1:])
    )
    budgets = storage_budgets(inventory[-1])
    assert tuple(item.multiplier for item in budgets) == (1, 3, 10, 30)
    for budget in budgets:
        assert budget.budget_bytes == AUTHENTICATED_Q8_MODEL_BYTES * budget.multiplier
        assert budget.headroom_bytes == budget.budget_bytes - inventory[-1].allocated_bytes
        assert budget.fits == (inventory[-1].allocated_bytes <= budget.budget_bytes)


def test_runtime_accounting_is_exact_for_two_layers_eight_experts_five_competitors() -> None:
    account = runtime_traffic_account(8, competitor_count=5)
    by_name = {component.name: component for component in account.folded_components}
    assert set(by_name) == {"runtime_rtb_gate", "runtime_rtb_up", "runtime_rtb_down"}
    assert all(component.record_count == 2 * 8 for component in account.folded_components)
    assert account.coefficient_bytes == 2 * 3 * 5 * 8 * 4
    assert account.residual_norm_bytes == 2 * 3 * 5 * 4
    assert account.routing_bytes == 2 * 8 * (2 + 4)
    assert account.token_index_bytes == (1 + 5) * 4
    assert account.margin_bytes == 5 * 4
    auxiliary = (
        account.coefficient_bytes
        + account.residual_norm_bytes
        + account.routing_bytes
        + account.token_index_bytes
        + account.margin_bytes
    )
    assert account.logical_bytes == sum(
        item.logical_bytes for item in account.folded_components
    ) + auxiliary
    assert account.transferred_bytes == sum(
        item.allocated_bytes for item in account.folded_components
    ) + auxiliary


def test_accounting_objects_reject_underreported_totals() -> None:
    with pytest.raises(ValueError, match="under- or mis-accounted"):
        StorageComponent(
            name="bad",
            record_count=1,
            payload_per_record=100,
            header_bytes=4,
            checksum_bytes=4,
            index_bytes=4,
            alignment=64,
            payload_bytes=99,
            metadata_bytes=12,
            padding_bytes=16,
            logical_bytes=112,
            allocated_bytes=128,
        )
    valid = static_storage_account(8)
    with pytest.raises(ValueError, match="static total"):
        StaticStorageAccount(
            rank=valid.rank,
            folded_scalar_bytes=valid.folded_scalar_bytes,
            basis_scalar_bytes=valid.basis_scalar_bytes,
            components=valid.components,
            logical_bytes=valid.logical_bytes - 1,
            allocated_bytes=valid.allocated_bytes,
        )


def test_record_batches_are_bounded_and_bad_record_shapes_fail_closed() -> None:
    good = ExpertBasisRecord(
        layer=0,
        expert=0,
        projection="gate",
        rank=8,
        values=np.zeros((2048, 8), dtype=np.float64),
    )
    assert len(validate_bounded_records([good, good], max_records=2)) == 2
    with pytest.raises(ValueError, match="materialization limit"):
        validate_bounded_records([good, good, good], max_records=2)
    bad = ExpertBasisRecord(
        layer=0,
        expert=0,
        projection="down",
        rank=8,
        values=np.zeros((2048, 8), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="record shape"):
        bad.validate()


def test_runtime_and_storage_input_validation_fail_closed() -> None:
    with pytest.raises(ValueError, match="projections"):
        runtime_traffic_account(8, projections=("gate", "gate"))
    with pytest.raises(ValueError, match="unknown"):
        runtime_traffic_account(8, projections=("router",))
    with pytest.raises(ValueError, match="suffix_layers"):
        runtime_traffic_account(8, suffix_layers=41)
    with pytest.raises(ValueError, match="unique"):
        storage_budgets(static_storage_account(8), multipliers=(1, 1))

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.common import TRACE_MANIFEST_SHA256, WORK_DIR
from src.vjp_authorization import (
    BEST_STEP_RULE,
    FINITE_DIFFERENCE_STEPS,
    MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR,
    RANDOM_DIRECTION_COUNT,
    REQUIRED_BOUNDARIES,
    SAMPLED_COORDINATE_COUNT,
    THRESHOLD_CONTRACT,
    BoundaryProblem,
    PrerequisiteBinding,
    VJPAuthorizationError,
    audit_boundary,
    audit_torch_reference,
    authorize_boundary_problems,
    bind_captured_route_weights,
    bind_controlled_prerequisites,
    direct_identity_record,
    make_controlled_boundary_problems,
    make_controlled_prerequisite_payloads,
    recompute_b1_q_selected,
    require_runtime_f0_harness_binding,
    run_controlled_authorization_fixture,
    validate_threshold_contract,
    write_vjp_authorization_run,
)


IMPLEMENTATION_COMMIT = "1" * 40


def _prerequisites() -> PrerequisiteBinding:
    a0, a1, cache, cache_authorization = make_controlled_prerequisite_payloads(
        implementation_commit=IMPLEMENTATION_COMMIT
    )
    return bind_controlled_prerequisites(
        gate_a0=a0,
        gate_a1=a1,
        cache_alignment=cache,
        cache_authorization=cache_authorization,
        implementation_commit=IMPLEMENTATION_COMMIT,
    )


def test_threshold_contract_is_exactly_frozen_and_enabled() -> None:
    assert FINITE_DIFFERENCE_STEPS == (
        1.0e-2,
        3.0e-3,
        1.0e-3,
        3.0e-4,
        1.0e-4,
        3.0e-5,
        1.0e-5,
        3.0e-6,
    )
    assert BEST_STEP_RULE == (
        "minimum_true_relative_error_then_absolute_error_then_larger_step_"
        "within_roundoff_plateau"
    )
    assert THRESHOLD_CONTRACT["manual_vs_pytorch_max_absolute_error"] == 5.0e-10
    assert THRESHOLD_CONTRACT["random_direction_max_relative_error"] == 5.0e-7
    assert THRESHOLD_CONTRACT["sampled_coordinate_max_relative_error"] == 5.0e-6
    assert THRESHOLD_CONTRACT["threshold_loosening_after_genuine_access"] is False
    assert len(validate_threshold_contract()) == 64


def test_controlled_prerequisites_bind_but_cannot_claim_scientific_status() -> None:
    binding = _prerequisites()
    binding.validate(require_scientific=False)
    assert binding.scientific is False
    with pytest.raises(VJPAuthorizationError) as caught:
        binding.validate(require_scientific=True)
    assert caught.value.code == "prerequisite_seal"


def test_a2_harness_must_equal_cache_measured_runtime_f0_harness() -> None:
    binding = _prerequisites()
    require_runtime_f0_harness_binding(
        binding, binding.runtime_f0_harness_binding_sha256
    )
    with pytest.raises(VJPAuthorizationError) as caught:
        require_runtime_f0_harness_binding(binding, "9" * 64)
    assert caught.value.code == "harness_binding"


@pytest.mark.parametrize(
    ("artifact", "mutation", "error_code"),
    (
        ("a0", ("gate_a0_pass", False), "gate_a0_prerequisite"),
        ("a0", ("negative_control_failures", ["wrong_mask"]), "gate_a0_prerequisite"),
        ("a1", ("gate_a1_pass", False), "gate_a1_prerequisite"),
        ("a1", ("failed_boundary_count", 1), "gate_a1_prerequisite"),
        ("cache", ("status", "forged_pass"), "cache_alignment_prerequisite"),
        ("cache", ("literal_float16_cast_derivative_claimed", True), "cache_alignment_prerequisite"),
        ("cache", ("straight_through_estimator_used", True), "cache_alignment_prerequisite"),
        ("decision", ("cache_forward_vjp_authorization_pass", False), "cache_authorization_prerequisite"),
        ("decision", ("f0_nominal_surrogate_aligned_for_vjp", False), "cache_authorization_prerequisite"),
        ("decision", ("decision_rule_frozen_before_genuine_alignment_access", False), "cache_authorization_prerequisite"),
    ),
)
def test_each_prerequisite_fails_closed(
    artifact: str, mutation: tuple[str, object], error_code: str
) -> None:
    a0, a1, cache, cache_authorization = make_controlled_prerequisite_payloads(
        implementation_commit=IMPLEMENTATION_COMMIT
    )
    selected = {
        "a0": a0,
        "a1": a1,
        "cache": cache,
        "decision": cache_authorization,
    }[artifact]
    selected[mutation[0]] = mutation[1]
    with pytest.raises(VJPAuthorizationError) as caught:
        bind_controlled_prerequisites(
            gate_a0=a0,
            gate_a1=a1,
            cache_alignment=cache,
            cache_authorization=cache_authorization,
            implementation_commit=IMPLEMENTATION_COMMIT,
        )
    assert caught.value.code == error_code


def test_six_boundary_controlled_fixture_passes_but_is_not_a2() -> None:
    result = run_controlled_authorization_fixture()
    assert result.status == "controlled_pass_not_authorized"
    assert result.gate_a2_pass is False
    assert tuple(item.boundary_id for item in result.boundary_summaries) == REQUIRED_BOUNDARIES
    assert len(result.boundary_summaries) == 6
    assert all(item.passed for item in result.boundary_summaries)
    assert all(item.random_direction_count == RANDOM_DIRECTION_COUNT for item in result.boundary_summaries)
    assert all(item.sampled_coordinate_count == SAMPLED_COORDINATE_COUNT for item in result.boundary_summaries)
    assert len(result.finite_difference_records) == (
        len(REQUIRED_BOUNDARIES)
        * (RANDOM_DIRECTION_COUNT + SAMPLED_COORDINATE_COUNT)
        * len(FINITE_DIFFERENCE_STEPS)
    )
    assert result.nonfinite_count == 0


def test_every_sample_uses_all_eight_steps_and_selects_exactly_one() -> None:
    problem = make_controlled_boundary_problems()[0][0]
    summary, records = audit_boundary(problem)
    assert summary.passed
    grouped: dict[tuple[str, int], list[object]] = {}
    for record in records:
        grouped.setdefault((record.check_kind, record.sample_index), []).append(record)
    assert len(grouped) == RANDOM_DIRECTION_COUNT + SAMPLED_COORDINATE_COUNT
    for sample_records in grouped.values():
        assert tuple(item.step for item in sample_records) == FINITE_DIFFERENCE_STEPS
        assert sum(item.selected_step for item in sample_records) == 1
        assert {item.best_step_rule for item in sample_records} == {BEST_STEP_RULE}


def test_direction_and_coordinate_selection_is_resume_deterministic() -> None:
    problem = make_controlled_boundary_problems()[0][2]
    first_summary, first = audit_boundary(problem)
    second_summary, second = audit_boundary(problem)
    assert first_summary == second_summary
    assert first == second


def test_selected_slot_coordinates_cover_every_layer_expert_slot() -> None:
    problem = make_controlled_boundary_problems()[0][-1]
    _, records = audit_boundary(problem)
    selected_coordinates = [
        item.coordinate
        for item in records
        if item.check_kind == "sampled_coordinate" and item.selected_step
    ]
    width = problem.point.shape[2]
    covered_slots = {
        int(coordinate) // width for coordinate in selected_coordinates if coordinate is not None
    }
    assert covered_slots == set(range(16))


@pytest.mark.parametrize("boundary_id", REQUIRED_BOUNDARIES)
def test_wrong_manual_adjoint_fails_affected_boundary(boundary_id: str) -> None:
    result = run_controlled_authorization_fixture(corrupt_boundary=boundary_id)
    assert result.status == "fail"
    assert result.gate_a2_pass is False
    affected = next(item for item in result.boundary_summaries if item.boundary_id == boundary_id)
    assert not affected.passed


def test_nonfinite_adjoint_is_counted_and_fails() -> None:
    boundary_id = "layer39_moe_input"
    result = run_controlled_authorization_fixture(nonfinite_boundary=boundary_id)
    assert result.status == "fail"
    assert result.nonfinite_count >= 1
    affected = next(item for item in result.boundary_summaries if item.boundary_id == boundary_id)
    assert not affected.passed


def test_missing_and_duplicate_boundary_inventory_fails() -> None:
    problems, identities = make_controlled_boundary_problems()
    missing = authorize_boundary_problems(
        prerequisites=_prerequisites(),
        problems=problems[:-1],
        direct_identities=identities,
        source_harness_binding_sha256=None,
        require_scientific=False,
    )
    assert missing.status == "fail"
    assert missing.inventory_missing == ("selected_expert_down_output_slots",)

    duplicated = authorize_boundary_problems(
        prerequisites=_prerequisites(),
        problems=problems + (problems[0],),
        direct_identities=identities,
        source_harness_binding_sha256=None,
        require_scientific=False,
    )
    assert duplicated.status == "fail"
    assert "duplicate_boundary" in duplicated.inventory_unexpected


def test_manual_vs_pytorch_threshold_is_applied_not_disabled() -> None:
    passing = run_controlled_authorization_fixture(
        reference_error=MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR
    )
    # IEEE representation may place the constructed error infinitesimally on
    # either side, so use a comfortably passing value for the positive control.
    if passing.status == "fail":
        passing = run_controlled_authorization_fixture(reference_error=1.0e-12)
    assert passing.status == "controlled_pass_not_authorized"
    assert all(item.status == "pass" for item in passing.torch_records)

    failing = run_controlled_authorization_fixture(reference_error=1.0e-8)
    assert failing.status == "fail"
    assert all(item.status == "fail" for item in failing.torch_records)
    assert all(
        item.maximum_absolute_error is not None
        and item.maximum_absolute_error > MANUAL_VS_PYTORCH_MAX_ABSOLUTE_ERROR
        for item in failing.torch_records
    )


def test_unavailable_pytorch_is_labelled_unavailable_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = make_controlled_boundary_problems()[0][0]
    no_reference = replace(problem, reference_adjoint=None, reference_kind=None)
    monkeypatch.setattr("src.vjp_authorization._torch_available", lambda: False)
    audit = audit_torch_reference(no_reference)
    assert audit.status == "unavailable_torch_not_installed"
    assert audit.maximum_absolute_error is None
    assert audit.relative_l2_error is None


def test_captured_float32_weights_recompute_q_selected_bit_exact_once() -> None:
    ids = np.asarray([250, 248, 9, 246, 1, 92, 75, 241], dtype=np.int32)
    weights = np.asarray([0.21, 0.19, 0.17, 0.14, 0.11, 0.08, 0.06, 0.04], dtype=np.float32)
    binding = bind_captured_route_weights(
        layer=39,
        expert_ids=ids,
        captured_weights=weights,
        source_payload_sha256="a" * 64,
        scientific=False,
    )
    q_aggregate = np.linspace(-2.0, 3.0, 32, dtype=np.float64)
    observed = recompute_b1_q_selected(
        q_aggregate, binding, require_scientific=False
    )
    expected = np.stack([np.float64(weight) * q_aggregate for weight in weights])
    assert observed.dtype == np.dtype("float64")
    assert observed.tobytes() == expected.tobytes()

    twice = expected * weights.astype(np.float64)[:, None]
    assert observed.tobytes() != twice.tobytes()


def test_q_selected_rejects_unrounded_or_wrong_dtype_inputs() -> None:
    ids = np.arange(8, dtype=np.int32)
    weights = np.full(8, np.float32(0.125), dtype=np.float32)
    binding = bind_captured_route_weights(
        layer=38,
        expert_ids=ids,
        captured_weights=weights,
        source_payload_sha256="b" * 64,
        scientific=False,
    )
    with pytest.raises(VJPAuthorizationError) as caught_dtype:
        recompute_b1_q_selected(
            np.ones(32, dtype=np.float32), binding, require_scientific=False
        )
    assert caught_dtype.value.code == "q_selected"
    q = np.ones(32, dtype=np.float64)
    q[0] = np.nan
    with pytest.raises(VJPAuthorizationError) as caught_nonfinite:
        recompute_b1_q_selected(q, binding, require_scientific=False)
    assert caught_nonfinite.value.code == "q_selected"


def test_route_weight_binding_rejects_dtype_hash_and_scientific_promotion() -> None:
    ids = np.arange(8, dtype=np.int32)
    weights = np.full(8, np.float32(0.125), dtype=np.float32)
    with pytest.raises(VJPAuthorizationError) as caught_dtype:
        bind_captured_route_weights(
            layer=39,
            expert_ids=ids,
            captured_weights=weights.astype(np.float64),
            source_payload_sha256="c" * 64,
            scientific=False,
        )
    assert caught_dtype.value.code == "dtype"

    with pytest.raises(VJPAuthorizationError) as caught_factory:
        bind_captured_route_weights(
            layer=39,
            expert_ids=ids,
            captured_weights=weights,
            source_payload_sha256="c" * 64,
            scientific=True,
        )
    assert caught_factory.value.code == "route_weight_seal"

    binding = bind_captured_route_weights(
        layer=39,
        expert_ids=ids,
        captured_weights=weights,
        source_payload_sha256="c" * 64,
        scientific=False,
    )
    with pytest.raises(VJPAuthorizationError) as caught_scientific:
        binding.validate(require_scientific=True)
    assert caught_scientific.value.code == "route_weight_seal"
    tampered = replace(binding, logical_content_sha256="d" * 64)
    with pytest.raises(VJPAuthorizationError) as caught_hash:
        tampered.validate(require_scientific=False)
    assert caught_hash.value.code == "route_weight_binding"


def test_direct_identity_is_bit_exact_including_dtype() -> None:
    expected = np.asarray([1.0, 2.0], dtype=np.float64)
    exact = direct_identity_record(
        "exact", expected, expected.copy(), detail="identity"
    )
    wrong_dtype = direct_identity_record(
        "wrong_dtype", expected, expected.astype(np.float32), detail="identity"
    )
    assert exact.passed
    assert not wrong_dtype.passed
    assert wrong_dtype.maximum_absolute_error == 0.0


def test_missing_adjoint_shape_or_dtype_fails_boundary() -> None:
    problem = make_controlled_boundary_problems()[0][0]
    wrong_shape = replace(
        problem, analytic_adjoint=np.ones(problem.point.size - 1, dtype=np.float64)
    )
    summary, records = audit_boundary(wrong_shape)
    assert not summary.passed
    assert summary.missing_adjoint
    assert records == ()

    wrong_dtype = replace(
        problem, analytic_adjoint=problem.analytic_adjoint.astype(np.float32)
    )
    summary_dtype, _ = audit_boundary(wrong_dtype)
    assert not summary_dtype.passed
    assert summary_dtype.missing_adjoint


def test_writer_emits_required_csv_and_json_helpers_below_work_dir() -> None:
    result = run_controlled_authorization_fixture()
    tmp_root = WORK_DIR / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vjp-auth-test-", dir=tmp_root) as directory:
        run_dir = Path(directory) / "run"
        write_vjp_authorization_run(
            run_dir=run_dir, result=result, run_id="controlled-vjp-test"
        )
        assert (run_dir / "summary.json").is_file()
        assert (run_dir / "genuine_vjp_authorization.json").is_file()
        assert (run_dir / "genuine_vjp_authorization.csv").is_file()
        assert (run_dir / "tables" / "vjp_authorization_summary.csv").is_file()
        assert (run_dir / "tables" / "genuine_vjp_authorization.csv").is_file()
        assert (run_dir / "tables" / "vjp_finite_difference_audit.csv").is_file()
        assert (run_dir / "tables" / "vjp_inventory.csv").is_file()
        summary = (run_dir / "summary.json").read_text(encoding="utf-8")
        assert '"gate_a2_pass": false' in summary
        assert '"held_out_status": "closed"' in summary

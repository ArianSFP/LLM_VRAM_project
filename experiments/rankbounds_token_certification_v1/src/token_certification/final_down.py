"""Level-2 nominal oracle and Level-3 final-routed-down certificate engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np

from backend_contract import (
    FLOAT32_HALF_MIN_SUBNORMAL,
    FLOAT32_UNIT_ROUNDOFF,
)
from rankbounds_nvme.bounds import (
    RankBoundResult,
    _matvec_rounding_error,
    evaluate_rank_bound,
    gamma as fp_gamma,
    nonnegative_matvec_upper,
    nonnegative_product_upper,
    nonnegative_sum_upper,
    orthogonality_defect_upper,
    vector_norm_upper,
)

from .intervals import (
    CoordinateInterval,
    VocabularyCertificate,
    certify_vocabulary_coordinate,
    certify_vocabulary_l2,
    greedy_argmax,
    rmsnorm,
    rmsnorm_coordinate_interval,
    rmsnorm_l2_bound,
    streamed_matvec,
)
from .model_io import ModelFinalHead
from .projection_backend import (
    PinnedQ8AVX2BackendProvider,
    ProjectionBackendProvider,
)
from .traces import FinalLayerTraceRecord


RANK_SCHEDULE = (0, 2, 4, 8, 16, 32, 64)


class SoundnessError(RuntimeError):
    """A claimed certificate excluded an observed authoritative value."""


@dataclass(frozen=True)
class BackendEnvelope:
    """Backend terms kept separate from rank/nonlinear terms.

    ``kind='analytical'`` is evidence grade C. ``kind='empirical_capture'`` is
    evidence grade D and must name the disjoint calibration source used to
    choose its envelope. ``real_arithmetic_control`` is only for controlled
    tests whose target contract is explicitly real-valued matrix arithmetic.
    """

    kind: Literal[
        "missing", "analytical", "empirical_capture", "real_arithmetic_control"
    ]
    provenance: str
    down_coordinate: np.ndarray | float = 0.0
    aggregate_coordinate: np.ndarray | float = 0.0
    rmsnorm_l2: float = 0.0
    rmsnorm_coordinate: np.ndarray | float = 0.0
    unembedding_margin: np.ndarray | float = 0.0
    aggregate_contract_proved: bool = False
    residual_add_contract_proved: bool = False
    rmsnorm_contract_proved: bool = False
    unembedding_contract_proved: bool = False

    @property
    def evidence_grade(self) -> str | None:
        if self.kind in {"analytical", "real_arithmetic_control"}:
            return "rigorous_suffix_certificate"
        if self.kind == "empirical_capture":
            return "empirical_capture_backend_certificate"
        return None

    @property
    def authorizes_certificate(self) -> bool:
        if self.kind == "real_arithmetic_control":
            return bool(self.provenance.strip())
        return (
            self.kind != "missing"
            and bool(self.provenance.strip())
            and self.aggregate_contract_proved
            and self.residual_add_contract_proved
            and self.rmsnorm_contract_proved
            and self.unembedding_contract_proved
        )

    def validate(self, active: int, hidden: int, vocab: int) -> None:
        shapes = (
            ("down_coordinate", self.down_coordinate, (active, hidden)),
            ("aggregate_coordinate", self.aggregate_coordinate, (hidden,)),
            ("rmsnorm_coordinate", self.rmsnorm_coordinate, (hidden,)),
            ("unembedding_margin", self.unembedding_margin, (vocab,)),
        )
        for name, value, shape in shapes:
            array = np.broadcast_to(np.asarray(value, dtype=np.float64), shape)
            if np.any(array < 0) or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} backend envelope is invalid")
        if self.rmsnorm_l2 < 0 or not math.isfinite(self.rmsnorm_l2):
            raise ValueError("RMSNorm L2 backend envelope is invalid")
        if self.kind != "missing" and not self.provenance.strip():
            raise ValueError("backend envelope provenance must be explicit")


@dataclass(frozen=True)
class FinalDownToken:
    sequence_id: str
    token_position: int
    prompt_domain: str
    x_down: np.ndarray
    selected_experts: np.ndarray
    routing_weights: np.ndarray
    exact_down_outputs: np.ndarray | None
    exact_routed_aggregate: np.ndarray | None
    final_residual_pre_moe: np.ndarray | None
    shared_expert_gated: np.ndarray | None
    final_residual_exact: np.ndarray | None
    final_normalized_exact: np.ndarray | None
    exact_logits: np.ndarray | None
    trace_sha256: str

    @classmethod
    def from_trace(cls, trace: FinalLayerTraceRecord) -> "FinalDownToken":
        return cls(
            sequence_id=trace.sequence_id,
            token_position=trace.token_position,
            prompt_domain=trace.prompt_domain,
            x_down=trace.x_down,
            selected_experts=trace.selected_experts,
            routing_weights=trace.routing_weights,
            exact_down_outputs=trace.exact_down_outputs,
            exact_routed_aggregate=trace.exact_routed_aggregate,
            final_residual_pre_moe=trace.final_residual_pre_moe,
            shared_expert_gated=trace.shared_expert_gated,
            final_residual_exact=trace.final_residual_exact,
            final_normalized_exact=trace.final_normalized_exact,
            exact_logits=trace.exact_logits,
            # The manifest digest binds tensors.bin, metadata, index, and
            # final_logits.f32.  A tensors-only payload digest would not bind
            # the exact labels and margins used by this experiment.
            trace_sha256=trace.trace_manifest_sha256,
        )

    def validate(self, model: ModelFinalHead) -> None:
        x_down = np.asarray(self.x_down)
        if x_down.ndim != 2 or x_down.shape[0] == 0 or x_down.shape[1] == 0:
            raise ValueError("final down inputs must have shape [active,input]")
        active, _input_width = x_down.shape
        hidden = int(np.asarray(model.output_norm).size)
        experts = np.asarray(self.selected_experts)
        weights = np.asarray(self.routing_weights)
        if experts.shape != (active,) or weights.shape != (active,):
            raise ValueError(
                "selected experts/routing weights must match active-expert count"
            )
        maximum_experts = 256
        metadata = getattr(getattr(model, "gguf", None), "metadata", {})
        if isinstance(metadata, dict):
            maximum_experts = int(
                metadata.get("qwen35moe.expert_count", maximum_experts)
            )
        if len(set(map(int, experts))) != active or np.any(experts < 0) or np.any(
            experts >= maximum_experts
        ):
            raise ValueError("selected expert ids are invalid or duplicated")
        if not np.all(np.isfinite(self.x_down)) or not np.all(np.isfinite(weights)):
            raise ValueError("final-down trace arrays must be finite")
        optional_shapes = (
            ("exact_down_outputs", self.exact_down_outputs, (active, hidden)),
            ("exact_routed_aggregate", self.exact_routed_aggregate, (hidden,)),
            ("final_residual_pre_moe", self.final_residual_pre_moe, (hidden,)),
            ("shared_expert_gated", self.shared_expert_gated, (hidden,)),
            ("final_residual_exact", self.final_residual_exact, (hidden,)),
            ("final_normalized_exact", self.final_normalized_exact, (hidden,)),
            ("exact_logits", self.exact_logits, (model.unembedding.shape[0],)),
        )
        for name, value, shape in optional_shapes:
            if value is not None and (
                np.asarray(value).shape != shape
                or not np.all(np.isfinite(value))
            ):
                raise ValueError(f"{name} is missing, nonfinite, or mis-shaped")


@dataclass(frozen=True)
class ExpertRankState:
    selected_slot: int
    expert_id: int
    rank_result: RankBoundResult
    exact_real_output: np.ndarray
    effective_activation: np.ndarray
    raw_to_effective_activation_l2: float
    projection_backend_evidence_grade: str | None
    predicted_backend_bitwise_match: bool | None
    actual_backend_discrepancy: np.ndarray | None
    backend_discrepancy_contained: bool | None


@dataclass(frozen=True)
class SoundnessAudit:
    aggregate_interval_contains_exact: bool | None
    hidden_interval_contains_exact: bool | None
    normalized_l2_contains_exact: bool | None
    normalized_interval_contains_exact: bool | None
    l2_margin_containment: bool | None
    coordinate_margin_containment: bool | None
    l2_false_certificate: bool
    coordinate_false_certificate: bool
    candidate_target_match_l2: bool | None
    candidate_target_match_coordinate: bool | None
    maximum_l2_margin_excess: float | None
    maximum_coordinate_margin_excess: float | None

    @property
    def passed(self) -> bool:
        booleans = (
            self.aggregate_interval_contains_exact,
            self.hidden_interval_contains_exact,
            self.normalized_l2_contains_exact,
            self.normalized_interval_contains_exact,
            self.l2_margin_containment,
            self.coordinate_margin_containment,
        )
        return (
            not self.l2_false_certificate
            and not self.coordinate_false_certificate
            and all(value is not False for value in booleans)
        )


@dataclass(frozen=True)
class FinalDownCertificateResult:
    sequence_id: str
    token_position: int
    rank: int
    coefficient_precision: int
    basis_method: str
    codec: str
    evidence_grade: str | None
    certificate_authorized: bool
    authorization_reason: str
    expert_states: tuple[ExpertRankState, ...]
    shadow_routed_aggregate: np.ndarray
    aggregate_coordinate_radius: np.ndarray
    final_hidden_centre: np.ndarray | None
    final_hidden_coordinate_radius: np.ndarray | None
    final_hidden_l2_radius: float | None
    normalized_centre: np.ndarray | None
    normalized_l2_radius: float | None
    normalized_interval: CoordinateInterval | None
    shadow_logits: np.ndarray | None
    l2_certificate: VocabularyCertificate | None
    coordinate_certificate: VocabularyCertificate | None
    exact_target_token: int | None
    coefficient_bytes: int
    basis_bytes: int
    bound_component_l2: dict[str, float]
    soundness: SoundnessAudit


def _broadcast_backend_down(
    backend: BackendEnvelope, active: int, hidden: int
) -> np.ndarray:
    return np.broadcast_to(
        np.asarray(backend.down_coordinate, dtype=np.float64),
        (active, hidden),
    )


def _evaluate_experts(
    token: FinalDownToken,
    model: ModelFinalHead,
    basis: np.ndarray,
    *,
    codec: str,
    coefficient_precision: int,
    backend: BackendEnvelope,
    projection_backend_provider: ProjectionBackendProvider | None,
) -> tuple[ExpertRankState, ...]:
    states: list[ExpertRankState] = []
    active = int(np.asarray(token.x_down).shape[0])
    hidden = int(np.asarray(model.output_norm).size)
    backend_down = _broadcast_backend_down(backend, active, hidden)
    for slot, expert_value in enumerate(token.selected_experts):
        expert = int(expert_value)
        w0, residual = model.experts.base_and_residual(
            39, expert, "down", codec
        )
        if not np.all(np.isfinite(w0)) or not np.all(np.isfinite(residual)):
            raise AssertionError("nonfinite base/residual reconstruction")
        raw_x = np.asarray(token.x_down[slot], dtype=np.float64)
        projection_term = (
            None
            if projection_backend_provider is None
            else projection_backend_provider.resolve_down(
                model, expert, np.asarray(token.x_down[slot], dtype=np.float32)
            )
        )
        x = (
            raw_x
            if projection_term is None
            else projection_term.effective_activation
        )
        projection_backend_radius = (
            np.zeros(hidden, dtype=np.float64)
            if projection_term is None
            else projection_term.coordinate_radius
        )
        combined_backend_radius = nonnegative_sum_upper(
            backend_down[slot], projection_backend_radius
        )
        result = evaluate_rank_bound(
            w0,
            residual,
            x,
            basis,
            coefficient_precision,
            target=np.float32,
            backend_arithmetic_envelope=combined_backend_radius,
        )
        exact_real = (w0 + residual) @ x
        actual_discrepancy: np.ndarray | None = None
        contained: bool | None = None
        predicted_match: bool | None = None
        if token.exact_down_outputs is not None:
            actual_discrepancy = np.abs(
                np.asarray(token.exact_down_outputs[slot], dtype=np.float64)
                - exact_real
            )
            contained = bool(
                np.all(actual_discrepancy <= combined_backend_radius)
            )
            if projection_term is not None:
                predicted_match = bool(
                    np.array_equal(
                        np.asarray(
                            token.exact_down_outputs[slot], dtype=np.float32
                        ).view(np.uint32),
                        projection_term.predicted_backend_output.view(np.uint32),
                    )
                )
        states.append(
            ExpertRankState(
                selected_slot=slot,
                expert_id=expert,
                rank_result=result,
                exact_real_output=exact_real,
                effective_activation=x,
                raw_to_effective_activation_l2=vector_norm_upper(raw_x - x),
                projection_backend_evidence_grade=(
                    None
                    if projection_term is None
                    else projection_term.evidence_grade
                ),
                predicted_backend_bitwise_match=predicted_match,
                actual_backend_discrepancy=actual_discrepancy,
                backend_discrepancy_contained=contained,
            )
        )
    return tuple(states)


def _component_aggregate(
    states: Sequence[ExpertRankState],
    weights: np.ndarray,
    component: str,
) -> np.ndarray:
    matrix = np.stack(
        [
            np.asarray(getattr(state.rank_result, component), dtype=np.float64)
            for state in states
        ],
        axis=0,
    )
    return nonnegative_matvec_upper(matrix.T, np.abs(weights))


def _margin_containment(
    exact_logits: np.ndarray,
    shadow_logits: np.ndarray,
    certificate: VocabularyCertificate,
) -> tuple[bool, float]:
    candidate = certificate.candidate
    exact = np.asarray(exact_logits, dtype=np.float64)
    shadow = np.asarray(shadow_logits, dtype=np.float64)
    exact_margins = exact[candidate] - exact
    shadow_margins = shadow[candidate] - shadow
    actual_error = np.abs(exact_margins - shadow_margins)
    excess = actual_error - certificate.pairwise_bounds
    excess[candidate] = -np.inf
    maximum = float(np.max(excess))
    return bool(maximum <= 0.0), maximum


def _empty_audit(
    aggregate_interval_contains_exact: bool | None = None,
) -> SoundnessAudit:
    return SoundnessAudit(
        aggregate_interval_contains_exact=aggregate_interval_contains_exact,
        hidden_interval_contains_exact=None,
        normalized_l2_contains_exact=None,
        normalized_interval_contains_exact=None,
        l2_margin_containment=None,
        coordinate_margin_containment=None,
        l2_false_certificate=False,
        coordinate_false_certificate=False,
        candidate_target_match_l2=None,
        candidate_target_match_coordinate=None,
        maximum_l2_margin_excess=None,
        maximum_coordinate_margin_excess=None,
    )


def _f32_add_centre_radius(
    uncertain_centre: np.ndarray,
    uncertain_radius: np.ndarray,
    exact_addend_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bound the graph operation ``f32(uncertain + exact_addend)``."""

    centre = np.asarray(uncertain_centre, dtype=np.float64)
    radius = np.asarray(uncertain_radius, dtype=np.float64)
    addend = np.asarray(exact_addend_f32, dtype=np.float32).astype(np.float64)
    if centre.shape != radius.shape or addend.shape != centre.shape:
        raise ValueError("F32 add operands have incompatible shapes")
    centre_input_f32 = centre.astype(np.float32).astype(np.float64)
    cast_error = np.abs(centre - centre_input_f32)
    output_f32 = np.add(
        centre_input_f32.astype(np.float32),
        addend.astype(np.float32),
        dtype=np.float32,
    ).astype(np.float64)
    centre_add_error = np.abs(
        output_f32 - (centre_input_f32 + addend)
    )
    target_operand_abs = nonnegative_sum_upper(np.abs(centre), radius)
    target_rounding = nonnegative_sum_upper(
        nonnegative_product_upper(
            FLOAT32_UNIT_ROUNDOFF,
            nonnegative_sum_upper(target_operand_abs, np.abs(addend)),
        ),
        FLOAT32_HALF_MIN_SUBNORMAL,
    )
    output_radius = nonnegative_sum_upper(
        radius, cast_error, target_rounding, centre_add_error
    )
    return output_f32, output_radius


def _f32_multiply_scalar_centre_radius(
    uncertain_centre: np.ndarray,
    uncertain_radius: np.ndarray,
    exact_scalar_f32: float,
) -> tuple[np.ndarray, np.ndarray]:
    centre = np.asarray(uncertain_centre, dtype=np.float64)
    radius = np.asarray(uncertain_radius, dtype=np.float64)
    scalar32 = np.float32(exact_scalar_f32)
    scalar = float(scalar32)
    centre_input_f32 = centre.astype(np.float32).astype(np.float64)
    cast_error = np.abs(centre - centre_input_f32)
    output_f32 = np.multiply(
        centre_input_f32.astype(np.float32), scalar32, dtype=np.float32
    ).astype(np.float64)
    centre_rounding = np.abs(output_f32 - centre_input_f32 * scalar)
    input_propagation = nonnegative_product_upper(
        abs(scalar), nonnegative_sum_upper(radius, cast_error)
    )
    target_rounding = nonnegative_sum_upper(
        nonnegative_product_upper(
            FLOAT32_UNIT_ROUNDOFF,
            abs(scalar),
            nonnegative_sum_upper(np.abs(centre), radius),
        ),
        FLOAT32_HALF_MIN_SUBNORMAL,
    )
    return output_f32, nonnegative_sum_upper(
        input_propagation, target_rounding, centre_rounding
    )


def _f32_add_two_uncertain(
    left_centre: np.ndarray,
    left_radius: np.ndarray,
    right_centre: np.ndarray,
    right_radius: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(left_centre, dtype=np.float64)
    right = np.asarray(right_centre, dtype=np.float64)
    left_r = np.asarray(left_radius, dtype=np.float64)
    right_r = np.asarray(right_radius, dtype=np.float64)
    left32 = left.astype(np.float32).astype(np.float64)
    right32 = right.astype(np.float32).astype(np.float64)
    output = np.add(
        left32.astype(np.float32),
        right32.astype(np.float32),
        dtype=np.float32,
    ).astype(np.float64)
    cast_error = nonnegative_sum_upper(
        np.abs(left - left32), np.abs(right - right32)
    )
    centre_rounding = np.abs(output - (left32 + right32))
    target_rounding = nonnegative_sum_upper(
        nonnegative_product_upper(
            FLOAT32_UNIT_ROUNDOFF,
            nonnegative_sum_upper(
                np.abs(left), left_r, np.abs(right), right_r
            ),
        ),
        FLOAT32_HALF_MIN_SUBNORMAL,
    )
    return output, nonnegative_sum_upper(
        left_r,
        right_r,
        cast_error,
        target_rounding,
        centre_rounding,
    )


def _routed_graph_aggregate(
    expert_centres: np.ndarray,
    expert_radii: np.ndarray,
    routing_weights: np.ndarray,
    external_radius: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pinned graph: F32 multiply each expert, then sequential adds 0..K-1."""

    weighted: list[tuple[np.ndarray, np.ndarray]] = []
    for slot in range(expert_centres.shape[0]):
        weighted.append(
            _f32_multiply_scalar_centre_radius(
                expert_centres[slot],
                expert_radii[slot],
                float(routing_weights[slot]),
            )
        )
    centre, radius = weighted[0]
    for next_centre, next_radius in weighted[1:]:
        centre, radius = _f32_add_two_uncertain(
            centre, radius, next_centre, next_radius
        )
    return centre, nonnegative_sum_upper(radius, external_radius)


def certify_final_down_token(
    token: FinalDownToken,
    model: ModelFinalHead,
    basis: np.ndarray,
    *,
    basis_method: str,
    codec: str = "high2_centered",
    coefficient_precision: int = 16,
    competitor_k: int = 32,
    backend: BackendEnvelope | None = None,
    projection_backend_provider: ProjectionBackendProvider | None = None,
    unembedding_row_norms: np.ndarray | None = None,
    chunk_rows: int = 4096,
    fail_closed: bool = True,
    compute_vocabulary_certificates: bool = True,
) -> FinalDownCertificateResult:
    """Run both Level-3 L2-ball and coordinate-interval certificates.

    When final-state arrays or a backend contract are missing, local rank
    results are still returned but ``certificate_authorized`` is false and no
    rigorous token decision is emitted.
    """

    token.validate(model)
    p = np.asarray(basis, dtype=np.float64)
    active, input_width = np.asarray(token.x_down).shape
    hidden = int(np.asarray(model.output_norm).size)
    if p.ndim != 2 or p.shape[0] != input_width:
        raise ValueError(
            "final-down basis input width differs from captured down input"
        )
    if p.shape[1] not in RANK_SCHEDULE and p.shape[1] not in (128, 256):
        raise ValueError("basis rank is outside the experiment schedule")
    selected_backend = (
        BackendEnvelope("missing", "no backend envelope supplied")
        if backend is None
        else backend
    )
    selected_backend.validate(active, hidden, model.unembedding.shape[0])
    selected_projection_provider = projection_backend_provider
    if selected_projection_provider is None and isinstance(model, ModelFinalHead):
        selected_projection_provider = PinnedQ8AVX2BackendProvider()
    states = _evaluate_experts(
        token,
        model,
        p,
        codec=codec,
        coefficient_precision=coefficient_precision,
        backend=selected_backend,
        projection_backend_provider=selected_projection_provider,
    )
    projection_grades = {
        state.projection_backend_evidence_grade
        for state in states
        if state.projection_backend_evidence_grade is not None
    }
    if "empirical_capture_backend_certificate" in projection_grades:
        combined_evidence_grade = "empirical_capture_backend_certificate"
    else:
        combined_evidence_grade = selected_backend.evidence_grade
    weights = np.asarray(token.routing_weights, dtype=np.float64)
    centres = np.stack(
        [state.rank_result.centre for state in states], axis=0
    )
    radii = np.stack(
        [state.rank_result.radius for state in states], axis=0
    )
    aggregate_backend = np.broadcast_to(
        np.asarray(selected_backend.aggregate_coordinate, dtype=np.float64),
        (hidden,),
    )
    aggregate_centre, aggregate_radius = _routed_graph_aggregate(
        centres, radii, weights, aggregate_backend
    )
    aggregate_contained = (
        CoordinateInterval.symmetric(
            aggregate_centre, aggregate_radius
        ).contains(np.asarray(token.exact_routed_aggregate, dtype=np.float64))
        if token.exact_routed_aggregate is not None
        else None
    )

    level3_arrays = (
        token.exact_routed_aggregate is not None
        and token.final_residual_pre_moe is not None
        and token.shared_expert_gated is not None
        and token.final_residual_exact is not None
        and token.final_normalized_exact is not None
        and token.exact_logits is not None
    )
    backend_contained = all(
        state.backend_discrepancy_contained is not False for state in states
    )
    authorized = bool(
        level3_arrays
        and selected_backend.authorizes_certificate
        and backend_contained
    )
    if not level3_arrays:
        reason = (
            "missing routed aggregate/attn_residual/shared_gated/l_out/"
            "result_norm/full_logits"
        )
    elif not selected_backend.authorizes_certificate:
        if not selected_backend.aggregate_contract_proved:
            reason = "first unsupported target operation: routed F32 aggregation"
        elif not selected_backend.residual_add_contract_proved:
            reason = "first unsupported target operation: graph-order F32 residual adds"
        elif not selected_backend.rmsnorm_contract_proved:
            reason = (
                "first unsupported target operation: pinned F32 RMSNorm "
                "square/sum/mean/sqrt/scale"
            )
        elif not selected_backend.unembedding_contract_proved:
            reason = (
                "first unsupported target operation: result_norm dynamic-Q8 "
                "quantization and Q8_0 output dot"
            )
        else:
            reason = "missing analytical or explicitly empirical backend envelope"
    elif not backend_contained:
        reason = "provided down-backend envelope excludes a captured output"
    else:
        reason = "authorized by explicit backend contract"

    component_names = (
        "tail_error",
        "coefficient_error",
        "arithmetic_error",
        "backend_error",
    )
    component_l2 = {
        name: vector_norm_upper(_component_aggregate(states, weights, name))
        for name in component_names
    }
    component_l2["aggregate_backend"] = vector_norm_upper(aggregate_backend)

    if not level3_arrays:
        return FinalDownCertificateResult(
            sequence_id=token.sequence_id,
            token_position=token.token_position,
            rank=p.shape[1],
            coefficient_precision=coefficient_precision,
            basis_method=basis_method,
            codec=codec,
            evidence_grade=combined_evidence_grade,
            certificate_authorized=False,
            authorization_reason=reason,
            expert_states=states,
            shadow_routed_aggregate=aggregate_centre,
            aggregate_coordinate_radius=aggregate_radius,
            final_hidden_centre=None,
            final_hidden_coordinate_radius=None,
            final_hidden_l2_radius=None,
            normalized_centre=None,
            normalized_l2_radius=None,
            normalized_interval=None,
            shadow_logits=None,
            l2_certificate=None,
            coordinate_certificate=None,
            exact_target_token=None,
            coefficient_bytes=sum(
                state.rank_result.metadata_bytes for state in states
            ),
            basis_bytes=int(p.size * p.dtype.itemsize),
            bound_component_l2=component_l2,
            soundness=_empty_audit(aggregate_contained),
        )

    exact_hidden = np.asarray(token.final_residual_exact, dtype=np.float64)
    shared_gated = np.asarray(token.shared_expert_gated, dtype=np.float32)
    residual_pre_moe = np.asarray(
        token.final_residual_pre_moe, dtype=np.float32
    )
    # Preserve the target graph order and F32 rounding:
    # ffn_out = f32(routed + shared_gated)
    # l_out   = f32(attn_residual + ffn_out)
    ffn_centre, ffn_radius = _f32_add_centre_radius(
        aggregate_centre, aggregate_radius, shared_gated
    )
    hidden_centre, hidden_coordinate_radius = _f32_add_centre_radius(
        ffn_centre, ffn_radius, residual_pre_moe
    )
    hidden_interval = CoordinateInterval.symmetric(
        hidden_centre, hidden_coordinate_radius
    )
    hidden_l2_radius = vector_norm_upper(hidden_coordinate_radius)

    if not compute_vocabulary_certificates:
        # Evidence-grade-A path: compute the same leak-free shadow centre and
        # logits, but do not evaluate or expose any certificate statistic.
        normalized_centre = rmsnorm(
            hidden_centre, model.output_norm, model.epsilon
        )
        shadow_logits = streamed_matvec(
            model.unembedding, normalized_centre, chunk_rows=chunk_rows
        )
        exact_hidden = np.asarray(
            token.final_residual_exact, dtype=np.float64
        )
        exact_logits = np.asarray(token.exact_logits, dtype=np.float64)
        exact_target = greedy_argmax(exact_logits)
        return FinalDownCertificateResult(
            sequence_id=token.sequence_id,
            token_position=token.token_position,
            rank=p.shape[1],
            coefficient_precision=coefficient_precision,
            basis_method=basis_method,
            codec=codec,
            evidence_grade=combined_evidence_grade,
            certificate_authorized=False,
            authorization_reason=(
                "empirical shadow mode: vocabulary certificate not computed"
            ),
            expert_states=states,
            shadow_routed_aggregate=aggregate_centre,
            aggregate_coordinate_radius=aggregate_radius,
            final_hidden_centre=hidden_centre,
            final_hidden_coordinate_radius=hidden_coordinate_radius,
            final_hidden_l2_radius=hidden_l2_radius,
            normalized_centre=normalized_centre,
            normalized_l2_radius=None,
            normalized_interval=None,
            shadow_logits=shadow_logits,
            l2_certificate=None,
            coordinate_certificate=None,
            exact_target_token=exact_target,
            coefficient_bytes=sum(
                state.rank_result.metadata_bytes for state in states
            ),
            basis_bytes=int(p.size * p.dtype.itemsize),
            bound_component_l2=component_l2,
            soundness=SoundnessAudit(
                aggregate_interval_contains_exact=aggregate_contained,
                hidden_interval_contains_exact=hidden_interval.contains(
                    exact_hidden
                ),
                normalized_l2_contains_exact=None,
                normalized_interval_contains_exact=None,
                l2_margin_containment=None,
                coordinate_margin_containment=None,
                l2_false_certificate=False,
                coordinate_false_certificate=False,
                candidate_target_match_l2=None,
                candidate_target_match_coordinate=None,
                maximum_l2_margin_excess=None,
                maximum_coordinate_margin_excess=None,
            ),
        )

    nominal_normalized = rmsnorm(
        hidden_centre, model.output_norm, model.epsilon
    )
    rms_arithmetic_factor = fp_gamma(3 * hidden_centre.size + 20)
    rms_arithmetic_coordinate = nonnegative_product_upper(
        np.abs(nominal_normalized), rms_arithmetic_factor
    )
    rms_arithmetic_l2 = vector_norm_upper(rms_arithmetic_coordinate)
    rms_l2 = rmsnorm_l2_bound(
        hidden_centre,
        hidden_l2_radius,
        model.output_norm,
        model.epsilon,
        arithmetic_radius=rms_arithmetic_l2,
        backend_radius=selected_backend.rmsnorm_l2,
    )
    rms_interval = rmsnorm_coordinate_interval(
        hidden_interval,
        model.output_norm,
        model.epsilon,
        arithmetic_radius=rms_arithmetic_coordinate,
        backend_radius=selected_backend.rmsnorm_coordinate,
    )
    shadow_logits = streamed_matvec(
        model.unembedding, rms_l2.centre, chunk_rows=chunk_rows
    )
    shadow_logit_arithmetic = np.empty(
        model.unembedding.shape[0], dtype=np.float64
    )
    specialized_matvec_error = getattr(
        model.unembedding, "matvec_rounding_error", None
    )
    if specialized_matvec_error is not None:
        shadow_logit_arithmetic[:] = specialized_matvec_error(
            rms_l2.centre, chunk_rows=chunk_rows
        )
    else:
        for start in range(0, model.unembedding.shape[0], chunk_rows):
            stop = min(start + chunk_rows, model.unembedding.shape[0])
            shadow_logit_arithmetic[start:stop] = _matvec_rounding_error(
                model.unembedding.rows(start, stop), rms_l2.centre
            )
    shadow_candidate = greedy_argmax(shadow_logits)
    margin_arithmetic = nonnegative_sum_upper(
        shadow_logit_arithmetic,
        float(shadow_logit_arithmetic[shadow_candidate]),
        np.broadcast_to(
            np.asarray(
                selected_backend.unembedding_margin, dtype=np.float64
            ),
            shadow_logits.shape,
        ),
    )
    l2_certificate = certify_vocabulary_l2(
        shadow_logits,
        model.unembedding,
        rms_l2.radius,
        competitor_k=competitor_k,
        row_norms=unembedding_row_norms,
        margin_arithmetic_envelope=margin_arithmetic,
        chunk_rows=chunk_rows,
    )
    coordinate_certificate = certify_vocabulary_coordinate(
        rms_l2.centre,
        rms_interval,
        model.unembedding,
        competitor_k=competitor_k,
        shadow_logits=shadow_logits,
        row_norms=unembedding_row_norms,
        margin_arithmetic_envelope=margin_arithmetic,
        chunk_rows=chunk_rows,
    )

    exact_normalized = np.asarray(
        token.final_normalized_exact, dtype=np.float64
    )
    exact_logits = np.asarray(token.exact_logits, dtype=np.float64)
    exact_target = greedy_argmax(exact_logits)
    hidden_contained = hidden_interval.contains(exact_hidden)
    normalized_distance = vector_norm_upper(
        exact_normalized - rms_l2.centre
    )
    norm_l2_contained = normalized_distance <= rms_l2.radius
    norm_interval_contained = rms_interval.contains(exact_normalized)
    l2_contained, l2_excess = _margin_containment(
        exact_logits, shadow_logits, l2_certificate
    )
    coordinate_contained, coordinate_excess = _margin_containment(
        exact_logits, shadow_logits, coordinate_certificate
    )
    l2_match = l2_certificate.candidate == exact_target
    coordinate_match = coordinate_certificate.candidate == exact_target
    # An unauthorized result is always fail-closed: it may report the
    # mathematical slack diagnostically but cannot emit a token certificate.
    l2_false = bool(
        authorized and l2_certificate.certified and not l2_match
    )
    coordinate_false = bool(
        authorized and coordinate_certificate.certified and not coordinate_match
    )
    audit = SoundnessAudit(
        aggregate_interval_contains_exact=aggregate_contained,
        hidden_interval_contains_exact=hidden_contained,
        normalized_l2_contains_exact=norm_l2_contained,
        normalized_interval_contains_exact=norm_interval_contained,
        l2_margin_containment=l2_contained,
        coordinate_margin_containment=coordinate_contained,
        l2_false_certificate=l2_false,
        coordinate_false_certificate=coordinate_false,
        candidate_target_match_l2=l2_match,
        candidate_target_match_coordinate=coordinate_match,
        maximum_l2_margin_excess=l2_excess,
        maximum_coordinate_margin_excess=coordinate_excess,
    )
    if fail_closed and authorized and not audit.passed:
        raise SoundnessError(
            f"final-down soundness failure for {token.sequence_id}:"
            f"{token.token_position}; audit={audit}"
        )

    return FinalDownCertificateResult(
        sequence_id=token.sequence_id,
        token_position=token.token_position,
        rank=p.shape[1],
        coefficient_precision=coefficient_precision,
        basis_method=basis_method,
        codec=codec,
        evidence_grade=combined_evidence_grade,
        certificate_authorized=authorized,
        authorization_reason=reason,
        expert_states=states,
        shadow_routed_aggregate=aggregate_centre,
        aggregate_coordinate_radius=aggregate_radius,
        final_hidden_centre=hidden_centre,
        final_hidden_coordinate_radius=hidden_coordinate_radius,
        final_hidden_l2_radius=hidden_l2_radius,
        normalized_centre=rms_l2.centre,
        normalized_l2_radius=rms_l2.radius,
        normalized_interval=rms_interval,
        shadow_logits=shadow_logits,
        l2_certificate=l2_certificate,
        coordinate_certificate=coordinate_certificate,
        exact_target_token=exact_target,
        coefficient_bytes=sum(
            state.rank_result.metadata_bytes for state in states
        ),
        basis_bytes=int(p.size * p.dtype.itemsize),
        bound_component_l2=component_l2,
        soundness=audit,
    )


def rmsnorm_vjp(
    hidden: np.ndarray,
    gamma: np.ndarray,
    downstream: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Exact real-arithmetic VJP of the supported final RMSNorm formula."""

    h = np.asarray(hidden, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    b = np.asarray(downstream, dtype=np.float64)
    if h.ndim != 1 or g.shape != h.shape or b.shape != h.shape:
        raise ValueError("RMSNorm VJP vectors have incompatible shapes")
    denominator = math.sqrt(float(np.dot(h, h)) / h.size + epsilon)
    scaled = g * b
    correction = h * (
        float(np.dot(h, scaled)) / (h.size * denominator**3)
    )
    return scaled / denominator - correction


@dataclass(frozen=True)
class VJPFiniteDifferenceResult:
    analytical: float
    finite_difference: float
    absolute_error: float
    relative_error: float
    step: float


def validate_rmsnorm_margin_vjp(
    hidden: np.ndarray,
    gamma: np.ndarray,
    unembedding_difference: np.ndarray,
    direction: np.ndarray,
    epsilon: float,
    *,
    step: float = 1e-5,
) -> VJPFiniteDifferenceResult:
    h = np.asarray(hidden, dtype=np.float64)
    u = np.asarray(unembedding_difference, dtype=np.float64)
    v = np.asarray(direction, dtype=np.float64)
    analytical_vector = rmsnorm_vjp(h, gamma, u, epsilon)
    analytical = float(np.dot(analytical_vector, v))

    def margin(point: np.ndarray) -> float:
        return float(np.dot(u, rmsnorm(point, gamma, epsilon)))

    finite = (margin(h + step * v) - margin(h - step * v)) / (2 * step)
    absolute = abs(analytical - finite)
    relative = absolute / max(abs(analytical), abs(finite), 1e-30)
    return VJPFiniteDifferenceResult(
        analytical=analytical,
        finite_difference=finite,
        absolute_error=absolute,
        relative_error=relative,
        step=step,
    )


@dataclass(frozen=True)
class NominalDirectionalRecord:
    sequence_id: str
    token_position: int
    candidate_token: int
    competitor_token: int
    rank: int
    nominal_bound: float
    nominal_tail_bound: float
    coefficient_contribution: float
    arithmetic_contribution: float
    backend_contribution: float
    actual_linearized_local_error: float
    sum_absolute_expert_local_error: float
    actual_whole_suffix_margin_error: float | None
    shadow_margin: float
    would_clear_shadow_margin: bool


def nominal_final_down_vjp(
    token: FinalDownToken,
    model: ModelFinalHead,
    basis: np.ndarray,
    *,
    basis_method: str,
    codec: str,
    coefficient_precision: int,
    competitors: Sequence[int],
    competitor_count: int = 8,
    backend: BackendEnvelope | None = None,
    projection_backend_provider: ProjectionBackendProvider | None = None,
    unembedding_row_norms: np.ndarray | None = None,
    chunk_rows: int = 4096,
) -> tuple[NominalDirectionalRecord, ...]:
    """Evaluate a continuous real-arithmetic nominal VJP; grade B only.

    This is the exact derivative of the documented float64 RMSNorm plus
    dequantized-Q8 real-unembedding surrogate.  It is not a derivative of the
    discontinuous authoritative F32 RMSNorm/dynamic-Q8/Q8-dot backend.
    """

    selected_backend = (
        BackendEnvelope("missing", "nominal oracle excludes backend proof")
        if backend is None
        else backend
    )
    diagnostic = certify_final_down_token(
        token,
        model,
        basis,
        basis_method=basis_method,
        codec=codec,
        coefficient_precision=coefficient_precision,
        competitor_k=max(len(competitors), 2),
        backend=selected_backend,
        projection_backend_provider=projection_backend_provider,
        unembedding_row_norms=unembedding_row_norms,
        chunk_rows=chunk_rows,
        fail_closed=False,
        compute_vocabulary_certificates=False,
    )
    if diagnostic.shadow_logits is None or diagnostic.final_hidden_centre is None:
        raise ValueError("nominal final-suffix VJP requires enriched Level-3 arrays")
    candidate = greedy_argmax(diagnostic.shadow_logits)
    selected_competitors: Sequence[int]
    if competitors:
        selected_competitors = competitors
    else:
        ids = np.arange(diagnostic.shadow_logits.size, dtype=np.int64)
        order = np.lexsort((ids, -diagnostic.shadow_logits))
        selected_competitors = [
            int(value)
            for value in order
            if int(value) != candidate
        ][:competitor_count]
    candidate_row = model.unembedding.rows(candidate, candidate + 1)[0]
    p = np.asarray(basis, dtype=np.float64)
    hidden_nominal = (
        np.asarray(token.final_residual_exact, dtype=np.float64)
        if token.final_residual_exact is not None
        else diagnostic.final_hidden_centre
    )
    records: list[NominalDirectionalRecord] = []
    for competitor in selected_competitors:
        competitor = int(competitor)
        if competitor == candidate:
            continue
        competitor_row = model.unembedding.rows(
            competitor, competitor + 1
        )[0]
        downstream = candidate_row - competitor_row
        hidden_vjp = rmsnorm_vjp(
            hidden_nominal, model.output_norm, downstream, model.epsilon
        )
        total_tail = 0.0
        total_coefficient = 0.0
        total_arithmetic = 0.0
        total_backend = 0.0
        signed_actual_linearized = 0.0
        sum_absolute_expert_local = 0.0
        for state in diagnostic.expert_states:
            slot = state.selected_slot
            a = float(token.routing_weights[slot]) * hidden_vjp
            w0, residual = model.experts.base_and_residual(
                39, state.expert_id, "down", codec
            )
            x = state.effective_activation
            if p.shape[1]:
                qx = x - p @ (p.T @ x)
                dual = residual.T @ a
                qdual = dual - p @ (p.T @ dual)
                central = float(
                    nonnegative_product_upper(
                        vector_norm_upper(qdual), vector_norm_upper(qx)
                    )
                )
                defect = float(
                    nonnegative_product_upper(
                        vector_norm_upper(dual),
                        orthogonality_defect_upper(p),
                        vector_norm_upper(x),
                    )
                )
                tail = float(nonnegative_sum_upper(central, defect))
            else:
                tail = float(
                    nonnegative_product_upper(
                        vector_norm_upper(residual.T @ a),
                        vector_norm_upper(x),
                    )
                )
            result = state.rank_result
            total_tail += tail
            total_coefficient += float(
                np.dot(np.abs(a), result.coefficient_error)
            )
            total_arithmetic += float(
                np.dot(np.abs(a), result.arithmetic_error)
            )
            total_backend += float(np.dot(np.abs(a), result.backend_error))
            exact_output = (
                np.asarray(token.exact_down_outputs[slot], dtype=np.float64)
                if token.exact_down_outputs is not None
                else state.exact_real_output
            )
            expert_local_error = float(
                np.dot(a, exact_output - result.centre)
            )
            signed_actual_linearized += expert_local_error
            sum_absolute_expert_local += abs(expert_local_error)
        nominal = float(
            nonnegative_sum_upper(
                total_tail,
                total_coefficient,
                total_arithmetic,
                total_backend,
            )
        )
        shadow_margin = float(
            diagnostic.shadow_logits[candidate]
            - diagnostic.shadow_logits[competitor]
        )
        whole_suffix: float | None = None
        if token.exact_logits is not None:
            exact = np.asarray(token.exact_logits, dtype=np.float64)
            exact_margin = float(exact[candidate] - exact[competitor])
            whole_suffix = abs(exact_margin - shadow_margin)
        records.append(
            NominalDirectionalRecord(
                sequence_id=token.sequence_id,
                token_position=token.token_position,
                candidate_token=candidate,
                competitor_token=competitor,
                rank=p.shape[1],
                nominal_bound=nominal,
                nominal_tail_bound=total_tail,
                coefficient_contribution=total_coefficient,
                arithmetic_contribution=total_arithmetic,
                backend_contribution=total_backend,
                actual_linearized_local_error=abs(
                    signed_actual_linearized
                ),
                sum_absolute_expert_local_error=(
                    sum_absolute_expert_local
                ),
                actual_whole_suffix_margin_error=whole_suffix,
                shadow_margin=shadow_margin,
                would_clear_shadow_margin=bool(shadow_margin - nominal > 0),
            )
        )
    return tuple(records)

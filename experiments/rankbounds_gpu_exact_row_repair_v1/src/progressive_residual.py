"""R0 -> signed D4 -> signed D6 continuous row-sealing cascade.

At every cumulative stage the newly revealed signed Q8 information enters the
centre and only the unseen code tail enters the blockwise radius.  Survivor
sets are intersected with the preceding set, so they cannot grow.  These are
Grade-B1 continuous certificates until a backend row/reduction/add contract is
independently pinned and demonstrated.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .ambiguity_mask import (
    AmbiguityMask,
    assert_survivors_do_not_grow,
    build_ambiguity_mask,
    monotone_survivors,
)
from .block_norms import ResidualBound, add_nonnegative_up, residual_block_bound, signed_dot_interval
from .lowbit_down import continuous_dense_row_dots, decompose_q8_weights
from .post_residual_seal import (
    PostResidualInterval,
    PostResidualSeal,
    seal_post_residual,
)
from .rounding_cells import Float32StoreContract, same_float32_bits, seal_intervals
from .routed_aggregate import RoutedAggregate, routed_aggregate_interval


STAGE_PRECISION = {"R0": "P2", "D4": "P4", "D6": "P6", "Q8": "P8"}


@dataclass(frozen=True)
class ProgressiveStageResult:
    stage: str
    precision: str
    block_width: int
    expert_centres: np.ndarray
    residual_bound: ResidualBound
    routed: RoutedAggregate
    post_residual: PostResidualSeal
    eligible_rows: np.ndarray
    newly_sealed: np.ndarray
    ambiguity: AmbiguityMask
    containment: np.ndarray | None
    false_seals: np.ndarray | None
    evidence_grade: str = "exact_activation_local_row_certificate"

    @property
    def ambiguous_count(self) -> int:
        return self.ambiguity.ambiguous_count

    @property
    def ambiguity_fraction(self) -> float:
        return self.ambiguity.ambiguity_fraction


def _validate_source_shapes(
    codes: np.ndarray,
    scale_bits: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    residual_stream: np.ndarray,
) -> tuple[int, int, int]:
    q = np.asarray(codes)
    scales = np.asarray(scale_bits)
    x = np.asarray(activations)
    rho = np.asarray(routing_weights)
    z = np.asarray(residual_stream)
    if q.ndim != 4 or q.shape[-1] != 32:
        raise ValueError("codes must have shape [experts, rows, blocks, 32]")
    experts, rows, blocks, _ = q.shape
    width = blocks * 32
    if scales.shape != (experts, rows, blocks):
        raise ValueError("scale bits must have shape [experts, rows, blocks]")
    if x.shape != (experts, width) or rho.shape != (experts,) or z.shape != (rows,):
        raise ValueError("activation/routing/residual shapes disagree with Q8 rows")
    return experts, rows, width


def exact_continuous_hidden_reference(
    codes: np.ndarray,
    scale_bits: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    residual_stream: np.ndarray,
    *,
    selected_order: np.ndarray | None = None,
) -> np.ndarray:
    """Offline Grade-B complete Q8 hidden reference (not backend Grade C)."""

    experts, rows, _width = _validate_source_shapes(
        codes, scale_bits, activations, routing_weights, residual_stream
    )
    order = np.arange(experts) if selected_order is None else np.asarray(selected_order)
    if order.shape != (experts,) or set(order.tolist()) != set(range(experts)):
        raise ValueError("selected order must be an expert permutation")
    expert_values = np.empty((experts, rows), dtype=np.float64)
    for expert in range(experts):
        decomposition = decompose_q8_weights(codes[expert], scale_bits[expert], "P8")
        expert_values[expert] = continuous_dense_row_dots(
            decomposition.authoritative_q8, activations[expert]
        )
    rho = np.asarray(routing_weights, dtype=np.float64)
    z = np.asarray(residual_stream, dtype=np.float64)
    hidden = np.empty(rows, dtype=np.float64)
    for row in range(rows):
        terms = [float(rho[expert]) * float(expert_values[expert, row]) for expert in order]
        hidden[row] = math.fsum([float(z[row]), *terms])
    return hidden


def evaluate_progressive_stage(
    stage: str,
    codes: np.ndarray,
    scale_bits: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    residual_stream: np.ndarray,
    *,
    block_width: int,
    selected_order: np.ndarray | None = None,
    previous_ambiguous: np.ndarray | None = None,
    exact_continuous_reference: np.ndarray | None = None,
    authoritative_stored_words: np.ndarray | None = None,
    backend_contract: Float32StoreContract | None = None,
    previous_interval: tuple[np.ndarray, np.ndarray] | None = None,
) -> ProgressiveStageResult:
    """Evaluate one cumulative signed-code stage for every output row."""

    if stage not in STAGE_PRECISION:
        raise ValueError(f"stage must be one of {tuple(STAGE_PRECISION)}")
    precision = STAGE_PRECISION[stage]
    experts, rows, width = _validate_source_shapes(
        codes, scale_bits, activations, routing_weights, residual_stream
    )
    centres = np.empty((experts, rows), dtype=np.float64)
    centre_arithmetic_radius = np.empty((experts, rows), dtype=np.float64)
    tails = np.empty((experts, rows, width), dtype=np.float64)
    for expert in range(experts):
        decomposition = decompose_q8_weights(codes[expert], scale_bits[expert], precision)
        centres[expert] = continuous_dense_row_dots(
            decomposition.resident_centre, activations[expert]
        )
        flattened_centre = decomposition.resident_centre.reshape(rows, width)
        for row in range(rows):
            dot_lower, dot_upper = signed_dot_interval(
                flattened_centre[row], activations[expert]
            )
            centre_arithmetic_radius[expert, row] = max(
                float(centres[expert, row]) - dot_lower,
                dot_upper - float(centres[expert, row]),
                0.0,
            )
        tails[expert] = decomposition.residual_tail.reshape(rows, width)
    bound = residual_block_bound(
        tails,
        np.asarray(activations, dtype=np.float64),
        np.asarray(routing_weights, dtype=np.float64),
        block_width,
    )
    expert_radii = np.empty_like(bound.expert_row_radii)
    for expert in range(experts):
        for row in range(rows):
            expert_radii[expert, row] = add_nonnegative_up(
                float(bound.expert_row_radii[expert, row]),
                float(centre_arithmetic_radius[expert, row]),
            )
    routed = routed_aggregate_interval(
        centres,
        expert_radii,
        routing_weights,
        selected_order=selected_order,
    )
    post = seal_post_residual(
        routed, residual_stream, backend_contract=backend_contract
    )
    if previous_interval is not None:
        previous_lower = np.asarray(previous_interval[0], dtype=np.float64)
        previous_upper = np.asarray(previous_interval[1], dtype=np.float64)
        if previous_lower.shape != (rows,) or previous_upper.shape != (rows,):
            raise ValueError("previous interval endpoints have the wrong row count")
        nested_lower = np.maximum(post.interval.lower, previous_lower)
        nested_upper = np.minimum(post.interval.upper, previous_upper)
        if np.any(nested_lower > nested_upper):
            raise AssertionError("successive sound intervals have an empty intersection")
        nested_radius = np.maximum(
            post.interval.centre - nested_lower,
            nested_upper - post.interval.centre,
        )
        nested_radius = np.maximum(nested_radius, 0.0)
        nested_interval = PostResidualInterval(
            centre=post.interval.centre,
            radius=nested_radius,
            lower=nested_lower,
            upper=nested_upper,
            residual_stream=post.interval.residual_stream,
        )
        nested_sealing = seal_intervals(
            nested_lower,
            nested_upper,
            centre=nested_interval.centre,
            radius=nested_interval.radius,
            backend_contract=backend_contract,
        )
        post = PostResidualSeal(nested_interval, nested_sealing)
    eligible = (
        np.ones(rows, dtype=bool)
        if previous_ambiguous is None
        else np.asarray(previous_ambiguous, dtype=bool)
    )
    if eligible.shape != (rows,):
        raise ValueError("previous ambiguity mask has the wrong row count")
    current_ambiguous = ~post.sealing.sealed
    survivors = monotone_survivors(eligible, current_ambiguous)
    newly_sealed = eligible & post.sealing.sealed
    ambiguity = build_ambiguity_mask(survivors)
    assert_survivors_do_not_grow(eligible, ambiguity.ambiguous)

    containment = None
    if exact_continuous_reference is not None:
        reference = np.asarray(exact_continuous_reference, dtype=np.float64)
        if reference.shape != (rows,):
            raise ValueError("continuous reference has the wrong row count")
        containment = (post.interval.lower <= reference) & (reference <= post.interval.upper)

    false_seals = None
    if authoritative_stored_words is not None:
        authoritative = np.asarray(authoritative_stored_words, dtype=np.float32)
        if authoritative.shape != (rows,):
            raise ValueError("authoritative stored vector has the wrong row count")
        false_seals = newly_sealed & ~same_float32_bits(
            post.sealing.predicted_words, authoritative
        )

    return ProgressiveStageResult(
        stage=stage,
        precision=precision,
        block_width=block_width,
        expert_centres=centres,
        residual_bound=bound,
        routed=routed,
        post_residual=post,
        eligible_rows=eligible.copy(),
        newly_sealed=newly_sealed,
        ambiguity=ambiguity,
        containment=containment,
        false_seals=false_seals,
    )


def run_progressive_cascade(
    codes: np.ndarray,
    scale_bits: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    residual_stream: np.ndarray,
    *,
    block_width: int,
    selected_order: np.ndarray | None = None,
    exact_continuous_reference: np.ndarray | None = None,
    authoritative_stored_words: np.ndarray | None = None,
    backend_contract: Float32StoreContract | None = None,
) -> tuple[ProgressiveStageResult, ProgressiveStageResult, ProgressiveStageResult]:
    """Run R0, D4, and D6 while enforcing survivor monotonicity."""

    results: list[ProgressiveStageResult] = []
    previous: np.ndarray | None = None
    previous_interval: tuple[np.ndarray, np.ndarray] | None = None
    for stage in ("R0", "D4", "D6"):
        result = evaluate_progressive_stage(
            stage,
            codes,
            scale_bits,
            activations,
            routing_weights,
            residual_stream,
            block_width=block_width,
            selected_order=selected_order,
            previous_ambiguous=previous,
            exact_continuous_reference=exact_continuous_reference,
            authoritative_stored_words=authoritative_stored_words,
            backend_contract=backend_contract,
            previous_interval=previous_interval,
        )
        if previous is not None:
            assert_survivors_do_not_grow(previous, result.ambiguity.ambiguous)
        previous = result.ambiguity.ambiguous
        previous_interval = (
            result.post_residual.interval.lower,
            result.post_residual.interval.upper,
        )
        results.append(result)
    return results[0], results[1], results[2]


__all__ = [
    "ProgressiveStageResult",
    "STAGE_PRECISION",
    "evaluate_progressive_stage",
    "exact_continuous_hidden_reference",
    "run_progressive_cascade",
]

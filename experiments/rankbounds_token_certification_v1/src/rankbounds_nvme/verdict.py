"""Conservative evidence grading and primary-verdict rules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class EvidenceGrade(StrEnum):
    MATHEMATICAL_REFERENCE = "mathematical_reference"
    GENUINE_ACTIVATION_NVME_SCREENING = "genuine_activation_nvme_screening"
    EMPIRICAL_CAPTURE_BACKEND = "empirical_capture_backend"
    PRODUCTION_BACKEND_VALIDATED = "production_backend_validated"


class PrimaryVerdict(StrEnum):
    PROMISING = "PROMISING"
    MARGINAL = "MARGINAL"
    ECONOMICALLY_INEFFECTIVE = "ECONOMICALLY INEFFECTIVE"
    SCIENTIFICALLY_BLOCKED = "SCIENTIFICALLY BLOCKED"


@dataclass(frozen=True, slots=True)
class VerdictInputs:
    genuine_committed_tokens: int
    test_sequences: int
    all_layers_captured: bool
    all_selected_experts_captured: bool
    instrumentation_equivalence_passed: bool
    semantic_validation_passed: bool
    soundness_failures: int
    best_test_byte_reduction_fraction: float | None
    best_test_ci95_low: float | None
    improvement_highly_concentrated: bool
    optimistic_residency_required: bool


def choose_primary_verdict(inputs: VerdictInputs) -> PrimaryVerdict:
    """Apply the report definitions without promoting weight-only evidence."""

    if (
        inputs.genuine_committed_tokens <= 0
        or inputs.test_sequences <= 0
        or not inputs.all_layers_captured
        or not inputs.all_selected_experts_captured
        or not inputs.instrumentation_equivalence_passed
        or not inputs.semantic_validation_passed
        or inputs.soundness_failures > 0
    ):
        return PrimaryVerdict.SCIENTIFICALLY_BLOCKED
    reduction = inputs.best_test_byte_reduction_fraction
    if reduction is None or reduction <= 0:
        return PrimaryVerdict.ECONOMICALLY_INEFFECTIVE
    lower = inputs.best_test_ci95_low
    uncertain = lower is None or lower <= 0
    if (
        uncertain
        or inputs.improvement_highly_concentrated
        or inputs.optimistic_residency_required
        or reduction < 0.20
    ):
        return PrimaryVerdict.MARGINAL
    return PrimaryVerdict.PROMISING


def should_extend_to_64_tokens(
    *,
    soundness_failures: int,
    paging_tolerable: bool,
    material_byte_reduction_observed: bool,
    driven_by_one_or_two_sequences: bool,
) -> bool:
    return (
        soundness_failures == 0
        and paging_tolerable
        and material_byte_reduction_observed
        and not driven_by_one_or_two_sequences
    )


def should_extend_to_256_tokens(
    *,
    soundness_failures: int,
    paging_tolerable: bool,
    material_byte_reduction_observed: bool,
    driven_by_one_or_two_sequences: bool,
) -> bool:
    return should_extend_to_64_tokens(
        soundness_failures=soundness_failures,
        paging_tolerable=paging_tolerable,
        material_byte_reduction_observed=material_byte_reduction_observed,
        driven_by_one_or_two_sequences=driven_by_one_or_two_sequences,
    )


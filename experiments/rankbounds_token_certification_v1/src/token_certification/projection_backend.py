"""Per-token final-down backend terms for the pinned dynamic-Q8 CPU path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from backend_contract import (
    FIRST_UNAUTHENTICATED_ASSUMPTION,
    evaluate_q8_0_rows_avx2,
    reconstruct_dynamic_q8_0_x86,
)

from .model_io import ModelFinalHead


@dataclass(frozen=True)
class ProjectionBackendTerm:
    effective_activation: np.ndarray
    coordinate_radius: np.ndarray
    predicted_backend_output: np.ndarray
    source_to_q8_error: np.ndarray
    q8_reproduction_error: np.ndarray
    evidence_grade: str
    provenance: str


class ProjectionBackendProvider(Protocol):
    evidence_grade: str
    provenance: str

    def resolve_down(
        self,
        model: ModelFinalHead,
        expert_id: int,
        raw_activation: np.ndarray,
    ) -> ProjectionBackendTerm: ...


@dataclass(frozen=True)
class PinnedQ8AVX2BackendProvider:
    """Data-dependent analytical terms plus capture-validated runtime scope.

    The mathematical row bound is analytical under the source contract, but
    the current trace does not authenticate MXCSR/kernel dispatch.  Therefore
    the default evidence label remains grade D.  ``runtime_authenticated`` may
    only be set by a future capture that closes that exact assumption.
    """

    row_chunk_size: int = 128
    runtime_authenticated: bool = False

    @property
    def evidence_grade(self) -> str:
        return (
            "rigorous_suffix_certificate"
            if self.runtime_authenticated
            else "empirical_capture_backend_certificate"
        )

    @property
    def provenance(self) -> str:
        if self.runtime_authenticated:
            return "pinned_q8_avx2_source_contract_and_authenticated_runtime"
        return (
            "pinned_q8_avx2_source_contract; runtime caveat: "
            + FIRST_UNAUTHENTICATED_ASSUMPTION
        )

    def resolve_down(
        self,
        model: ModelFinalHead,
        expert_id: int,
        raw_activation: np.ndarray,
    ) -> ProjectionBackendTerm:
        raw = np.asarray(raw_activation, dtype=np.float32)
        reconstructed = reconstruct_dynamic_q8_0_x86(raw)
        routed = model.experts.routed_tensor(39, "down")
        radii: list[np.ndarray] = []
        outputs: list[np.ndarray] = []
        with model.experts.expert(routed, int(expert_id)) as view:
            for start in range(0, view.output_size, self.row_chunk_size):
                stop = min(start + self.row_chunk_size, view.output_size)
                evaluation = evaluate_q8_0_rows_avx2(
                    np.asarray(view.scale_bits[start:stop]),
                    np.asarray(view.codes[start:stop]),
                    raw,
                    quantized_activation=reconstructed.quantized,
                )
                radii.append(
                    np.asarray(
                        evaluation.shared_q8_backend_bound, dtype=np.float64
                    )
                )
                outputs.append(
                    np.asarray(evaluation.output, dtype=np.float32)
                )
        return ProjectionBackendTerm(
            effective_activation=reconstructed.values_float64,
            coordinate_radius=np.concatenate(radii),
            predicted_backend_output=np.concatenate(outputs),
            source_to_q8_error=reconstructed.source_to_q8_error,
            q8_reproduction_error=reconstructed.reproduction_error_bound,
            evidence_grade=self.evidence_grade,
            provenance=self.provenance,
        )


__all__ = [
    "PinnedQ8AVX2BackendProvider",
    "ProjectionBackendProvider",
    "ProjectionBackendTerm",
]

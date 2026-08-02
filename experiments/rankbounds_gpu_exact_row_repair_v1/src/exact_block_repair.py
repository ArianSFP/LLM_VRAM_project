"""Progressive exact activation-block refinement for one ambiguous row.

Fetched blocks contribute signed interval-enclosed dots to the centre; only
unfetched blocks remain in the unsigned Cauchy radius.  The oracle policy is
explicitly diagnostic and must not select a deployed schedule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .block_norms import (
    BoundError,
    block_l2_norms_upper,
    scale_interval,
    signed_dot_interval,
    sum_nonnegative_up,
    validate_block_width,
)
from .rounding_cells import Float32StoreContract, unique_rounding_cell


@dataclass(frozen=True)
class ExactBlockCandidate:
    expert: int
    block: int
    start: int
    stop: int
    bound_upper: float
    bytes: int
    signed_lower: float
    signed_upper: float
    diagnostic_signed_midpoint: float


@dataclass(frozen=True)
class ExactBlockStep:
    fetched_blocks: int
    fetched_bytes: int
    expert: int | None
    block: int | None
    centre: float
    radius: float
    lower: float
    upper: float
    sealed: bool
    stored_word: np.float32 | None


@dataclass(frozen=True)
class ExactBlockRefinement:
    policy: str
    block_width: int
    candidates: tuple[ExactBlockCandidate, ...]
    steps: tuple[ExactBlockStep, ...]
    stopped_after_seal: bool
    evidence_grade: str = "exact_activation_local_row_certificate"


def exact_block_candidates(
    residual_row_by_expert: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    block_width: int,
    *,
    bytes_per_block: int = 32,
) -> tuple[ExactBlockCandidate, ...]:
    residual = np.asarray(residual_row_by_expert, dtype=np.float64)
    x = np.asarray(activations, dtype=np.float64)
    rho = np.asarray(routing_weights, dtype=np.float64)
    if residual.ndim != 2 or x.shape != residual.shape or rho.shape != (residual.shape[0],):
        raise BoundError("residual/activation must be [E,K] and routing [E]")
    if np.any(~np.isfinite(residual)) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(rho)):
        raise BoundError("exact block inputs must be finite")
    if bytes_per_block <= 0:
        raise BoundError("bytes per block must be positive")
    experts, dimension = residual.shape
    width = validate_block_width(block_width, dimension)
    row_norms = block_l2_norms_upper(residual, width)
    x_norms = block_l2_norms_upper(x, width)
    candidates: list[ExactBlockCandidate] = []
    for expert in range(experts):
        for block, start in enumerate(range(0, dimension, width)):
            stop = start + width
            bound = float(row_norms[expert, block] * x_norms[expert, block])
            bound = float(np.nextafter(bound, np.inf)) if bound != 0.0 else 0.0
            bound *= abs(float(rho[expert]))
            bound = float(np.nextafter(bound, np.inf)) if bound != 0.0 else 0.0
            dot_lo, dot_hi = signed_dot_interval(
                residual[expert, start:stop], x[expert, start:stop]
            )
            signed_lo, signed_hi = scale_interval(dot_lo, dot_hi, float(rho[expert]))
            candidates.append(
                ExactBlockCandidate(
                    expert=expert,
                    block=block,
                    start=start,
                    stop=stop,
                    bound_upper=bound,
                    bytes=bytes_per_block,
                    signed_lower=signed_lo,
                    signed_upper=signed_hi,
                    diagnostic_signed_midpoint=signed_lo + 0.5 * (signed_hi - signed_lo),
                )
            )
    return tuple(candidates)


def order_exact_blocks(
    candidates: tuple[ExactBlockCandidate, ...], policy: str
) -> tuple[ExactBlockCandidate, ...]:
    if policy == "largest_bound_contribution":
        key = lambda item: (-item.bound_upper, item.expert, item.block)
    elif policy == "expert_major_contiguous":
        key = lambda item: (item.expert, item.block)
    elif policy == "block_major_contiguous":
        key = lambda item: (item.block, item.expert)
    elif policy == "byte_normalized_greedy":
        key = lambda item: (-item.bound_upper / item.bytes, item.expert, item.block)
    elif policy == "oracle_signed_diagnostic":
        key = lambda item: (-abs(item.diagnostic_signed_midpoint), item.expert, item.block)
    else:
        raise ValueError("unknown exact-block refinement policy")
    return tuple(sorted(candidates, key=key))


def refine_exact_blocks(
    base_centre: float,
    residual_row_by_expert: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    block_width: int,
    *,
    base_radius: float = 0.0,
    policy: str = "largest_bound_contribution",
    bytes_per_block: int = 32,
    backend_contract: Float32StoreContract | None = None,
) -> ExactBlockRefinement:
    """Fetch/refine blocks until sealing or complete exact-block coverage.

    ``base_radius`` must enclose every uncertainty already present in
    ``base_centre`` (for example low-bit dot and routed/add arithmetic).  The
    default zero is valid only when the supplied base centre is exact under the
    declared continuous contract.
    """

    if not np.isfinite(base_centre):
        raise BoundError("base centre must be finite")
    if not np.isfinite(base_radius) or base_radius < 0.0:
        raise BoundError("base radius must be finite and nonnegative")
    raw_candidates = exact_block_candidates(
        residual_row_by_expert,
        activations,
        routing_weights,
        block_width,
        bytes_per_block=bytes_per_block,
    )
    candidates = order_exact_blocks(raw_candidates, policy)
    remaining = list(candidates)
    known_lower = float(base_centre) - float(base_radius)
    known_upper = float(base_centre) + float(base_radius)
    if base_radius != 0.0:
        known_lower = float(np.nextafter(known_lower, -np.inf))
        known_upper = float(np.nextafter(known_upper, np.inf))
    fetched_bytes = 0
    steps: list[ExactBlockStep] = []

    def append_step(candidate: ExactBlockCandidate | None) -> bool:
        radius = sum_nonnegative_up(item.bound_upper for item in remaining)
        lower = known_lower - radius
        upper = known_upper + radius
        if radius != 0.0:
            lower = float(np.nextafter(lower, -np.inf))
            upper = float(np.nextafter(upper, np.inf))
        centre = lower + 0.5 * (upper - lower)
        word = unique_rounding_cell(lower, upper, backend_contract=backend_contract)
        steps.append(
            ExactBlockStep(
                fetched_blocks=len(candidates) - len(remaining),
                fetched_bytes=fetched_bytes,
                expert=None if candidate is None else candidate.expert,
                block=None if candidate is None else candidate.block,
                centre=centre,
                radius=max(centre - lower, upper - centre),
                lower=lower,
                upper=upper,
                sealed=word is not None,
                stored_word=word,
            )
        )
        return word is not None

    if append_step(None):
        return ExactBlockRefinement(policy, block_width, candidates, tuple(steps), True)
    for candidate in candidates:
        remaining.remove(candidate)
        fetched_bytes += candidate.bytes
        if candidate.signed_lower != 0.0:
            known_lower = float(np.nextafter(known_lower + candidate.signed_lower, -np.inf))
        if candidate.signed_upper != 0.0:
            known_upper = float(np.nextafter(known_upper + candidate.signed_upper, np.inf))
        if append_step(candidate):
            return ExactBlockRefinement(policy, block_width, candidates, tuple(steps), True)
    return ExactBlockRefinement(policy, block_width, candidates, tuple(steps), False)


__all__ = [
    "ExactBlockCandidate",
    "ExactBlockRefinement",
    "ExactBlockStep",
    "exact_block_candidates",
    "order_exact_blocks",
    "refine_exact_blocks",
]

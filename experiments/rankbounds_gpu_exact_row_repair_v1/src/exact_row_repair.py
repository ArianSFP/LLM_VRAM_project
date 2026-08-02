"""Complete authoritative-Q8 row reconstruction for unresolved coordinates.

The repair path reconstructs the original Q8 row and evaluates that row
directly.  It never assumes ``low_bit_dot + residual_dot`` is backend-equal to
the original row kernel.  The implemented evaluator is an offline continuous
Grade-B oracle.  ``backend_bit_exact`` is deliberately false until a pinned
GPU/backend row kernel, routing reduction, and residual-add order pass Gate A.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .q8_row_reconstruction import q8_row_dot_continuous
from .rounding_cells import Float32StoreContract, round_float32


@dataclass(frozen=True)
class ContinuousRowRepair:
    rows: np.ndarray
    continuous_values: np.ndarray
    stored_words: np.ndarray
    selected_order: tuple[int, ...]
    complete_q8_rows_reconstructed: int
    backend_bit_exact: bool = False
    evidence_grade: str = "continuous_mathematical_row_oracle"


def _validate_repair_inputs(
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
        raise ValueError("codes must have shape [E,O,B,32]")
    experts, rows, blocks, _ = q.shape
    if scales.shape != (experts, rows, blocks):
        raise ValueError("scale bits must have shape [E,O,B]")
    if x.shape != (experts, blocks * 32):
        raise ValueError("activations must have shape [E,B*32]")
    if rho.shape != (experts,) or z.shape != (rows,):
        raise ValueError("routing/residual stream shapes disagree")
    return experts, rows, blocks * 32


def repair_q8_rows_continuous(
    codes: np.ndarray,
    scale_bits: np.ndarray,
    activations: np.ndarray,
    routing_weights: np.ndarray,
    residual_stream: np.ndarray,
    rows: np.ndarray,
    *,
    selected_order: np.ndarray | None = None,
    backend_contract: Float32StoreContract | None = None,
) -> ContinuousRowRepair:
    """Recompute all selected-expert Q8 rows for exactly ``rows``."""

    experts, output_rows, _width = _validate_repair_inputs(
        codes, scale_bits, activations, routing_weights, residual_stream
    )
    requested = np.asarray(rows)
    if requested.dtype.kind not in "iu" or requested.ndim != 1:
        raise ValueError("repair rows must be a one-dimensional integer array")
    requested = requested.astype(np.int64)
    if np.any(requested < 0) or np.any(requested >= output_rows):
        raise ValueError("repair row is out of range")
    if np.unique(requested).size != requested.size:
        raise ValueError("repair rows must not contain duplicates")
    order = np.arange(experts, dtype=np.int64) if selected_order is None else np.asarray(selected_order)
    if order.shape != (experts,) or set(order.tolist()) != set(range(experts)):
        raise ValueError("selected order must be an expert permutation")
    q = np.asarray(codes)
    scales = np.asarray(scale_bits)
    x = np.asarray(activations, dtype=np.float64)
    rho = np.asarray(routing_weights, dtype=np.float64)
    z = np.asarray(residual_stream, dtype=np.float64)
    continuous = np.empty(requested.size, dtype=np.float64)
    stored = np.empty(requested.size, dtype=np.float32)
    for output_index, row in enumerate(requested):
        expert_dots = [
            q8_row_dot_continuous(q[expert, row], scales[expert, row], x[expert])
            for expert in order
        ]
        routed_terms = [
            float(rho[expert]) * expert_dots[position]
            for position, expert in enumerate(order)
        ]
        value = float(math.fsum([float(z[row]), *routed_terms]))
        continuous[output_index] = value
        stored[output_index] = round_float32(value, backend_contract)
    return ContinuousRowRepair(
        rows=requested,
        continuous_values=continuous,
        stored_words=stored,
        selected_order=tuple(int(item) for item in order),
        complete_q8_rows_reconstructed=requested.size * experts,
    )


def ordered_q8_row_float32_diagnostic(
    row_codes: np.ndarray,
    row_scale_bits: np.ndarray,
    activation: np.ndarray,
) -> np.float32:
    """Serial float32 diagnostic, explicitly not an inferred backend kernel."""

    codes = np.asarray(row_codes, dtype=np.int8)
    scales_bits = np.asarray(row_scale_bits, dtype="<u2")
    if codes.ndim != 2 or codes.shape[-1] != 32 or scales_bits.shape != codes.shape[:-1]:
        raise ValueError("one Q8 row requires codes [B,32] and scales [B]")
    scales = scales_bits.view("<f2").astype(np.float32)
    x = np.asarray(activation, dtype=np.float32).reshape(-1)
    if x.size != codes.size:
        raise ValueError("activation width disagrees with row")
    acc = np.float32(0.0)
    flat_codes = codes.reshape(-1)
    expanded_scales = np.repeat(scales, 32)
    with np.errstate(over="ignore", invalid="ignore"):
        for code, scale, value in zip(flat_codes, expanded_scales, x):
            weight = np.multiply(np.float32(code), scale, dtype=np.float32)
            product = np.multiply(weight, value, dtype=np.float32)
            acc = np.add(acc, product, dtype=np.float32)
    return acc


__all__ = [
    "ContinuousRowRepair",
    "ordered_q8_row_float32_diagnostic",
    "repair_q8_rows_continuous",
]

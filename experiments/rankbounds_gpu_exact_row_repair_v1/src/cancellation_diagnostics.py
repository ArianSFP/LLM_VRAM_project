"""Post-hoc residual-cancellation decomposition.

Every function in this module is Grade-B oracle diagnostics.  Exact signed
block values are never returned as deployment radii and must not authorize a
seal unless the corresponding signed band or block was actually fetched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CancellationResult:
    block_width: int
    b0: np.ndarray
    b1: np.ndarray
    b2: np.ndarray
    b3: np.ndarray
    g_within_block: np.ndarray
    g_cross_block: np.ndarray
    g_cross_expert: np.ndarray
    g_total: np.ndarray
    signed_block_contributions: np.ndarray


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Return NaN for undefined ratios; unavailable is never numeric zero."""

    result = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=result, where=denominator != 0)
    return result


def cancellation_decomposition(
    residual: np.ndarray,
    activation: np.ndarray,
    routing_weights: np.ndarray,
    block_width: int,
) -> CancellationResult:
    """Compute B0/B1/B2/B3 for all output rows.

    Shapes are residual ``[experts, rows, 512]``, activation
    ``[experts, 512]``, and routing weights ``[experts]``.
    """

    r = np.asarray(residual, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    rho = np.asarray(routing_weights, dtype=np.float64)
    if r.ndim != 3 or r.shape[2] != 512:
        raise ValueError("residual must have shape [experts,rows,512]")
    if x.shape != (r.shape[0], 512) or rho.shape != (r.shape[0],):
        raise ValueError("activation or routing geometry differs")
    if block_width <= 0 or 512 % block_width:
        raise ValueError("block_width must be a positive divisor of 512")
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(rho)):
        raise ValueError("cancellation diagnostics require finite inputs")

    experts, rows, _ = r.shape
    blocks = 512 // block_width
    rb = r.reshape(experts, rows, blocks, block_width)
    xb = x.reshape(experts, blocks, block_width)

    # Oracle exact signed block scalar, delta[e,row,b].
    delta = rho[:, None, None] * np.einsum("erbk,ebk->erb", rb, xb, dtype=np.float64)
    row_norm = np.linalg.norm(rb, axis=3)
    activation_norm = np.linalg.norm(xb, axis=2)
    b0 = np.sum(np.abs(rho)[:, None, None] * row_norm * activation_norm[:, None, :], axis=(0, 2), dtype=np.float64)
    b1 = np.sum(np.abs(delta), axis=(0, 2), dtype=np.float64)
    per_expert = np.sum(delta, axis=2, dtype=np.float64)
    b2 = np.sum(np.abs(per_expert), axis=0, dtype=np.float64)
    b3 = np.abs(np.sum(per_expert, axis=0, dtype=np.float64))

    return CancellationResult(
        block_width=block_width,
        b0=b0,
        b1=b1,
        b2=b2,
        b3=b3,
        g_within_block=_ratio(b0, b1),
        g_cross_block=_ratio(b1, b2),
        g_cross_expert=_ratio(b2, b3),
        g_total=_ratio(b0, b3),
        signed_block_contributions=delta,
    )


def recovered_fraction(original_b0: np.ndarray, remaining_radius: np.ndarray) -> np.ndarray:
    """Diagnostic fraction of a deployable radius removed by loaded signs."""

    initial = np.asarray(original_b0, dtype=np.float64)
    remaining = np.asarray(remaining_radius, dtype=np.float64)
    if initial.shape != remaining.shape or np.any(initial < 0) or np.any(remaining < 0):
        raise ValueError("radii must share shape and be nonnegative")
    result = np.full(initial.shape, np.nan, dtype=np.float64)
    np.divide(initial - remaining, initial, out=result, where=initial != 0)
    return result


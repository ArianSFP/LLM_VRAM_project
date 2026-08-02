"""Routed expert aggregation with directed continuous enclosures.

The aggregate preserves the declared selected-expert order for its diagnostic
centre.  Its interval encloses the order-independent continuous mathematical
sum.  It is not a Grade-C assertion about an unpinned backend reduction tree.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .block_norms import BoundError


def _down(value: float) -> float:
    return value if value == -math.inf else float(np.nextafter(np.float64(value), -np.inf))


def _up(value: float) -> float:
    return value if value == math.inf else float(np.nextafter(np.float64(value), np.inf))


@dataclass(frozen=True)
class RoutedAggregate:
    centre: np.ndarray
    radius: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    selected_order: tuple[int, ...]
    evidence_grade: str = "exact_activation_local_row_certificate"
    backend_reduction_tree_pinned: bool = False


def _validate_order(order: np.ndarray | None, experts: int) -> np.ndarray:
    if order is None:
        return np.arange(experts, dtype=np.int64)
    result = np.asarray(order)
    if result.dtype.kind not in "iu" or result.shape != (experts,):
        raise BoundError("selected order must be an integer permutation of experts")
    result = result.astype(np.int64)
    if set(result.tolist()) != set(range(experts)):
        raise BoundError("selected order must be a complete expert permutation")
    return result


def routed_aggregate_interval(
    expert_centres: np.ndarray,
    expert_radii: np.ndarray,
    routing_weights: np.ndarray,
    *,
    selected_order: np.ndarray | None = None,
    arithmetic_epsilon: np.ndarray | float = 0.0,
) -> RoutedAggregate:
    """Aggregate expert intervals in authenticated selected-expert order."""

    centres = np.asarray(expert_centres, dtype=np.float64)
    radii = np.asarray(expert_radii, dtype=np.float64)
    weights = np.asarray(routing_weights, dtype=np.float64)
    if centres.ndim != 2 or radii.shape != centres.shape:
        raise BoundError("expert centres/radii must both have shape [E,O]")
    experts, rows = centres.shape
    if weights.shape != (experts,):
        raise BoundError("routing weights must have shape [E]")
    if (
        np.any(~np.isfinite(centres))
        or np.any(~np.isfinite(radii))
        or np.any(radii < 0.0)
        or np.any(~np.isfinite(weights))
    ):
        raise BoundError("aggregate inputs must be finite with nonnegative radii")
    epsilon = np.broadcast_to(np.asarray(arithmetic_epsilon, dtype=np.float64), (rows,))
    if np.any(np.isnan(epsilon)) or np.any(epsilon < 0.0):
        raise BoundError("arithmetic epsilon must be nonnegative and not NaN")
    order = _validate_order(selected_order, experts)
    centre = np.zeros(rows, dtype=np.float64)
    lower = np.zeros(rows, dtype=np.float64)
    upper = np.zeros(rows, dtype=np.float64)
    for row in range(rows):
        centre_acc = 0.0
        lower_acc = 0.0
        upper_acc = 0.0
        for expert in order:
            c = float(centres[expert, row])
            r = float(radii[expert, row])
            w = float(weights[expert])
            # Diagnostic centre follows the declared serial order.
            centre_acc = float(centre_acc + float(w * c))
            source_lo = c - r
            source_hi = c + r
            if r != 0.0:
                source_lo = _down(source_lo)
                source_hi = _up(source_hi)
            product_a = w * source_lo
            product_b = w * source_hi
            contribution_lo = _down(min(product_a, product_b)) if w != 0.0 else 0.0
            contribution_hi = _up(max(product_a, product_b)) if w != 0.0 else 0.0
            if contribution_lo != 0.0:
                lower_acc = _down(lower_acc + contribution_lo)
            if contribution_hi != 0.0:
                upper_acc = _up(upper_acc + contribution_hi)
        if epsilon[row] != 0.0:
            lower_acc = _down(lower_acc - float(epsilon[row]))
            upper_acc = _up(upper_acc + float(epsilon[row]))
        centre[row] = centre_acc
        lower[row] = lower_acc
        upper[row] = upper_acc
    radius = np.maximum(centre - lower, upper - centre)
    radius = np.where(radius == 0.0, 0.0, np.nextafter(radius, np.inf))
    return RoutedAggregate(
        centre=centre,
        radius=radius,
        lower=lower,
        upper=upper,
        selected_order=tuple(int(item) for item in order),
    )


def ordered_float32_routed_sum_diagnostic(
    expert_outputs: np.ndarray,
    routing_weights: np.ndarray,
    selected_order: np.ndarray | None = None,
) -> np.ndarray:
    """Operation-order diagnostic only; not a backend-equivalence claim."""

    outputs = np.asarray(expert_outputs, dtype=np.float32)
    weights = np.asarray(routing_weights, dtype=np.float32)
    if outputs.ndim != 2 or weights.shape != (outputs.shape[0],):
        raise BoundError("outputs [E,O] and weights [E] required")
    order = _validate_order(selected_order, outputs.shape[0])
    result = np.zeros(outputs.shape[1], dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for expert in order:
            product = np.multiply(weights[expert], outputs[expert], dtype=np.float32)
            result = np.add(result, product, dtype=np.float32)
    return result


__all__ = [
    "RoutedAggregate",
    "ordered_float32_routed_sum_diagnostic",
    "routed_aggregate_interval",
]

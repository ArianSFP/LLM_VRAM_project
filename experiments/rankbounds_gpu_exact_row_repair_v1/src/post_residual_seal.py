"""Location-H authoritative-residual addition and exact cell sealing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .block_norms import BoundError
from .rounding_cells import Float32StoreContract, IntervalSealResult, seal_intervals
from .routed_aggregate import RoutedAggregate


@dataclass(frozen=True)
class PostResidualInterval:
    centre: np.ndarray
    radius: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    residual_stream: np.ndarray
    evidence_grade: str = "exact_activation_local_row_certificate"


@dataclass(frozen=True)
class PostResidualSeal:
    interval: PostResidualInterval
    sealing: IntervalSealResult


def add_authoritative_residual_stream(
    aggregate: RoutedAggregate,
    residual_stream: np.ndarray,
    *,
    residual_radius: np.ndarray | float = 0.0,
) -> PostResidualInterval:
    """Add exact ``z`` (or an explicitly bounded ``z``) with outward endpoints."""

    z = np.asarray(residual_stream, dtype=np.float64)
    if z.shape != aggregate.centre.shape or np.any(~np.isfinite(z)):
        raise BoundError("residual stream must be one finite value per aggregate row")
    zr = np.broadcast_to(np.asarray(residual_radius, dtype=np.float64), z.shape)
    if np.any(np.isnan(zr)) or np.any(zr < 0.0):
        raise BoundError("residual radius must be nonnegative and not NaN")
    centre = aggregate.centre + z
    lower = aggregate.lower + (z - zr)
    upper = aggregate.upper + (z + zr)
    lower = np.nextafter(lower, -np.inf)
    upper = np.nextafter(upper, np.inf)
    radius = np.maximum(centre - lower, upper - centre)
    radius = np.nextafter(radius, np.inf)
    return PostResidualInterval(centre, radius, lower, upper, z)


def seal_post_residual(
    aggregate: RoutedAggregate,
    residual_stream: np.ndarray,
    *,
    residual_radius: np.ndarray | float = 0.0,
    backend_contract: Float32StoreContract | None = None,
) -> PostResidualSeal:
    interval = add_authoritative_residual_stream(
        aggregate, residual_stream, residual_radius=residual_radius
    )
    sealing = seal_intervals(
        interval.lower,
        interval.upper,
        centre=interval.centre,
        radius=interval.radius,
        backend_contract=backend_contract,
    )
    return PostResidualSeal(interval, sealing)


__all__ = [
    "PostResidualInterval",
    "PostResidualSeal",
    "add_authoritative_residual_stream",
    "seal_post_residual",
]

"""Progressive signed direct-D refinement with a certified remaining tail."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def deterministic_coordinate_order(
    residual: np.ndarray,
    *,
    expected_abs_product: np.ndarray | None = None,
) -> np.ndarray:
    r = np.asarray(residual, dtype=np.float64)
    if r.ndim != 1 or not np.all(np.isfinite(r)):
        raise ValueError("residual must be a finite vector")
    priority = np.abs(r)
    if expected_abs_product is not None:
        expected = np.asarray(expected_abs_product, dtype=np.float64)
        if expected.shape != r.shape or np.any(expected < 0.0):
            raise ValueError("expected_abs_product is invalid")
        priority = expected
    # lexsort's last key is primary; coordinate ID is deterministic tie-break.
    return np.lexsort((np.arange(r.size), -priority)).astype(np.int64)


def tail_bound(
    residual: np.ndarray,
    activation: np.ndarray,
    unseen: np.ndarray,
    family: str = "best",
) -> float:
    r = np.asarray(residual, dtype=np.float64)[unseen]
    x = np.asarray(activation, dtype=np.float64)[unseen]
    candidates = {
        "l2": float(np.linalg.norm(r, 2) * np.linalg.norm(x, 2)),
        "l1_linf": float(np.linalg.norm(r, 1) * np.linalg.norm(x, np.inf))
        if r.size
        else 0.0,
        "linf_l1": float(np.linalg.norm(r, np.inf) * np.linalg.norm(x, 1))
        if r.size
        else 0.0,
        "width1": float(np.dot(np.abs(r), np.abs(x))),
    }
    if family == "best":
        value = min(candidates.values())
    elif family in candidates:
        value = candidates[family]
    else:
        raise ValueError("unknown tail family")
    return float(np.nextafter(value, np.inf))


@dataclass(frozen=True)
class SparseStep:
    corrections: int
    centre: float
    radius: float
    lower: float
    cleared: bool


def progressive_signed_refinement(
    dense_centre: float,
    residual: np.ndarray,
    activation: np.ndarray,
    order: Sequence[int],
    correction_counts: Sequence[int],
    *,
    tail_family: str = "best",
) -> tuple[SparseStep, ...]:
    r = np.asarray(residual, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    permutation = np.asarray(order, dtype=np.int64)
    if r.ndim != 1 or x.shape != r.shape:
        raise ValueError("D residual/activation dimensions differ")
    if sorted(permutation.tolist()) != list(range(r.size)):
        raise ValueError("order is not a complete coordinate permutation")
    steps: list[SparseStep] = []
    for count in correction_counts:
        n = min(max(0, int(count)), r.size)
        seen = permutation[:n]
        unseen = permutation[n:]
        centre = float(dense_centre + np.dot(r[seen], x[seen]))
        radius = tail_bound(r, x, unseen, family=tail_family)
        lower = float(np.nextafter(centre - radius, -np.inf))
        steps.append(
            SparseStep(
                corrections=n,
                centre=centre,
                radius=radius,
                lower=lower,
                cleared=lower > 0.0,
            )
        )
    return tuple(steps)


def exact_interval_dot(row: np.ndarray, activation: np.ndarray) -> tuple[float, float]:
    """Conservative binary64 endpoint around a complete direct-D dot."""

    a = np.asarray(row, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if a.ndim != 1 or x.shape != a.shape:
        raise ValueError("row/activation dimensions differ")
    centre = float(np.dot(a, x))
    gamma = (a.size * np.finfo(np.float64).eps) / (
        1.0 - a.size * np.finfo(np.float64).eps
    )
    radius = gamma * float(np.dot(np.abs(a), np.abs(x)))
    return (
        float(np.nextafter(centre - radius, -np.inf)),
        float(np.nextafter(centre + radius, np.inf)),
    )


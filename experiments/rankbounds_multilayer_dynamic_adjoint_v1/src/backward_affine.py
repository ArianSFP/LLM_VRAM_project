"""Fail-closed affine propagation primitives for suffix certification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .hybrid_uncertainty import HybridUncertainty, upward


class UnsupportedRigorousOperation(RuntimeError):
    """An operation lacks a declared sound set transformer."""


@dataclass(frozen=True)
class PropagationStep:
    name: str
    operation: str
    supported: bool
    detail: str


def propagate_linear(
    uncertainty: HybridUncertainty,
    matrix: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    operator_norm_upper: float | None = None,
) -> HybridUncertainty:
    result = uncertainty.linear(matrix, operator_norm_upper=operator_norm_upper)
    if bias is None:
        return result
    offset = np.asarray(bias, dtype=np.float64)
    if offset.ndim != 1 or offset.size != result.dimension:
        raise ValueError("bias shape mismatch")
    return HybridUncertainty(result.centre + offset, result.generators, result.tail_l2)


def propagate_residual(
    residual_stream: HybridUncertainty,
    branch: HybridUncertainty,
    *,
    shared_generators: bool,
) -> HybridUncertainty:
    return residual_stream.add(branch, correlated=shared_generators)


def append_bounded_error(
    uncertainty: HybridUncertainty, error_l2_upper: float
) -> HybridUncertainty:
    if error_l2_upper < 0.0 or not np.isfinite(error_l2_upper):
        raise ValueError("error radius must be finite and nonnegative")
    return HybridUncertainty(
        uncertainty.centre,
        uncertainty.generators,
        upward(uncertainty.tail_l2 + error_l2_upper),
    )


def execute_fail_closed(
    initial: HybridUncertainty,
    operations: Iterable[tuple[str, Callable[[HybridUncertainty], HybridUncertainty] | None]],
) -> tuple[HybridUncertainty, list[PropagationStep]]:
    current = initial
    audit: list[PropagationStep] = []
    for name, transformer in operations:
        if transformer is None:
            audit.append(
                PropagationStep(name, "undeclared", False, "no certified set transformer")
            )
            raise UnsupportedRigorousOperation(
                f"fail-closed at {name}: no certified set transformer"
            )
        current = transformer(current)
        audit.append(PropagationStep(name, "declared_transformer", True, "applied"))
    return current, audit


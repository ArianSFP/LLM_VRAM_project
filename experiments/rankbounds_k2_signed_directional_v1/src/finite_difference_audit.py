"""Deterministic central-difference and directional audits for controlled VJPs.

The audit accepts a one-vector parameterization.  Multi-input operations are
tested by packing their inputs explicitly, keeping the differentiation target
unambiguous.  Results are Grade-B controlled implementation evidence only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from .interval_arithmetic import require_finite
from .reverse_vjp import CONTROLLED_GRADE_B


DEFAULT_STEPS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
DEFAULT_DIRECTIONAL_SEED = 20260730
ScalarizedForward = Callable[[np.ndarray], object]


@dataclass(frozen=True)
class CentralDifferenceRecord:
    operation: str
    step: float
    numeric_gradient: np.ndarray
    analytic_gradient: np.ndarray
    absolute_l2_error: float
    relative_l2_error: float
    max_absolute_error: float
    worst_coordinate: int
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class DirectionalDifferenceRecord:
    operation: str
    direction_index: int
    step: float
    analytic_derivative: float
    numeric_derivative: float
    absolute_error: float
    relative_error: float
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class VJPAuditSummary:
    operation: str
    best_central_step: float
    best_central_absolute_l2_error: float
    best_central_relative_l2_error: float
    best_central_max_absolute_error: float
    max_best_directional_absolute_error: float
    max_best_directional_relative_error: float
    worst_direction_index: int
    central_records: tuple[CentralDifferenceRecord, ...]
    directional_records: tuple[DirectionalDifferenceRecord, ...]
    evidence_grade: str = CONTROLLED_GRADE_B


@dataclass(frozen=True)
class VJPAuditInventorySummary:
    worst_operation: str
    worst_relative_error: float
    operation_count: int
    evidence_grade: str = CONTROLLED_GRADE_B


def _vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector")
    require_finite(result, what=name)
    return result


def _operation(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("operation name cannot be empty")
    return value.strip()


def _steps(values: Iterable[float]) -> tuple[float, ...]:
    materialized = tuple(float(value) for value in values)
    if not materialized:
        raise ValueError("finite-difference step sweep cannot be empty")
    if len(set(materialized)) != len(materialized):
        raise ValueError("finite-difference steps must be unique")
    if any(not np.isfinite(value) or value <= 0.0 for value in materialized):
        raise ValueError("finite-difference steps must be finite and strictly positive")
    return materialized


def _relative_error(absolute_error: float, *references: float) -> float:
    scale = max(*(abs(float(value)) for value in references), np.finfo(np.float64).tiny)
    return float(absolute_error / scale)


def scalarize_output(output: object, output_cotangent: object) -> float:
    value = np.asarray(output, dtype=np.float64)
    cotangent = np.asarray(output_cotangent, dtype=np.float64)
    if value.shape != cotangent.shape:
        raise ValueError(
            f"output shape {value.shape} differs from cotangent shape {cotangent.shape}"
        )
    if value.size == 0:
        raise ValueError("forward output cannot be empty")
    require_finite(value, cotangent, what="scalarized forward output")
    result = float(np.sum(value * cotangent, dtype=np.float64))
    if not np.isfinite(result):
        raise FloatingPointError("scalarized forward output is not finite")
    return result


def central_difference_gradient(
    forward: ScalarizedForward,
    point: object,
    output_cotangent: object,
    *,
    step: float,
) -> np.ndarray:
    x = _vector(point, name="finite-difference point")
    checked_step = _steps((step,))[0]
    gradient = np.empty_like(x)
    for coordinate in range(x.size):
        perturbation = np.zeros_like(x)
        perturbation[coordinate] = checked_step
        plus = scalarize_output(forward(x + perturbation), output_cotangent)
        minus = scalarize_output(forward(x - perturbation), output_cotangent)
        gradient[coordinate] = (plus - minus) / (2.0 * checked_step)
    require_finite(gradient, what="central finite-difference gradient")
    return gradient


def central_difference_step_sweep(
    operation: str,
    forward: ScalarizedForward,
    point: object,
    output_cotangent: object,
    analytic_gradient: object,
    *,
    steps: Iterable[float] = DEFAULT_STEPS,
) -> tuple[CentralDifferenceRecord, ...]:
    name = _operation(operation)
    x = _vector(point, name="finite-difference point")
    analytic = _vector(analytic_gradient, name="analytic VJP")
    if analytic.shape != x.shape:
        raise ValueError("analytic VJP must match the flattened input point")
    records: list[CentralDifferenceRecord] = []
    for step in _steps(steps):
        numeric = central_difference_gradient(
            forward, x, output_cotangent, step=step
        )
        difference = numeric - analytic
        absolute_l2 = float(np.linalg.norm(difference))
        analytic_l2 = float(np.linalg.norm(analytic))
        numeric_l2 = float(np.linalg.norm(numeric))
        relative_l2 = _relative_error(absolute_l2, analytic_l2, numeric_l2)
        absolute_coordinates = np.abs(difference)
        worst_coordinate = int(np.argmax(absolute_coordinates))
        records.append(
            CentralDifferenceRecord(
                operation=name,
                step=step,
                numeric_gradient=numeric,
                analytic_gradient=analytic.copy(),
                absolute_l2_error=absolute_l2,
                relative_l2_error=relative_l2,
                max_absolute_error=float(absolute_coordinates[worst_coordinate]),
                worst_coordinate=worst_coordinate,
            )
        )
    return tuple(records)


def directional_derivative_step_sweep(
    operation: str,
    forward: ScalarizedForward,
    point: object,
    output_cotangent: object,
    analytic_gradient: object,
    *,
    steps: Iterable[float] = DEFAULT_STEPS,
    direction_count: int = 8,
    seed: int = DEFAULT_DIRECTIONAL_SEED,
) -> tuple[DirectionalDifferenceRecord, ...]:
    name = _operation(operation)
    x = _vector(point, name="directional-audit point")
    analytic = _vector(analytic_gradient, name="analytic VJP")
    if analytic.shape != x.shape:
        raise ValueError("analytic VJP must match the flattened input point")
    if isinstance(direction_count, bool) or not isinstance(direction_count, int):
        raise TypeError("direction_count must be an integer")
    if direction_count <= 0:
        raise ValueError("direction_count must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("directional seed must be an integer")
    checked_steps = _steps(steps)
    generator = np.random.default_rng(seed)
    records: list[DirectionalDifferenceRecord] = []
    for direction_index in range(direction_count):
        direction = generator.normal(size=x.size)
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm == 0.0:
            raise FloatingPointError("random audit direction is invalid")
        direction /= norm
        analytic_derivative = float(analytic @ direction)
        if not np.isfinite(analytic_derivative):
            raise FloatingPointError("analytic directional derivative is not finite")
        for step in checked_steps:
            plus = scalarize_output(forward(x + step * direction), output_cotangent)
            minus = scalarize_output(forward(x - step * direction), output_cotangent)
            numeric = float((plus - minus) / (2.0 * step))
            if not np.isfinite(numeric):
                raise FloatingPointError("numeric directional derivative is not finite")
            absolute = abs(numeric - analytic_derivative)
            records.append(
                DirectionalDifferenceRecord(
                    operation=name,
                    direction_index=direction_index,
                    step=step,
                    analytic_derivative=analytic_derivative,
                    numeric_derivative=numeric,
                    absolute_error=absolute,
                    relative_error=_relative_error(
                        absolute, analytic_derivative, numeric
                    ),
                )
            )
    return tuple(records)


def audit_vjp(
    operation: str,
    forward: ScalarizedForward,
    point: object,
    output_cotangent: object,
    analytic_gradient: object,
    *,
    steps: Iterable[float] = DEFAULT_STEPS,
    direction_count: int = 8,
    seed: int = DEFAULT_DIRECTIONAL_SEED,
) -> VJPAuditSummary:
    checked_steps = _steps(steps)
    central = central_difference_step_sweep(
        operation,
        forward,
        point,
        output_cotangent,
        analytic_gradient,
        steps=checked_steps,
    )
    directional = directional_derivative_step_sweep(
        operation,
        forward,
        point,
        output_cotangent,
        analytic_gradient,
        steps=checked_steps,
        direction_count=direction_count,
        seed=seed,
    )
    best_central = min(
        central, key=lambda record: (record.relative_l2_error, record.step)
    )
    best_by_direction: list[DirectionalDifferenceRecord] = []
    for direction_index in range(direction_count):
        candidates = tuple(
            record
            for record in directional
            if record.direction_index == direction_index
        )
        best_by_direction.append(
            min(candidates, key=lambda record: (record.relative_error, record.step))
        )
    worst_direction = max(
        best_by_direction,
        key=lambda record: (record.relative_error, record.absolute_error),
    )
    return VJPAuditSummary(
        operation=_operation(operation),
        best_central_step=best_central.step,
        best_central_absolute_l2_error=best_central.absolute_l2_error,
        best_central_relative_l2_error=best_central.relative_l2_error,
        best_central_max_absolute_error=best_central.max_absolute_error,
        max_best_directional_absolute_error=max(
            record.absolute_error for record in best_by_direction
        ),
        max_best_directional_relative_error=worst_direction.relative_error,
        worst_direction_index=worst_direction.direction_index,
        central_records=central,
        directional_records=directional,
    )


def summarize_operation_audits(
    summaries: Iterable[VJPAuditSummary],
) -> VJPAuditInventorySummary:
    materialized = tuple(summaries)
    if not materialized:
        raise ValueError("at least one VJP audit summary is required")
    names = tuple(summary.operation for summary in materialized)
    if len(set(names)) != len(names):
        raise ValueError("operation audit names must be unique")
    worst = max(
        materialized,
        key=lambda summary: max(
            summary.best_central_relative_l2_error,
            summary.max_best_directional_relative_error,
        ),
    )
    error = max(
        worst.best_central_relative_l2_error,
        worst.max_best_directional_relative_error,
    )
    if not np.isfinite(error):
        raise FloatingPointError("aggregate VJP audit error is not finite")
    return VJPAuditInventorySummary(
        worst_operation=worst.operation,
        worst_relative_error=float(error),
        operation_count=len(materialized),
    )


__all__ = [
    "CentralDifferenceRecord",
    "DEFAULT_DIRECTIONAL_SEED",
    "DEFAULT_STEPS",
    "DirectionalDifferenceRecord",
    "VJPAuditInventorySummary",
    "VJPAuditSummary",
    "audit_vjp",
    "central_difference_gradient",
    "central_difference_step_sweep",
    "directional_derivative_step_sweep",
    "scalarize_output",
    "summarize_operation_audits",
]

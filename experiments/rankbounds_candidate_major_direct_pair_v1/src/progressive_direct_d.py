"""Controlled, fail-closed progressive direct-D interval rows.

The module contains no trace or model loader.  It consumes only static proof
row coefficient intervals and runtime-available activations.  D4, D6 and the
interval-complete row all enclose the same direct-D coefficients; evaluated
margin intervals are intersected so refinement can never widen a proof.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np


DIRECT_D_STAGES = ("D4", "D6", "DEXACT")
FORBIDDEN_ORACLE_INPUTS = frozenset(
    {
        "full_hidden",
        "direct_full_hidden",
        "correction_hidden",
        "full_hidden_minus_base_hidden",
        "full_hidden_base_hidden",
        "exact_correction_hidden",
        "exact_correction_vector",
        "exact_runtime_correction_vector",
        "exact_final_residual_correction",
        "exact_final_residual",
        "exact_residual_dot",
        "exact_margin",
        "target",
        "target_id",
        "target_label",
        "target_labels",
        "target_logit",
        "target_token",
        "target_logits",
    }
)


class DirectDContainmentError(ArithmeticError):
    """A purported interval or refinement failed containment."""


class OracleInputError(PermissionError):
    """An audit-only quantity reached a deployable mathematical path."""


def _normalise_key(value: object) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(value).strip())
    text = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_").lower()
    while "__" in text:
        text = text.replace("__", "_")
    return text


def _is_forbidden_oracle_key(key: str) -> bool:
    if key in FORBIDDEN_ORACLE_INPUTS or key.startswith("target_"):
        return True
    tokens = frozenset(part for part in key.split("_") if part)
    if {"full", "hidden"} <= tokens:
        return True
    if {"correction", "hidden"} <= tokens:
        return True
    if "exact" in tokens and "margin" in tokens:
        return True
    if "exact" in tokens and "residual" in tokens and (
        "dot" in tokens or "correction" in tokens or "vector" in tokens
    ):
        return True
    return False


def ensure_deployable_inputs(values: Mapping[str, Any] | None) -> None:
    """Reject oracle/target fields recursively before proof evaluation."""

    if values is None:
        return
    if not isinstance(values, Mapping):
        raise TypeError("deployment_inputs must be a mapping")

    visited: set[int] = set()

    def visit(value: object, location: str) -> None:
        if isinstance(value, Mapping):
            identity = id(value)
            if identity in visited:
                return
            visited.add(identity)
            for raw_key, nested in value.items():
                key = _normalise_key(raw_key)
                child = f"{location}.{raw_key}" if location else str(raw_key)
                if _is_forbidden_oracle_key(key):
                    raise OracleInputError(f"oracle input is forbidden: {child}")
                visit(nested, child)
        elif isinstance(value, (list, tuple, set, frozenset)):
            identity = id(value)
            if identity in visited:
                return
            visited.add(identity)
            for index, nested in enumerate(value):
                visit(nested, f"{location}[{index}]")

    visit(values, "")


def _vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector")
    return np.ascontiguousarray(result)


def _freeze(value: object, *, name: str) -> np.ndarray:
    result = np.array(_vector(value, name=name), dtype=np.float64, copy=True)
    result.flags.writeable = False
    return result


def _down(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def _up(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def _directed_product(first: float, second: float) -> tuple[float, float]:
    if not math.isfinite(first) or not math.isfinite(second):
        raise ValueError("directed-product inputs must be finite")
    if first == 0.0 or second == 0.0:
        return 0.0, 0.0
    nominal = float(np.float64(first) * np.float64(second))
    if not math.isfinite(nominal):
        raise OverflowError("directed product overflowed")
    return (
        float(np.nextafter(np.float64(nominal), -np.inf)),
        float(np.nextafter(np.float64(nominal), np.inf)),
    )


def _directed_add(
    first: tuple[float, float], second: tuple[float, float]
) -> tuple[float, float]:
    low_nominal = float(np.float64(first[0]) + np.float64(second[0]))
    high_nominal = float(np.float64(first[1]) + np.float64(second[1]))
    if not math.isfinite(low_nominal) or not math.isfinite(high_nominal):
        raise OverflowError("directed interval addition overflowed")
    low = 0.0 if first[0] == second[0] == 0.0 else float(
        np.nextafter(np.float64(low_nominal), -np.inf)
    )
    high = 0.0 if first[1] == second[1] == 0.0 else float(
        np.nextafter(np.float64(high_nominal), np.inf)
    )
    return low, high


def outward_interval_dot(
    coefficient_lower: object,
    coefficient_upper: object,
    activation: object,
) -> tuple[float, float]:
    """Enclose a coefficient interval dotted with a binary64 activation."""

    lower = _vector(coefficient_lower, name="coefficient_lower")
    upper = _vector(coefficient_upper, name="coefficient_upper")
    x = _vector(activation, name="activation")
    if lower.shape != upper.shape or lower.shape != x.shape:
        raise ValueError("interval-dot dimensions differ")
    if np.any(lower > upper):
        raise DirectDContainmentError("coefficient interval has negative width")
    total = (0.0, 0.0)
    for lo, hi, value in zip(lower, upper, x, strict=True):
        scalar = float(value)
        if scalar >= 0.0:
            term = (
                _directed_product(float(lo), scalar)[0],
                _directed_product(float(hi), scalar)[1],
            )
        else:
            term = (
                _directed_product(float(hi), scalar)[0],
                _directed_product(float(lo), scalar)[1],
            )
        total = _directed_add(total, term)
    return total


def outward_add_intervals(
    first: tuple[float, float], second: tuple[float, float]
) -> tuple[float, float]:
    if first[0] > first[1] or second[0] > second[1]:
        raise DirectDContainmentError("cannot add a negative-width interval")
    return _directed_add(first, second)


@dataclass(frozen=True)
class DirectDStage:
    name: str
    bits: int | None
    centre: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    incremental_payload_bytes: int

    def __post_init__(self) -> None:
        if self.name not in DIRECT_D_STAGES:
            raise ValueError("unknown direct-D stage")
        centre = _freeze(self.centre, name="centre")
        lower = _freeze(self.lower, name="lower")
        upper = _freeze(self.upper, name="upper")
        if centre.shape != lower.shape or upper.shape != lower.shape:
            raise ValueError("direct-D stage dimensions differ")
        if np.any(lower > upper) or np.any(centre < lower) or np.any(centre > upper):
            raise DirectDContainmentError("invalid direct-D coefficient interval")
        if int(self.incremental_payload_bytes) < 0:
            raise ValueError("incremental payload cannot be negative")
        object.__setattr__(self, "centre", centre)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "incremental_payload_bytes", int(self.incremental_payload_bytes))

    @property
    def width(self) -> int:
        return int(self.centre.size)


@dataclass(frozen=True)
class ProgressiveDirectDRow:
    stages: tuple[DirectDStage, ...]

    def __post_init__(self) -> None:
        stages = tuple(self.stages)
        if tuple(stage.name for stage in stages) != DIRECT_D_STAGES:
            raise ValueError("direct-D row must contain D4, D6, DEXACT in order")
        width = stages[0].width
        previous = stages[0]
        for stage in stages[1:]:
            if stage.width != width:
                raise ValueError("direct-D stage widths differ")
            if np.any(stage.lower < previous.lower) or np.any(stage.upper > previous.upper):
                raise DirectDContainmentError("later direct-D stage widened")
            previous = stage
        object.__setattr__(self, "stages", stages)

    @property
    def width(self) -> int:
        return self.stages[0].width

    def stage(self, name: str) -> DirectDStage:
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(name)


def _quantized_stage(
    exact_lower: np.ndarray,
    exact_upper: np.ndarray,
    *,
    bits: int,
    name: str,
    parent: DirectDStage | None,
) -> DirectDStage:
    qmax = (1 << (bits - 1)) - 1
    midpoint = exact_lower + (exact_upper - exact_lower) * 0.5
    maximum = float(
        np.max(np.maximum(np.abs(exact_lower), np.abs(exact_upper)), initial=0.0)
    )
    scale = 0.0 if maximum == 0.0 else float(
        np.nextafter(np.float64(maximum / qmax), np.inf)
    )
    if scale == 0.0:
        decoded = np.zeros_like(midpoint)
    else:
        codes = np.clip(np.rint(midpoint / scale), -qmax, qmax)
        decoded = np.asarray(codes * scale, dtype=np.float64)
    distance = np.maximum(np.abs(decoded - exact_lower), np.abs(exact_upper - decoded))
    distance = np.where(distance == 0.0, 0.0, _up(distance))
    raw_lower = np.where(distance == 0.0, decoded, _down(decoded - distance))
    raw_upper = np.where(distance == 0.0, decoded, _up(decoded + distance))
    if np.any(raw_lower > exact_lower) or np.any(raw_upper < exact_upper):
        raise DirectDContainmentError(f"{name} failed exact coefficient containment")
    lower = raw_lower if parent is None else np.maximum(raw_lower, parent.lower)
    upper = raw_upper if parent is None else np.minimum(raw_upper, parent.upper)
    if np.any(lower > exact_lower) or np.any(upper < exact_upper):
        raise DirectDContainmentError(f"{name} nested intersection lost exact coefficients")
    # The stored centre need only lie in the deployed interval.  Clipping is
    # deterministic and leaves soundness entirely in explicit lower/upper.
    centre = np.minimum(np.maximum(decoded, lower), upper)
    payload = math.ceil(exact_lower.size * bits / 8) + 8
    return DirectDStage(name, bits, centre, lower, upper, payload)


def build_nested_direct_d_row(
    coefficient_lower: object,
    coefficient_upper: object | None = None,
    *,
    deployment_inputs: Mapping[str, Any] | None = None,
) -> ProgressiveDirectDRow:
    """Build D4 -> D6 -> interval-complete coefficient enclosures."""

    ensure_deployable_inputs(deployment_inputs)
    lower = _vector(coefficient_lower, name="coefficient_lower")
    upper = lower.copy() if coefficient_upper is None else _vector(
        coefficient_upper, name="coefficient_upper"
    )
    if lower.shape != upper.shape or lower.size == 0:
        raise ValueError("direct-D coefficient interval dimensions differ")
    if np.any(lower > upper):
        raise DirectDContainmentError("direct-D coefficient interval has negative width")
    d4 = _quantized_stage(lower, upper, bits=4, name="D4", parent=None)
    d6 = _quantized_stage(lower, upper, bits=6, name="D6", parent=d4)
    exact_centre = lower + (upper - lower) * 0.5
    exact = DirectDStage(
        "DEXACT",
        None,
        exact_centre,
        np.maximum(lower, d6.lower),
        np.minimum(upper, d6.upper),
        lower.size * 16,
    )
    return ProgressiveDirectDRow((d4, d6, exact))


@dataclass(frozen=True)
class DirectDEvaluation:
    stage: str
    lower: float
    upper: float
    incremental_payload_bytes: int
    cumulative_payload_bytes: int

    @property
    def clears(self) -> bool:
        return self.lower > 0.0


def evaluate_nested_direct_d(
    record: ProgressiveDirectDRow,
    activation: object,
    *,
    base_margin_interval: tuple[float, float] = (0.0, 0.0),
    deployment_inputs: Mapping[str, Any] | None = None,
) -> tuple[DirectDEvaluation, ...]:
    """Evaluate and intersect D4, D6 and exact margin intervals."""

    ensure_deployable_inputs(deployment_inputs)
    x = _vector(activation, name="activation")
    if x.size != record.width:
        raise ValueError("activation width differs from direct-D row")
    base = (float(base_margin_interval[0]), float(base_margin_interval[1]))
    if not all(map(math.isfinite, base)) or base[0] > base[1]:
        raise DirectDContainmentError("base margin interval is invalid")
    active = (-math.inf, math.inf)
    cumulative = 0
    output: list[DirectDEvaluation] = []
    for stage in record.stages:
        raw = outward_add_intervals(base, outward_interval_dot(stage.lower, stage.upper, x))
        active = (max(active[0], raw[0]), min(active[1], raw[1]))
        if active[0] > active[1]:
            raise DirectDContainmentError(f"negative-width margin intersection at {stage.name}")
        cumulative += stage.incremental_payload_bytes
        output.append(
            DirectDEvaluation(
                stage.name,
                active[0],
                active[1],
                stage.incremental_payload_bytes,
                cumulative,
            )
        )
    return tuple(output)


__all__ = [
    "DIRECT_D_STAGES",
    "FORBIDDEN_ORACLE_INPUTS",
    "DirectDContainmentError",
    "DirectDEvaluation",
    "DirectDStage",
    "OracleInputError",
    "ProgressiveDirectDRow",
    "build_nested_direct_d_row",
    "ensure_deployable_inputs",
    "evaluate_nested_direct_d",
    "outward_add_intervals",
    "outward_interval_dot",
]

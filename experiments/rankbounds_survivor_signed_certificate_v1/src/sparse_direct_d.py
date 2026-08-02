"""Fail-closed sparse signed corrections for sealed direct-D proof rows.

Fetched residual coefficients are intervals, not assumed-exact rounded
subtractions.  Every selected signed contribution is accumulated outward and
every unseen coordinate remains covered by a directed nonnegative tail.  A
raw-row controlled mode is retained for tests but is never deployment eligible.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np

from progressive_direct_d import (
    DeploymentSealError,
    DirectDContainmentError,
    DirectDIdentity,
    NestedDirectDRow,
    QuantizedDirectDRow,
    canonical_array_sha256,
    dot_interval,
    verify_direct_d_record,
)


def _vector(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector")
    return np.ascontiguousarray(result)


def _freeze(value: object, *, name: str) -> np.ndarray:
    result = np.array(_vector(value, name=name), dtype=np.float64, copy=True)
    result.flags.writeable = False
    return result


def _up_scalar(value: float) -> float:
    return float(np.nextafter(np.float64(value), np.float64(np.inf)))


def _down_scalar(value: float) -> float:
    return float(np.nextafter(np.float64(value), np.float64(-np.inf)))


def _up(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def _down(value: object) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def _multiply_interval(lower: float, upper: float, scalar: float) -> tuple[float, float]:
    if not all(math.isfinite(value) for value in (lower, upper, scalar)):
        raise ValueError("interval-product inputs must be finite")
    if lower > upper:
        raise DirectDContainmentError("negative residual interval")
    if scalar == 0.0:
        return 0.0, 0.0
    lo_source, hi_source = (lower, upper) if scalar > 0.0 else (upper, lower)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lo_nominal = float(np.float64(lo_source) * np.float64(scalar))
        hi_nominal = float(np.float64(hi_source) * np.float64(scalar))
    if not math.isfinite(lo_nominal) or not math.isfinite(hi_nominal):
        raise OverflowError("sparse residual product overflowed")
    return _down_scalar(lo_nominal), _up_scalar(hi_nominal)


def _add_interval(
    first: tuple[float, float], second: tuple[float, float]
) -> tuple[float, float]:
    with np.errstate(over="ignore", invalid="ignore"):
        low = float(np.float64(first[0]) + np.float64(second[0]))
        high = float(np.float64(first[1]) + np.float64(second[1]))
    if not math.isfinite(low) or not math.isfinite(high):
        raise OverflowError("sparse interval accumulation overflowed")
    lower = 0.0 if first[0] == 0.0 and second[0] == 0.0 else _down_scalar(low)
    upper = 0.0 if first[1] == 0.0 and second[1] == 0.0 else _up_scalar(high)
    return lower, upper


def _nonnegative_product_up(first: float, second: float) -> float:
    if first < 0.0 or second < 0.0 or not math.isfinite(first) or not math.isfinite(second):
        raise ValueError("nonnegative product inputs are invalid")
    if first == 0.0 or second == 0.0:
        return 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        product = float(np.float64(first) * np.float64(second))
    if not math.isfinite(product):
        return float(np.inf)
    return _up_scalar(product)


def _nonnegative_sum_up(values: np.ndarray) -> float:
    total = 0.0
    for value in values:
        if value < 0.0 or math.isnan(float(value)):
            raise ValueError("nonnegative sum received invalid input")
        if math.isinf(float(value)):
            return float(np.inf)
        nominal = float(np.float64(total) + np.float64(value))
        if not math.isfinite(nominal):
            return float(np.inf)
        total = nominal if total == 0.0 and value == 0.0 else _up_scalar(nominal)
    return total


def _l1_up(values: np.ndarray) -> float:
    return _nonnegative_sum_up(np.abs(values))


def _l2_up(values: np.ndarray) -> float:
    squares = np.asarray(
        [_nonnegative_product_up(abs(float(value)), abs(float(value))) for value in values],
        dtype=np.float64,
    )
    square_sum = _nonnegative_sum_up(squares)
    if math.isinf(square_sum):
        return float(np.inf)
    root = math.sqrt(square_sum)
    if root == 0.0:
        return 0.0
    return _up_scalar(root)


def deterministic_coordinate_order(
    residual: object,
    *,
    method: str = "largest_absolute_residual",
    training_mean_abs_product: object | None = None,
    training_p90_abs_product: object | None = None,
) -> np.ndarray:
    """Construct a deterministic, deployment-independent coordinate order."""

    values = _vector(residual, name="residual")
    if method == "largest_absolute_residual":
        priority = np.abs(values)
    elif method == "training_mean_abs_product":
        if training_mean_abs_product is None:
            raise ValueError("training mean scores are required")
        priority = _vector(training_mean_abs_product, name="training_mean_abs_product")
    elif method == "training_p90_abs_product":
        if training_p90_abs_product is None:
            raise ValueError("training p90 scores are required")
        priority = _vector(training_p90_abs_product, name="training_p90_abs_product")
    else:
        raise ValueError("unknown sparse direct-D coordinate order")
    if priority.shape != values.shape or np.any(priority < 0.0):
        raise ValueError("coordinate priorities are invalid")
    return np.lexsort((np.arange(values.size, dtype=np.int64), -priority)).astype(np.int64)


def order_from_stored_magnitudes(
    activation: object,
    stored_residual_magnitude_upper: object,
) -> np.ndarray:
    """Schedule with runtime ``x`` and authenticated magnitude metadata only."""

    x = _vector(activation, name="activation")
    magnitude = _vector(
        stored_residual_magnitude_upper, name="stored_residual_magnitude_upper"
    )
    if x.shape != magnitude.shape or np.any(magnitude < 0.0):
        raise ValueError("stored residual magnitudes are invalid")
    with np.errstate(over="ignore", invalid="ignore"):
        priority = np.abs(x) * magnitude
    priority = np.where(np.isnan(priority), np.inf, priority)
    return np.lexsort((np.arange(x.size, dtype=np.int64), -priority)).astype(np.int64)


def _validate_order(order: Sequence[int], width: int) -> np.ndarray:
    result = np.asarray(order, dtype=np.int64)
    if result.shape != (width,) or sorted(result.tolist()) != list(range(width)):
        raise ValueError("coordinate order must be a complete permutation")
    result = np.array(result, copy=True)
    result.flags.writeable = False
    return result


def remaining_tail_bound(
    residual_magnitude_upper: object,
    activation: object,
    unseen: Sequence[int],
    *,
    family: str = "best",
) -> tuple[float, str]:
    """Return a directed upper bound on the still-unread residual dot."""

    magnitude = _vector(residual_magnitude_upper, name="residual_magnitude_upper")
    x = _vector(activation, name="activation")
    if magnitude.shape != x.shape or np.any(magnitude < 0.0):
        raise ValueError("residual magnitude/activation dimensions differ")
    indices = np.asarray(unseen, dtype=np.int64)
    if (
        indices.ndim != 1
        or np.any(indices < 0)
        or np.any(indices >= x.size)
        or len(set(indices.tolist())) != indices.size
    ):
        raise ValueError("unseen coordinates must be unique valid indices")
    r = magnitude[indices]
    q = np.abs(x[indices])
    if r.size == 0:
        return 0.0, "exact"
    width1 = _nonnegative_sum_up(
        np.asarray(
            [_nonnegative_product_up(float(first), float(second)) for first, second in zip(r, q, strict=True)],
            dtype=np.float64,
        )
    )
    l2 = _nonnegative_product_up(_l2_up(r), _l2_up(q))
    l1_linf = _nonnegative_product_up(_l1_up(r), float(np.max(q, initial=0.0)))
    linf_l1 = _nonnegative_product_up(float(np.max(r, initial=0.0)), _l1_up(q))
    candidates: Mapping[str, float] = {
        "width1": width1,
        "l2": l2,
        "l1_linf": l1_linf,
        "linf_l1": linf_l1,
    }
    if family == "best":
        selected = min(candidates, key=lambda key: (candidates[key], key))
    elif family in candidates:
        selected = family
    else:
        raise ValueError("unknown sparse tail family")
    return candidates[selected], selected


def _residual_payload_sha256(
    identity: DirectDIdentity,
    parent_payload_sha256: str,
    dense: QuantizedDirectDRow,
    lower: np.ndarray,
    upper: np.ndarray,
    magnitude: np.ndarray,
    order: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps(identity.metadata(), sort_keys=True, separators=(",", ":")).encode("ascii")
    )
    digest.update(parent_payload_sha256.encode("ascii"))
    digest.update(f"D{dense.bits}:{dense.scale.hex()}:".encode("ascii"))
    digest.update(np.ascontiguousarray(dense.codes).tobytes())
    digest.update(canonical_array_sha256(dense.decoded).encode("ascii"))
    digest.update(canonical_array_sha256(dense.error_upper).encode("ascii"))
    for value in (lower, upper, magnitude):
        digest.update(canonical_array_sha256(value).encode("ascii"))
    digest.update(np.ascontiguousarray(order.astype("<i8", copy=False)).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SparseDirectDRecord:
    dense: QuantizedDirectDRow
    signed_residual: np.ndarray
    magnitude_upper: np.ndarray
    order: np.ndarray
    residual_lower: np.ndarray | None = None
    residual_upper: np.ndarray | None = None
    identity: DirectDIdentity | None = None
    parent_payload_sha256: str | None = None
    payload_sha256: str | None = None

    def __post_init__(self) -> None:
        residual = _freeze(self.signed_residual, name="signed_residual")
        magnitude = _freeze(self.magnitude_upper, name="magnitude_upper")
        order = _validate_order(self.order, residual.size)
        lower = residual if self.residual_lower is None else _freeze(
            self.residual_lower, name="residual_lower"
        )
        upper = residual if self.residual_upper is None else _freeze(
            self.residual_upper, name="residual_upper"
        )
        if (
            residual.shape != self.dense.decoded.shape
            or magnitude.shape != residual.shape
            or lower.shape != residual.shape
            or upper.shape != residual.shape
        ):
            raise ValueError("sparse direct-D record dimensions differ")
        if np.any(lower > upper) or np.any(residual < lower) or np.any(residual > upper):
            raise DirectDContainmentError("invalid sparse residual interval")
        required = np.maximum(np.abs(lower), np.abs(upper))
        if np.any(magnitude < required):
            raise DirectDContainmentError("residual magnitude metadata underestimates an interval")
        if self.identity is None:
            if self.parent_payload_sha256 is not None or self.payload_sha256 is not None:
                raise DeploymentSealError("unbound sparse hashes are not a deployment seal")
            payload = None
        else:
            if self.parent_payload_sha256 is None:
                raise DeploymentSealError("sealed sparse record lacks its parent direct-D seal")
            computed = _residual_payload_sha256(
                self.identity,
                self.parent_payload_sha256,
                self.dense,
                lower,
                upper,
                magnitude,
                order,
            )
            if self.payload_sha256 is not None and self.payload_sha256 != computed:
                raise DeploymentSealError("sparse direct-D payload checksum does not match")
            payload = computed
        object.__setattr__(self, "signed_residual", residual)
        object.__setattr__(self, "magnitude_upper", magnitude)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "residual_lower", lower)
        object.__setattr__(self, "residual_upper", upper)
        object.__setattr__(self, "payload_sha256", payload)

    @property
    def sealed(self) -> bool:
        return (
            self.identity is not None
            and self.parent_payload_sha256 is not None
            and self.payload_sha256 is not None
        )


def _residual_intervals(
    direct_lower: np.ndarray,
    direct_upper: np.ndarray,
    decoded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore"):
        lower_nominal = direct_lower - decoded
        upper_nominal = direct_upper - decoded
    if not np.all(np.isfinite(lower_nominal)) or not np.all(np.isfinite(upper_nominal)):
        raise OverflowError("sparse residual subtraction overflowed")
    lower = np.where(direct_lower == decoded, 0.0, _down(lower_nominal))
    upper = np.where(direct_upper == decoded, 0.0, _up(upper_nominal))
    centre = lower + (upper - lower) * 0.5
    centre = np.minimum(np.maximum(centre, lower), upper)
    return centre, lower, upper


def build_sparse_record(
    exact_row: object,
    dense: QuantizedDirectDRow,
    *,
    order: Sequence[int] | None = None,
    controlled: bool = False,
) -> SparseDirectDRecord:
    """Build an unsealed sparse record for controlled tests only."""

    if not controlled:
        raise DeploymentSealError(
            "raw sparse records are controlled-only; use build_sparse_record_from_nested"
        )
    exact = _vector(exact_row, name="exact_row")
    if exact.shape != dense.decoded.shape:
        raise ValueError("exact and dense direct-D rows differ in width")
    centre, lower, upper = _residual_intervals(exact, exact, dense.decoded)
    magnitude = _up(np.maximum(np.abs(lower), np.abs(upper)))
    magnitude[(lower == 0.0) & (upper == 0.0)] = 0.0
    resolved_order = (
        deterministic_coordinate_order(centre)
        if order is None
        else _validate_order(order, centre.size)
    )
    return SparseDirectDRecord(
        dense,
        centre,
        magnitude,
        resolved_order,
        residual_lower=lower,
        residual_upper=upper,
    )


def build_sparse_record_from_nested(
    record: NestedDirectDRow,
    *,
    bits: int = 4,
    order: Sequence[int] | None = None,
) -> SparseDirectDRecord:
    """Build a sparse signed stream bound to a sealed direct-D parent row."""

    if not record.sealed or record.identity is None or record.payload_sha256 is None:
        raise DeploymentSealError("sparse deployment records require a sealed direct-D parent")
    verify_direct_d_record(record, record.identity)
    precision = int(bits)
    if precision not in record.quantized:
        raise ValueError("requested dense precision is absent from the parent record")
    dense = record.quantized[precision]
    centre, lower, upper = _residual_intervals(
        record.coefficient_lower, record.coefficient_upper, dense.decoded
    )
    magnitude = _up(np.maximum(np.abs(lower), np.abs(upper)))
    magnitude[(lower == 0.0) & (upper == 0.0)] = 0.0
    resolved_order = (
        deterministic_coordinate_order(centre)
        if order is None
        else _validate_order(order, centre.size)
    )
    return SparseDirectDRecord(
        dense,
        centre,
        magnitude,
        resolved_order,
        residual_lower=lower,
        residual_upper=upper,
        identity=record.identity,
        parent_payload_sha256=record.payload_sha256,
    )


@dataclass(frozen=True)
class SparseDStep:
    corrections: int
    centre: float
    radius: float
    lower: float
    upper: float
    tail_family: str
    deployment_eligible: bool = False
    identity: DirectDIdentity | None = None

    @property
    def clears(self) -> bool:
        return self.deployment_eligible and self.lower > 0.0

    @property
    def positive_lower_margin(self) -> bool:
        return self.lower > 0.0


def _check_sparse_seal(record: SparseDirectDRecord, expected: DirectDIdentity) -> None:
    if not record.sealed or record.identity != expected:
        raise DeploymentSealError("sparse direct-D identity mismatch (including possible row swap)")
    computed = _residual_payload_sha256(
        record.identity,
        record.parent_payload_sha256,
        record.dense,
        record.residual_lower,
        record.residual_upper,
        record.magnitude_upper,
        record.order,
    )
    if computed != record.payload_sha256:
        raise DeploymentSealError("sparse direct-D payload changed after sealing")


def progressive_sparse_direct_d(
    record: SparseDirectDRecord,
    activation: object,
    correction_counts: Sequence[int],
    *,
    base_margin: float = 0.0,
    base_margin_interval: tuple[float, float] | None = None,
    tail_family: str = "best",
    expected_identity: DirectDIdentity | None = None,
    controlled: bool = False,
) -> tuple[SparseDStep, ...]:
    """Add fetched signed intervals and bound every coefficient not fetched."""

    x = _vector(activation, name="activation")
    if x.shape != record.dense.decoded.shape or not np.isfinite(base_margin):
        raise ValueError("sparse direct-D activation/base margin is invalid")
    if controlled:
        eligible = False
    else:
        if expected_identity is None:
            raise DeploymentSealError("deployment sparse evaluation requires an expected identity")
        _check_sparse_seal(record, expected_identity)
        eligible = True
    if base_margin_interval is None:
        if not controlled:
            raise DeploymentSealError(
                "deployment sparse evaluation requires an outward base-margin interval"
            )
        margin_interval = (float(base_margin), float(base_margin))
    else:
        margin_interval = (float(base_margin_interval[0]), float(base_margin_interval[1]))
        if (
            not all(math.isfinite(value) for value in margin_interval)
            or margin_interval[0] > margin_interval[1]
            or not (margin_interval[0] <= base_margin <= margin_interval[1])
        ):
            raise ValueError("invalid sparse base-margin interval")
    dense_lower, dense_upper = dot_interval(record.dense.decoded, x)
    partial = _add_interval(margin_interval, (dense_lower, dense_upper))
    counts = tuple(int(value) for value in correction_counts)
    if any(value < 0 or value > x.size for value in counts):
        raise ValueError("sparse correction count is outside the row")
    if list(counts) != sorted(counts) or len(set(counts)) != len(counts):
        raise ValueError("sparse correction counts must be unique and ascending")
    output: list[SparseDStep] = []
    consumed = 0
    for count in counts:
        for position in range(consumed, count):
            coordinate = int(record.order[position])
            contribution = _multiply_interval(
                float(record.residual_lower[coordinate]),
                float(record.residual_upper[coordinate]),
                float(x[coordinate]),
            )
            partial = _add_interval(partial, contribution)
        consumed = count
        unseen = record.order[count:]
        tail, selected = remaining_tail_bound(
            record.magnitude_upper, x, unseen, family=tail_family
        )
        if math.isinf(tail):
            lower, upper = float(-np.inf), float(np.inf)
            centre, radius = 0.0, float(np.inf)
            step_eligible = False
        else:
            lower = _down_scalar(partial[0] - tail) if tail != 0.0 else partial[0]
            upper = _up_scalar(partial[1] + tail) if tail != 0.0 else partial[1]
            centre = lower + (upper - lower) * 0.5
            radius = _up_scalar(max(centre - lower, upper - centre))
            step_eligible = eligible
        output.append(
            SparseDStep(
                count,
                centre,
                radius,
                lower,
                upper,
                selected,
                step_eligible,
                record.identity if step_eligible else None,
            )
        )
    return tuple(output)


__all__ = [
    "SparseDStep",
    "SparseDirectDRecord",
    "build_sparse_record",
    "build_sparse_record_from_nested",
    "deterministic_coordinate_order",
    "order_from_stored_magnitudes",
    "progressive_sparse_direct_d",
    "remaining_tail_bound",
]

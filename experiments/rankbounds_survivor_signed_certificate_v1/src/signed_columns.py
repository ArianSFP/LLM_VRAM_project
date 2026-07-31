"""Fail-closed progressive signed vocabulary-column refinement.

The deployed state contains only the current margin interval, static outward
absolute-column metadata, and the runtime coefficients ``w_e * x_e[i]``.
Loading a column adds its *signed* contribution and removes that coordinate
from the remaining width-one tail.  A column whose magnitude exceeds its
authenticated metadata is rejected instead of being silently clipped.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Sequence

import numpy as np


class ColumnMetadataError(ArithmeticError):
    """Raised when a loaded column is inconsistent with proof metadata."""


def _finite_array(value: object, *, name: str, ndim: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return np.ascontiguousarray(array)


def _up(value: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), np.inf)


def _down(value: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.asarray(value, dtype=np.float64), -np.inf)


def _sum_nonnegative_up(values: np.ndarray, *, axis: int | tuple[int, ...]) -> np.ndarray:
    """Sequential outward sum for nonnegative binary64 values."""

    array = np.asarray(values, dtype=np.float64)
    if np.any(array < 0.0) or not np.all(np.isfinite(array)):
        raise ValueError("outward nonnegative sum received invalid values")
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    axes = tuple(item % array.ndim for item in axes)
    keep = tuple(index for index in range(array.ndim) if index not in axes)
    moved = np.transpose(array, axes + keep)
    leading = int(np.prod([array.shape[index] for index in axes], dtype=np.int64))
    trailing_shape = tuple(array.shape[index] for index in keep)
    flat = moved.reshape((leading,) + trailing_shape)
    total = np.zeros(trailing_shape, dtype=np.float64)
    for row in flat:
        total = _up(total + row)
    return total


def column_checksum(column: object) -> str:
    values = _finite_array(column, name="column", ndim=1)
    digest = hashlib.sha256()
    digest.update(b"signed-vocabulary-column-v1\0")
    digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
    digest.update(values.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def runtime_coefficients(weights: object, activations: object) -> np.ndarray:
    """Return the deployable coefficients ``w_e * x_e[i]``."""

    w = _finite_array(weights, name="weights", ndim=1)
    x = _finite_array(activations, name="activations", ndim=2)
    if x.shape[0] != w.size:
        raise ValueError("one routing weight is required per expert activation")
    return np.ascontiguousarray(w[:, None] * x)


def runtime_coefficient_intervals(
    weights: object, activations: object
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nominal and outward endpoints for the real products ``w_e*x_e[i]``."""

    nominal = runtime_coefficients(weights, activations)
    return nominal, _down(nominal), _up(nominal)


def _record_checksum(
    nominal: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    model_sha256: str,
    candidate_id: int,
    expert_id: int,
    coordinate_id: int,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"signed-vocabulary-column-record-v2\0")
    digest.update(str(model_sha256).encode("ascii"))
    digest.update(np.asarray([candidate_id, expert_id, coordinate_id], dtype="<i8").tobytes())
    for array in (nominal, lower, upper):
        values = np.ascontiguousarray(array, dtype="<f8")
        digest.update(np.asarray(values.shape, dtype="<i8").tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SignedColumnRecord:
    nominal: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    model_sha256: str
    candidate_id: int
    expert_id: int
    coordinate_id: int
    checksum: str

    def __post_init__(self) -> None:
        nominal = _finite_array(self.nominal, name="column nominal", ndim=1)
        lower = _finite_array(self.lower, name="column lower", ndim=1)
        upper = _finite_array(self.upper, name="column upper", ndim=1)
        if nominal.shape != lower.shape or lower.shape != upper.shape:
            raise ValueError("signed column endpoint dimensions differ")
        if np.any(lower > nominal) or np.any(nominal > upper):
            raise ColumnMetadataError("signed column nominal lies outside its endpoints")
        if len(str(self.model_sha256)) != 64:
            raise ValueError("signed column model SHA is invalid")
        expected = _record_checksum(
            nominal,
            lower,
            upper,
            str(self.model_sha256),
            int(self.candidate_id),
            int(self.expert_id),
            int(self.coordinate_id),
        )
        if str(self.checksum) != expected:
            raise ColumnMetadataError("signed column record checksum mismatch")
        object.__setattr__(self, "nominal", nominal)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)


def build_signed_column_record(
    nominal: object,
    lower: object,
    upper: object,
    *,
    model_sha256: str,
    candidate_id: int,
    expert_id: int,
    coordinate_id: int,
) -> SignedColumnRecord:
    values = _finite_array(nominal, name="column nominal", ndim=1)
    lo = _finite_array(lower, name="column lower", ndim=1)
    hi = _finite_array(upper, name="column upper", ndim=1)
    checksum = _record_checksum(
        values,
        lo,
        hi,
        str(model_sha256),
        int(candidate_id),
        int(expert_id),
        int(coordinate_id),
    )
    return SignedColumnRecord(
        values,
        lo,
        hi,
        str(model_sha256),
        int(candidate_id),
        int(expert_id),
        int(coordinate_id),
        checksum,
    )


def schedule_by_runtime_magnitude(
    coefficients: object,
    maximum_column_magnitude: object,
) -> tuple[tuple[int, int], ...]:
    """Deterministic deployable schedule using only known coefficients/metadata."""

    coeff = _finite_array(coefficients, name="coefficients", ndim=2)
    maxima = _finite_array(
        maximum_column_magnitude, name="maximum_column_magnitude", ndim=2
    )
    if coeff.shape != maxima.shape or np.any(maxima < 0.0):
        raise ValueError("column maxima must be nonnegative and match coefficients")
    score = np.abs(coeff) * maxima
    entries = [
        (-float(score[expert, coordinate]), expert, coordinate)
        for expert in range(score.shape[0])
        for coordinate in range(score.shape[1])
    ]
    entries.sort()
    return tuple((expert, coordinate) for _, expert, coordinate in entries)


@dataclass(frozen=True)
class SignedColumnState:
    """One immutable refinement state over all competitor margins."""

    partial_lower: np.ndarray
    partial_upper: np.ndarray
    absolute_column_upper: np.ndarray
    coefficients: np.ndarray
    coefficient_lower: np.ndarray
    coefficient_upper: np.ndarray
    remaining: np.ndarray
    model_sha256: str
    candidate_id: int
    loaded: tuple[tuple[int, int], ...] = ()
    checksums: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        lower = _finite_array(self.partial_lower, name="partial_lower", ndim=1)
        upper = _finite_array(self.partial_upper, name="partial_upper", ndim=1)
        metadata = _finite_array(
            self.absolute_column_upper, name="absolute_column_upper", ndim=3
        )
        coeff = _finite_array(self.coefficients, name="coefficients", ndim=2)
        coeff_lower = _finite_array(
            self.coefficient_lower, name="coefficient_lower", ndim=2
        )
        coeff_upper = _finite_array(
            self.coefficient_upper, name="coefficient_upper", ndim=2
        )
        remaining = np.asarray(self.remaining, dtype=bool)
        if lower.shape != upper.shape or np.any(lower > upper):
            raise ValueError("partial margin intervals are invalid")
        if (
            metadata.shape[:2] != coeff.shape
            or metadata.shape[2] != lower.size
            or coeff_lower.shape != coeff.shape
            or coeff_upper.shape != coeff.shape
            or np.any(coeff_lower > coeff)
            or np.any(coeff > coeff_upper)
        ):
            raise ValueError("column metadata dimensions are inconsistent")
        if np.any(metadata < 0.0) or remaining.shape != coeff.shape:
            raise ValueError("column metadata/remaining mask is invalid")
        if len(set(self.loaded)) != len(self.loaded):
            raise ValueError("a signed column cannot be loaded twice")
        if len(self.loaded) != len(self.checksums):
            raise ValueError("loaded column/checksum counts differ")
        if len(str(self.model_sha256)) != 64 or int(self.candidate_id) < 0:
            raise ValueError("signed column state identity is invalid")
        object.__setattr__(self, "partial_lower", lower)
        object.__setattr__(self, "partial_upper", upper)
        object.__setattr__(self, "absolute_column_upper", metadata)
        object.__setattr__(self, "coefficients", coeff)
        object.__setattr__(self, "coefficient_lower", coeff_lower)
        object.__setattr__(self, "coefficient_upper", coeff_upper)
        object.__setattr__(self, "remaining", np.ascontiguousarray(remaining))

    @property
    def remaining_radius(self) -> np.ndarray:
        coefficient_absolute = np.maximum(
            np.abs(self.coefficient_lower), np.abs(self.coefficient_upper)
        )
        terms = _up(
            coefficient_absolute[:, :, None]
            * self.absolute_column_upper
            * self.remaining[:, :, None]
        )
        return _sum_nonnegative_up(terms, axis=(0, 1))

    @property
    def lower(self) -> np.ndarray:
        return _down(self.partial_lower - self.remaining_radius)

    @property
    def upper(self) -> np.ndarray:
        return _up(self.partial_upper + self.remaining_radius)

    @property
    def centre(self) -> np.ndarray:
        # This is reporting-only; proof decisions use lower/upper directly.
        return self.partial_lower + 0.5 * (self.partial_upper - self.partial_lower)

    def survivor_mask(self) -> np.ndarray:
        """Return competitors not eliminated by a strict positive lower margin."""

        return self.lower <= 0.0


def initialize_refinement(
    base_margin: object,
    absolute_column_upper: object,
    coefficients: object,
    *,
    base_radius: object | None = None,
    coefficient_lower: object,
    coefficient_upper: object,
    model_sha256: str,
    candidate_id: int,
) -> SignedColumnState:
    """Create a D0 state before any signed vocabulary column is loaded."""

    base = _finite_array(base_margin, name="base_margin", ndim=1)
    metadata = _finite_array(
        absolute_column_upper, name="absolute_column_upper", ndim=3
    )
    coeff = _finite_array(coefficients, name="coefficients", ndim=2)
    coeff_lower = _finite_array(
        coefficient_lower, name="coefficient_lower", ndim=2
    )
    coeff_upper = _finite_array(
        coefficient_upper, name="coefficient_upper", ndim=2
    )
    if metadata.shape[:2] != coeff.shape or metadata.shape[2] != base.size:
        raise ValueError("base, coefficient, and column dimensions differ")
    if np.any(metadata < 0.0):
        raise ValueError("absolute column metadata must be nonnegative")
    if base_radius is None:
        radius = np.zeros_like(base)
    else:
        radius = _finite_array(base_radius, name="base_radius", ndim=1)
        if radius.shape != base.shape or np.any(radius < 0.0):
            raise ValueError("base_radius is invalid")
    lower = _down(base - radius)
    upper = _up(base + radius)
    return SignedColumnState(
        partial_lower=lower,
        partial_upper=upper,
        absolute_column_upper=metadata,
        coefficients=coeff,
        coefficient_lower=coeff_lower,
        coefficient_upper=coeff_upper,
        remaining=np.ones(coeff.shape, dtype=bool),
        model_sha256=str(model_sha256),
        candidate_id=int(candidate_id),
    )


def load_signed_column(
    state: SignedColumnState,
    expert: int,
    coordinate: int,
    column: SignedColumnRecord,
    *,
    expected_checksum: str,
) -> SignedColumnState:
    """Load one authenticated signed column and refine every margin interval."""

    expert_id = int(expert)
    coordinate_id = int(coordinate)
    if not (0 <= expert_id < state.coefficients.shape[0]):
        raise IndexError("expert index is out of range")
    if not (0 <= coordinate_id < state.coefficients.shape[1]):
        raise IndexError("coordinate index is out of range")
    if not state.remaining[expert_id, coordinate_id]:
        raise ValueError("signed column was already loaded")
    if not isinstance(column, SignedColumnRecord):
        raise TypeError("deployment column loads require a SignedColumnRecord")
    if (
        column.model_sha256 != state.model_sha256
        or column.candidate_id != state.candidate_id
        or column.expert_id != expert_id
        or column.coordinate_id != coordinate_id
    ):
        raise ColumnMetadataError("signed column record identity mismatch")
    values = column.nominal
    if values.size != state.partial_lower.size:
        raise ValueError("signed column has the wrong vocabulary length")
    digest = column.checksum
    if digest != str(expected_checksum):
        raise ColumnMetadataError("signed column checksum mismatch")
    allowed = state.absolute_column_upper[expert_id, coordinate_id]
    endpoint_magnitude = np.maximum(np.abs(column.lower), np.abs(column.upper))
    if np.any(endpoint_magnitude > allowed):
        first = int(np.flatnonzero(endpoint_magnitude > allowed)[0])
        raise ColumnMetadataError(
            f"signed column exceeds its outward magnitude at vocabulary row {first}"
        )

    coefficient_lower = state.coefficient_lower[expert_id, coordinate_id]
    coefficient_upper = state.coefficient_upper[expert_id, coordinate_id]
    products = np.stack(
        (
            coefficient_lower * column.lower,
            coefficient_lower * column.upper,
            coefficient_upper * column.lower,
            coefficient_upper * column.upper,
        )
    )
    product_lower = np.min(_down(products), axis=0)
    product_upper = np.max(_up(products), axis=0)
    lower = _down(state.partial_lower + product_lower)
    upper = _up(state.partial_upper + product_upper)
    remaining = state.remaining.copy()
    remaining[expert_id, coordinate_id] = False
    return SignedColumnState(
        partial_lower=lower,
        partial_upper=upper,
        absolute_column_upper=state.absolute_column_upper,
        coefficients=state.coefficients,
        coefficient_lower=state.coefficient_lower,
        coefficient_upper=state.coefficient_upper,
        remaining=remaining,
        model_sha256=state.model_sha256,
        candidate_id=state.candidate_id,
        loaded=state.loaded + ((expert_id, coordinate_id),),
        checksums=state.checksums + (digest,),
    )


@dataclass(frozen=True)
class ColumnRefinementStep:
    columns_loaded: int
    last_column: tuple[int, int] | None
    survivor_ids: tuple[int, ...]
    lower: np.ndarray
    upper: np.ndarray


def run_progressive_columns(
    base_margin: object,
    signed_columns: object,
    absolute_column_upper: object,
    coefficients: object,
    order: Sequence[tuple[int, int]],
    *,
    competitor_ids: Sequence[int] | None = None,
    checkpoints: Iterable[int] | None = None,
    model_sha256: str = "0" * 64,
    candidate_id: int = 0,
) -> tuple[SignedColumnState, tuple[ColumnRefinementStep, ...]]:
    """Controlled dense loader used to validate the production streaming API."""

    columns = _finite_array(signed_columns, name="signed_columns", ndim=3)
    metadata = _finite_array(
        absolute_column_upper, name="absolute_column_upper", ndim=3
    )
    if columns.shape != metadata.shape:
        raise ValueError("signed columns and metadata must share one shape")
    coefficient_values = _finite_array(coefficients, name="coefficients", ndim=2)
    state = initialize_refinement(
        base_margin,
        metadata,
        coefficient_values,
        coefficient_lower=_down(coefficient_values),
        coefficient_upper=_up(coefficient_values),
        model_sha256=model_sha256,
        candidate_id=candidate_id,
    )
    vocabulary = state.partial_lower.size
    ids = (
        np.arange(vocabulary, dtype=np.int64)
        if competitor_ids is None
        else np.asarray(competitor_ids, dtype=np.int64)
    )
    if ids.shape != (vocabulary,) or len(set(ids.tolist())) != vocabulary:
        raise ValueError("competitor_ids must be unique and vocabulary-aligned")
    selected = set(range(1, len(order) + 1)) if checkpoints is None else {
        int(value) for value in checkpoints
    }
    if any(value < 0 or value > len(order) for value in selected):
        raise ValueError("a checkpoint is outside the schedule")
    steps: list[ColumnRefinementStep] = []
    if 0 in selected:
        mask = state.survivor_mask()
        steps.append(
            ColumnRefinementStep(0, None, tuple(map(int, ids[mask])), state.lower, state.upper)
        )
    for count, (expert, coordinate) in enumerate(order, start=1):
        record = build_signed_column_record(
            columns[int(expert), int(coordinate)],
            columns[int(expert), int(coordinate)],
            columns[int(expert), int(coordinate)],
            model_sha256=model_sha256,
            candidate_id=candidate_id,
            expert_id=int(expert),
            coordinate_id=int(coordinate),
        )
        state = load_signed_column(
            state,
            expert,
            coordinate,
            record,
            expected_checksum=record.checksum,
        )
        if count in selected:
            mask = state.survivor_mask()
            steps.append(
                ColumnRefinementStep(
                    count,
                    (int(expert), int(coordinate)),
                    tuple(map(int, ids[mask])),
                    state.lower,
                    state.upper,
                )
            )
    return state, tuple(steps)


__all__ = [
    "ColumnMetadataError",
    "ColumnRefinementStep",
    "SignedColumnState",
    "SignedColumnRecord",
    "build_signed_column_record",
    "column_checksum",
    "initialize_refinement",
    "load_signed_column",
    "run_progressive_columns",
    "runtime_coefficients",
    "runtime_coefficient_intervals",
    "schedule_by_runtime_magnitude",
]

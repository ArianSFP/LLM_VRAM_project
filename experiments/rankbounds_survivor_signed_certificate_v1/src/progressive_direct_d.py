"""Fail-closed, interval-complete direct-D proof-row refinement.

The deployment record is constructed from authenticated folded-output rows
``G[d]``, ``G[j]`` and an authenticated final-down residual matrix ``R_e``.
Every real operation used to form

    D_e,d,j = R_e.T @ (G[d] - G[j])

is enclosed with directed binary64 interval arithmetic.  Records are sealed to
the model, candidate, competitor, expert and source-array hashes.  Evaluation
requires the caller to state those identities again, which makes a candidate /
competitor swap fail closed.

Raw-row construction remains available only for deterministic controlled
tests.  Such records and their intervals are explicitly ineligible to issue a
deployment certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Mapping, Sequence

import numpy as np


DIRECT_D_BITS = (4, 6, 8, 12, 16)
DIRECT_D_STAGES = ("D4", "D6", "D8", "D12", "D16", "DEXACT")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class DirectDContainmentError(ArithmeticError):
    """Raised when a claimed direct-D enclosure is inconsistent."""


class DeploymentSealError(PermissionError):
    """Raised when an unsealed or identity-mismatched row reaches deployment."""


def _vector(value: object, *, name: str, copy: bool = False) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector")
    result = np.array(result, dtype=np.float64, order="C", copy=copy)
    return result


def _matrix(value: object, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite matrix")
    return np.ascontiguousarray(result)


def _freeze(array: np.ndarray) -> np.ndarray:
    result = np.array(array, dtype=np.float64, order="C", copy=True)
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


def _directed_product(first: float, second: float) -> tuple[float, float]:
    """Enclose the exact-real product of two finite binary64 values."""

    if not math.isfinite(first) or not math.isfinite(second):
        raise ValueError("directed product operands must be finite")
    if first == 0.0 or second == 0.0:
        return 0.0, 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        nominal = float(np.float64(first) * np.float64(second))
    if not math.isfinite(nominal):
        raise OverflowError("directed product overflowed binary64")
    return _down_scalar(nominal), _up_scalar(nominal)


def _directed_add(
    first: tuple[float, float], second: tuple[float, float]
) -> tuple[float, float]:
    with np.errstate(over="ignore", invalid="ignore"):
        low = float(np.float64(first[0]) + np.float64(second[0]))
        high = float(np.float64(first[1]) + np.float64(second[1]))
    if not math.isfinite(low) or not math.isfinite(high):
        raise OverflowError("directed interval addition overflowed binary64")
    if first[0] == 0.0 and second[0] == 0.0:
        lower = 0.0
    else:
        lower = _down_scalar(low)
    if first[1] == 0.0 and second[1] == 0.0:
        upper = 0.0
    else:
        upper = _up_scalar(high)
    return lower, upper


def dot_interval(left: object, right: object) -> tuple[float, float]:
    """Enclose the exact-real dot of finite binary64 operands.

    Each product and every accumulation step is rounded outward.  This avoids
    the unsafe ``gamma_n * fl(sum(abs(products)))`` shortcut, including its
    subnormal and cancellation edge cases.
    """

    a = _vector(left, name="left")
    b = _vector(right, name="right")
    if a.shape != b.shape:
        raise ValueError("dot operands have different dimensions")
    interval = (0.0, 0.0)
    for first, second in zip(a, b, strict=True):
        interval = _directed_add(
            interval, _directed_product(float(first), float(second))
        )
    return interval


def _interval_dot(
    coefficient_lower: np.ndarray,
    coefficient_upper: np.ndarray,
    activation: np.ndarray,
) -> tuple[float, float]:
    """Enclose ``sum_i coefficient_i * activation_i`` componentwise."""

    if coefficient_lower.shape != coefficient_upper.shape or activation.shape != coefficient_lower.shape:
        raise ValueError("interval-dot dimensions differ")
    if np.any(coefficient_lower > coefficient_upper):
        raise DirectDContainmentError("coefficient interval has negative width")
    total = (0.0, 0.0)
    for lower, upper, value in zip(
        coefficient_lower, coefficient_upper, activation, strict=True
    ):
        scalar = float(value)
        if scalar == 0.0:
            term = (0.0, 0.0)
        elif scalar > 0.0:
            term = (
                _directed_product(float(lower), scalar)[0],
                _directed_product(float(upper), scalar)[1],
            )
        else:
            term = (
                _directed_product(float(upper), scalar)[0],
                _directed_product(float(lower), scalar)[1],
            )
        total = _directed_add(total, term)
    return total


def canonical_array_sha256(value: object) -> str:
    """Hash shape plus canonical little-endian binary64 payload."""

    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("cannot authenticate a nonfinite array")
    payload = np.ascontiguousarray(array.astype("<f8", copy=False))
    header = json.dumps(
        {"dtype": "<f8", "shape": list(payload.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(b"\0")
    digest.update(payload.tobytes(order="C"))
    return digest.hexdigest()


def _validated_sha256(value: str, *, name: str) -> str:
    result = str(value).lower()
    if _SHA256.fullmatch(result) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return result


@dataclass(frozen=True)
class DirectDIdentity:
    """Authenticated identity of one candidate-minus-competitor expert row."""

    model_sha256: str
    candidate_id: int
    competitor_id: int
    expert_id: int
    candidate_row_sha256: str
    competitor_row_sha256: str
    residual_matrix_sha256: str
    direction: str = "candidate_minus_competitor"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "model_sha256", _validated_sha256(self.model_sha256, name="model_sha256")
        )
        for field in (
            "candidate_row_sha256",
            "competitor_row_sha256",
            "residual_matrix_sha256",
        ):
            object.__setattr__(
                self, field, _validated_sha256(getattr(self, field), name=field)
            )
        if isinstance(self.candidate_id, bool) or int(self.candidate_id) < 0:
            raise ValueError("candidate_id must be a nonnegative integer")
        if isinstance(self.competitor_id, bool) or int(self.competitor_id) < 0:
            raise ValueError("competitor_id must be a nonnegative integer")
        if isinstance(self.expert_id, bool) or int(self.expert_id) < 0:
            raise ValueError("expert_id must be a nonnegative integer")
        object.__setattr__(self, "candidate_id", int(self.candidate_id))
        object.__setattr__(self, "competitor_id", int(self.competitor_id))
        object.__setattr__(self, "expert_id", int(self.expert_id))
        if self.candidate_id == self.competitor_id:
            raise ValueError("candidate and competitor must differ")
        if self.direction != "candidate_minus_competitor":
            raise ValueError("only candidate-minus-competitor direct-D rows are valid")

    def metadata(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_row_sha256": self.candidate_row_sha256,
            "competitor_id": self.competitor_id,
            "competitor_row_sha256": self.competitor_row_sha256,
            "direction": self.direction,
            "expert_id": self.expert_id,
            "model_sha256": self.model_sha256,
            "residual_matrix_sha256": self.residual_matrix_sha256,
        }


@dataclass(frozen=True)
class QuantizedDirectDRow:
    bits: int
    codes: np.ndarray
    scale: float
    decoded: np.ndarray
    error_upper: np.ndarray

    def __post_init__(self) -> None:
        if int(self.bits) not in DIRECT_D_BITS:
            raise ValueError("unsupported direct-D precision")
        codes = np.array(self.codes, copy=True)
        decoded = _freeze(_vector(self.decoded, name="decoded"))
        error = _freeze(_vector(self.error_upper, name="error_upper"))
        if codes.ndim != 1 or codes.shape != decoded.shape or error.shape != decoded.shape:
            raise ValueError("quantized direct-D arrays are inconsistent")
        if not np.isfinite(self.scale) or self.scale < 0.0 or np.any(error < 0.0):
            raise ValueError("quantized direct-D scale/error is invalid")
        qmax = (1 << (int(self.bits) - 1)) - 1
        if np.any(codes < -qmax) or np.any(codes > qmax):
            raise ValueError("direct-D code is outside the signed precision")
        codes.flags.writeable = False
        object.__setattr__(self, "bits", int(self.bits))
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "decoded", decoded)
        object.__setattr__(self, "error_upper", error)


def _distance_up(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.abs(first - second)
    result = np.where(first == second, 0.0, _up(result))
    if not np.all(np.isfinite(result)):
        raise OverflowError("interval distance overflowed")
    return result


def _quantize_interval_row(
    centre: np.ndarray,
    coefficient_lower: np.ndarray,
    coefficient_upper: np.ndarray,
    bits: int,
) -> QuantizedDirectDRow:
    precision = int(bits)
    if precision not in DIRECT_D_BITS:
        raise ValueError(f"bits must be one of {DIRECT_D_BITS}")
    qmax = (1 << (precision - 1)) - 1
    maximum = float(np.max(np.abs(centre), initial=0.0))
    scale = 0.0 if maximum == 0.0 else _up_scalar(maximum / qmax)
    if scale == 0.0:
        codes = np.zeros(centre.size, dtype=np.int8)
        decoded = np.zeros_like(centre)
    else:
        wide_codes = np.clip(np.rint(centre / scale), -qmax, qmax).astype(np.int64)
        dtype = np.int8 if precision <= 8 else np.int16
        codes = wide_codes.astype(dtype)
        decoded = codes.astype(np.float64) * scale
    error = np.maximum(
        _distance_up(decoded, coefficient_lower),
        _distance_up(coefficient_upper, decoded),
    )
    error[(coefficient_lower == decoded) & (coefficient_upper == decoded)] = 0.0
    reconstructed_lower = np.where(error == 0.0, decoded, _down(decoded - error))
    reconstructed_upper = np.where(error == 0.0, decoded, _up(decoded + error))
    if np.any(coefficient_lower < reconstructed_lower) or np.any(
        coefficient_upper > reconstructed_upper
    ):
        raise DirectDContainmentError("constructed coefficient enclosure failed")
    return QuantizedDirectDRow(precision, codes, scale, decoded, error)


def quantize_direct_d_row(row: object, bits: int) -> QuantizedDirectDRow:
    """Controlled helper for an exact binary64 row (not a sealed record)."""

    exact = _vector(row, name="row")
    return _quantize_interval_row(exact, exact, exact, bits)


def _record_payload_sha256(
    identity: DirectDIdentity,
    lower: np.ndarray,
    upper: np.ndarray,
    quantized: Mapping[int, QuantizedDirectDRow],
) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps(identity.metadata(), sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
    )
    for name, value in (("lower", lower), ("upper", upper)):
        digest.update(name.encode("ascii"))
        digest.update(canonical_array_sha256(value).encode("ascii"))
    for bits in sorted(quantized):
        row = quantized[bits]
        digest.update(f"D{bits}:{row.scale.hex()}:".encode("ascii"))
        digest.update(np.ascontiguousarray(row.codes).tobytes())
        digest.update(canonical_array_sha256(row.decoded).encode("ascii"))
        digest.update(canonical_array_sha256(row.error_upper).encode("ascii"))
    return digest.hexdigest()


@dataclass(frozen=True)
class NestedDirectDRow:
    exact: np.ndarray
    quantized: Mapping[int, QuantizedDirectDRow]
    coefficient_lower: np.ndarray | None = None
    coefficient_upper: np.ndarray | None = None
    identity: DirectDIdentity | None = None
    payload_sha256: str | None = None

    def __post_init__(self) -> None:
        exact = _freeze(_vector(self.exact, name="exact"))
        lower = exact if self.coefficient_lower is None else _freeze(
            _vector(self.coefficient_lower, name="coefficient_lower")
        )
        upper = exact if self.coefficient_upper is None else _freeze(
            _vector(self.coefficient_upper, name="coefficient_upper")
        )
        if lower.shape != exact.shape or upper.shape != exact.shape:
            raise ValueError("direct-D coefficient interval dimensions differ")
        if np.any(lower > upper) or np.any(exact < lower) or np.any(exact > upper):
            raise DirectDContainmentError("invalid direct-D coefficient interval")
        rows = dict(self.quantized)
        if not rows:
            raise ValueError("at least one quantized direct-D stage is required")
        for bits, row in rows.items():
            if int(bits) != row.bits or row.decoded.shape != exact.shape:
                raise ValueError("nested direct-D stage identity/dimensions differ")
            row_lower = np.where(
                row.error_upper == 0.0,
                row.decoded,
                _down(row.decoded - row.error_upper),
            )
            row_upper = np.where(
                row.error_upper == 0.0,
                row.decoded,
                _up(row.decoded + row.error_upper),
            )
            if np.any(lower < row_lower) or np.any(upper > row_upper):
                raise DirectDContainmentError(f"D{bits} coefficient tail is too small")
        if self.identity is None:
            if self.payload_sha256 is not None:
                raise DeploymentSealError("an unbound payload digest is not a deployment seal")
            payload = None
        else:
            computed = _record_payload_sha256(self.identity, lower, upper, rows)
            if self.payload_sha256 is not None and self.payload_sha256 != computed:
                raise DeploymentSealError("direct-D payload checksum does not match")
            payload = computed
        object.__setattr__(self, "exact", exact)
        object.__setattr__(self, "coefficient_lower", lower)
        object.__setattr__(self, "coefficient_upper", upper)
        object.__setattr__(self, "quantized", rows)
        object.__setattr__(self, "payload_sha256", payload)

    @property
    def sealed(self) -> bool:
        return self.identity is not None and self.payload_sha256 is not None


def build_nested_direct_d_row(
    row: object,
    *,
    precisions: Sequence[int] = DIRECT_D_BITS,
    controlled: bool = False,
) -> NestedDirectDRow:
    """Build an unsealed raw-row record for controlled tests only."""

    if not controlled:
        raise DeploymentSealError(
            "raw direct-D rows are controlled-only; use "
            "build_authenticated_direct_d_row for deployment"
        )
    exact = _vector(row, name="row")
    unique = tuple(dict.fromkeys(int(bits) for bits in precisions))
    if not unique or tuple(sorted(unique)) != unique:
        raise ValueError("direct-D precisions must be nonempty, unique and ascending")
    return NestedDirectDRow(
        exact=exact,
        coefficient_lower=exact,
        coefficient_upper=exact,
        quantized={
            bits: _quantize_interval_row(exact, exact, exact, bits) for bits in unique
        },
    )


def _direct_d_coefficients_interval(
    candidate_row: np.ndarray,
    competitor_row: np.ndarray,
    residual_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if candidate_row.shape != competitor_row.shape:
        raise ValueError("candidate and competitor folded rows differ in width")
    if residual_matrix.shape[0] != candidate_row.size:
        raise ValueError("R_e must have shape [folded_width, expert_width]")
    nominal_direction = candidate_row - competitor_row
    direction_lower = np.where(
        candidate_row == competitor_row,
        0.0,
        _down(nominal_direction),
    )
    direction_upper = np.where(
        candidate_row == competitor_row,
        0.0,
        _up(nominal_direction),
    )
    width = residual_matrix.shape[1]
    lower = np.zeros(width, dtype=np.float64)
    upper = np.zeros(width, dtype=np.float64)
    for coordinate in range(candidate_row.size):
        weights = residual_matrix[coordinate]
        lo_source = np.where(weights >= 0.0, direction_lower[coordinate], direction_upper[coordinate])
        hi_source = np.where(weights >= 0.0, direction_upper[coordinate], direction_lower[coordinate])
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            lo_nominal = weights * lo_source
            hi_nominal = weights * hi_source
        if not np.all(np.isfinite(lo_nominal)) or not np.all(np.isfinite(hi_nominal)):
            raise OverflowError("direct-D interval product overflowed")
        term_lower = np.where((weights == 0.0) | (lo_source == 0.0), 0.0, _down(lo_nominal))
        term_upper = np.where((weights == 0.0) | (hi_source == 0.0), 0.0, _up(hi_nominal))
        with np.errstate(over="ignore", invalid="ignore"):
            next_lower = lower + term_lower
            next_upper = upper + term_upper
        if not np.all(np.isfinite(next_lower)) or not np.all(np.isfinite(next_upper)):
            raise OverflowError("direct-D interval accumulation overflowed")
        lower = np.where((lower == 0.0) & (term_lower == 0.0), 0.0, _down(next_lower))
        upper = np.where((upper == 0.0) & (term_upper == 0.0), 0.0, _up(next_upper))
    # A diagnostic centre only; soundness uses lower/upper.
    centre = lower + (upper - lower) * 0.5
    centre = np.minimum(np.maximum(centre, lower), upper)
    return centre, lower, upper


def build_authenticated_direct_d_row(
    candidate_folded_row: object,
    competitor_folded_row: object,
    residual_matrix: object,
    *,
    model_sha256: str,
    candidate_id: int,
    competitor_id: int,
    expert_id: int,
    expected_candidate_row_sha256: str,
    expected_competitor_row_sha256: str,
    expected_residual_matrix_sha256: str,
    precisions: Sequence[int] = DIRECT_D_BITS,
) -> NestedDirectDRow:
    """Construct and seal an interval-complete direct-D row.

    Expected hashes must come from authenticated static metadata.  Computing a
    hash and then accepting that same newly computed value is intentionally not
    offered as a deployment shortcut.
    """

    candidate = _vector(candidate_folded_row, name="candidate_folded_row")
    competitor = _vector(competitor_folded_row, name="competitor_folded_row")
    residual = _matrix(residual_matrix, name="residual_matrix")
    expected_candidate = _validated_sha256(
        expected_candidate_row_sha256, name="expected_candidate_row_sha256"
    )
    expected_competitor = _validated_sha256(
        expected_competitor_row_sha256, name="expected_competitor_row_sha256"
    )
    expected_residual = _validated_sha256(
        expected_residual_matrix_sha256, name="expected_residual_matrix_sha256"
    )
    actual_candidate = canonical_array_sha256(candidate)
    actual_competitor = canonical_array_sha256(competitor)
    actual_residual = canonical_array_sha256(residual)
    if actual_candidate != expected_candidate:
        raise DeploymentSealError("candidate folded-row authentication failed")
    if actual_competitor != expected_competitor:
        raise DeploymentSealError("competitor folded-row authentication failed")
    if actual_residual != expected_residual:
        raise DeploymentSealError("expert residual-matrix authentication failed")
    identity = DirectDIdentity(
        model_sha256=model_sha256,
        candidate_id=candidate_id,
        competitor_id=competitor_id,
        expert_id=expert_id,
        candidate_row_sha256=actual_candidate,
        competitor_row_sha256=actual_competitor,
        residual_matrix_sha256=actual_residual,
    )
    unique = tuple(dict.fromkeys(int(bits) for bits in precisions))
    if not unique or tuple(sorted(unique)) != unique:
        raise ValueError("direct-D precisions must be nonempty, unique and ascending")
    centre, lower, upper = _direct_d_coefficients_interval(candidate, competitor, residual)
    quantized = {
        bits: _quantize_interval_row(centre, lower, upper, bits) for bits in unique
    }
    return NestedDirectDRow(
        exact=centre,
        coefficient_lower=lower,
        coefficient_upper=upper,
        quantized=quantized,
        identity=identity,
    )


def _assert_identity(record: NestedDirectDRow, expected: DirectDIdentity) -> None:
    if not record.sealed:
        raise DeploymentSealError("unsealed direct-D record cannot enter deployment")
    if record.identity != expected:
        raise DeploymentSealError("direct-D identity mismatch (including possible row swap)")
    computed = _record_payload_sha256(
        record.identity,
        record.coefficient_lower,
        record.coefficient_upper,
        record.quantized,
    )
    if computed != record.payload_sha256:
        raise DeploymentSealError("direct-D payload changed after sealing")


def verify_direct_d_record(
    record: NestedDirectDRow, expected_identity: DirectDIdentity
) -> None:
    """Verify the identity binding and payload checksum of a sealed record."""

    _assert_identity(record, expected_identity)


@dataclass(frozen=True)
class DirectDInterval:
    stage: str
    centre: float
    radius: float
    lower: float
    upper: float
    raw_lower: float
    raw_upper: float
    deployment_eligible: bool = False
    identity: DirectDIdentity | None = None

    @property
    def clears(self) -> bool:
        return self.deployment_eligible and self.lower > 0.0

    @property
    def positive_lower_margin(self) -> bool:
        """Geometric predicate; unlike ``clears`` it does not claim a certificate."""

        return self.lower > 0.0

    def contains(self, value: float) -> bool:
        return self.lower <= float(value) <= self.upper


def _interval_result(
    stage: str,
    centre: float,
    lower: float,
    upper: float,
    *,
    deployment_eligible: bool,
    identity: DirectDIdentity | None,
) -> DirectDInterval:
    if lower > upper:
        raise DirectDContainmentError("negative direct-D interval")
    if not math.isfinite(lower) or not math.isfinite(upper):
        # Infinite endpoints are a valid fail-closed enclosure, never a reason
        # to manufacture a finite midpoint or radius.
        midpoint = centre if math.isfinite(centre) else 0.0
        radius = float(np.inf)
        deployment_eligible = False
    else:
        midpoint = lower + (upper - lower) * 0.5
        if not math.isfinite(midpoint):
            midpoint = centre
        radius = _up_scalar(max(midpoint - lower, upper - midpoint))
    return DirectDInterval(
        stage,
        midpoint,
        radius,
        lower,
        upper,
        lower,
        upper,
        deployment_eligible,
        identity,
    )


def evaluate_quantized_row(
    row: QuantizedDirectDRow,
    activation: object,
    *,
    controlled: bool = False,
) -> DirectDInterval:
    """Evaluate a detached quantized row; it is never deployment eligible."""

    if not controlled:
        raise DeploymentSealError(
            "a detached quantized row has no candidate/expert seal; evaluate a nested record"
        )
    x = _vector(activation, name="activation")
    if x.shape != row.decoded.shape:
        raise ValueError("direct-D row/activation dimensions differ")
    lower_coeff = np.where(
        row.error_upper == 0.0,
        row.decoded,
        _down(row.decoded - row.error_upper),
    )
    upper_coeff = np.where(
        row.error_upper == 0.0,
        row.decoded,
        _up(row.decoded + row.error_upper),
    )
    lower, upper = _interval_dot(lower_coeff, upper_coeff, x)
    centre = float(np.dot(row.decoded, x))
    return _interval_result(
        f"D{row.bits}", centre, lower, upper,
        deployment_eligible=False, identity=None
    )


def evaluate_exact_row(
    row: object,
    activation: object,
    *,
    controlled: bool = False,
) -> DirectDInterval:
    """Evaluate a raw exact binary64 row for controlled tests only."""

    if not controlled:
        raise DeploymentSealError("raw exact rows are not authenticated deployment records")
    exact = _vector(row, name="row")
    x = _vector(activation, name="activation")
    lower, upper = dot_interval(exact, x)
    return _interval_result(
        "DEXACT", float(np.dot(exact, x)), lower, upper,
        deployment_eligible=False, identity=None
    )


def _evaluate_record_stage(
    record: NestedDirectDRow,
    activation: np.ndarray,
    stage: str,
    *,
    eligible: bool,
) -> DirectDInterval:
    if stage == "DEXACT":
        lower, upper = _interval_dot(
            record.coefficient_lower, record.coefficient_upper, activation
        )
        centre = float(np.dot(record.exact, activation))
    else:
        bits = int(stage[1:])
        row = record.quantized[bits]
        lower_coeff = np.where(
            row.error_upper == 0.0,
            row.decoded,
            _down(row.decoded - row.error_upper),
        )
        upper_coeff = np.where(
            row.error_upper == 0.0,
            row.decoded,
            _up(row.decoded + row.error_upper),
        )
        lower, upper = _interval_dot(lower_coeff, upper_coeff, activation)
        centre = float(np.dot(row.decoded, activation))
    return _interval_result(
        stage, centre, lower, upper,
        deployment_eligible=eligible, identity=record.identity if eligible else None
    )


def evaluate_nested_direct_d(
    record: NestedDirectDRow,
    activation: object,
    *,
    include_exact: bool = True,
    expected_identity: DirectDIdentity | None = None,
    controlled: bool = False,
) -> tuple[DirectDInterval, ...]:
    """Evaluate nested proof precisions and intersect their valid intervals."""

    if controlled:
        eligible = False
    else:
        if expected_identity is None:
            raise DeploymentSealError("deployment evaluation requires an expected identity")
        _assert_identity(record, expected_identity)
        eligible = True
    x = _vector(activation, name="activation")
    if x.shape != record.exact.shape:
        raise ValueError("direct-D row/activation dimensions differ")
    stages = [f"D{bits}" for bits in sorted(record.quantized)]
    if include_exact:
        stages.append("DEXACT")
    raw = [_evaluate_record_stage(record, x, stage, eligible=eligible) for stage in stages]
    result: list[DirectDInterval] = []
    active_lower = -np.inf
    active_upper = np.inf
    for interval in raw:
        lower = max(float(active_lower), interval.raw_lower)
        upper = min(float(active_upper), interval.raw_upper)
        if lower > upper:
            raise DirectDContainmentError(
                f"negative nested intersection at {interval.stage}: {lower} > {upper}"
            )
        result.append(
            _interval_result(
                interval.stage,
                interval.centre,
                lower,
                upper,
                deployment_eligible=eligible,
                identity=record.identity if eligible else None,
            )
        )
        active_lower, active_upper = lower, upper
    return tuple(result)


def _scale_interval(lower: float, upper: float, coefficient: float) -> tuple[float, float]:
    if not np.isfinite(coefficient):
        raise ValueError("routing weight must be finite")
    if coefficient == 0.0:
        return 0.0, 0.0
    if coefficient > 0.0:
        return (
            _directed_product(coefficient, lower)[0],
            _directed_product(coefficient, upper)[1],
        )
    return (
        _directed_product(coefficient, upper)[0],
        _directed_product(coefficient, lower)[1],
    )


@dataclass(frozen=True)
class SurvivorStageResult:
    stage: str
    lower: np.ndarray
    upper: np.ndarray
    survivors: tuple[int, ...]
    deployment_eligible: bool = False

    @property
    def certified(self) -> bool:
        return self.deployment_eligible and not self.survivors


def _base_intervals(
    base: np.ndarray,
    lower: object | None,
    upper: object | None,
    *,
    controlled: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if lower is None or upper is None:
        if not controlled:
            raise DeploymentSealError(
                "deployment direct-D cascade requires an outward base-margin interval"
            )
        return base.copy(), base.copy()
    lo = _vector(lower, name="base_margin_lower")
    hi = _vector(upper, name="base_margin_upper")
    if lo.shape != base.shape or hi.shape != base.shape or np.any(lo > hi):
        raise ValueError("invalid base-margin intervals")
    if np.any(base < lo) or np.any(base > hi):
        raise DirectDContainmentError("base-margin centre is outside its interval")
    return lo, hi


def evaluate_survivor_stage(
    base_margin: object,
    records: Sequence[Sequence[NestedDirectDRow]],
    weights: object,
    activations: object,
    stage: str,
    *,
    competitor_ids: Sequence[int] | None = None,
    candidate_id: int | None = None,
    expert_ids: Sequence[int] | None = None,
    model_sha256: str | None = None,
    base_margin_lower: object | None = None,
    base_margin_upper: object | None = None,
    controlled: bool = False,
) -> SurvivorStageResult:
    """Evaluate one direct-D precision over all supplied survivor/expert rows."""

    base = _vector(base_margin, name="base_margin")
    base_lo, base_hi = _base_intervals(
        base, base_margin_lower, base_margin_upper, controlled=controlled
    )
    w = _vector(weights, name="weights")
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != w.size or not np.all(np.isfinite(x)):
        raise ValueError("activations must be finite [expert, coordinate]")
    if len(records) != base.size:
        raise ValueError("one direct-D record family is required per competitor")
    ids = tuple(range(base.size)) if competitor_ids is None else tuple(map(int, competitor_ids))
    if len(ids) != base.size or len(set(ids)) != len(ids):
        raise ValueError("competitor IDs must be unique and aligned")
    stage_name = str(stage).upper()
    if stage_name not in DIRECT_D_STAGES:
        raise ValueError("unknown direct-D stage")
    if not controlled:
        if candidate_id is None or expert_ids is None or model_sha256 is None:
            raise DeploymentSealError(
                "deployment cascade requires model/candidate/competitor/expert identities"
            )
        expected_model = _validated_sha256(model_sha256, name="model_sha256")
        experts = tuple(map(int, expert_ids))
        if len(experts) != w.size or len(set(experts)) != len(experts):
            raise ValueError("expert IDs must be unique and aligned")
    else:
        expected_model = ""
        experts = tuple(range(w.size))
    lower_values = np.empty(base.size, dtype=np.float64)
    upper_values = np.empty(base.size, dtype=np.float64)
    for competitor, family in enumerate(records):
        if len(family) != w.size:
            raise ValueError("one direct-D row is required per selected expert")
        interval = (float(base_lo[competitor]), float(base_hi[competitor]))
        for expert, record in enumerate(family):
            if record.exact.shape != (x.shape[1],):
                raise ValueError("direct-D record width differs from activation width")
            if not controlled:
                identity = record.identity
                if identity is None:
                    raise DeploymentSealError("unsealed survivor record")
                expected = DirectDIdentity(
                    model_sha256=expected_model,
                    candidate_id=int(candidate_id),
                    competitor_id=ids[competitor],
                    expert_id=experts[expert],
                    candidate_row_sha256=identity.candidate_row_sha256,
                    competitor_row_sha256=identity.competitor_row_sha256,
                    residual_matrix_sha256=identity.residual_matrix_sha256,
                )
                _assert_identity(record, expected)
            row_interval = _evaluate_record_stage(
                record, x[expert], stage_name, eligible=not controlled
            )
            interval = _directed_add(
                interval,
                _scale_interval(row_interval.lower, row_interval.upper, float(w[expert])),
            )
        lower_values[competitor], upper_values[competitor] = interval
    survivors = tuple(ids[index] for index in np.flatnonzero(lower_values <= 0.0))
    return SurvivorStageResult(
        stage_name, lower_values, upper_values, survivors, not controlled
    )


def progressive_survivor_direct_d(
    base_margin: object,
    records: Sequence[Sequence[NestedDirectDRow]],
    weights: object,
    activations: object,
    *,
    stages: Sequence[str] = DIRECT_D_STAGES,
    competitor_ids: Sequence[int] | None = None,
    candidate_id: int | None = None,
    expert_ids: Sequence[int] | None = None,
    model_sha256: str | None = None,
    base_margin_lower: object | None = None,
    base_margin_upper: object | None = None,
    controlled: bool = False,
) -> tuple[SurvivorStageResult, ...]:
    """Run the nested survivor cascade, preserving fail-closed eligibility."""

    requested = tuple(str(stage).upper() for stage in stages)
    indices = [DIRECT_D_STAGES.index(stage) for stage in requested]
    if indices != sorted(indices) or len(indices) != len(set(indices)):
        raise ValueError("direct-D stages must be unique and ordered")
    active_lower: np.ndarray | None = None
    active_upper: np.ndarray | None = None
    ids = None if competitor_ids is None else tuple(map(int, competitor_ids))
    output: list[SurvivorStageResult] = []
    for stage in requested:
        raw = evaluate_survivor_stage(
            base_margin,
            records,
            weights,
            activations,
            stage,
            competitor_ids=ids,
            candidate_id=candidate_id,
            expert_ids=expert_ids,
            model_sha256=model_sha256,
            base_margin_lower=base_margin_lower,
            base_margin_upper=base_margin_upper,
            controlled=controlled,
        )
        if active_lower is None:
            active_lower = raw.lower.copy()
            active_upper = raw.upper.copy()
        else:
            active_lower = np.maximum(active_lower, raw.lower)
            active_upper = np.minimum(active_upper, raw.upper)
            invalid = active_lower > active_upper
            if np.any(invalid):
                first = int(np.flatnonzero(invalid)[0])
                raise DirectDContainmentError(
                    f"negative survivor interval intersection at row {first}"
                )
        resolved_ids = tuple(range(active_lower.size)) if ids is None else ids
        survivors = tuple(
            resolved_ids[index] for index in np.flatnonzero(active_lower <= 0.0)
        )
        output.append(
            SurvivorStageResult(
                stage, active_lower.copy(), active_upper.copy(), survivors, raw.deployment_eligible
            )
        )
        if not survivors:
            break
    return tuple(output)


__all__ = [
    "DIRECT_D_BITS",
    "DIRECT_D_STAGES",
    "DeploymentSealError",
    "DirectDContainmentError",
    "DirectDIdentity",
    "DirectDInterval",
    "NestedDirectDRow",
    "QuantizedDirectDRow",
    "SurvivorStageResult",
    "build_authenticated_direct_d_row",
    "build_nested_direct_d_row",
    "canonical_array_sha256",
    "dot_interval",
    "evaluate_exact_row",
    "evaluate_nested_direct_d",
    "evaluate_quantized_row",
    "evaluate_survivor_stage",
    "progressive_survivor_direct_d",
    "quantize_direct_d_row",
    "verify_direct_d_record",
]

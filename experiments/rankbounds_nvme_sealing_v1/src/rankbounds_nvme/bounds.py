"""Float64 mathematical-reference rank bounds and exact-row fallback."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
from typing import Iterable

import numpy as np

from .rounding import SealResult, seal_intervals, target_dtype


FLOAT64_EPS = np.finfo(np.float64).eps
FLOAT64_MIN_SUBNORMAL = float(np.nextafter(0.0, 1.0))


def gamma(operations: int) -> float:
    """Standard floating-point error factor n*u/(1-n*u)."""

    if operations <= 0:
        return 0.0
    product = Fraction(operations) * Fraction.from_float(FLOAT64_EPS)
    if product >= 1:
        raise ValueError("operation count too large for gamma bound")
    exact = product / (1 - product)
    return float(np.nextafter(float(exact), np.inf))


def outward_nonnegative(values: np.ndarray | float) -> np.ndarray:
    return np.nextafter(np.maximum(np.asarray(values, dtype=np.float64), 0.0), np.inf)


def nonnegative_sum_upper(
    *values: np.ndarray | float,
) -> np.ndarray:
    """Add nonnegative float64 inputs, rounding upward after every addition."""

    if not values:
        raise ValueError("at least one addend is required")
    operands = np.broadcast_arrays(
        *(np.asarray(value, dtype=np.float64) for value in values)
    )
    if any(np.any(value < 0) or np.any(np.isnan(value)) for value in operands):
        raise ValueError("upper-bound addends must be nonnegative")
    result = operands[0].copy()
    for value in operands[1:]:
        with np.errstate(over="ignore"):
            summed = result + value
            result = np.where(
                (result == 0) & (value == 0),
                0.0,
                np.nextafter(summed, np.inf),
            )
    return result


def nonnegative_product_upper(
    *values: np.ndarray | float,
) -> np.ndarray:
    """Multiply nonnegative float64 inputs, rounding upward after every product."""

    if not values:
        raise ValueError("at least one factor is required")
    operands = np.broadcast_arrays(
        *(np.asarray(value, dtype=np.float64) for value in values)
    )
    if any(np.any(value < 0) or np.any(np.isnan(value)) for value in operands):
        raise ValueError("upper-bound factors must be nonnegative")
    result = operands[0].copy()
    for value in operands[1:]:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            product = result * value
            finite_zero = (
                ((result == 0) & np.isfinite(value))
                | ((value == 0) & np.isfinite(result))
            )
            indeterminate_upper = (
                ((result == 0) & np.isinf(value))
                | ((value == 0) & np.isinf(result))
            )
            result = np.where(
                finite_zero,
                0.0,
                np.where(
                    indeterminate_upper,
                    np.inf,
                    np.nextafter(product, np.inf),
                ),
            )
    return result


def _underflow_allowance(operations: int) -> float:
    """Conservative absolute allowance for gradual-underflow roundings."""

    if operations <= 0:
        return 0.0
    return float(
        nonnegative_product_upper(
            FLOAT64_MIN_SUBNORMAL, float(operations)
        )
    )


def _nonnegative_reduction_upper(
    values: np.ndarray, *, axis: int
) -> np.ndarray:
    """Upper-bound an axis sum, including normal and underflow errors."""

    a = np.asarray(values, dtype=np.float64)
    if np.any(a < 0) or np.any(np.isnan(a)):
        raise ValueError("upper-bound reduction inputs must be nonnegative")
    count = a.shape[axis]
    if count == 0:
        return np.zeros(np.delete(a.shape, axis), dtype=np.float64)
    result = np.sum(a, axis=axis, dtype=np.float64)
    relative = nonnegative_product_upper(
        np.maximum(result, 0.0),
        nonnegative_sum_upper(1.0, gamma(count + 1)),
    )
    upper = nonnegative_sum_upper(
        relative, _underflow_allowance(count + 1)
    )
    all_zero = np.all(a == 0, axis=axis)
    return np.where(all_zero, 0.0, upper)


def nonnegative_matvec_upper(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(vector, dtype=np.float64)
    if np.any(a < 0) or np.any(b < 0):
        raise ValueError("upper-bound dot inputs must be nonnegative")
    if a.ndim != 2 or b.ndim != 1 or a.shape[1] != b.shape[0]:
        raise ValueError("incompatible matrix/vector shapes")
    result = a @ b
    factor = nonnegative_sum_upper(1.0, gamma(2 * a.shape[1] + 1))
    relative = nonnegative_product_upper(np.maximum(result, 0.0), factor)
    upper = nonnegative_sum_upper(
        relative, _underflow_allowance(2 * a.shape[1] + 1)
    )
    return np.where(np.all((a == 0) | (b == 0), axis=1), 0.0, upper)


def row_norm_upper(matrix: np.ndarray) -> np.ndarray:
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("row_norm_upper expects a matrix")
    absolute = np.abs(a)
    width = a.shape[1]
    if width == 0:
        return np.zeros(a.shape[0], dtype=np.float64)
    scale = np.max(absolute, axis=1)
    infinite = np.isinf(scale)
    safe_scale = np.where((scale > 0) & ~infinite, scale, 1.0)
    normalized = absolute / safe_scale[:, np.newaxis]
    normalized = np.where(
        absolute == 0.0, 0.0, np.nextafter(normalized, np.inf)
    )
    squares = nonnegative_product_upper(normalized, normalized)
    square_sum = _nonnegative_reduction_upper(squares, axis=1)
    root = np.nextafter(np.sqrt(square_sum), np.inf)
    result = nonnegative_product_upper(scale, root)
    result = np.where(scale == 0, 0.0, result)
    return np.where(infinite, np.inf, result)


def vector_norm_upper(vector: np.ndarray) -> float:
    x = np.asarray(vector, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("vector_norm_upper expects a vector")
    if x.size == 0:
        return 0.0
    return float(row_norm_upper(x[np.newaxis, :])[0])


def orthonormalize(
    candidates: np.ndarray,
    against: np.ndarray | None = None,
    *,
    tolerance: float = 1e-12,
) -> np.ndarray:
    """Return deterministic orthonormal columns, optionally against a prefix."""

    x = np.asarray(candidates, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("candidates must be a matrix with column directions")
    if against is not None:
        prefix = np.asarray(against, dtype=np.float64)
        if prefix.ndim != 2 or prefix.shape[0] != x.shape[0]:
            raise ValueError("against basis has incompatible shape")
        x = x - prefix @ (prefix.T @ x)
        x = x - prefix @ (prefix.T @ x)
    q, r = np.linalg.qr(x, mode="reduced")
    diagonal = np.abs(np.diag(r))
    keep = diagonal > tolerance
    q = q[:, keep]
    if q.size:
        pivots = np.argmax(np.abs(q), axis=0)
        signs = np.sign(q[pivots, np.arange(q.shape[1])])
        signs[signs == 0] = 1
        q = q * signs
    if against is not None and q.size:
        q = q - prefix @ (prefix.T @ q)
        q, _ = np.linalg.qr(q, mode="reduced")
    assert_orthonormal(q, against=against, tolerance=max(tolerance, 1e-11))
    return q


def assert_orthonormal(
    basis: np.ndarray,
    *,
    against: np.ndarray | None = None,
    tolerance: float = 1e-10,
) -> None:
    p = np.asarray(basis, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("basis must be two-dimensional")
    if p.shape[1]:
        error = np.max(np.abs(p.T @ p - np.eye(p.shape[1])))
        if error > tolerance:
            raise ValueError(f"basis orthogonality error {error} exceeds {tolerance}")
    if against is not None and p.shape[1]:
        prefix = np.asarray(against, dtype=np.float64)
        cross = np.max(np.abs(prefix.T @ p)) if prefix.shape[1] else 0.0
        if cross > tolerance:
            raise ValueError(f"path cross-orthogonality error {cross} exceeds {tolerance}")


@dataclass(frozen=True)
class QuantizedCoefficients:
    decoded: np.ndarray
    error: np.ndarray
    bits: int
    row_scales: np.ndarray | None
    payload_bytes: int
    scale_bytes: int

    @property
    def encoded_bytes(self) -> int:
        return self.payload_bytes + self.scale_bytes


def quantize_coefficients(coefficients: np.ndarray, bits: int) -> QuantizedCoefficients:
    a = np.asarray(coefficients, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("coefficients must be a matrix")
    if not np.all(np.isfinite(a)):
        raise ValueError("coefficients must be finite")
    rows, columns = a.shape
    if bits == 64:
        return QuantizedCoefficients(
            decoded=a.copy(),
            error=np.zeros_like(a),
            bits=bits,
            row_scales=None,
            payload_bytes=rows * columns * 8,
            scale_bytes=0,
        )
    if bits == 32:
        with np.errstate(over="ignore"):
            decoded = a.astype(np.float32).astype(np.float64)
        if not np.all(np.isfinite(decoded)):
            raise ValueError(
                "coefficient metadata is not representable in float32"
            )
        error = outward_nonnegative(np.abs(a - decoded))
        return QuantizedCoefficients(
            decoded=decoded,
            error=error,
            bits=bits,
            row_scales=None,
            payload_bytes=rows * columns * 4,
            scale_bytes=0,
        )
    if bits not in (4, 8, 16):
        raise ValueError("coefficient precision must be 4, 8, 16, 32, or 64")
    qmax = (1 << (bits - 1)) - 1
    maxima = np.max(np.abs(a), axis=1) if columns else np.zeros(rows)
    ideal_scales = np.where(maxima == 0, 1.0, maxima / qmax)
    stored_scales = ideal_scales.astype(np.float32)
    safe_scales = stored_scales.astype(np.float64)
    if np.any(np.isinf(safe_scales)):
        raise ValueError("coefficient row scale is not representable in float32")
    encoded = np.zeros_like(a)
    representable = safe_scales != 0
    if np.any(representable):
        encoded[representable] = np.rint(
            a[representable] / safe_scales[representable, np.newaxis]
        )
        encoded[representable] = np.clip(
            encoded[representable], -qmax, qmax
        )
    decoded = encoded * safe_scales[:, np.newaxis]
    error = outward_nonnegative(np.abs(a - decoded))
    return QuantizedCoefficients(
        decoded=decoded,
        error=error,
        bits=bits,
        row_scales=stored_scales,
        payload_bytes=(rows * columns * bits + 7) // 8,
        scale_bytes=rows * 4,
    )


@dataclass(frozen=True)
class RankBoundResult:
    cumulative_rank: int
    coefficient_precision: int
    y0: np.ndarray
    centre: np.ndarray
    coefficient_error: np.ndarray
    tail_error: np.ndarray
    arithmetic_error: np.ndarray
    backend_error: np.ndarray
    radius: np.ndarray
    rho: np.ndarray
    x_perp_norm: float
    seal: SealResult
    beta: np.ndarray
    metadata_bytes: int
    target: np.dtype
    w0_sha256: str
    residual_sha256: str
    activation_sha256: str

    @property
    def unresolved(self) -> np.ndarray:
        return ~self.seal.sealed


def _matvec_rounding_error(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    absolute_matrix = np.abs(matrix)
    absolute_vector = np.abs(vector)
    products = nonnegative_matvec_upper(absolute_matrix, absolute_vector)
    operations = 2 * matrix.shape[1] + 1
    bound = nonnegative_sum_upper(
        nonnegative_product_upper(gamma(operations), products),
        _underflow_allowance(operations),
    )
    # A dot product whose every exact product is zero has exact real value
    # zero.  Its floating-point evaluation also performs only signed-zero
    # products and additions, so no magnitude error is possible.  Retaining
    # the generic underflow allowance here is sound but needlessly destroys
    # the unique signed-zero rounding cell for structurally zero model rows.
    exact_zero = np.all(
        (absolute_matrix == 0.0) | (absolute_vector[np.newaxis, :] == 0.0),
        axis=1,
    )
    return np.where(exact_zero, 0.0, bound)


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode("ascii"))
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _matrix_product_error(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    absolute_left = np.abs(left)
    absolute_right = np.abs(right)
    products = nonnegative_matrix_product_upper(absolute_left, absolute_right)
    operations = 2 * left.shape[1] + 1
    bound = nonnegative_sum_upper(
        nonnegative_product_upper(gamma(operations), products),
        _underflow_allowance(operations),
    )
    # Boolean matrix multiplication is the any-overlap test for nonzero
    # factors and avoids materialising a rows x inner x columns mask.
    exact_zero = ~(
        (absolute_left != 0.0) @ (absolute_right != 0.0)
    )
    return np.where(exact_zero, 0.0, bound)


def orthogonality_defect_upper(basis: np.ndarray) -> float:
    """Conservative Frobenius upper bound for ``||P.T @ P - I||_2``."""

    p = np.asarray(basis, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("basis must be two-dimensional")
    rank = p.shape[1]
    if rank == 0:
        return 0.0
    identity = np.eye(rank, dtype=np.float64)
    gram = p.T @ p
    nominal = gram - identity
    product_error = _matrix_product_error(p.T, p)
    subtraction_error = nonnegative_product_upper(
        FLOAT64_EPS,
        nonnegative_sum_upper(np.abs(gram), identity),
    )
    component_upper = nonnegative_sum_upper(
        np.abs(nominal), product_error, subtraction_error
    )
    return vector_norm_upper(component_upper.reshape(-1))


def evaluate_rank_bound(
    w0: np.ndarray,
    residual: np.ndarray,
    activation: np.ndarray,
    basis: np.ndarray,
    coefficient_precision: int,
    *,
    target: str | np.dtype = np.float32,
    backend_arithmetic_envelope: np.ndarray | float = 0.0,
) -> RankBoundResult:
    """Evaluate one cumulative orthonormal rank bound.

    The implementation separates metadata, perpendicular-tail, and arithmetic
    contributions.  Float64 reduction bounds and numerical projector leakage
    are included in the arithmetic component.
    """

    w0 = np.asarray(w0, dtype=np.float64)
    r = np.asarray(residual, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    p = np.asarray(basis, dtype=np.float64)
    if w0.ndim != 2 or r.shape != w0.shape:
        raise ValueError("w0 and residual must be equal-shaped matrices")
    if x.shape != (w0.shape[1],):
        raise ValueError("activation has incompatible shape")
    if p.ndim != 2 or p.shape[0] != w0.shape[1]:
        raise ValueError("basis has incompatible shape")
    if not np.all(np.isfinite(w0)) or not np.all(np.isfinite(r)):
        raise ValueError("weight matrices must be finite")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(p)):
        raise ValueError("activation and basis must be finite")
    assert_orthonormal(p)

    rows, width = w0.shape
    rank = p.shape[1]
    y0 = w0 @ x
    y0_error = _matvec_rounding_error(w0, x)

    if rank == 0:
        beta = np.empty(0, dtype=np.float64)
        coefficient_error = np.zeros(rows, dtype=np.float64)
        rho = row_norm_upper(r)
        x_perp = x.copy()
        x_perp_norm = vector_norm_upper(x_perp)
        tail_error = nonnegative_product_upper(rho, x_perp_norm)
        arithmetic_error = y0_error
        centre = y0.copy()
        metadata_bytes = 0
    else:
        beta = p.T @ x
        beta_error = _matvec_rounding_error(p.T, x)
        coefficients = r @ p
        coefficient_compute_error = _matrix_product_error(r, p)
        quantized = quantize_coefficients(coefficients, coefficient_precision)
        metadata_error = nonnegative_sum_upper(
            quantized.error, coefficient_compute_error
        )

        beta_abs_upper = nonnegative_sum_upper(np.abs(beta), beta_error)
        coefficient_error = nonnegative_matvec_upper(
            metadata_error, beta_abs_upper
        )
        centre = y0 + quantized.decoded @ beta

        mu_reduction_error = _matvec_rounding_error(quantized.decoded, beta)
        beta_propagation = nonnegative_matvec_upper(
            np.abs(quantized.decoded), beta_error
        )

        represented = coefficients @ p.T
        represented_error = nonnegative_sum_upper(
            _matrix_product_error(coefficients, p.T),
            nonnegative_matrix_product_upper(
                coefficient_compute_error, np.abs(p.T)
            ),
        )
        r_perp = r - represented
        subtraction_error = nonnegative_product_upper(
            FLOAT64_EPS,
            nonnegative_sum_upper(np.abs(r), np.abs(represented)),
        )
        r_perp_error = nonnegative_sum_upper(
            represented_error, subtraction_error
        )
        rho = nonnegative_sum_upper(
            row_norm_upper(r_perp), row_norm_upper(r_perp_error)
        )

        projected = p @ beta
        x_perp = x - projected
        subtraction_error_vector = nonnegative_product_upper(
            FLOAT64_EPS,
            nonnegative_sum_upper(np.abs(x), np.abs(projected)),
        )
        x_perp_error = float(
            nonnegative_sum_upper(
                vector_norm_upper(_matvec_rounding_error(p, beta)),
                vector_norm_upper(
                    nonnegative_matvec_upper(np.abs(p), beta_error)
                ),
                vector_norm_upper(subtraction_error_vector),
            )
        )
        x_perp_norm = float(
            nonnegative_sum_upper(vector_norm_upper(x_perp), x_perp_error)
        )
        tail_error = nonnegative_product_upper(rho, x_perp_norm)

        orthogonality_defect = orthogonality_defect_upper(p)
        coefficient_row_norm = nonnegative_sum_upper(
            row_norm_upper(coefficients),
            row_norm_upper(coefficient_compute_error),
        )
        projector_leakage = nonnegative_product_upper(
            coefficient_row_norm,
            orthogonality_defect,
            nonnegative_sum_upper(
                vector_norm_upper(beta), vector_norm_upper(beta_error)
            ),
        )
        centre_add_error = nonnegative_product_upper(
            FLOAT64_EPS,
            nonnegative_sum_upper(
                np.abs(y0), np.abs(quantized.decoded @ beta)
            ),
        )
        arithmetic_error = nonnegative_sum_upper(
            y0_error,
            mu_reduction_error,
            beta_propagation,
            projector_leakage,
            centre_add_error,
        )
        metadata_bytes = quantized.encoded_bytes

    backend = np.broadcast_to(
        np.asarray(backend_arithmetic_envelope, dtype=np.float64), (rows,)
    )
    if np.any(backend < 0) or not np.all(np.isfinite(backend)):
        raise ValueError("backend arithmetic envelope must be finite and nonnegative")
    radius = nonnegative_sum_upper(
        coefficient_error, tail_error, arithmetic_error, backend
    )
    resolved_target = target_dtype(target)
    seal = seal_intervals(centre, radius, resolved_target)
    return RankBoundResult(
        cumulative_rank=rank,
        coefficient_precision=coefficient_precision,
        y0=y0,
        centre=centre,
        coefficient_error=coefficient_error,
        tail_error=tail_error,
        arithmetic_error=arithmetic_error,
        backend_error=backend,
        radius=radius,
        rho=rho,
        x_perp_norm=float(x_perp_norm),
        seal=seal,
        beta=beta,
        metadata_bytes=metadata_bytes,
        target=resolved_target,
        w0_sha256=_array_sha256(w0),
        residual_sha256=_array_sha256(r),
        activation_sha256=_array_sha256(x),
    )


def nonnegative_matrix_product_upper(
    left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("incompatible matrix shapes")
    if np.any(a < 0) or np.any(b < 0):
        raise ValueError("upper-bound product inputs must be nonnegative")
    product = a @ b
    factor = nonnegative_sum_upper(1.0, gamma(2 * a.shape[1] + 1))
    relative = nonnegative_product_upper(np.maximum(product, 0.0), factor)
    upper = nonnegative_sum_upper(
        relative, _underflow_allowance(2 * a.shape[1] + 1)
    )
    zero = np.all(
        (a[:, :, np.newaxis] == 0)
        | (b[np.newaxis, :, :] == 0),
        axis=1,
    )
    return np.where(zero, 0.0, upper)


def evaluate_banded_rank_bound(
    w0: np.ndarray,
    residual: np.ndarray,
    activation: np.ndarray,
    bands: Iterable[np.ndarray],
    coefficient_precision: int,
    **kwargs: object,
) -> RankBoundResult:
    """Evaluate a root-to-node path represented as orthogonal rank bands."""

    band_list = [np.asarray(band, dtype=np.float64) for band in bands]
    if not band_list:
        width = np.asarray(w0).shape[1]
        basis = np.empty((width, 0), dtype=np.float64)
    else:
        basis = np.concatenate(band_list, axis=1)
    assert_orthonormal(basis)
    return evaluate_rank_bound(
        w0,
        residual,
        activation,
        basis,
        coefficient_precision,
        **kwargs,
    )


def exact_residual_row_fallback(
    w0: np.ndarray,
    residual: np.ndarray,
    activation: np.ndarray,
    rank_result: RankBoundResult,
    *,
    target: str | np.dtype | None = None,
) -> np.ndarray:
    """Return sealed values plus exact residual-row results for unresolved rows."""

    w0 = np.asarray(w0, dtype=np.float64)
    r = np.asarray(residual, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if w0.shape != r.shape or w0.shape[0] != rank_result.centre.shape[0]:
        raise ValueError("fallback shapes do not match rank result")
    resolved_target = (
        rank_result.target if target is None else target_dtype(target)
    )
    if resolved_target != rank_result.target:
        raise ValueError(
            "fallback target dtype must match the rank-bound target dtype"
        )
    if (
        _array_sha256(w0) != rank_result.w0_sha256
        or _array_sha256(r) != rank_result.residual_sha256
        or _array_sha256(x) != rank_result.activation_sha256
    ):
        raise ValueError(
            "fallback weights/residual/activation do not match the "
            "rank-bound result"
        )
    output = np.asarray(rank_result.seal.rounded, dtype=resolved_target).copy()
    unresolved = rank_result.unresolved
    if np.any(unresolved):
        exact_repaired = rank_result.y0[unresolved] + r[unresolved] @ x
        output[unresolved] = np.asarray(
            exact_repaired, dtype=resolved_target
        )
    return output


@dataclass(frozen=True)
class AggregateBoundResult:
    centre: np.ndarray
    radius: np.ndarray
    seal: SealResult


def routed_aggregate_bound(
    expert_centres: np.ndarray,
    expert_radii: np.ndarray,
    routing_weights: np.ndarray,
    *,
    target: str | np.dtype = np.float32,
    arithmetic_envelope: np.ndarray | float = 0.0,
) -> AggregateBoundResult:
    centres = np.asarray(expert_centres, dtype=np.float64)
    radii = np.asarray(expert_radii, dtype=np.float64)
    weights = np.asarray(routing_weights, dtype=np.float64)
    if centres.ndim != 2 or radii.shape != centres.shape:
        raise ValueError("expert centres/radii must have shape [experts, rows]")
    if weights.shape != (centres.shape[0],):
        raise ValueError("routing weights have incompatible shape")
    if not np.all(np.isfinite(centres)):
        raise ValueError("expert centres must be finite")
    if np.any(radii < 0) or not np.all(np.isfinite(radii)):
        raise ValueError("expert radii must be finite and nonnegative")
    if not np.all(np.isfinite(weights)):
        raise ValueError("routing weights must be finite")

    centre = weights @ centres
    propagated = nonnegative_matvec_upper(
        radii.T, np.abs(weights)
    )
    sum_error = _matvec_rounding_error(centres.T, weights)
    envelope = np.broadcast_to(
        np.asarray(arithmetic_envelope, dtype=np.float64), centre.shape
    )
    if np.any(envelope < 0) or not np.all(np.isfinite(envelope)):
        raise ValueError(
            "aggregate arithmetic envelope must be finite and nonnegative"
        )
    radius = nonnegative_sum_upper(propagated, sum_error, envelope)
    seal = seal_intervals(centre, radius, target_dtype(target))
    return AggregateBoundResult(centre, radius, seal)

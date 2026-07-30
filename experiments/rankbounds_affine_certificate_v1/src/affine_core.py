"""Shared two-sided affine-core identities and conservative cross bounds.

For orthonormal right/input basis ``P`` and output/dual basis ``G``, this
module evaluates

    C = G.T R P
    alpha = P.T x
    beta = G.T a

and retains the signed core ``beta.T C alpha``.  Every omitted cross term is
bounded independently; no cancellation is invented between unknown tails.
The routines operate on one expert residual at a time.

These bounds are sound for the documented real-valued linear projection up to
the explicitly inflated float64 norm calculations.  They do not enclose the
authoritative routed/RMSNorm/dynamic-Q8 suffix and therefore remain evidence
grade B2.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

import numpy as np


NormMethod = Literal["exact_svd", "exact_small_matrix", "frobenius"]


def _matrix(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _vector(name: str, value: np.ndarray, width: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (width,):
        raise ValueError(f"{name} must have shape {(width,)}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _gamma(operation_count: int) -> float:
    """Standard ``gamma_n`` float64 roundoff factor."""

    if operation_count <= 0:
        return 0.0
    eps = np.finfo(np.float64).eps
    product = operation_count * eps
    if product >= 1.0:
        return math.inf
    return product / (1.0 - product)


def _up(value: float) -> float:
    if not np.isfinite(value):
        if value == math.inf:
            return value
        raise FloatingPointError("non-finite value in outward upper calculation")
    return float(np.nextafter(max(value, 0.0), math.inf))


def nonnegative_product_upper(*values: float) -> float:
    result = 1.0
    count = 0
    for value in values:
        number = float(value)
        if not np.isfinite(number) or number < 0.0:
            raise ValueError("upper-bound factors must be finite and nonnegative")
        result *= number
        count += 1
    if not np.isfinite(result):
        return math.inf
    return _up(result * (1.0 + _gamma(max(count - 1, 0))))


def nonnegative_sum_upper(*values: float) -> float:
    result = 0.0
    for value in values:
        number = float(value)
        if not np.isfinite(number) or number < 0.0:
            raise ValueError("upper-bound addends must be finite and nonnegative")
        result += number
    if not np.isfinite(result):
        return math.inf
    return _up(result * (1.0 + _gamma(max(len(values) - 1, 0))))


def vector_norm_upper(vector: np.ndarray) -> float:
    """Inflated Euclidean norm of one stored float64 vector."""

    value = np.asarray(vector, dtype=np.float64)
    if value.ndim != 1 or not np.all(np.isfinite(value)):
        raise ValueError("vector must be a finite one-dimensional array")
    raw = float(np.linalg.norm(value))
    return _up(raw * (1.0 + _gamma(max(value.size * 2, 1))))


def orthogonality_defect(basis: np.ndarray) -> float:
    p = _matrix("basis", basis)
    if p.shape[1] == 0:
        return 0.0
    return float(np.linalg.norm(p.T @ p - np.eye(p.shape[1]), ord=2))


def assert_orthonormal(basis: np.ndarray, *, tolerance: float = 1e-10) -> None:
    defect = orthogonality_defect(basis)
    if defect > tolerance:
        raise ValueError(
            f"basis orthogonality defect {defect:.6g} exceeds {tolerance:.6g}"
        )


@dataclass(frozen=True)
class OperatorNormUpper:
    value: float
    method: str
    raw_estimate: float
    reconstruction_residual_frobenius: float
    roundoff_inflation: float
    matrix_shape: tuple[int, int]
    certified_power_iteration_used: bool = False

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def frobenius_norm_upper(matrix: np.ndarray) -> OperatorNormUpper:
    """Frobenius upper bound on spectral norm with explicit inflation."""

    value = _matrix("matrix", matrix)
    raw = float(np.linalg.norm(value, ord="fro"))
    inflation = _gamma(max(2 * value.size, 1))
    upper = _up(raw * (1.0 + inflation))
    return OperatorNormUpper(
        value=upper,
        method="frobenius_float64_outward",
        raw_estimate=raw,
        reconstruction_residual_frobenius=0.0,
        roundoff_inflation=inflation,
        matrix_shape=value.shape,
    )


def exact_spectral_norm_upper(matrix: np.ndarray) -> OperatorNormUpper:
    """SVD estimate plus a reconstructed-residual and roundoff allowance.

    An ordinary largest singular value returned by a numerical routine is not
    itself assumed to be an upper bound.  We reconstruct the factorization and
    apply ``||A|| <= ||U S V.T|| + ||A-U S V.T||``.  Both terms receive a
    conservative float64 operation-count inflation.
    """

    value = _matrix("matrix", matrix)
    if value.size == 0:
        return OperatorNormUpper(
            value=0.0,
            method="exact_svd_reconstruction_residual_outward",
            raw_estimate=0.0,
            reconstruction_residual_frobenius=0.0,
            roundoff_inflation=0.0,
            matrix_shape=value.shape,
        )
    u, singular, vt = np.linalg.svd(value, full_matrices=False)
    raw = float(singular[0]) if singular.size else 0.0
    left_scaled = u * singular[np.newaxis, :]
    reconstructed = left_scaled @ vt
    residual_float = value - reconstructed

    # Bound the real-arithmetic product represented by the returned factors.
    # Numerical U and V need not be exactly orthogonal, so use their Gram
    # defects rather than assuming ||U||=||V||=1.
    identity = np.eye(singular.size, dtype=np.float64)
    u_defect = frobenius_norm_upper(u.T @ u - identity).value
    v_defect = frobenius_norm_upper(vt @ vt.T - identity).value
    u_norm = _up(math.sqrt(max(1.0 + u_defect, 0.0)))
    v_norm = _up(math.sqrt(max(1.0 + v_defect, 0.0)))
    factor_norm = nonnegative_product_upper(u_norm, raw, v_norm)

    # fl(A@B) differs from the exact product of the stored factors.  Standard
    # componentwise GEMM analysis gives gamma_k |A|@|B|.  Its Frobenius norm
    # safely bounds the induced spectral error.
    inner = max(singular.size, 1)
    product_roundoff_matrix = (
        _gamma(inner)
        * (np.abs(left_scaled) @ np.abs(vt))
    )
    product_roundoff = frobenius_norm_upper(product_roundoff_matrix).value
    residual = nonnegative_sum_upper(
        frobenius_norm_upper(residual_float).value,
        product_roundoff,
    )
    upper = nonnegative_sum_upper(factor_norm, residual)
    inflation = max(u_defect, v_defect, _gamma(inner))
    return OperatorNormUpper(
        value=upper,
        method="exact_svd_reconstruction_residual_outward",
        raw_estimate=raw,
        reconstruction_residual_frobenius=residual,
        roundoff_inflation=inflation,
        matrix_shape=value.shape,
    )


def safe_operator_norm(
    matrix: np.ndarray, *, method: NormMethod = "frobenius"
) -> OperatorNormUpper:
    """Return a declared safe upper method; power iteration is unavailable."""

    if method == "frobenius":
        return frobenius_norm_upper(matrix)
    if method in {"exact_svd", "exact_small_matrix"}:
        result = exact_spectral_norm_upper(matrix)
        if method == "exact_small_matrix":
            return OperatorNormUpper(
                value=result.value,
                method="exact_small_matrix_svd_residual_outward",
                raw_estimate=result.raw_estimate,
                reconstruction_residual_frobenius=(
                    result.reconstruction_residual_frobenius
                ),
                roundoff_inflation=result.roundoff_inflation,
                matrix_shape=result.matrix_shape,
            )
        return result
    raise ValueError(
        "unsupported norm method; ordinary power iteration is not a sound "
        "upper bound"
    )


def power_iteration_upper_bound(*_args: object, **_kwargs: object) -> float:
    """Reject the unsafe method explicitly rather than silently mislabel it."""

    raise ValueError(
        "ordinary power iteration provides a lower estimate, not a certified "
        "spectral-norm upper bound"
    )


@dataclass(frozen=True)
class SharedCoreOperators:
    core: np.ndarray
    gtr_qp: np.ndarray
    qg_rp: np.ndarray
    qg_r_qp: np.ndarray


def shared_core_operators(
    residual: np.ndarray, right_basis: np.ndarray, output_basis: np.ndarray
) -> SharedCoreOperators:
    """Construct the small core and three omitted cross operators."""

    r = _matrix("residual", residual)
    p = _matrix("right_basis", right_basis)
    g = _matrix("output_basis", output_basis)
    if p.shape[0] != r.shape[1]:
        raise ValueError("right basis has incompatible width")
    if g.shape[0] != r.shape[0]:
        raise ValueError("output basis has incompatible width")
    assert_orthonormal(p)
    assert_orthonormal(g)
    rp = r @ p
    r_qp = r - rp @ p.T
    qg_rp = rp - g @ (g.T @ rp)
    qg_r_qp = r_qp - g @ (g.T @ r_qp)
    return SharedCoreOperators(
        core=np.ascontiguousarray(g.T @ rp),
        gtr_qp=np.ascontiguousarray(g.T @ r_qp),
        qg_rp=np.ascontiguousarray(qg_rp),
        qg_r_qp=np.ascontiguousarray(qg_r_qp),
    )


@dataclass(frozen=True)
class SharedCoreCrossNorms:
    gtr_qp: OperatorNormUpper
    qg_rp: OperatorNormUpper
    qg_r_qp: OperatorNormUpper

    def as_dict(self) -> dict[str, object]:
        return {
            "gtr_qp": self.gtr_qp.as_dict(),
            "qg_rp": self.qg_rp.as_dict(),
            "qg_r_qp": self.qg_r_qp.as_dict(),
        }


def shared_core_cross_norms(
    operators: SharedCoreOperators, *, method: NormMethod
) -> SharedCoreCrossNorms:
    return SharedCoreCrossNorms(
        gtr_qp=safe_operator_norm(operators.gtr_qp, method=method),
        qg_rp=safe_operator_norm(operators.qg_rp, method=method),
        qg_r_qp=safe_operator_norm(operators.qg_r_qp, method=method),
    )


@dataclass(frozen=True)
class SharedCoreEvaluation:
    exact_scalar: float
    signed_core_centre: float
    exact_cross_input: float
    exact_cross_output: float
    exact_cross_bilinear: float
    exact_residual_from_centre: float
    cross_input_radius: float
    cross_output_radius: float
    cross_bilinear_radius: float
    total_cross_radius: float
    alpha_norm: float
    beta_norm: float
    x_perp_norm: float
    a_perp_norm: float
    norm_method: str
    contained: bool
    containment_slack: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_shared_affine_core(
    residual: np.ndarray,
    x: np.ndarray,
    a: np.ndarray,
    right_basis: np.ndarray,
    output_basis: np.ndarray,
    *,
    norm_method: NormMethod = "frobenius",
    operators: SharedCoreOperators | None = None,
    cross_norms: SharedCoreCrossNorms | None = None,
) -> SharedCoreEvaluation:
    """Evaluate the exact decomposition and a sum of independent cross bounds."""

    r = _matrix("residual", residual)
    p = _matrix("right_basis", right_basis)
    g = _matrix("output_basis", output_basis)
    x_value = _vector("x", x, r.shape[1])
    a_value = _vector("a", a, r.shape[0])
    if p.shape[0] != r.shape[1] or g.shape[0] != r.shape[0]:
        raise ValueError("basis shape is incompatible with residual")
    assert_orthonormal(p)
    assert_orthonormal(g)
    ops = (
        shared_core_operators(r, p, g)
        if operators is None
        else operators
    )
    norms = (
        shared_core_cross_norms(ops, method=norm_method)
        if cross_norms is None
        else cross_norms
    )
    alpha = p.T @ x_value
    beta = g.T @ a_value
    x_perp = x_value - p @ alpha
    a_perp = a_value - g @ beta
    centre = float(beta @ ops.core @ alpha)
    cross_input = float(beta @ ops.gtr_qp @ x_perp)
    cross_output = float(a_perp @ ops.qg_rp @ alpha)
    cross_bilinear = float(a_perp @ ops.qg_r_qp @ x_perp)
    exact = float(a_value @ r @ x_value)
    residual_from_centre = exact - centre

    alpha_norm = vector_norm_upper(alpha)
    beta_norm = vector_norm_upper(beta)
    x_perp_norm = vector_norm_upper(x_perp)
    a_perp_norm = vector_norm_upper(a_perp)
    input_radius = nonnegative_product_upper(
        beta_norm, norms.gtr_qp.value, x_perp_norm
    )
    output_radius = nonnegative_product_upper(
        a_perp_norm, norms.qg_rp.value, alpha_norm
    )
    bilinear_radius = nonnegative_product_upper(
        a_perp_norm, norms.qg_r_qp.value, x_perp_norm
    )
    total = nonnegative_sum_upper(
        input_radius, output_radius, bilinear_radius
    )
    slack = total - abs(residual_from_centre)
    tolerance = 64.0 * np.finfo(np.float64).eps * max(
        abs(exact), abs(centre), total, 1.0
    )
    return SharedCoreEvaluation(
        exact_scalar=exact,
        signed_core_centre=centre,
        exact_cross_input=cross_input,
        exact_cross_output=cross_output,
        exact_cross_bilinear=cross_bilinear,
        exact_residual_from_centre=residual_from_centre,
        cross_input_radius=input_radius,
        cross_output_radius=output_radius,
        cross_bilinear_radius=bilinear_radius,
        total_cross_radius=total,
        alpha_norm=alpha_norm,
        beta_norm=beta_norm,
        x_perp_norm=x_perp_norm,
        a_perp_norm=a_perp_norm,
        norm_method=norms.gtr_qp.method,
        contained=bool(slack >= -tolerance),
        containment_slack=slack,
    )


@dataclass(frozen=True)
class RowScaledInt16:
    quantized: np.ndarray
    scales: np.ndarray
    reconstructed: np.ndarray
    error: np.ndarray
    maximum_absolute_error: float


def quantize_int16_row_scaled(matrix: np.ndarray) -> RowScaledInt16:
    """Deterministic symmetric row-scaled int16 storage surrogate."""

    value = _matrix("matrix", matrix)
    maximum = np.max(np.abs(value), axis=1) if value.shape[1] else np.zeros(value.shape[0])
    scales = maximum / 32767.0
    quantized = np.zeros(value.shape, dtype=np.int16)
    nonzero = scales > 0.0
    if value.shape[1] and np.any(nonzero):
        rounded = np.rint(value[nonzero] / scales[nonzero, np.newaxis])
        rounded = np.clip(rounded, -32767.0, 32767.0)
        quantized[nonzero] = rounded.astype(np.int16)
    reconstructed = quantized.astype(np.float64) * scales[:, np.newaxis]
    error = value - reconstructed
    return RowScaledInt16(
        quantized=quantized,
        scales=scales,
        reconstructed=reconstructed,
        error=error,
        maximum_absolute_error=float(np.max(np.abs(error))) if error.size else 0.0,
    )


@dataclass(frozen=True)
class QuantizedCoreEvaluation:
    unquantized: SharedCoreEvaluation
    quantized_signed_centre: float
    exact_core_storage_error: float
    core_storage_error_radius: float
    total_radius: float
    exact_residual_from_quantized_centre: float
    contained: bool
    containment_slack: float
    storage_norm_method: str

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["unquantized"] = self.unquantized.as_dict()
        return result


def evaluate_quantized_core(
    residual: np.ndarray,
    x: np.ndarray,
    a: np.ndarray,
    right_basis: np.ndarray,
    output_basis: np.ndarray,
    *,
    core_storage: RowScaledInt16 | None = None,
    norm_method: NormMethod = "frobenius",
    storage_norm_method: NormMethod = "frobenius",
) -> QuantizedCoreEvaluation:
    """Add a certified linear storage-error radius to the shared-core tail."""

    r = _matrix("residual", residual)
    p = _matrix("right_basis", right_basis)
    g = _matrix("output_basis", output_basis)
    ops = shared_core_operators(r, p, g)
    evaluation = evaluate_shared_affine_core(
        r,
        x,
        a,
        p,
        g,
        norm_method=norm_method,
        operators=ops,
    )
    storage = (
        quantize_int16_row_scaled(ops.core)
        if core_storage is None
        else core_storage
    )
    if storage.reconstructed.shape != ops.core.shape:
        raise ValueError("stored core has incompatible shape")
    x_value = _vector("x", x, r.shape[1])
    a_value = _vector("a", a, r.shape[0])
    alpha = p.T @ x_value
    beta = g.T @ a_value
    quantized_centre = float(beta @ storage.reconstructed @ alpha)
    exact_storage_error = evaluation.signed_core_centre - quantized_centre
    storage_norm = safe_operator_norm(
        storage.error, method=storage_norm_method
    )
    storage_radius = nonnegative_product_upper(
        vector_norm_upper(beta),
        storage_norm.value,
        vector_norm_upper(alpha),
    )
    total = nonnegative_sum_upper(
        evaluation.total_cross_radius, storage_radius
    )
    exact_residual = evaluation.exact_scalar - quantized_centre
    slack = total - abs(exact_residual)
    tolerance = 64.0 * np.finfo(np.float64).eps * max(
        abs(evaluation.exact_scalar), abs(quantized_centre), total, 1.0
    )
    return QuantizedCoreEvaluation(
        unquantized=evaluation,
        quantized_signed_centre=quantized_centre,
        exact_core_storage_error=exact_storage_error,
        core_storage_error_radius=storage_radius,
        total_radius=total,
        exact_residual_from_quantized_centre=exact_residual,
        contained=bool(slack >= -tolerance),
        containment_slack=slack,
        storage_norm_method=storage_norm.method,
    )


__all__ = [
    "NormMethod",
    "OperatorNormUpper",
    "QuantizedCoreEvaluation",
    "RowScaledInt16",
    "SharedCoreCrossNorms",
    "SharedCoreEvaluation",
    "SharedCoreOperators",
    "assert_orthonormal",
    "evaluate_quantized_core",
    "evaluate_shared_affine_core",
    "exact_spectral_norm_upper",
    "frobenius_norm_upper",
    "nonnegative_product_upper",
    "nonnegative_sum_upper",
    "orthogonality_defect",
    "power_iteration_upper_bound",
    "quantize_int16_row_scaled",
    "safe_operator_norm",
    "shared_core_cross_norms",
    "shared_core_operators",
    "vector_norm_upper",
]

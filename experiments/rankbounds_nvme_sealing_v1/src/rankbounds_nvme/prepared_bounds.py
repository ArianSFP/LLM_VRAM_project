"""Prepared cumulative rank bounds without repeated group geometry work.

The reference :func:`rankbounds_nvme.bounds.evaluate_rank_bound` intentionally
spells out every operation for one rank.  A grid evaluation must not call that
reference independently for every activation, rank, and coefficient
precision: coefficients and residual-tail geometry depend only on the
projection and basis.

This module provides a bounded-memory prepared form.  For each method it
computes ``R @ P_max`` and its analytical error once, slices that cumulative
coefficient matrix for every requested rank, and prepares coefficient
quantization once per rank/precision.  Tail row norms use the identity

``||r(I - PP.T)||^2 =
  ||r||^2 - ||rP||^2 + (rP)(P.T P - I)(rP).T``.

Directed lower bounds on captured coefficient energy and an upper Frobenius
bound on the orthogonality defect make the resulting ``rho`` conservative.
No full represented matrix or residual-tail matrix is formed.

Activation preparation separately caches ``W0 @ x``, its arithmetic bound,
``R @ x``, activation hashes, basis coordinates, and perpendicular norms.
The returned :class:`~rankbounds_nvme.bounds.RankBoundResult` retains the
reference evaluator's semantics and can be passed to a prepared exact-row
fallback which does not hash or multiply the same matrices again.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np

from .bounds import (
    FLOAT64_EPS,
    RankBoundResult,
    _array_sha256,
    _matvec_rounding_error,
    _matrix_product_error,
    nonnegative_matvec_upper,
    nonnegative_product_upper,
    nonnegative_sum_upper,
    orthogonality_defect_upper,
    quantize_coefficients,
    row_norm_upper,
    vector_norm_upper,
    assert_orthonormal,
)
from .rounding import seal_intervals, target_dtype


SUPPORTED_COEFFICIENT_PRECISIONS = (4, 8, 16, 32, 64)


def _owned_float64(values: np.ndarray, *, ndim: int) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True, order="C")
    if result.ndim != ndim:
        raise ValueError(f"expected a {ndim}-dimensional float64 array")
    if not np.all(np.isfinite(result)):
        raise ValueError("prepared bound inputs must be finite")
    result.flags.writeable = False
    return result


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values)
    result.flags.writeable = False
    return result


def _nonnegative_difference_lower(
    minuend: np.ndarray,
    subtrahend: np.ndarray,
) -> np.ndarray:
    """Directed lower bound for ``max(minuend - subtrahend, 0)``."""

    left = np.asarray(minuend, dtype=np.float64)
    right = np.asarray(subtrahend, dtype=np.float64)
    if np.any(left < 0) or np.any(right < 0):
        raise ValueError("difference-lower inputs must be nonnegative")
    nominal = left - right
    lowered = np.nextafter(nominal, -np.inf)
    return np.maximum(lowered, 0.0)


def _nonnegative_product_lower(
    left: np.ndarray | float,
    right: np.ndarray | float,
) -> np.ndarray:
    """Directed lower bound for a nonnegative binary64 product."""

    a, b = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
    )
    if np.any(a < 0) or np.any(b < 0):
        raise ValueError("product-lower inputs must be nonnegative")
    nominal = a * b
    lowered = np.nextafter(nominal, -np.inf)
    # nextafter(0, -inf) is negative; zero is the sharper valid lower bound.
    return np.maximum(lowered, 0.0)


def _row_square_sum_lower(values: np.ndarray) -> np.ndarray:
    """Directed lower bound for each nonnegative row's squared norm."""

    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or np.any(matrix < 0):
        raise ValueError("row-square lower bound expects a nonnegative matrix")
    total = np.zeros(matrix.shape[0], dtype=np.float64)
    for column in range(matrix.shape[1]):
        square = _nonnegative_product_lower(
            matrix[:, column], matrix[:, column]
        )
        nominal = total + square
        total = np.maximum(np.nextafter(nominal, -np.inf), 0.0)
    return total


def _coefficient_norm_square_lower(
    nominal: np.ndarray,
    error: np.ndarray,
) -> np.ndarray:
    coefficients = np.asarray(nominal, dtype=np.float64)
    envelope = np.asarray(error, dtype=np.float64)
    if coefficients.ndim != 2 or envelope.shape != coefficients.shape:
        raise ValueError("coefficient nominal/error shapes differ")
    if np.any(envelope < 0) or not np.all(np.isfinite(envelope)):
        raise ValueError("coefficient errors must be finite and nonnegative")
    absolute_lower = _nonnegative_difference_lower(
        np.abs(coefficients), envelope
    )
    return _row_square_sum_lower(absolute_lower)


def _rho_from_norm_identity(
    *,
    residual_norm_square_upper: np.ndarray,
    coefficients: np.ndarray,
    coefficient_compute_error: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Bound ``||r(I-PP.T)||`` without materializing ``r(I-PP.T)``.

    If ``delta = ||P.T P - I||_2 <= 1``, then for ``c = rP``

    ``tail^2 <= ||r||^2 - (1-delta)||c||^2``.

    The implementation uses an outward upper bound for residual energy, a
    directed lower bound for coefficient energy, and the existing conservative
    Frobenius upper bound for ``delta``.  The ``delta > 1`` branch is included
    for completeness, although prepared bases must also pass the normal
    orthonormality check.
    """

    residual_square = np.asarray(
        residual_norm_square_upper, dtype=np.float64
    )
    c = np.asarray(coefficients, dtype=np.float64)
    c_error = np.asarray(coefficient_compute_error, dtype=np.float64)
    p = np.asarray(basis, dtype=np.float64)
    if residual_square.shape != (c.shape[0],):
        raise ValueError("residual energy and coefficient rows differ")
    if c_error.shape != c.shape:
        raise ValueError("coefficient error shape differs")
    if p.ndim != 2 or p.shape[1] != c.shape[1]:
        raise ValueError("basis and coefficient ranks differ")

    defect = orthogonality_defect_upper(p)
    coefficient_square_lower = _coefficient_norm_square_lower(c, c_error)
    if defect <= 1.0:
        one_minus_defect_lower = max(
            0.0, float(np.nextafter(1.0 - defect, -np.inf))
        )
        captured_lower = _nonnegative_product_lower(
            coefficient_square_lower, one_minus_defect_lower
        )
        nominal_square = residual_square - captured_lower
        tail_square_upper = np.nextafter(
            np.maximum(nominal_square, 0.0), np.inf
        )
    else:
        coefficient_norm_upper = nonnegative_sum_upper(
            row_norm_upper(c), row_norm_upper(c_error)
        )
        coefficient_square_upper = nonnegative_product_upper(
            coefficient_norm_upper, coefficient_norm_upper
        )
        excess_defect = float(np.nextafter(defect - 1.0, np.inf))
        tail_square_upper = nonnegative_sum_upper(
            residual_square,
            nonnegative_product_upper(
                coefficient_square_upper, excess_defect
            ),
        )
    rho = np.nextafter(np.sqrt(tail_square_upper), np.inf)
    return _readonly(rho), float(defect)


@dataclass(frozen=True, order=True, slots=True)
class GridPoint:
    method: str
    rank: int
    coefficient_precision: int


@dataclass(frozen=True, slots=True)
class PreparedCoefficientState:
    decoded: np.ndarray
    metadata_error: np.ndarray
    metadata_bytes: int


@dataclass(frozen=True, slots=True)
class PreparedRankGeometry:
    rank: int
    rho: np.ndarray
    orthogonality_defect: float
    coefficient_row_norm_upper: np.ndarray


@dataclass(frozen=True, slots=True)
class PreparedMethod:
    name: str
    basis_max: np.ndarray
    coefficients_max: np.ndarray
    coefficient_compute_error_max: np.ndarray
    ranks: Mapping[int, PreparedRankGeometry]
    coefficients: Mapping[tuple[int, int], PreparedCoefficientState]


@dataclass(frozen=True, slots=True)
class PreparedProjectionGrid:
    """Activation-independent state for one W0/residual projection."""

    w0: np.ndarray
    residual: np.ndarray
    ranks: tuple[int, ...]
    coefficient_precisions: tuple[int, ...]
    methods: Mapping[str, PreparedMethod]
    rank_zero_rho: np.ndarray
    residual_norm_square_upper: np.ndarray
    w0_sha256: str
    residual_sha256: str
    coefficient_product_count: int
    represented_tail_matrix_count: int = 0

    @property
    def rows(self) -> int:
        return int(self.w0.shape[0])

    @property
    def width(self) -> int:
        return int(self.w0.shape[1])

    def prepare_activation(
        self,
        activation: np.ndarray,
        *,
        target: str | np.dtype = np.float32,
        backend_arithmetic_envelope: np.ndarray | float = 0.0,
    ) -> "PreparedActivationGrid":
        return prepare_projection_activation(
            self,
            activation,
            target=target,
            backend_arithmetic_envelope=backend_arithmetic_envelope,
        )


@dataclass(frozen=True, slots=True)
class _PreparedActivationMethod:
    beta_max: np.ndarray
    beta_error_max: np.ndarray
    x_perp_norms: Mapping[int, float]


@dataclass(slots=True)
class PreparedActivationGrid:
    """One activation's cached state and lazily evaluated rank grid."""

    projection: PreparedProjectionGrid
    activation: np.ndarray
    target: np.dtype
    backend_error: np.ndarray
    y0: np.ndarray
    y0_error: np.ndarray
    residual_output: np.ndarray
    reference_output: np.ndarray
    activation_sha256: str
    methods: Mapping[str, _PreparedActivationMethod]
    _results: dict[GridPoint, RankBoundResult] = field(default_factory=dict)
    _rank_zero_template: RankBoundResult | None = None

    def evaluate(
        self,
        method: str,
        rank: int,
        coefficient_precision: int,
    ) -> RankBoundResult:
        point = GridPoint(
            str(method), int(rank), int(coefficient_precision)
        )
        if point.method not in self.projection.methods:
            raise KeyError(f"unknown prepared method {point.method!r}")
        if point.rank not in self.projection.ranks:
            raise KeyError(f"rank {point.rank} was not prepared")
        if (
            point.coefficient_precision
            not in self.projection.coefficient_precisions
        ):
            raise KeyError(
                "coefficient precision "
                f"{point.coefficient_precision} was not prepared"
            )
        cached = self._results.get(point)
        if cached is not None:
            return cached
        if point.rank == 0:
            result = self._evaluate_rank_zero(
                point.coefficient_precision
            )
        else:
            result = self._evaluate_nonzero(point)
        self._results[point] = result
        return result

    def evaluate_all(self) -> Mapping[GridPoint, RankBoundResult]:
        for method in self.projection.methods:
            for precision in self.projection.coefficient_precisions:
                for rank in self.projection.ranks:
                    self.evaluate(method, rank, precision)
        return MappingProxyType(dict(self._results))

    @property
    def computed_grid_points(self) -> int:
        return len(self._results)

    def exact_residual_row_fallback(
        self,
        result: RankBoundResult,
        *,
        target: str | np.dtype | None = None,
    ) -> np.ndarray:
        """Merge cached exact residual outputs into unresolved coordinates."""

        resolved_target = (
            result.target if target is None else target_dtype(target)
        )
        if resolved_target != result.target or resolved_target != self.target:
            raise ValueError(
                "fallback target must match prepared activation/result target"
            )
        if (
            result.w0_sha256 != self.projection.w0_sha256
            or result.residual_sha256 != self.projection.residual_sha256
            or result.activation_sha256 != self.activation_sha256
        ):
            raise ValueError(
                "rank result does not belong to this prepared activation"
            )
        output = np.asarray(
            result.seal.rounded, dtype=resolved_target
        ).copy()
        unresolved = result.unresolved
        if np.any(unresolved):
            output[unresolved] = np.asarray(
                self.reference_output[unresolved],
                dtype=resolved_target,
            )
        return output

    def _evaluate_rank_zero(
        self, coefficient_precision: int
    ) -> RankBoundResult:
        if self._rank_zero_template is None:
            rows = self.projection.rows
            coefficient_error = np.zeros(rows, dtype=np.float64)
            tail_error = nonnegative_product_upper(
                self.projection.rank_zero_rho,
                vector_norm_upper(self.activation),
            )
            radius = nonnegative_sum_upper(
                coefficient_error,
                tail_error,
                self.y0_error,
                self.backend_error,
            )
            centre = self.y0.copy()
            seal = seal_intervals(centre, radius, self.target)
            self._rank_zero_template = RankBoundResult(
                cumulative_rank=0,
                coefficient_precision=coefficient_precision,
                y0=self.y0,
                centre=centre,
                coefficient_error=coefficient_error,
                tail_error=tail_error,
                arithmetic_error=self.y0_error,
                backend_error=self.backend_error,
                radius=radius,
                rho=self.projection.rank_zero_rho,
                x_perp_norm=vector_norm_upper(self.activation),
                seal=seal,
                beta=np.empty(0, dtype=np.float64),
                metadata_bytes=0,
                target=self.target,
                w0_sha256=self.projection.w0_sha256,
                residual_sha256=self.projection.residual_sha256,
                activation_sha256=self.activation_sha256,
            )
        if (
            self._rank_zero_template.coefficient_precision
            == coefficient_precision
        ):
            return self._rank_zero_template
        return replace(
            self._rank_zero_template,
            coefficient_precision=coefficient_precision,
        )

    def _evaluate_nonzero(self, point: GridPoint) -> RankBoundResult:
        prepared_method = self.projection.methods[point.method]
        geometry = prepared_method.ranks[point.rank]
        coefficient_state = prepared_method.coefficients[
            (point.rank, point.coefficient_precision)
        ]
        activation_state = self.methods[point.method]
        beta = activation_state.beta_max[: point.rank]
        beta_error = activation_state.beta_error_max[: point.rank]
        beta_abs_upper = nonnegative_sum_upper(
            np.abs(beta), beta_error
        )
        coefficient_error = nonnegative_matvec_upper(
            coefficient_state.metadata_error, beta_abs_upper
        )

        rank_correction = coefficient_state.decoded @ beta
        centre = self.y0 + rank_correction
        mu_reduction_error = _matvec_rounding_error(
            coefficient_state.decoded, beta
        )
        beta_propagation = nonnegative_matvec_upper(
            np.abs(coefficient_state.decoded), beta_error
        )
        projector_leakage = nonnegative_product_upper(
            geometry.coefficient_row_norm_upper,
            geometry.orthogonality_defect,
            nonnegative_sum_upper(
                vector_norm_upper(beta),
                vector_norm_upper(beta_error),
            ),
        )
        centre_add_error = nonnegative_product_upper(
            FLOAT64_EPS,
            nonnegative_sum_upper(
                np.abs(self.y0), np.abs(rank_correction)
            ),
        )
        arithmetic_error = nonnegative_sum_upper(
            self.y0_error,
            mu_reduction_error,
            beta_propagation,
            projector_leakage,
            centre_add_error,
        )
        x_perp_norm = activation_state.x_perp_norms[point.rank]
        tail_error = nonnegative_product_upper(
            geometry.rho, x_perp_norm
        )
        radius = nonnegative_sum_upper(
            coefficient_error,
            tail_error,
            arithmetic_error,
            self.backend_error,
        )
        seal = seal_intervals(centre, radius, self.target)
        return RankBoundResult(
            cumulative_rank=point.rank,
            coefficient_precision=point.coefficient_precision,
            y0=self.y0,
            centre=centre,
            coefficient_error=coefficient_error,
            tail_error=tail_error,
            arithmetic_error=arithmetic_error,
            backend_error=self.backend_error,
            radius=radius,
            rho=geometry.rho,
            x_perp_norm=x_perp_norm,
            seal=seal,
            beta=beta,
            metadata_bytes=coefficient_state.metadata_bytes,
            target=self.target,
            w0_sha256=self.projection.w0_sha256,
            residual_sha256=self.projection.residual_sha256,
            activation_sha256=self.activation_sha256,
        )


def prepare_projection_grid(
    w0: np.ndarray,
    residual: np.ndarray,
    bases: Mapping[str, np.ndarray],
    *,
    ranks: Sequence[int],
    coefficient_precisions: Sequence[int],
) -> PreparedProjectionGrid:
    """Prepare all activation-independent state for one projection group."""

    base = _owned_float64(w0, ndim=2)
    correction = _owned_float64(residual, ndim=2)
    if base.shape != correction.shape:
        raise ValueError("w0 and residual must have equal shapes")
    if not bases:
        raise ValueError("at least one cumulative basis is required")

    rank_grid = tuple(int(rank) for rank in ranks)
    if not rank_grid or tuple(sorted(set(rank_grid))) != rank_grid:
        raise ValueError("ranks must be strictly increasing and unique")
    if rank_grid[0] < 0 or rank_grid[-1] > base.shape[1]:
        raise ValueError("prepared rank is outside projection width")
    precision_grid = tuple(int(value) for value in coefficient_precisions)
    if (
        not precision_grid
        or len(set(precision_grid)) != len(precision_grid)
        or any(
            value not in SUPPORTED_COEFFICIENT_PRECISIONS
            for value in precision_grid
        )
    ):
        raise ValueError(
            "coefficient precisions must be unique values from "
            f"{SUPPORTED_COEFFICIENT_PRECISIONS}"
        )

    residual_norm = row_norm_upper(correction)
    residual_norm_square = _readonly(
        nonnegative_product_upper(residual_norm, residual_norm)
    )
    rank_zero_rho = _readonly(residual_norm)
    maximum_rank = rank_grid[-1]
    prepared_methods: dict[str, PreparedMethod] = {}
    for raw_name, raw_basis in bases.items():
        name = str(raw_name)
        if not name.strip() or name in prepared_methods:
            raise ValueError("basis method names must be nonempty and unique")
        basis = _owned_float64(raw_basis, ndim=2)
        if basis.shape[0] != base.shape[1]:
            raise ValueError(f"basis {name!r} has the wrong input width")
        if basis.shape[1] < maximum_rank:
            raise ValueError(
                f"basis {name!r} has only {basis.shape[1]} columns"
            )
        basis = _readonly(
            np.array(
                basis[:, :maximum_rank],
                dtype=np.float64,
                copy=True,
                order="C",
            )
        )
        assert_orthonormal(basis, tolerance=1e-9)

        if maximum_rank:
            coefficients_max = correction @ basis
            coefficient_error_max = _matrix_product_error(
                correction, basis
            )
        else:
            coefficients_max = np.empty(
                (base.shape[0], 0), dtype=np.float64
            )
            coefficient_error_max = np.empty_like(coefficients_max)
        if not np.all(np.isfinite(coefficients_max)) or not np.all(
            np.isfinite(coefficient_error_max)
        ):
            raise ValueError("prepared coefficient computation overflowed")
        coefficients_max = _readonly(coefficients_max)
        coefficient_error_max = _readonly(coefficient_error_max)

        rank_states: dict[int, PreparedRankGeometry] = {}
        coefficient_states: dict[
            tuple[int, int], PreparedCoefficientState
        ] = {}
        previous_rho = rank_zero_rho
        for rank in rank_grid:
            if rank == 0:
                rank_states[rank] = PreparedRankGeometry(
                    rank=0,
                    rho=rank_zero_rho,
                    orthogonality_defect=0.0,
                    coefficient_row_norm_upper=np.zeros(
                        base.shape[0], dtype=np.float64
                    ),
                )
                continue
            prefix = coefficients_max[:, :rank]
            prefix_error = coefficient_error_max[:, :rank]
            rho, defect = _rho_from_norm_identity(
                residual_norm_square_upper=residual_norm_square,
                coefficients=prefix,
                coefficient_compute_error=prefix_error,
                basis=basis[:, :rank],
            )
            # The basis is cumulative and independently asserted
            # orthonormal.  Therefore the exact perpendicular row norm cannot
            # increase with rank.  Intersecting two valid upper bounds keeps
            # containment while preventing outward-rounding slack in the norm
            # identity from manufacturing a false increase.
            rho = _readonly(np.minimum(rho, previous_rho))
            previous_rho = rho
            coefficient_row_norm = _readonly(
                nonnegative_sum_upper(
                    row_norm_upper(prefix),
                    row_norm_upper(prefix_error),
                )
            )
            rank_states[rank] = PreparedRankGeometry(
                rank=rank,
                rho=rho,
                orthogonality_defect=defect,
                coefficient_row_norm_upper=coefficient_row_norm,
            )
            for precision in precision_grid:
                quantized = quantize_coefficients(prefix, precision)
                metadata_error = _readonly(
                    nonnegative_sum_upper(
                        quantized.error, prefix_error
                    )
                )
                coefficient_states[(rank, precision)] = (
                    PreparedCoefficientState(
                        decoded=_readonly(quantized.decoded),
                        metadata_error=metadata_error,
                        metadata_bytes=quantized.encoded_bytes,
                    )
                )
        prepared_methods[name] = PreparedMethod(
            name=name,
            basis_max=basis,
            coefficients_max=coefficients_max,
            coefficient_compute_error_max=coefficient_error_max,
            ranks=MappingProxyType(rank_states),
            coefficients=MappingProxyType(coefficient_states),
        )

    return PreparedProjectionGrid(
        w0=base,
        residual=correction,
        ranks=rank_grid,
        coefficient_precisions=precision_grid,
        methods=MappingProxyType(prepared_methods),
        rank_zero_rho=rank_zero_rho,
        residual_norm_square_upper=residual_norm_square,
        w0_sha256=_array_sha256(base),
        residual_sha256=_array_sha256(correction),
        coefficient_product_count=len(prepared_methods),
        represented_tail_matrix_count=0,
    )


def _prepare_activation_method(
    basis: np.ndarray,
    activation: np.ndarray,
    ranks: Sequence[int],
) -> _PreparedActivationMethod:
    if basis.shape[1]:
        beta_max = basis.T @ activation
        beta_error_max = _matvec_rounding_error(
            basis.T, activation
        )
    else:
        beta_max = np.empty(0, dtype=np.float64)
        beta_error_max = np.empty(0, dtype=np.float64)
    beta_max = _readonly(beta_max)
    beta_error_max = _readonly(beta_error_max)
    norms: dict[int, float] = {}
    previous_norm = vector_norm_upper(activation)
    for rank in ranks:
        if rank == 0:
            norms[rank] = previous_norm
            continue
        prefix = basis[:, :rank]
        beta = beta_max[:rank]
        beta_error = beta_error_max[:rank]
        projected = prefix @ beta
        x_perp = activation - projected
        subtraction_error = nonnegative_product_upper(
            FLOAT64_EPS,
            nonnegative_sum_upper(
                np.abs(activation), np.abs(projected)
            ),
        )
        x_perp_error = float(
            nonnegative_sum_upper(
                vector_norm_upper(
                    _matvec_rounding_error(prefix, beta)
                ),
                vector_norm_upper(
                    nonnegative_matvec_upper(
                        np.abs(prefix), beta_error
                    )
                ),
                vector_norm_upper(subtraction_error),
            )
        )
        candidate_norm = float(
            nonnegative_sum_upper(
                vector_norm_upper(x_perp), x_perp_error
            )
        )
        # As above, a cumulative orthonormal projection has nonincreasing
        # perpendicular activation norm.  The prior value remains a sound
        # upper bound for the current prefix.
        previous_norm = min(previous_norm, candidate_norm)
        norms[rank] = previous_norm
    return _PreparedActivationMethod(
        beta_max=beta_max,
        beta_error_max=beta_error_max,
        x_perp_norms=MappingProxyType(norms),
    )


def prepare_projection_activation(
    projection: PreparedProjectionGrid,
    activation: np.ndarray,
    *,
    target: str | np.dtype = np.float32,
    backend_arithmetic_envelope: np.ndarray | float = 0.0,
) -> PreparedActivationGrid:
    """Prepare one activation, caching all method/rank-independent work."""

    x = _owned_float64(activation, ndim=1)
    if x.shape != (projection.width,):
        raise ValueError("activation has incompatible projection width")
    resolved_target = target_dtype(target)
    backend = np.array(
        np.broadcast_to(
            np.asarray(
                backend_arithmetic_envelope, dtype=np.float64
            ),
            (projection.rows,),
        ),
        dtype=np.float64,
        copy=True,
    )
    if np.any(backend < 0) or not np.all(np.isfinite(backend)):
        raise ValueError(
            "backend arithmetic envelope must be finite and nonnegative"
        )
    backend.flags.writeable = False

    y0 = _readonly(projection.w0 @ x)
    y0_error = _readonly(_matvec_rounding_error(projection.w0, x))
    residual_output = _readonly(projection.residual @ x)
    reference_output = _readonly(y0 + residual_output)
    methods = {
        name: _prepare_activation_method(
            method.basis_max, x, projection.ranks
        )
        for name, method in projection.methods.items()
    }
    return PreparedActivationGrid(
        projection=projection,
        activation=x,
        target=resolved_target,
        backend_error=backend,
        y0=y0,
        y0_error=y0_error,
        residual_output=residual_output,
        reference_output=reference_output,
        activation_sha256=_array_sha256(x),
        methods=MappingProxyType(methods),
    )


def evaluate_prepared_grid(
    activation: PreparedActivationGrid,
) -> Mapping[GridPoint, RankBoundResult]:
    """Evaluate all prepared method/rank/precision combinations."""

    return activation.evaluate_all()


def exact_residual_row_fallback_prepared(
    activation: PreparedActivationGrid,
    result: RankBoundResult,
    *,
    target: str | np.dtype | None = None,
) -> np.ndarray:
    """Functional wrapper for the cached exact-row fallback."""

    return activation.exact_residual_row_fallback(result, target=target)


__all__ = [
    "GridPoint",
    "PreparedActivationGrid",
    "PreparedCoefficientState",
    "PreparedMethod",
    "PreparedProjectionGrid",
    "PreparedRankGeometry",
    "SUPPORTED_COEFFICIENT_PRECISIONS",
    "evaluate_prepared_grid",
    "exact_residual_row_fallback_prepared",
    "prepare_projection_activation",
    "prepare_projection_grid",
]

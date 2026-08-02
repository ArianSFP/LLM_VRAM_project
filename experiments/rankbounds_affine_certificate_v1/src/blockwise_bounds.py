"""Certified blockwise bounds for stored finite floating-point arrays.

The functions in this module reason about the *real-valued interpretation* of
the supplied floating-point entries.  Reductions used as proof quantities are
formed with :class:`fractions.Fraction`, then converted outward to binary64.
This is intentionally slower than a numerical kernel and is intended for
controlled certificate tests and metadata construction.

For a partition ``I_b`` and uncertainty satisfying
``||delta[I_b]||_2 <= radius[b]``, the implemented bounds are

``coordinate[i] = sum_b radius[b] * ||A[i, I_b]||_2``,

``direction(a) = sum_b radius[b] * ||A[:, I_b].T a||_2``, and

``output_l2 = sum_b radius[b] * sigma_upper(A[:, I_b])``.

Power iteration is never a certified spectral upper bound.  Diagnostic power
estimates have a distinct type and certificate APIs reject them.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
from typing import Iterable, Sequence

import numpy as np


__all__ = [
    "BlockPartition",
    "BlockwiseCoordinateBound",
    "BlockwiseDirectionalBound",
    "BlockwiseOutputL2Bound",
    "CertifiedSpectralUpper",
    "PowerIterationEstimate",
    "UnsafeBoundMethodError",
    "certified_spectral_upper",
    "coordinate_bound",
    "directional_bound",
    "matrix_sha256",
    "output_l2_bound",
    "power_iteration_estimate",
    "require_certified_upper",
    "vector_l1_upper",
    "vector_l2_upper",
]


class UnsafeBoundMethodError(ValueError):
    """Raised when a diagnostic estimate is offered as a proof quantity."""


def _finite_array(
    value: np.ndarray | Sequence[float],
    *,
    ndim: int,
    name: str,
) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _fraction(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def _fraction_to_upper(value: Fraction) -> float:
    """Smallest easily obtained binary64 value no smaller than ``value``."""

    if value < 0:
        raise ValueError("upper conversion expects a nonnegative value")
    if value == 0:
        return 0.0
    try:
        result = float(value)
    except OverflowError:
        return math.inf
    if math.isinf(result):
        return math.inf
    while _fraction(result) < value:
        result = math.nextafter(result, math.inf)
    return result


def _fraction_to_lower(value: Fraction) -> float:
    """Binary64 value no greater than a finite exact rational."""

    try:
        result = float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf
    if math.isinf(result):
        return result
    while _fraction(result) > value:
        result = math.nextafter(result, -math.inf)
    return result


def _sqrt_fraction_upper(value: Fraction) -> float:
    if value < 0:
        raise ValueError("square-root input must be nonnegative")
    if value == 0:
        return 0.0
    try:
        approximate = math.sqrt(float(value))
    except OverflowError:
        return math.inf
    if math.isinf(approximate):
        return math.inf
    while _fraction(approximate) * _fraction(approximate) < value:
        approximate = math.nextafter(approximate, math.inf)
    return approximate


def _sum_upper(values: Iterable[float]) -> float:
    total = Fraction(0)
    for value in values:
        numeric = float(value)
        if numeric < 0 or math.isnan(numeric):
            raise ValueError("proof sums require nonnegative terms")
        if math.isinf(numeric):
            return math.inf
        total += _fraction(numeric)
    return _fraction_to_upper(total)


def _product_upper(*values: float) -> float:
    product = Fraction(1)
    for value in values:
        numeric = float(value)
        if numeric < 0 or math.isnan(numeric):
            raise ValueError("proof products require nonnegative factors")
        if math.isinf(numeric):
            return 0.0 if product == 0 else math.inf
        product *= _fraction(numeric)
    return _fraction_to_upper(product)


def vector_l1_upper(vector: np.ndarray | Sequence[float]) -> float:
    """Outward upper bound on the exact L1 norm of stored entries."""

    value = _finite_array(vector, ndim=1, name="vector")
    return _fraction_to_upper(
        sum((_fraction(abs(item)) for item in value), Fraction(0))
    )


def vector_l2_upper(vector: np.ndarray | Sequence[float]) -> float:
    """Outward upper bound on the exact Euclidean norm of stored entries."""

    value = _finite_array(vector, ndim=1, name="vector")
    squares = sum(
        (_fraction(item) * _fraction(item) for item in value),
        Fraction(0),
    )
    return _sqrt_fraction_upper(squares)


def _row_l2_uppers(matrix: np.ndarray) -> np.ndarray:
    result = np.empty(matrix.shape[0], dtype=np.float64)
    for row in range(matrix.shape[0]):
        result[row] = vector_l2_upper(matrix[row])
    return result


def _frobenius_upper(matrix: np.ndarray) -> float:
    return vector_l2_upper(np.asarray(matrix, dtype=np.float64).reshape(-1))


def _schur_upper(matrix: np.ndarray) -> float:
    """Return ``sqrt(||A||_1 ||A||_inf)`` with exact reductions."""

    if matrix.size == 0:
        return 0.0
    row_sums = [
        sum((_fraction(abs(item)) for item in row), Fraction(0))
        for row in matrix
    ]
    column_sums = [
        sum(
            (_fraction(abs(matrix[row, column])) for row in range(matrix.shape[0])),
            Fraction(0),
        )
        for column in range(matrix.shape[1])
    ]
    one = max(column_sums, default=Fraction(0))
    infinity = max(row_sums, default=Fraction(0))
    return _sqrt_fraction_upper(one * infinity)


def _exact_dot_interval(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    if left.shape != right.shape:
        raise ValueError("dot operands have different shapes")
    exact = sum(
        (_fraction(a) * _fraction(b) for a, b in zip(left, right)),
        Fraction(0),
    )
    return _fraction_to_lower(exact), (
        _fraction_to_upper(exact)
        if exact >= 0
        else -_fraction_to_lower(-exact)
    )


def _transpose_matvec_abs_upper(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Componentwise upper bounds for ``abs(matrix.T @ vector)``."""

    if matrix.shape[0] != vector.size:
        raise ValueError("matrix/vector dimensions differ")
    result = np.empty(matrix.shape[1], dtype=np.float64)
    for column in range(matrix.shape[1]):
        exact = sum(
            (
                _fraction(matrix[row, column]) * _fraction(vector[row])
                for row in range(matrix.shape[0])
            ),
            Fraction(0),
        )
        result[column] = _fraction_to_upper(abs(exact))
    return result


def matrix_sha256(matrix: np.ndarray | Sequence[Sequence[float]]) -> str:
    """Hash shape plus canonical C-order float64 bytes."""

    value = _finite_array(matrix, ndim=2, name="matrix")
    canonical = np.ascontiguousarray(value.astype("<f8", copy=False))
    digest = hashlib.sha256()
    digest.update(b"rankbounds-affine-matrix-f64-v1\0")
    digest.update(f"{canonical.shape[0]},{canonical.shape[1]}\0".encode("ascii"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class BlockPartition:
    """A complete, non-overlapping partition represented by boundaries."""

    boundaries: tuple[int, ...]

    def __post_init__(self) -> None:
        values = tuple(int(value) for value in self.boundaries)
        if len(values) < 2:
            raise ValueError("a partition needs at least one block")
        if values[0] != 0:
            raise ValueError("partition must start at zero")
        if any(right <= left for left, right in zip(values, values[1:])):
            raise ValueError("partition boundaries must be strictly increasing")
        object.__setattr__(self, "boundaries", values)

    @property
    def length(self) -> int:
        return self.boundaries[-1]

    @property
    def block_count(self) -> int:
        return len(self.boundaries) - 1

    @property
    def slices(self) -> tuple[slice, ...]:
        return tuple(
            slice(left, right)
            for left, right in zip(self.boundaries, self.boundaries[1:])
        )

    def require_length(self, length: int) -> None:
        if self.length != int(length):
            raise ValueError(
                f"partition length {self.length} does not match {int(length)}"
            )

    @classmethod
    def from_sizes(cls, sizes: Sequence[int]) -> "BlockPartition":
        if not sizes or any(int(size) <= 0 for size in sizes):
            raise ValueError("block sizes must be nonempty and positive")
        boundaries = [0]
        for size in sizes:
            boundaries.append(boundaries[-1] + int(size))
        return cls(tuple(boundaries))

    @classmethod
    def uniform(cls, length: int, block_size: int) -> "BlockPartition":
        length = int(length)
        block_size = int(block_size)
        if length <= 0 or block_size <= 0:
            raise ValueError("length and block_size must be positive")
        boundaries = list(range(0, length, block_size))
        boundaries.append(length)
        return cls(tuple(boundaries))


def _coerce_partition(
    length: int,
    partition: BlockPartition | Sequence[int] | int,
) -> BlockPartition:
    if isinstance(partition, BlockPartition):
        result = partition
    elif isinstance(partition, int):
        result = BlockPartition.uniform(length, partition)
    else:
        values = tuple(int(item) for item in partition)
        if len(values) >= 2 and values[0] == 0 and values[-1] == length:
            result = BlockPartition(values)
        else:
            result = BlockPartition.from_sizes(values)
    result.require_length(length)
    return result


def _radii(
    value: Sequence[float] | np.ndarray,
    block_count: int,
) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (block_count,):
        raise ValueError("one radius is required for each block")
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError("block radii must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class CertifiedSpectralUpper:
    """A matrix-bound proof object for a spectral-norm upper bound."""

    value: float
    method: str
    matrix_sha256: str
    shape: tuple[int, int]

    def __post_init__(self) -> None:
        if math.isnan(float(self.value)) or float(self.value) < 0:
            raise ValueError("certified spectral value must be nonnegative")
        if self.method not in (
            "frobenius",
            "schur",
            "min_frobenius_schur",
        ):
            raise ValueError("unrecognized certified spectral method")
        if (
            len(self.matrix_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.matrix_sha256)
        ):
            raise ValueError("matrix_sha256 must be lowercase SHA-256")
        if len(self.shape) != 2 or any(int(item) < 0 for item in self.shape):
            raise ValueError("invalid matrix shape")


@dataclass(frozen=True)
class PowerIterationEstimate:
    """A diagnostic lower/nominal estimate, deliberately not a proof type."""

    value: float
    iterations: int
    matrix_sha256: str
    shape: tuple[int, int]
    certified: bool = False


def certified_spectral_upper(
    matrix: np.ndarray | Sequence[Sequence[float]],
    *,
    method: str = "min_frobenius_schur",
) -> CertifiedSpectralUpper:
    """Build a safe spectral upper from Frobenius and/or Schur bounds."""

    value = _finite_array(matrix, ndim=2, name="matrix")
    lowered = str(method).lower()
    if "power" in lowered or "random" in lowered:
        raise UnsafeBoundMethodError(
            "power/randomized iteration is not a certified spectral upper"
        )
    if lowered not in ("frobenius", "schur", "min_frobenius_schur"):
        raise ValueError("unsupported certified spectral method")
    frobenius = _frobenius_upper(value)
    schur = _schur_upper(value)
    if lowered == "frobenius":
        bound = frobenius
    elif lowered == "schur":
        bound = schur
    else:
        bound = min(frobenius, schur)
    return CertifiedSpectralUpper(
        value=bound,
        method=lowered,
        matrix_sha256=matrix_sha256(value),
        shape=value.shape,
    )


def power_iteration_estimate(
    matrix: np.ndarray | Sequence[Sequence[float]],
    *,
    iterations: int = 8,
    start: np.ndarray | Sequence[float] | None = None,
) -> PowerIterationEstimate:
    """Return a deterministic diagnostic estimate, never a certificate."""

    value = _finite_array(matrix, ndim=2, name="matrix")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if value.shape[1] == 0:
        estimate = 0.0
    else:
        if start is None:
            vector = np.ones(value.shape[1], dtype=np.float64)
        else:
            vector = _finite_array(start, ndim=1, name="start").copy()
            if vector.size != value.shape[1]:
                raise ValueError("power start has incompatible dimension")
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise ValueError("power start must be nonzero")
        vector /= norm
        estimate = 0.0
        for _ in range(iterations):
            image = value @ vector
            estimate = float(np.linalg.norm(image))
            adjoint = value.T @ image
            adjoint_norm = float(np.linalg.norm(adjoint))
            if adjoint_norm == 0:
                estimate = 0.0
                break
            vector = adjoint / adjoint_norm
        estimate = float(np.linalg.norm(value @ vector))
    return PowerIterationEstimate(
        value=estimate,
        iterations=int(iterations),
        matrix_sha256=matrix_sha256(value),
        shape=value.shape,
    )


def require_certified_upper(
    matrix: np.ndarray | Sequence[Sequence[float]],
    proof: CertifiedSpectralUpper,
) -> float:
    """Validate proof type, shape, and hash before returning its value."""

    value = _finite_array(matrix, ndim=2, name="matrix")
    if not isinstance(proof, CertifiedSpectralUpper):
        raise UnsafeBoundMethodError(
            "a CertifiedSpectralUpper bound object is required"
        )
    if proof.shape != value.shape or proof.matrix_sha256 != matrix_sha256(value):
        raise ValueError("spectral proof is bound to a different matrix")
    return float(proof.value)


@dataclass(frozen=True)
class BlockwiseCoordinateBound:
    partition: BlockPartition
    block_radii: np.ndarray
    contributions: np.ndarray
    radius: np.ndarray


@dataclass(frozen=True)
class BlockwiseDirectionalBound:
    partition: BlockPartition
    block_radii: np.ndarray
    direction: np.ndarray
    contributions: np.ndarray
    total: float


@dataclass(frozen=True)
class BlockwiseOutputL2Bound:
    partition: BlockPartition
    block_radii: np.ndarray
    spectral_bounds: tuple[CertifiedSpectralUpper, ...]
    contributions: np.ndarray
    total: float


def coordinate_bound(
    matrix: np.ndarray | Sequence[Sequence[float]],
    partition: BlockPartition | Sequence[int] | int,
    block_radii: Sequence[float] | np.ndarray,
) -> BlockwiseCoordinateBound:
    """Bound every output coordinate for independent input L2 blocks."""

    value = _finite_array(matrix, ndim=2, name="matrix")
    blocks = _coerce_partition(value.shape[1], partition)
    radii = _radii(block_radii, blocks.block_count)
    contributions = np.empty(
        (value.shape[0], blocks.block_count), dtype=np.float64
    )
    for index, block_slice in enumerate(blocks.slices):
        row_norms = _row_l2_uppers(value[:, block_slice])
        for row, norm in enumerate(row_norms):
            contributions[row, index] = _product_upper(radii[index], norm)
    total = np.array(
        [_sum_upper(row) for row in contributions], dtype=np.float64
    )
    return BlockwiseCoordinateBound(
        partition=blocks,
        block_radii=radii.copy(),
        contributions=contributions,
        radius=total,
    )


def directional_bound(
    matrix: np.ndarray | Sequence[Sequence[float]],
    direction: np.ndarray | Sequence[float],
    partition: BlockPartition | Sequence[int] | int,
    block_radii: Sequence[float] | np.ndarray,
) -> BlockwiseDirectionalBound:
    """Bound ``abs(direction.T @ matrix @ delta)`` over block L2 balls."""

    value = _finite_array(matrix, ndim=2, name="matrix")
    vector = _finite_array(direction, ndim=1, name="direction")
    if vector.size != value.shape[0]:
        raise ValueError("direction dimension differs from matrix output")
    blocks = _coerce_partition(value.shape[1], partition)
    radii = _radii(block_radii, blocks.block_count)
    contributions = np.empty(blocks.block_count, dtype=np.float64)
    for index, block_slice in enumerate(blocks.slices):
        projected_abs = _transpose_matvec_abs_upper(
            value[:, block_slice], vector
        )
        norm = vector_l2_upper(projected_abs)
        contributions[index] = _product_upper(radii[index], norm)
    return BlockwiseDirectionalBound(
        partition=blocks,
        block_radii=radii.copy(),
        direction=vector.copy(),
        contributions=contributions,
        total=_sum_upper(contributions),
    )


def output_l2_bound(
    matrix: np.ndarray | Sequence[Sequence[float]],
    partition: BlockPartition | Sequence[int] | int,
    block_radii: Sequence[float] | np.ndarray,
    *,
    spectral_bounds: Sequence[CertifiedSpectralUpper] | None = None,
) -> BlockwiseOutputL2Bound:
    """Bound output L2 error using one certified norm proof per input block."""

    value = _finite_array(matrix, ndim=2, name="matrix")
    blocks = _coerce_partition(value.shape[1], partition)
    radii = _radii(block_radii, blocks.block_count)
    matrices = [value[:, block_slice] for block_slice in blocks.slices]
    if spectral_bounds is None:
        proofs = tuple(certified_spectral_upper(block) for block in matrices)
    else:
        if len(spectral_bounds) != blocks.block_count:
            raise ValueError("one spectral proof is required for each block")
        proofs = tuple(spectral_bounds)
        for block, proof in zip(matrices, proofs):
            require_certified_upper(block, proof)
    contributions = np.array(
        [
            _product_upper(radius, proof.value)
            for radius, proof in zip(radii, proofs)
        ],
        dtype=np.float64,
    )
    return BlockwiseOutputL2Bound(
        partition=blocks,
        block_radii=radii.copy(),
        spectral_bounds=proofs,
        contributions=contributions,
        total=_sum_upper(contributions),
    )


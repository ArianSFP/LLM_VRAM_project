"""Affine uncertainty sets with explicit shared and independent symbols.

An :class:`AffineSet` denotes

``centre + sum_s generator_s @ u_s + [-r, r] + E * B_2``

where each ``u_s`` uses the domain declared by its :class:`SignedBlock`.
Globally equal symbol IDs mean the same latent variable.  ``add_shared``
preserves that identity (and therefore cancellation); ``add_independent``
requires an explicit fresh namespace and constructs a Minkowski sum.

Coordinate remainder and isotropic L2 remainder are deliberately anonymous:
they are always combined conservatively and never silently treated as shared.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Mapping, Sequence

import numpy as np

from blockwise_bounds import (
    CertifiedSpectralUpper,
    _fraction,
    _fraction_to_lower,
    _fraction_to_upper,
    _product_upper,
    _sum_upper,
    certified_spectral_upper,
    require_certified_upper,
    vector_l2_upper,
)
from signed_blocks import (
    SignedBlock,
    SymbolBlockId,
    SymbolFactory,
    coordinate_radius_upper,
    merge_shared_blocks,
    quantize_block,
    support_upper,
)


__all__ = [
    "AffineSet",
    "SupportInterval",
]


def _finite_vector(
    value: np.ndarray | Sequence[float],
    name: str,
) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be one finite vector")
    return result


def _finite_matrix(
    value: np.ndarray | Sequence[Sequence[float]],
    name: str,
) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be one finite matrix")
    return result


def _freeze(value: np.ndarray) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True, order="C")
    result.flags.writeable = False
    return result


def _signed_upper(value: Fraction) -> float:
    return (
        _fraction_to_upper(value)
        if value >= 0
        else -_fraction_to_lower(-value)
    )


def _round_fraction(value: Fraction) -> tuple[float, float]:
    try:
        decoded = float(value)
    except OverflowError as exc:
        raise ValueError("certified affine arithmetic overflows float64") from exc
    if not math.isfinite(decoded):
        raise ValueError("certified affine arithmetic overflows float64")
    return decoded, _fraction_to_upper(abs(value - _fraction(decoded)))


def _add_vectors_with_error(
    left: np.ndarray,
    right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if left.shape != right.shape:
        raise ValueError("vector shapes differ")
    decoded = np.empty_like(left)
    error = np.empty_like(left)
    for index in range(left.size):
        decoded[index], error[index] = _round_fraction(
            _fraction(left[index]) + _fraction(right[index])
        )
    return decoded, error


def _matvec_with_error(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if matrix.shape[1] != vector.size:
        raise ValueError("matrix/vector dimensions differ")
    decoded = np.empty(matrix.shape[0], dtype=np.float64)
    error = np.empty(matrix.shape[0], dtype=np.float64)
    for row in range(matrix.shape[0]):
        exact = sum(
            (
                _fraction(matrix[row, column]) * _fraction(vector[column])
                for column in range(matrix.shape[1])
            ),
            Fraction(0),
        )
        decoded[row], error[row] = _round_fraction(exact)
    return decoded, error


def _matmul_with_error(
    left: np.ndarray,
    right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if left.shape[1] != right.shape[0]:
        raise ValueError("matrix dimensions differ")
    decoded = np.empty((left.shape[0], right.shape[1]), dtype=np.float64)
    error = np.empty_like(decoded)
    for row in range(left.shape[0]):
        for column in range(right.shape[1]):
            exact = sum(
                (
                    _fraction(left[row, inner])
                    * _fraction(right[inner, column])
                    for inner in range(left.shape[1])
                ),
                Fraction(0),
            )
            decoded[row, column], error[row, column] = _round_fraction(exact)
    return decoded, error


def _generator_error_radius(
    entry_error: np.ndarray,
    domain: str,
) -> np.ndarray:
    result = np.empty(entry_error.shape[0], dtype=np.float64)
    for row in range(entry_error.shape[0]):
        if domain == "box":
            result[row] = _sum_upper(entry_error[row])
        else:
            result[row] = vector_l2_upper(entry_error[row])
    return result


def _coordinate_map_radius(
    matrix: np.ndarray,
    radius: np.ndarray,
) -> np.ndarray:
    result = np.empty(matrix.shape[0], dtype=np.float64)
    for row in range(matrix.shape[0]):
        exact = sum(
            (
                abs(_fraction(matrix[row, column])) * _fraction(radius[column])
                for column in range(matrix.shape[1])
            ),
            Fraction(0),
        )
        result[row] = _fraction_to_upper(exact)
    return result


def _sum_radius_vectors(*values: np.ndarray) -> np.ndarray:
    if not values:
        raise ValueError("at least one radius vector is required")
    shape = values[0].shape
    if any(value.shape != shape for value in values):
        raise ValueError("radius vector shapes differ")
    return np.array(
        [_sum_upper(value[index] for value in values) for index in range(shape[0])],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class SupportInterval:
    """Outward scalar interval for a directional affine image."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if math.isnan(float(self.lower)) or math.isnan(float(self.upper)):
            raise ValueError("support interval may not contain NaN")
        if float(self.lower) > float(self.upper):
            raise ValueError("support interval endpoints are reversed")

    def contains(self, value: float) -> bool:
        return self.lower <= float(value) <= self.upper


@dataclass(frozen=True)
class AffineSet:
    """A centre, named signed blocks, and conservative anonymous remainders."""

    centre: np.ndarray
    blocks: tuple[SignedBlock, ...] = ()
    coordinate_radius: np.ndarray | float = 0.0
    isotropic_l2_radius: float = 0.0

    def __post_init__(self) -> None:
        centre = _finite_vector(self.centre, "centre")
        blocks = tuple(self.blocks)
        seen: set[SymbolBlockId] = set()
        for block in blocks:
            if not isinstance(block, SignedBlock):
                raise TypeError("blocks must contain SignedBlock values")
            if block.output_dim != centre.size:
                raise ValueError("block output dimension differs from centre")
            if block.symbol_id in seen:
                raise ValueError(
                    "duplicate symbol ID inside one AffineSet; merge it first"
                )
            seen.add(block.symbol_id)
        radius = np.broadcast_to(
            np.asarray(self.coordinate_radius, dtype=np.float64),
            centre.shape,
        )
        if not np.all(np.isfinite(radius)) or np.any(radius < 0):
            raise ValueError("coordinate radius must be finite/nonnegative")
        l2_radius = float(self.isotropic_l2_radius)
        if not math.isfinite(l2_radius) or l2_radius < 0:
            raise ValueError("isotropic L2 radius must be finite/nonnegative")
        object.__setattr__(self, "centre", _freeze(centre))
        object.__setattr__(
            self,
            "blocks",
            tuple(sorted(blocks, key=lambda block: block.symbol_id)),
        )
        object.__setattr__(self, "coordinate_radius", _freeze(radius))
        object.__setattr__(self, "isotropic_l2_radius", l2_radius)

    @property
    def dimension(self) -> int:
        return self.centre.size

    @classmethod
    def point(cls, value: np.ndarray | Sequence[float]) -> "AffineSet":
        return cls(np.asarray(value, dtype=np.float64))

    def support_interval(
        self,
        direction: np.ndarray | Sequence[float],
    ) -> SupportInterval:
        """Return a sound directional interval after shared IDs are merged."""

        vector = _finite_vector(direction, "direction")
        if vector.size != self.dimension:
            raise ValueError("direction dimension differs from affine set")
        centre_exact = sum(
            (
                _fraction(vector[index]) * _fraction(self.centre[index])
                for index in range(self.dimension)
            ),
            Fraction(0),
        )
        contributions = [support_upper(block, vector) for block in self.blocks]
        coordinate = sum(
            (
                abs(_fraction(vector[index]))
                * _fraction(self.coordinate_radius[index])
                for index in range(self.dimension)
            ),
            Fraction(0),
        )
        contributions.append(_fraction_to_upper(coordinate))
        contributions.append(
            _product_upper(vector_l2_upper(vector), self.isotropic_l2_radius)
        )
        radius = _sum_upper(contributions)
        exact_radius = _fraction(radius)
        return SupportInterval(
            _fraction_to_lower(centre_exact - exact_radius),
            _signed_upper(centre_exact + exact_radius),
        )

    def interval_hull(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a coordinate box containing the complete affine set."""

        total = self.coordinate_radius.copy()
        for block in self.blocks:
            total = _sum_radius_vectors(total, coordinate_radius_upper(block))
        if self.isotropic_l2_radius:
            total = _sum_radius_vectors(
                total,
                np.full(self.dimension, self.isotropic_l2_radius),
            )
        lower = np.empty(self.dimension, dtype=np.float64)
        upper = np.empty(self.dimension, dtype=np.float64)
        for index in range(self.dimension):
            radius = _fraction(total[index])
            centre = _fraction(self.centre[index])
            lower[index] = _fraction_to_lower(centre - radius)
            upper[index] = _signed_upper(centre + radius)
        return lower, upper

    def add_shared(self, other: "AffineSet") -> "AffineSet":
        """Add sets while preserving equal symbol identities and cancellation."""

        if not isinstance(other, AffineSet) or other.dimension != self.dimension:
            raise ValueError("affine-set dimensions differ")
        centre, centre_error = _add_vectors_with_error(
            self.centre, other.centre
        )
        merged = merge_shared_blocks((*self.blocks, *other.blocks))
        merge_error = merged.coordinate_rounding_radius
        if merge_error.size == 0:
            merge_error = np.zeros(self.dimension, dtype=np.float64)
        coordinate = _sum_radius_vectors(
            self.coordinate_radius,
            other.coordinate_radius,
            centre_error,
            merge_error,
        )
        return AffineSet(
            centre,
            merged.blocks,
            coordinate,
            _sum_upper(
                (self.isotropic_l2_radius, other.isotropic_l2_radius)
            ),
        )

    def add_independent(
        self,
        other: "AffineSet",
        *,
        namespace: str,
    ) -> "AffineSet":
        """Minkowski-add ``other`` after explicitly freshening all its symbols."""

        if not isinstance(other, AffineSet) or other.dimension != self.dimension:
            raise ValueError("affine-set dimensions differ")
        existing = {block.symbol_id for block in self.blocks}
        factory = SymbolFactory(namespace)
        mapping: dict[SymbolBlockId, SymbolBlockId] = {}
        fresh: list[SignedBlock] = []
        for block in other.blocks:
            if block.symbol_id not in mapping:
                candidate = factory.allocate()
                while candidate in existing:
                    candidate = factory.allocate()
                mapping[block.symbol_id] = candidate
                existing.add(candidate)
            fresh.append(block.with_symbol(mapping[block.symbol_id]))
        centre, centre_error = _add_vectors_with_error(
            self.centre, other.centre
        )
        coordinate = _sum_radius_vectors(
            self.coordinate_radius,
            other.coordinate_radius,
            centre_error,
        )
        return AffineSet(
            centre,
            (*self.blocks, *fresh),
            coordinate,
            _sum_upper(
                (self.isotropic_l2_radius, other.isotropic_l2_radius)
            ),
        )

    def negated(self) -> "AffineSet":
        return AffineSet(
            -self.centre,
            tuple(block.negated() for block in self.blocks),
            self.coordinate_radius,
            self.isotropic_l2_radius,
        )

    def subtract_shared(self, other: "AffineSet") -> "AffineSet":
        return self.add_shared(other.negated())

    def linear_map_certified(
        self,
        matrix: np.ndarray | Sequence[Sequence[float]],
        *,
        spectral_bound: CertifiedSpectralUpper | None = None,
        arithmetic_radius: np.ndarray | Sequence[float] | float = 0.0,
    ) -> "AffineSet":
        """Map the complete set through a stored matrix with rounding enclosure."""

        value = _finite_matrix(matrix, "matrix")
        if value.shape[1] != self.dimension:
            raise ValueError("matrix input dimension differs from affine set")
        centre, centre_error = _matvec_with_error(value, self.centre)
        mapped_blocks: list[SignedBlock] = []
        generator_error = np.zeros(value.shape[0], dtype=np.float64)
        for block in self.blocks:
            decoded, entry_error = _matmul_with_error(
                value, block.generator
            )
            block_error = _generator_error_radius(
                entry_error, block.domain
            )
            generator_error = _sum_radius_vectors(
                generator_error, block_error
            )
            if np.any(decoded != 0.0):
                mapped_blocks.append(
                    SignedBlock(block.symbol_id, decoded, block.domain)
                )
        mapped_coordinate = _coordinate_map_radius(
            value, self.coordinate_radius
        )
        arithmetic = np.broadcast_to(
            np.asarray(arithmetic_radius, dtype=np.float64),
            (value.shape[0],),
        )
        if not np.all(np.isfinite(arithmetic)) or np.any(arithmetic < 0):
            raise ValueError("arithmetic radius must be finite/nonnegative")
        coordinate = _sum_radius_vectors(
            centre_error,
            generator_error,
            mapped_coordinate,
            arithmetic,
        )
        proof = (
            certified_spectral_upper(value)
            if spectral_bound is None
            else spectral_bound
        )
        sigma = require_certified_upper(value, proof)
        l2_radius = _product_upper(self.isotropic_l2_radius, sigma)
        return AffineSet(
            centre,
            tuple(mapped_blocks),
            coordinate,
            l2_radius,
        )

    def quantized_enclosure(
        self,
        dtype: str | np.dtype = np.float32,
        *,
        quantize_centre: bool = True,
        quantize_generators: bool = True,
    ) -> "AffineSet":
        """Decode lower-precision metadata and inflate a containment remainder."""

        target = np.dtype(dtype)
        if target.kind != "f" or target.itemsize not in (2, 4, 8):
            raise ValueError("quantized affine dtype must be float16/32/64")
        coordinate = self.coordinate_radius.copy()
        if quantize_centre:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                centre = self.centre.astype(target).astype(np.float64)
            if not np.all(np.isfinite(centre)):
                raise ValueError("centre is not representable in requested dtype")
            centre_error = np.array(
                [
                    _fraction_to_upper(
                        abs(_fraction(old) - _fraction(new))
                    )
                    for old, new in zip(self.centre, centre)
                ],
                dtype=np.float64,
            )
            coordinate = _sum_radius_vectors(coordinate, centre_error)
        else:
            centre = self.centre.copy()

        blocks: list[SignedBlock] = []
        for block in self.blocks:
            if quantize_generators:
                quantized = quantize_block(block, target)
                blocks.append(quantized.block)
                coordinate = _sum_radius_vectors(
                    coordinate, quantized.coordinate_error_radius
                )
            else:
                blocks.append(block)
        return AffineSet(
            centre,
            tuple(blocks),
            coordinate,
            self.isotropic_l2_radius,
        )

    def sample(
        self,
        symbols: Mapping[SymbolBlockId, np.ndarray | Sequence[float]],
        *,
        coordinate_offset: np.ndarray | Sequence[float] | None = None,
        l2_offset: np.ndarray | Sequence[float] | None = None,
    ) -> np.ndarray:
        """Evaluate one admissible point; intended for deterministic tests."""

        expected = {block.symbol_id for block in self.blocks}
        if set(symbols) != expected:
            raise ValueError("symbol assignment does not match affine blocks")
        result = self.centre.copy()
        for block in self.blocks:
            latent = _finite_vector(symbols[block.symbol_id], "latent symbol")
            if latent.size != block.latent_dim:
                raise ValueError("latent symbol dimension differs")
            if block.domain == "box":
                if np.any(np.abs(latent) > 1.0):
                    raise ValueError("box symbol lies outside [-1,1]")
            elif vector_l2_upper(latent) > 1.0:
                raise ValueError("L2 symbol lies outside the unit ball")
            result = result + block.generator @ latent
        if coordinate_offset is not None:
            offset = _finite_vector(coordinate_offset, "coordinate_offset")
            if offset.size != self.dimension or np.any(
                np.abs(offset) > self.coordinate_radius
            ):
                raise ValueError("coordinate offset lies outside remainder")
            result = result + offset
        if l2_offset is not None:
            offset = _finite_vector(l2_offset, "l2_offset")
            if (
                offset.size != self.dimension
                or vector_l2_upper(offset) > self.isotropic_l2_radius
            ):
                raise ValueError("L2 offset lies outside remainder")
            result = result + offset
        return result


"""Affine generators with explicit identities and independent coordinate tails.

Generator IDs are semantic noise-symbol identities.  Coefficients with the
same ID may cancel under addition because they describe the same symbol.
Independent tails are radii, have no identity, and are always added by
absolute magnitude; they can never acquire false cancellation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .interval_arithmetic import (
    Interval,
    as_float64,
    interval_add,
    interval_dot,
    interval_mul,
    interval_sum,
    require_finite,
    upper_add,
    upper_product,
)


def _signed_view(interval: Interval) -> tuple[np.ndarray, np.ndarray]:
    return interval.center_radius()


def _coordinate_dot_interval(left: np.ndarray, right: np.ndarray) -> Interval:
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("coordinate dot operands must be aligned vectors")
    return interval_dot(Interval.point(left), Interval.point(right))


@dataclass(frozen=True)
class AffineUncertainty:
    """Set ``center + sum(generator[id] * eps_id) + independent_tail``.

    Each ``eps_id`` lies in ``[-1, 1]``.  The independent tail is an
    elementwise box with no shared identity across objects.
    """

    center: np.ndarray
    generator_ids: tuple[str, ...]
    generators: np.ndarray
    independent_tail_radius: np.ndarray

    def __post_init__(self) -> None:
        center = as_float64(self.center)
        generators = as_float64(self.generators)
        tail = as_float64(self.independent_tail_radius)
        ids = tuple(str(value) for value in self.generator_ids)
        if center.ndim != 1:
            raise ValueError("affine center must be one-dimensional")
        if generators.ndim != 2 or generators.shape != (len(ids), center.size):
            raise ValueError("generators must have shape [generator_id, dimension]")
        if tail.shape != center.shape:
            raise ValueError("independent tail shape must match the center")
        if len(set(ids)) != len(ids):
            raise ValueError("generator IDs must be unique")
        require_finite(center, generators, tail, what="affine uncertainty")
        if np.any(tail < 0.0):
            raise ValueError("independent tail radius must be nonnegative")
        object.__setattr__(self, "center", np.array(center, copy=True))
        object.__setattr__(self, "generator_ids", ids)
        object.__setattr__(self, "generators", np.array(generators, copy=True))
        object.__setattr__(self, "independent_tail_radius", np.array(tail, copy=True))

    @classmethod
    def point(cls, value: object) -> "AffineUncertainty":
        center = as_float64(value)
        if center.ndim != 1:
            raise ValueError("affine point must be one-dimensional")
        return cls(center, (), np.empty((0, center.size)), np.zeros_like(center))

    @property
    def centre(self) -> np.ndarray:
        return self.center

    @property
    def dimension(self) -> int:
        return self.center.size

    @property
    def generator_count(self) -> int:
        return len(self.generator_ids)

    def generator_map(self) -> dict[str, np.ndarray]:
        return {
            identity: self.generators[index].copy()
            for index, identity in enumerate(self.generator_ids)
        }

    def aligned_generators(self, identities: Sequence[str]) -> np.ndarray:
        source = {identity: index for index, identity in enumerate(self.generator_ids)}
        result = np.zeros((len(identities), self.dimension), dtype=np.float64)
        for target, identity in enumerate(identities):
            if identity in source:
                result[target] = self.generators[source[identity]]
        return result

    def generator_radius(self) -> np.ndarray:
        if self.generator_count == 0:
            return np.zeros_like(self.center)
        return interval_sum(Interval.point(np.abs(self.generators)), axis=0).upper

    def coordinate_radius(self) -> np.ndarray:
        return upper_add(self.generator_radius(), self.independent_tail_radius)

    def interval(self) -> Interval:
        return Interval.from_center_radius(self.center, self.coordinate_radius())

    def sample(self, symbols: dict[str, float], independent_tail: object | None = None) -> np.ndarray:
        epsilon = np.asarray([symbols[identity] for identity in self.generator_ids], dtype=np.float64)
        if np.any(np.abs(epsilon) > 1.0) or not np.all(np.isfinite(epsilon)):
            raise ValueError("affine noise symbols must be finite and in [-1, 1]")
        tail = (
            np.zeros_like(self.center)
            if independent_tail is None
            else as_float64(independent_tail)
        )
        if tail.shape != self.center.shape or np.any(np.abs(tail) > self.independent_tail_radius):
            raise ValueError("independent tail sample exceeds its radius")
        return self.center + epsilon @ self.generators + tail

    def add(self, other: "AffineUncertainty") -> "AffineUncertainty":
        if self.dimension != other.dimension:
            raise ValueError("affine dimensions differ")
        identities = self.generator_ids + tuple(
            identity for identity in other.generator_ids if identity not in self.generator_ids
        )
        left = self.aligned_generators(identities)
        right = other.aligned_generators(identities)
        output_generators = np.empty_like(left)
        generator_rounding = np.zeros(self.dimension, dtype=np.float64)
        left_ids = set(self.generator_ids)
        right_ids = set(other.generator_ids)
        for index, identity in enumerate(identities):
            if identity not in left_ids:
                output_generators[index] = right[index]
            elif identity not in right_ids:
                output_generators[index] = left[index]
            else:
                combined = interval_add(Interval.point(left[index]), Interval.point(right[index]))
                center, radius = _signed_view(combined)
                output_generators[index] = center
                generator_rounding = upper_add(generator_rounding, radius)
        center_interval = interval_add(Interval.point(self.center), Interval.point(other.center))
        center, center_rounding = _signed_view(center_interval)
        tail = upper_add(
            self.independent_tail_radius,
            other.independent_tail_radius,
            center_rounding,
            generator_rounding,
        )
        return AffineUncertainty(center, identities, output_generators, tail)

    def negate(self) -> "AffineUncertainty":
        return AffineUncertainty(
            -self.center,
            self.generator_ids,
            -self.generators,
            self.independent_tail_radius,
        )

    def subtract(self, other: "AffineUncertainty") -> "AffineUncertainty":
        return self.add(other.negate())

    def scale(self, coefficient: float) -> "AffineUncertainty":
        scalar = np.float64(coefficient)
        require_finite(scalar, what="affine scale")
        center_interval = interval_mul(Interval.point(self.center), Interval.point(scalar))
        center, center_rounding = _signed_view(center_interval)
        generators = np.empty_like(self.generators)
        generator_rounding = np.zeros(self.dimension, dtype=np.float64)
        for index, row in enumerate(self.generators):
            enclosed = interval_mul(Interval.point(row), Interval.point(scalar))
            generators[index], rounding = _signed_view(enclosed)
            generator_rounding = upper_add(generator_rounding, rounding)
        tail = upper_add(
            upper_product(abs(scalar), self.independent_tail_radius),
            center_rounding,
            generator_rounding,
        )
        return AffineUncertainty(center, self.generator_ids, generators, tail)

    def linear(self, matrix: object) -> "AffineUncertainty":
        transform = as_float64(matrix)
        if transform.ndim != 2 or transform.shape[1] != self.dimension:
            raise ValueError("linear transform must have shape [output, input]")
        require_finite(transform, what="affine linear transform")
        output_dimension = transform.shape[0]
        center = np.empty(output_dimension, dtype=np.float64)
        center_rounding = np.empty(output_dimension, dtype=np.float64)
        generators = np.empty((self.generator_count, output_dimension), dtype=np.float64)
        generator_rounding = np.zeros(output_dimension, dtype=np.float64)
        tail_linear = np.empty(output_dimension, dtype=np.float64)
        for output, row in enumerate(transform):
            center_interval = _coordinate_dot_interval(row, self.center)
            center[output], center_rounding[output] = _signed_view(center_interval)
            tail_linear[output] = float(
                interval_dot(
                    Interval.point(np.abs(row)),
                    Interval.point(self.independent_tail_radius),
                ).upper
            )
            for generator in range(self.generator_count):
                enclosed = _coordinate_dot_interval(row, self.generators[generator])
                value, rounding = _signed_view(enclosed)
                generators[generator, output] = float(value)
                generator_rounding[output] = float(
                    upper_add(generator_rounding[output], rounding)
                )
        tail = upper_add(tail_linear, center_rounding, generator_rounding)
        return AffineUncertainty(center, self.generator_ids, generators, tail)

    def directional_interval(self, direction: object) -> Interval:
        q = as_float64(direction)
        if q.ndim != 1 or q.size != self.dimension:
            raise ValueError("direction shape mismatch")
        require_finite(q, what="affine direction")
        center_interval = _coordinate_dot_interval(q, self.center)
        center, center_rounding = _signed_view(center_interval)
        generator_radius_terms: list[np.ndarray] = []
        generator_rounding_terms: list[np.ndarray] = []
        for row in self.generators:
            enclosed = _coordinate_dot_interval(q, row)
            coefficient, rounding = _signed_view(enclosed)
            generator_radius_terms.append(np.abs(coefficient))
            generator_rounding_terms.append(rounding)
        generator_radius = upper_add(*generator_radius_terms) if generator_radius_terms else np.asarray(0.0)
        generator_rounding = (
            upper_add(*generator_rounding_terms)
            if generator_rounding_terms
            else np.asarray(0.0)
        )
        tail_radius = interval_dot(
            Interval.point(np.abs(q)),
            Interval.point(self.independent_tail_radius),
        ).upper
        radius = upper_add(
            generator_radius, generator_rounding, tail_radius, center_rounding
        )
        return Interval.from_center_radius(center, radius)


def independent_box(center: object, radius: object) -> AffineUncertainty:
    center_array, radius_array = np.broadcast_arrays(as_float64(center), as_float64(radius))
    if center_array.ndim != 1:
        raise ValueError("independent box must be one-dimensional")
    return AffineUncertainty(
        center_array,
        (),
        np.empty((0, center_array.size)),
        radius_array,
    )


def generator_box(
    center: object,
    generator_ids: Iterable[str],
    generators: object,
    independent_tail_radius: object | None = None,
) -> AffineUncertainty:
    center_array = as_float64(center)
    tail = (
        np.zeros_like(center_array)
        if independent_tail_radius is None
        else as_float64(independent_tail_radius)
    )
    return AffineUncertainty(
        center_array,
        tuple(generator_ids),
        as_float64(generators),
        tail,
    )


__all__ = ["AffineUncertainty", "generator_box", "independent_box"]

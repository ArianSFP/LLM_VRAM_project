"""Signed centre + affine generators + certified L2-tail representation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def upward(value: float) -> float:
    if value < 0.0 or np.isnan(value):
        raise ValueError("radius must be nonnegative and not NaN")
    return float(np.nextafter(np.float64(value), np.inf))


@dataclass(frozen=True)
class HybridUncertainty:
    """Set ``centre + generators.T @ eps + tail``, ``|eps_i|<=1``.

    ``tail`` is any vector with Euclidean norm no larger than ``tail_l2``.
    Generator identities are preserved by linear and residual operations.
    """

    centre: np.ndarray
    generators: np.ndarray
    tail_l2: float

    def __post_init__(self) -> None:
        centre = np.asarray(self.centre, dtype=np.float64)
        generators = np.asarray(self.generators, dtype=np.float64)
        if centre.ndim != 1:
            raise ValueError("centre must be one-dimensional")
        if generators.ndim != 2 or generators.shape[1] != centre.size:
            raise ValueError("generators must have shape [generator, dimension]")
        if not np.all(np.isfinite(centre)) or not np.all(np.isfinite(generators)):
            raise ValueError("centre and generators must be finite")
        if not np.isfinite(self.tail_l2) or self.tail_l2 < 0.0:
            raise ValueError("tail_l2 must be finite and nonnegative")
        object.__setattr__(self, "centre", centre.copy())
        object.__setattr__(self, "generators", generators.copy())
        object.__setattr__(self, "tail_l2", float(self.tail_l2))

    @property
    def dimension(self) -> int:
        return self.centre.size

    @property
    def generator_count(self) -> int:
        return self.generators.shape[0]

    def coordinate_interval(self) -> tuple[np.ndarray, np.ndarray]:
        affine_radius = np.sum(np.abs(self.generators), axis=0)
        radius = np.nextafter(affine_radius + self.tail_l2, np.inf)
        return (
            np.nextafter(self.centre - radius, -np.inf),
            np.nextafter(self.centre + radius, np.inf),
        )

    def l2_radius(self) -> float:
        generator_radius = sum(float(np.linalg.norm(row)) for row in self.generators)
        return upward(generator_radius + self.tail_l2)

    def directional_interval(self, direction: np.ndarray) -> tuple[float, float, float]:
        q = np.asarray(direction, dtype=np.float64)
        if q.ndim != 1 or q.size != self.dimension:
            raise ValueError("direction shape mismatch")
        centre = float(q @ self.centre)
        generator_radius = float(np.sum(np.abs(self.generators @ q)))
        tail_radius = float(np.nextafter(np.linalg.norm(q), np.inf)) * self.tail_l2
        radius = upward(generator_radius + tail_radius)
        return centre, float(np.nextafter(centre - radius, -np.inf)), float(
            np.nextafter(centre + radius, np.inf)
        )

    def linear(self, matrix: np.ndarray, *, operator_norm_upper: float | None = None) -> "HybridUncertainty":
        transform = np.asarray(matrix, dtype=np.float64)
        if transform.ndim != 2 or transform.shape[1] != self.dimension:
            raise ValueError("matrix must have shape [output, input]")
        if operator_norm_upper is None:
            operator_norm_upper = upward(float(np.linalg.norm(transform, ord=2)))
        elif operator_norm_upper + 0.0 < float(np.linalg.norm(transform, ord=2)):
            raise ValueError("operator_norm_upper underestimates the reference spectral norm")
        return HybridUncertainty(
            transform @ self.centre,
            self.generators @ transform.T,
            upward(float(operator_norm_upper) * self.tail_l2),
        )

    def add(self, other: "HybridUncertainty", *, correlated: bool = False) -> "HybridUncertainty":
        if self.dimension != other.dimension:
            raise ValueError("uncertainty dimensions differ")
        if correlated:
            if self.generators.shape != other.generators.shape:
                raise ValueError("correlated addition requires matching generator identities")
            generators = self.generators + other.generators
        else:
            generators = np.vstack((self.generators, other.generators))
        return HybridUncertainty(
            self.centre + other.centre,
            generators,
            upward(self.tail_l2 + other.tail_l2),
        )


def from_box(lower: np.ndarray, upper: np.ndarray) -> HybridUncertainty:
    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    if low.ndim != 1 or low.shape != high.shape or np.any(low > high):
        raise ValueError("invalid interval box")
    centre = (low + high) / 2.0
    radii = np.nextafter((high - low) / 2.0, np.inf)
    return HybridUncertainty(centre, np.diag(radii), 0.0)


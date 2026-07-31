"""Proof-safe scalar tables for residual activation-codebook paths.

The table stores an outward interval for every dual-row/codeword dot product.
At runtime the selected scalar intervals are added and the still-exact
activation residual is bounded with blockwise Cauchy--Schwarz.  Codeword
selection is never trusted as a correctness claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from activation_codebook import ActivationEncoding, ResidualVQModel
from dual_reference import (
    IntervalVector,
    aggregate_weighted_intervals,
    block_l2_radii,
    interval_dot,
    transpose_matvec_interval,
)


def _freeze(value: np.ndarray, *, dtype: np.dtype | type = np.float64) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.flags.writeable = False
    return result


def _validated_interval(value: IntervalVector, *, name: str) -> IntervalVector:
    center = np.asarray(value.center, dtype=np.float64)
    radius = np.asarray(value.radius, dtype=np.float64)
    if (
        center.ndim != 1
        or radius.shape != center.shape
        or not np.all(np.isfinite(center))
        or not np.all(np.isfinite(radius))
        or np.any(radius < 0.0)
    ):
        raise ValueError(f"{name} must be one finite interval vector")
    return IntervalVector(_freeze(center), _freeze(radius), str(value.method))


def _absolute_interval_upper(value: IntervalVector) -> np.ndarray:
    nominal = np.abs(value.center) + value.radius
    result = np.where(
        (value.center == 0.0) & (value.radius == 0.0),
        0.0,
        np.nextafter(nominal, np.inf),
    )
    if not np.all(np.isfinite(result)):
        raise OverflowError("coefficient interval magnitude overflowed")
    return result


@dataclass(frozen=True)
class ScalarLookupStage:
    """One scalar interval table with shape ``[block, codeword]``."""

    stage_index: int
    center: np.ndarray
    radius: np.ndarray

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=np.float64)
        radius = np.asarray(self.radius, dtype=np.float64)
        if (
            center.ndim != 2
            or center.shape[0] <= 0
            or center.shape[1] <= 0
            or radius.shape != center.shape
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(radius))
            or np.any(radius < 0.0)
        ):
            raise ValueError("scalar lookup stage has invalid intervals")
        if isinstance(self.stage_index, bool) or int(self.stage_index) < 0:
            raise ValueError("stage_index must be nonnegative")
        object.__setattr__(self, "stage_index", int(self.stage_index))
        object.__setattr__(self, "center", _freeze(center))
        object.__setattr__(self, "radius", _freeze(radius))


@dataclass(frozen=True)
class ScalarLookupTable:
    """Scalar lookup intervals and a dual-norm tail bound."""

    coefficient: IntervalVector
    block_size: int
    codebook_sha256: str
    stages: tuple[ScalarLookupStage, ...]
    coefficient_block_l2_upper: np.ndarray
    representation: str = "interval_scalar_lookup_block_l2_tail_v1"

    def __post_init__(self) -> None:
        coefficient = _validated_interval(self.coefficient, name="coefficient")
        width = int(self.block_size)
        if width <= 0 or coefficient.center.size % width:
            raise ValueError("coefficient dimension must be divisible by block_size")
        if len(self.codebook_sha256) != 64:
            raise ValueError("codebook_sha256 must be a SHA-256 digest")
        stages = tuple(self.stages)
        if not stages:
            raise ValueError("at least one scalar lookup stage is required")
        if tuple(stage.stage_index for stage in stages) != tuple(range(len(stages))):
            raise ValueError("scalar lookup stage indices must be contiguous")
        block_count = coefficient.center.size // width
        if any(stage.center.shape[0] != block_count for stage in stages):
            raise ValueError("scalar lookup/codebook block counts differ")
        norms = np.asarray(self.coefficient_block_l2_upper, dtype=np.float64)
        if (
            norms.shape != (block_count,)
            or not np.all(np.isfinite(norms))
            or np.any(norms < 0.0)
        ):
            raise ValueError("coefficient block norms are invalid")
        object.__setattr__(self, "coefficient", coefficient)
        object.__setattr__(self, "block_size", width)
        object.__setattr__(self, "stages", stages)
        object.__setattr__(
            self, "coefficient_block_l2_upper", _freeze(norms)
        )

    @property
    def dimension(self) -> int:
        return int(self.coefficient.center.size)


@dataclass(frozen=True)
class ScalarLookupEvaluation:
    """One lookup-plus-residual interval for a dual-row dot product."""

    depth: int
    center: float
    radius: float
    lookup_center: float
    lookup_radius: float
    residual_absolute_bound: float
    lookup_count: int

    def __post_init__(self) -> None:
        for name in (
            "center",
            "radius",
            "lookup_center",
            "lookup_radius",
            "residual_absolute_bound",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in {"radius", "lookup_radius", "residual_absolute_bound"} and value < 0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        depth = int(self.depth)
        lookup_count = int(self.lookup_count)
        if depth <= 0 or lookup_count <= 0:
            raise ValueError("depth and lookup_count must be positive")
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "lookup_count", lookup_count)

    @property
    def lower(self) -> float:
        if self.radius == 0.0:
            return self.center
        return float(np.nextafter(self.center - self.radius, -np.inf))

    @property
    def upper(self) -> float:
        if self.radius == 0.0:
            return self.center
        return float(np.nextafter(self.center + self.radius, np.inf))

    def contains(self, value: float) -> bool:
        exact = float(value)
        return math.isfinite(exact) and self.lower <= exact <= self.upper


def build_scalar_lookup_table(
    coefficient: IntervalVector,
    model: ResidualVQModel,
) -> ScalarLookupTable:
    """Precompute interval dots for one signed dual or pair-difference row."""

    row = _validated_interval(coefficient, name="coefficient")
    if row.center.shape != (model.dimension,):
        raise ValueError("coefficient/codebook dimensions differ")
    stages: list[ScalarLookupStage] = []
    for codebook_stage in model.stages:
        centers = np.empty(
            (model.block_count, codebook_stage.codebook_size), dtype=np.float64
        )
        radii = np.empty_like(centers)
        for block in range(model.block_count):
            start = block * model.block_size
            stop = start + model.block_size
            coefficient_block = IntervalVector(
                row.center[start:stop],
                row.radius[start:stop],
                row.method,
            )
            for codeword in range(codebook_stage.codebook_size):
                center, radius = interval_dot(
                    coefficient_block,
                    codebook_stage.codewords[block, codeword],
                )
                centers[block, codeword] = center
                radii[block, codeword] = radius
        stages.append(
            ScalarLookupStage(codebook_stage.stage_index, centers, radii)
        )
    coefficient_norms = block_l2_radii(
        _absolute_interval_upper(row), model.block_size
    )
    return ScalarLookupTable(
        coefficient=row,
        block_size=model.block_size,
        codebook_sha256=model.sha256,
        stages=tuple(stages),
        coefficient_block_l2_upper=coefficient_norms,
    )


def evaluate_scalar_lookup(
    table: ScalarLookupTable,
    encoding: ActivationEncoding,
    *,
    depth: int | None = None,
) -> ScalarLookupEvaluation:
    """Enclose the exact coefficient/activation dot at a VQ depth."""

    if encoding.model_sha256 != table.codebook_sha256:
        raise ValueError("activation encoding and scalar table use different codebooks")
    selected_depth = len(encoding.stages) if depth is None else int(depth)
    if not 1 <= selected_depth <= len(encoding.stages):
        raise ValueError("depth is outside the activation encoding")
    if selected_depth > len(table.stages):
        raise ValueError("scalar table does not contain the requested depth")
    if encoding.activation.shape != (table.dimension,):
        raise ValueError("activation and scalar table dimensions differ")

    selected_intervals: list[IntervalVector] = []
    lookup_count = 0
    for stage_index in range(selected_depth):
        encoded_stage = encoding.stages[stage_index]
        scalar_stage = table.stages[stage_index]
        indices = np.asarray(encoded_stage.proposed_indices, dtype=np.int64)
        if (
            indices.shape != (scalar_stage.center.shape[0],)
            or np.any(indices < 0)
            or np.any(indices >= scalar_stage.center.shape[1])
        ):
            raise ValueError("activation encoding contains invalid codeword indices")
        blocks = np.arange(indices.size, dtype=np.int64)
        selected_intervals.append(
            IntervalVector(
                scalar_stage.center[blocks, indices],
                scalar_stage.radius[blocks, indices],
                f"scalar_lookup_stage_{stage_index}",
            )
        )
        lookup_count += int(indices.size)

    lookup = aggregate_weighted_intervals(
        selected_intervals, [1.0] * len(selected_intervals)
    )
    # The aggregation retains one scalar per block; sum those independent
    # intervals to obtain the complete selected-codeword contribution.
    lookup_total = aggregate_weighted_intervals(
        [
            IntervalVector(
                np.asarray([lookup.center[block]], dtype=np.float64),
                np.asarray([lookup.radius[block]], dtype=np.float64),
                "selected_scalar_block",
            )
            for block in range(lookup.center.size)
        ],
        [1.0] * lookup.center.size,
    )
    residual_norms = encoding.stage(selected_depth).residual_block_l2_upper
    residual_dot = transpose_matvec_interval(
        table.coefficient_block_l2_upper[:, None],
        residual_norms,
        method="block_l2_scalar_lookup_tail",
    )
    residual_bound = float(residual_dot.upper[0])
    lookup_center = float(lookup_total.center[0])
    lookup_radius = float(lookup_total.radius[0])
    total_radius = float(
        np.nextafter(lookup_radius + residual_bound, np.inf)
    )
    if not math.isfinite(total_radius):
        raise OverflowError("scalar lookup interval overflowed")
    return ScalarLookupEvaluation(
        depth=selected_depth,
        center=lookup_center,
        radius=total_radius,
        lookup_center=lookup_center,
        lookup_radius=lookup_radius,
        residual_absolute_bound=residual_bound,
        lookup_count=lookup_count,
    )


__all__ = [
    "ScalarLookupEvaluation",
    "ScalarLookupStage",
    "ScalarLookupTable",
    "build_scalar_lookup_table",
    "evaluate_scalar_lookup",
]

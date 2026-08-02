"""Shape-safe kernels and exact geometry for ``R.T @ B`` records.

Only one expert record (or a deliberately bounded batch) is materialized by
these helpers.  Complete 40-layer databases are represented by integer size
plans in :mod:`storage_accounting`, never allocated here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .adjoint_bases import (
    CONTROLLED_EVIDENCE,
    validate_orthonormal_basis,
    validate_supported_rank,
)
from .interval_arithmetic import require_finite


PROJECTIONS = ("gate", "up", "down")
MAX_MATERIALIZED_RECORDS = 1024


@dataclass(frozen=True)
class ModelGeometry:
    layers: int = 40
    experts_per_layer: int = 256
    residual_width: int = 2048
    intermediate_width: int = 512

    def validate(self) -> None:
        for name, value in (
            ("layers", self.layers),
            ("experts_per_layer", self.experts_per_layer),
            ("residual_width", self.residual_width),
            ("intermediate_width", self.intermediate_width),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    def input_width(self, projection: str) -> int:
        self.validate()
        if projection in ("gate", "up"):
            return self.residual_width
        if projection == "down":
            return self.intermediate_width
        raise ValueError(f"unknown projection: {projection!r}")

    def output_width(self, projection: str) -> int:
        self.validate()
        if projection in ("gate", "up"):
            return self.intermediate_width
        if projection == "down":
            return self.residual_width
        raise ValueError(f"unknown projection: {projection!r}")


@dataclass(frozen=True)
class ExpertBasisRecord:
    layer: int
    expert: int
    projection: str
    rank: int
    values: np.ndarray
    evidence: str = CONTROLLED_EVIDENCE

    def validate(self, geometry: ModelGeometry = ModelGeometry()) -> None:
        geometry.validate()
        if isinstance(self.layer, bool) or not isinstance(self.layer, int):
            raise TypeError("layer must be an integer")
        if isinstance(self.expert, bool) or not isinstance(self.expert, int):
            raise TypeError("expert must be an integer")
        if not 0 <= self.layer < geometry.layers:
            raise ValueError("layer index is outside model geometry")
        if not 0 <= self.expert < geometry.experts_per_layer:
            raise ValueError("expert index is outside model geometry")
        checked_rank = validate_supported_rank(self.rank)
        values = np.asarray(self.values, dtype=np.float64)
        expected = (geometry.input_width(self.projection), checked_rank)
        if values.shape != expected:
            raise ValueError(f"record shape {values.shape} differs from expected {expected}")
        require_finite(values, what="expert basis record")


def projection_coefficient_count(
    geometry: ModelGeometry, projection: str, rank: int
) -> int:
    checked_rank = validate_supported_rank(rank)
    geometry.validate()
    return (
        geometry.layers
        * geometry.experts_per_layer
        * geometry.input_width(projection)
        * checked_rank
    )


def basis_coefficient_count(
    geometry: ModelGeometry, projection: str, rank: int
) -> int:
    checked_rank = validate_supported_rank(rank)
    geometry.validate()
    return geometry.layers * geometry.output_width(projection) * checked_rank


def all_projection_coefficient_count(geometry: ModelGeometry, rank: int) -> int:
    checked_rank = validate_supported_rank(rank)
    return sum(
        projection_coefficient_count(geometry, projection, checked_rank)
        for projection in PROJECTIONS
    )


def precompute_expert_basis(residual_operator: object, basis: object) -> np.ndarray:
    """Compute one scalable expert object ``R.T @ B``.

    ``R`` has shape ``[adjoint_dimension, activation_dimension]`` and ``B``
    has shape ``[adjoint_dimension, rank]``.  The returned record therefore
    has shape ``[activation_dimension, rank]``.
    """

    operator = np.asarray(residual_operator, dtype=np.float64)
    if operator.ndim != 2 or min(operator.shape) <= 0:
        raise ValueError("residual operator must be a nonempty matrix")
    require_finite(operator, what="residual operator")
    matrix = validate_orthonormal_basis(basis)
    if operator.shape[0] != matrix.shape[0]:
        raise ValueError("residual operator and basis output dimensions differ")
    folded = operator.T @ matrix
    require_finite(folded, what="R.T @ B")
    return folded


def signed_basis_center(
    coefficients: object, folded_basis: object, activation: object
) -> float:
    alpha = np.asarray(coefficients, dtype=np.float64)
    folded = np.asarray(folded_basis, dtype=np.float64)
    x = np.asarray(activation, dtype=np.float64)
    if alpha.ndim != 1 or x.ndim != 1 or folded.ndim != 2:
        raise ValueError("coefficients/activation must be vectors and folded basis a matrix")
    if folded.shape != (x.size, alpha.size):
        raise ValueError("folded basis must have shape [activation_dimension, rank]")
    validate_supported_rank(alpha.size)
    require_finite(alpha, folded, x, what="signed basis center")
    center = float(alpha @ (folded.T @ x))
    if not np.isfinite(center):
        raise FloatingPointError("signed basis center is not finite")
    return center


def make_expert_basis_record(
    *,
    layer: int,
    expert: int,
    projection: str,
    residual_operator: object,
    basis: object,
    geometry: ModelGeometry = ModelGeometry(),
) -> ExpertBasisRecord:
    values = precompute_expert_basis(residual_operator, basis)
    record = ExpertBasisRecord(
        layer=layer,
        expert=expert,
        projection=projection,
        rank=values.shape[1],
        values=values,
    )
    record.validate(geometry)
    return record


def validate_bounded_records(
    records: Iterable[ExpertBasisRecord],
    *,
    geometry: ModelGeometry = ModelGeometry(),
    max_records: int = MAX_MATERIALIZED_RECORDS,
) -> tuple[ExpertBasisRecord, ...]:
    """Validate a bounded controlled batch without permitting a huge DB build."""

    if isinstance(max_records, bool) or not isinstance(max_records, int) or max_records <= 0:
        raise ValueError("max_records must be a positive integer")
    materialized: list[ExpertBasisRecord] = []
    for record in records:
        if len(materialized) >= max_records:
            raise ValueError(
                "record batch exceeds the explicit materialization limit; use size planning instead"
            )
        if not isinstance(record, ExpertBasisRecord):
            raise TypeError("all records must be ExpertBasisRecord instances")
        record.validate(geometry)
        materialized.append(record)
    return tuple(materialized)


__all__ = [
    "ExpertBasisRecord",
    "MAX_MATERIALIZED_RECORDS",
    "ModelGeometry",
    "PROJECTIONS",
    "all_projection_coefficient_count",
    "basis_coefficient_count",
    "make_expert_basis_record",
    "precompute_expert_basis",
    "projection_coefficient_count",
    "signed_basis_center",
    "validate_bounded_records",
]

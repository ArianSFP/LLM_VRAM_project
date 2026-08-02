"""Authenticated size model for dynamic-adjoint expert databases.

The scalable static object is ``R.T @ B``.  Gate and up residuals map a
2,048-value input to 512 outputs, so their folded basis records contain
``2048 * rank`` coefficients per expert.  Down maps 512 values to 2,048 and
contains ``512 * rank`` coefficients.  This module computes those counts; it
does not claim that a basis has been learned when adjoint traces are absent.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable


EXPECTED_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
PROJECTIONS = ("gate", "up", "down")


class GeometryAuthenticationError(RuntimeError):
    """Raised when storage arithmetic is not tied to verified model geometry."""


@dataclass(frozen=True)
class ModelGeometry:
    layers: int = 40
    experts_per_layer: int = 256
    residual_width: int = 2048
    intermediate_width: int = 512

    def validate(self) -> None:
        values = (
            self.layers,
            self.experts_per_layer,
            self.residual_width,
            self.intermediate_width,
        )
        if any((not isinstance(value, int)) or value <= 0 for value in values):
            raise ValueError("all geometry dimensions must be positive integers")

    def input_width(self, projection: str) -> int:
        if projection in ("gate", "up"):
            return self.residual_width
        if projection == "down":
            return self.intermediate_width
        raise ValueError(f"unknown projection: {projection}")

    def output_width(self, projection: str) -> int:
        if projection in ("gate", "up"):
            return self.intermediate_width
        if projection == "down":
            return self.residual_width
        raise ValueError(f"unknown projection: {projection}")


@dataclass(frozen=True)
class RecordOverhead:
    """Declared packed-record overhead, separate from page rounding."""

    header_bytes: int = 64
    checksum_bytes: int = 32
    index_bytes: int = 16

    @property
    def bytes(self) -> int:
        return self.header_bytes + self.checksum_bytes + self.index_bytes


def _load_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise GeometryAuthenticationError(f"expected JSON object: {path}")
    return value


def authenticated_geometry(work_dir: Path) -> tuple[ModelGeometry, int]:
    """Load geometry only after the full model SHA has passed verification.

    Returns ``(geometry, q8_model_bytes)``.  The model itself is never opened.
    """

    experiment = _load_object(work_dir / "config" / "experiment.json")
    verification = _load_object(work_dir / "provenance" / "model_verification.json")
    if verification.get("passed") is not True or verification.get("full_file_hashed") is not True:
        raise GeometryAuthenticationError("a passing full-file model hash is required")
    if verification.get("sha256") != EXPECTED_MODEL_SHA256:
        raise GeometryAuthenticationError("verified model SHA does not match the contract")
    if experiment.get("model_sha256") != EXPECTED_MODEL_SHA256:
        raise GeometryAuthenticationError("experiment model SHA does not match the contract")
    geometry = ModelGeometry(
        layers=int(experiment["layers"]),
        experts_per_layer=int(experiment["experts_per_layer"]),
        residual_width=int(experiment["residual_width"]),
        intermediate_width=int(experiment["intermediate_width"]),
    )
    geometry.validate()
    expected = ModelGeometry()
    if geometry != expected:
        raise GeometryAuthenticationError(
            f"authenticated geometry {geometry!r} differs from expected {expected!r}"
        )
    model_bytes = int(verification["bytes"])
    if model_bytes <= 0:
        raise GeometryAuthenticationError("verified model byte size is invalid")
    return geometry, model_bytes


def projection_coefficient_count(
    geometry: ModelGeometry, projection: str, rank: int
) -> int:
    geometry.validate()
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError("rank must be a positive integer")
    return (
        geometry.layers
        * geometry.experts_per_layer
        * geometry.input_width(projection)
        * rank
    )


def basis_coefficient_count(
    geometry: ModelGeometry, projection: str, rank: int
) -> int:
    """Coefficient count for one layer-specific ``B`` per projection."""

    if rank <= 0:
        raise ValueError("rank must be positive")
    return geometry.layers * geometry.output_width(projection) * rank


def database_inventory(
    geometry: ModelGeometry,
    ranks: Iterable[int],
    *,
    scalar_bits: int = 16,
    overhead: RecordOverhead = RecordOverhead(),
) -> list[dict[str, int | str]]:
    if scalar_bits <= 0 or scalar_bits % 8:
        raise ValueError("scalar_bits must be a positive whole number of bytes")
    scalar_bytes = scalar_bits // 8
    rows: list[dict[str, int | str]] = []
    for rank in ranks:
        if not isinstance(rank, int) or rank <= 0:
            raise ValueError("every rank must be a positive integer")
        for projection in PROJECTIONS:
            folded = projection_coefficient_count(geometry, projection, rank)
            bases = basis_coefficient_count(geometry, projection, rank)
            record_count = geometry.layers * geometry.experts_per_layer
            basis_record_count = geometry.layers
            coefficient_bytes = (folded + bases) * scalar_bytes
            metadata_bytes = (record_count + basis_record_count) * overhead.bytes
            total = coefficient_bytes + metadata_bytes
            rows.append(
                {
                    "projection": projection,
                    "rank": rank,
                    "input_width": geometry.input_width(projection),
                    "output_width": geometry.output_width(projection),
                    "expert_records": record_count,
                    "basis_records": basis_record_count,
                    "rtb_coefficients": folded,
                    "basis_coefficients": bases,
                    "scalar_bits": scalar_bits,
                    "coefficient_bytes": coefficient_bytes,
                    "headers_bytes": (record_count + basis_record_count) * overhead.header_bytes,
                    "checksums_bytes": (record_count + basis_record_count) * overhead.checksum_bytes,
                    "indices_bytes": (record_count + basis_record_count) * overhead.index_bytes,
                    "metadata_bytes": metadata_bytes,
                    "logical_bytes": total,
                    "pages_4k": math.ceil(total / 4096),
                    "extents_64k": math.ceil(total / 65536),
                }
            )
    return rows


def aggregate_rank(rows: Iterable[dict[str, int | str]]) -> list[dict[str, int]]:
    accumulators: dict[int, dict[str, int]] = {}
    for row in rows:
        rank = int(row["rank"])
        accumulator = accumulators.setdefault(
            rank,
            {
                "rank": rank,
                "rtb_coefficients": 0,
                "basis_coefficients": 0,
                "coefficient_bytes": 0,
                "metadata_bytes": 0,
                "logical_bytes": 0,
            },
        )
        for key in tuple(accumulator):
            if key != "rank":
                accumulator[key] += int(row[key])
    result = []
    for rank in sorted(accumulators):
        row = accumulators[rank]
        row["pages_4k"] = math.ceil(row["logical_bytes"] / 4096)
        row["extents_64k"] = math.ceil(row["logical_bytes"] / 65536)
        result.append(row)
    return result


def assert_closed_form(geometry: ModelGeometry, rank: int, coefficient_count: int) -> None:
    expected = (
        geometry.layers
        * geometry.experts_per_layer
        * (2 * geometry.residual_width + geometry.intermediate_width)
        * rank
    )
    if coefficient_count != expected:
        raise AssertionError(
            f"R^T B coefficient mismatch: observed {coefficient_count}, expected {expected}"
        )

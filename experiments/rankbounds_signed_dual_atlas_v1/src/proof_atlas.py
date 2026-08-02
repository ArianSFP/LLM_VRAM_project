"""Fail-closed blockwise-L2 proof-atlas cells.

Retrieval is deliberately non-authoritative.  A proposed cell certifies only
after exact metadata checks and an outward enclosure of the runtime query's
distance from the cell centre.  A wrong nearest neighbour therefore becomes a
miss, never a false token certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Mapping, Sequence

import numpy as np

from dual_reference import (
    IntervalVector,
    block_l2_radii,
    interval_dot,
    subtract_exact_floats,
    transpose_matvec_interval,
)


def _freeze(value: np.ndarray, *, dtype: np.dtype | type = np.float64) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.flags.writeable = False
    return result


def _finite_vector(value: np.ndarray, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be one finite vector")
    return result


def _validated_interval(value: IntervalVector, *, dimension: int) -> IntervalVector:
    center = np.asarray(value.center, dtype=np.float64)
    radius = np.asarray(value.radius, dtype=np.float64)
    if (
        center.shape != (dimension,)
        or radius.shape != center.shape
        or not np.all(np.isfinite(center))
        or not np.all(np.isfinite(radius))
        or np.any(radius < 0.0)
    ):
        raise ValueError("pair row is not a valid query-dimensional interval")
    return IntervalVector(_freeze(center), _freeze(radius), str(value.method))


def _absolute_interval_upper(value: IntervalVector) -> np.ndarray:
    nominal = np.abs(value.center) + value.radius
    result = np.where(
        (value.center == 0.0) & (value.radius == 0.0),
        0.0,
        np.nextafter(nominal, np.inf),
    )
    if not np.all(np.isfinite(result)):
        raise OverflowError("pair-row magnitude overflowed")
    return result


def _sha_field(value: str, *, name: str) -> str:
    result = str(value)
    if result and (len(result) != 64 or any(c not in "0123456789abcdef" for c in result)):
        raise ValueError(f"{name} must be empty or a lowercase SHA-256 digest")
    return result


@dataclass(frozen=True)
class RouteSignature:
    """Ordered final-layer route and the captured routing semantics."""

    expert_ids: tuple[int, ...]
    routing_weight_contract: str
    model_sha256: str = ""
    trace_sha256: str = ""

    def __post_init__(self) -> None:
        experts = tuple(int(expert) for expert in self.expert_ids)
        if any(expert < 0 for expert in experts):
            raise ValueError("expert IDs must be nonnegative")
        if not str(self.routing_weight_contract):
            raise ValueError("routing_weight_contract must be explicit")
        object.__setattr__(self, "expert_ids", experts)
        object.__setattr__(
            self, "routing_weight_contract", str(self.routing_weight_contract)
        )
        object.__setattr__(
            self, "model_sha256", _sha_field(self.model_sha256, name="model_sha256")
        )
        object.__setattr__(
            self, "trace_sha256", _sha_field(self.trace_sha256, name="trace_sha256")
        )

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(",".join(str(expert) for expert in self.expert_ids).encode("ascii"))
        digest.update(b"\0")
        digest.update(self.routing_weight_contract.encode("utf-8"))
        digest.update(b"\0")
        digest.update(self.model_sha256.encode("ascii"))
        digest.update(b"\0")
        digest.update(self.trace_sha256.encode("ascii"))
        return digest.hexdigest()


@dataclass(frozen=True)
class ProofAtlasCell:
    """A stored inner blockwise-L2 region for one route and candidate."""

    cell_id: str
    route_signature: RouteSignature
    candidate: int
    competitors: tuple[int, ...]
    center: np.ndarray
    block_size: int
    query_block_radii: np.ndarray
    center_margin_center: np.ndarray
    center_margin_radius: np.ndarray
    cell_support_upper: np.ndarray
    certified_lower_margins: np.ndarray
    pair_row_sha256: tuple[str, ...]
    valid: bool
    proof_sha256: str
    representation: str = "blockwise_l2_inner_cell_v1"

    def __post_init__(self) -> None:
        if not str(self.cell_id):
            raise ValueError("cell_id must be nonempty")
        candidate = int(self.candidate)
        competitors = tuple(int(value) for value in self.competitors)
        if candidate < 0 or not competitors or any(value < 0 for value in competitors):
            raise ValueError("candidate and competitor IDs must be nonnegative")
        if candidate in competitors or len(set(competitors)) != len(competitors):
            raise ValueError("competitor IDs must be unique and exclude candidate")
        center = _finite_vector(self.center, name="center")
        width = int(self.block_size)
        if width <= 0 or center.size % width:
            raise ValueError("cell dimension must be divisible by block_size")
        blocks = center.size // width
        radii = _finite_vector(self.query_block_radii, name="query_block_radii")
        if radii.shape != (blocks,) or np.any(radii < 0.0):
            raise ValueError("query block radii are invalid")
        pair_count = len(competitors)
        arrays = (
            self.center_margin_center,
            self.center_margin_radius,
            self.cell_support_upper,
            self.certified_lower_margins,
        )
        prepared: list[np.ndarray] = []
        for value in arrays:
            item = _finite_vector(value, name="cell proof vector")
            if item.shape != (pair_count,):
                raise ValueError("cell proof vector length differs from competitors")
            prepared.append(item)
        if np.any(prepared[1] < 0.0) or np.any(prepared[2] < 0.0):
            raise ValueError("cell proof radii must be nonnegative")
        row_hashes = tuple(
            _sha_field(value, name="pair_row_sha256")
            for value in self.pair_row_sha256
        )
        if len(row_hashes) != pair_count or any(not value for value in row_hashes):
            raise ValueError("one nonempty pair-row hash is required per competitor")
        proof_hash = _sha_field(self.proof_sha256, name="proof_sha256")
        if not proof_hash:
            raise ValueError("proof_sha256 must be present")
        expected_valid = bool(np.all(prepared[3] > 0.0))
        if bool(self.valid) != expected_valid:
            raise ValueError("cell valid flag disagrees with strict lower margins")
        expected_hash = _cell_hash(
            cell_id=str(self.cell_id),
            route_signature=self.route_signature,
            candidate=candidate,
            competitors=competitors,
            center=center,
            block_size=width,
            query_block_radii=radii,
            center_margin_center=prepared[0],
            center_margin_radius=prepared[1],
            cell_support_upper=prepared[2],
            certified_lower_margins=prepared[3],
            pair_hashes=row_hashes,
        )
        if proof_hash != expected_hash:
            raise ValueError("proof-atlas cell checksum mismatch")
        object.__setattr__(self, "candidate", candidate)
        object.__setattr__(self, "competitors", competitors)
        object.__setattr__(self, "center", _freeze(center))
        object.__setattr__(self, "block_size", width)
        object.__setattr__(self, "query_block_radii", _freeze(radii))
        object.__setattr__(self, "center_margin_center", _freeze(prepared[0]))
        object.__setattr__(self, "center_margin_radius", _freeze(prepared[1]))
        object.__setattr__(self, "cell_support_upper", _freeze(prepared[2]))
        object.__setattr__(self, "certified_lower_margins", _freeze(prepared[3]))
        object.__setattr__(self, "pair_row_sha256", row_hashes)
        object.__setattr__(self, "valid", expected_valid)
        object.__setattr__(self, "proof_sha256", proof_hash)

    @property
    def dimension(self) -> int:
        return int(self.center.size)


@dataclass(frozen=True)
class AtlasCheck:
    """Auditable result of checking one proposed cell."""

    cell_id: str
    metadata_match: bool
    contained: bool
    cell_valid: bool
    certified: bool
    reason: str
    query_block_distance_upper: np.ndarray

    def __post_init__(self) -> None:
        distances = np.asarray(self.query_block_distance_upper, dtype=np.float64)
        if distances.ndim != 1 or np.any(distances < 0.0) or np.any(np.isnan(distances)):
            raise ValueError("query block distances are invalid")
        object.__setattr__(self, "query_block_distance_upper", _freeze(distances))
        if bool(self.certified) and not (
            bool(self.metadata_match) and bool(self.contained) and bool(self.cell_valid)
        ):
            raise ValueError("a cell cannot certify without every proof condition")


@dataclass(frozen=True)
class AtlasQueryResult:
    """Fail-closed result across one or more retrieval proposals."""

    certified: bool
    certified_cell_id: str | None
    checks: tuple[AtlasCheck, ...]

    def __post_init__(self) -> None:
        checks = tuple(self.checks)
        successful = [check.cell_id for check in checks if check.certified]
        if bool(self.certified) != bool(successful):
            raise ValueError("query result disagrees with individual cell checks")
        if self.certified_cell_id not in successful and self.certified_cell_id is not None:
            raise ValueError("certified_cell_id does not identify a successful check")
        if successful and self.certified_cell_id is None:
            raise ValueError("successful query result requires a cell ID")
        object.__setattr__(self, "checks", checks)


def _pair_row_hash(row: IntervalVector, competitor: int) -> str:
    digest = hashlib.sha256()
    digest.update(f"{int(competitor)}\0{row.method}\0".encode("utf-8"))
    digest.update(memoryview(np.ascontiguousarray(row.center.astype("<f8", copy=False))).cast("B"))
    digest.update(memoryview(np.ascontiguousarray(row.radius.astype("<f8", copy=False))).cast("B"))
    return digest.hexdigest()


def _cell_hash(
    *,
    cell_id: str,
    route_signature: RouteSignature,
    candidate: int,
    competitors: tuple[int, ...],
    center: np.ndarray,
    block_size: int,
    query_block_radii: np.ndarray,
    center_margin_center: np.ndarray,
    center_margin_radius: np.ndarray,
    cell_support_upper: np.ndarray,
    certified_lower_margins: np.ndarray,
    pair_hashes: tuple[str, ...],
) -> str:
    digest = hashlib.sha256()
    digest.update(f"{cell_id}\0{route_signature.sha256}\0{candidate}\0".encode("utf-8"))
    digest.update(",".join(str(value) for value in competitors).encode("ascii"))
    digest.update(f"\0{block_size}\0".encode("ascii"))
    for value in (
        center,
        query_block_radii,
        center_margin_center,
        center_margin_radius,
        cell_support_upper,
        certified_lower_margins,
    ):
        digest.update(memoryview(np.ascontiguousarray(value.astype("<f8", copy=False))).cast("B"))
    for value in pair_hashes:
        digest.update(value.encode("ascii"))
    return digest.hexdigest()


def build_block_l2_cell(
    *,
    cell_id: str,
    route_signature: RouteSignature,
    candidate: int,
    center: np.ndarray,
    block_size: int,
    query_block_radii: np.ndarray,
    pair_rows: Mapping[int, IntervalVector],
) -> ProofAtlasCell:
    """Construct and prove a blockwise-L2 inner cell.

    ``pair_rows[j]`` must enclose ``F_candidate - F_j``.  The cell is marked
    valid only when every outward lower margin is strictly positive.
    """

    query_center = _finite_vector(center, name="center")
    width = int(block_size)
    if width <= 0 or query_center.size % width:
        raise ValueError("center dimension must be divisible by block_size")
    cell_radii = _finite_vector(query_block_radii, name="query_block_radii")
    if (
        cell_radii.shape != (query_center.size // width,)
        or np.any(cell_radii < 0.0)
    ):
        raise ValueError("query_block_radii geometry is invalid")
    if not pair_rows:
        raise ValueError("a proof cell requires at least one competitor")
    competitors = tuple(int(value) for value in pair_rows)
    if int(candidate) in competitors or len(set(competitors)) != len(competitors):
        raise ValueError("competitors must be unique and exclude candidate")

    margin_centers: list[float] = []
    margin_radii: list[float] = []
    support_values: list[float] = []
    lower_values: list[float] = []
    pair_hashes: list[str] = []
    for competitor in competitors:
        row = _validated_interval(
            pair_rows[competitor], dimension=query_center.size
        )
        margin_center, margin_radius = interval_dot(row, query_center)
        coefficient_norms = block_l2_radii(
            _absolute_interval_upper(row), width
        )
        support_interval = transpose_matvec_interval(
            coefficient_norms[:, None],
            cell_radii,
            method="atlas_block_l2_support",
        )
        support = float(support_interval.upper[0])
        margin_interval = IntervalVector(
            np.asarray([margin_center], dtype=np.float64),
            np.asarray([margin_radius], dtype=np.float64),
            "atlas_center_margin",
        )
        difference = subtract_exact_floats(
            np.asarray([margin_interval.lower[0]], dtype=np.float64),
            np.asarray([support], dtype=np.float64),
        )
        lower = float(difference.lower[0])
        margin_centers.append(margin_center)
        margin_radii.append(margin_radius)
        support_values.append(support)
        lower_values.append(lower)
        pair_hashes.append(_pair_row_hash(row, competitor))

    margin_center_array = np.asarray(margin_centers, dtype=np.float64)
    margin_radius_array = np.asarray(margin_radii, dtype=np.float64)
    support_array = np.asarray(support_values, dtype=np.float64)
    lower_array = np.asarray(lower_values, dtype=np.float64)
    pair_hash_tuple = tuple(pair_hashes)
    competitor_tuple = tuple(competitors)
    proof_hash = _cell_hash(
        cell_id=str(cell_id),
        route_signature=route_signature,
        candidate=int(candidate),
        competitors=competitor_tuple,
        center=query_center,
        block_size=width,
        query_block_radii=cell_radii,
        center_margin_center=margin_center_array,
        center_margin_radius=margin_radius_array,
        cell_support_upper=support_array,
        certified_lower_margins=lower_array,
        pair_hashes=pair_hash_tuple,
    )
    return ProofAtlasCell(
        cell_id=str(cell_id),
        route_signature=route_signature,
        candidate=int(candidate),
        competitors=competitor_tuple,
        center=query_center,
        block_size=width,
        query_block_radii=cell_radii,
        center_margin_center=margin_center_array,
        center_margin_radius=margin_radius_array,
        cell_support_upper=support_array,
        certified_lower_margins=lower_array,
        pair_row_sha256=pair_hash_tuple,
        valid=bool(np.all(lower_array > 0.0)),
        proof_sha256=proof_hash,
    )


def verify_cell(
    cell: ProofAtlasCell,
    query: np.ndarray,
    *,
    route_signature: RouteSignature,
    candidate: int,
) -> AtlasCheck:
    """Verify one retrieved cell against runtime metadata and exact query."""

    value = np.asarray(query, dtype=np.float64)
    if value.ndim != 1 or not np.all(np.isfinite(value)):
        return AtlasCheck(
            cell.cell_id, False, False, cell.valid, False,
            "query_not_finite_vector", np.asarray([], dtype=np.float64)
        )
    if value.shape != cell.center.shape:
        return AtlasCheck(
            cell.cell_id, False, False, cell.valid, False,
            "query_dimension_mismatch", np.asarray([], dtype=np.float64)
        )
    metadata_match = (
        route_signature == cell.route_signature
        and int(candidate) == cell.candidate
    )
    difference = subtract_exact_floats(value, cell.center)
    absolute_upper = _absolute_interval_upper(difference)
    distances = block_l2_radii(absolute_upper, cell.block_size)
    contained = bool(np.all(distances <= cell.query_block_radii))
    certified = bool(metadata_match and contained and cell.valid)
    if not metadata_match:
        reason = "route_or_candidate_mismatch"
    elif not contained:
        reason = "query_outside_cell"
    elif not cell.valid:
        reason = "cell_not_strictly_inside_candidate_polytope"
    else:
        reason = "certified"
    return AtlasCheck(
        cell.cell_id,
        metadata_match,
        contained,
        cell.valid,
        certified,
        reason,
        distances,
    )


class ProofAtlas:
    """Immutable atlas with proposal-only nearest-centre retrieval."""

    def __init__(self, cells: Sequence[ProofAtlasCell]) -> None:
        records = tuple(cells)
        if not records:
            raise ValueError("proof atlas requires at least one cell")
        if len({cell.cell_id for cell in records}) != len(records):
            raise ValueError("proof atlas cell IDs must be unique")
        dimension = records[0].dimension
        if any(cell.dimension != dimension for cell in records):
            raise ValueError("proof atlas cell dimensions differ")
        self._cells = records
        self._by_id = {cell.cell_id: cell for cell in records}
        self._dimension = dimension

    @property
    def cells(self) -> tuple[ProofAtlasCell, ...]:
        return self._cells

    @property
    def dimension(self) -> int:
        return self._dimension

    def propose_nearest(
        self, query: np.ndarray, *, limit: int = 1
    ) -> tuple[str, ...]:
        """Return nearest cell IDs as non-authoritative retrieval proposals."""

        value = _finite_vector(query, name="query")
        if value.shape != (self.dimension,):
            raise ValueError("query dimension differs from atlas")
        count = int(limit)
        if count <= 0:
            raise ValueError("limit must be positive")
        ranked: list[tuple[float, str]] = []
        for cell in self.cells:
            difference = value - cell.center
            scale = float(np.max(np.abs(difference)))
            if scale == 0.0:
                distance = 0.0
            else:
                distance = scale * float(np.linalg.norm(difference / scale))
            ranked.append((distance, cell.cell_id))
        ranked.sort(key=lambda item: (item[0], item[1]))
        return tuple(cell_id for _, cell_id in ranked[:count])

    def try_certify(
        self,
        query: np.ndarray,
        *,
        route_signature: RouteSignature,
        candidate: int,
        proposed_cell_ids: Sequence[str],
    ) -> AtlasQueryResult:
        """Check only proposed cells; missing/wrong proposals fail closed."""

        checks: list[AtlasCheck] = []
        certified_cell_id: str | None = None
        for cell_id in proposed_cell_ids:
            cell = self._by_id.get(str(cell_id))
            if cell is None:
                checks.append(
                    AtlasCheck(
                        str(cell_id),
                        False,
                        False,
                        False,
                        False,
                        "unknown_cell_id",
                        np.asarray([], dtype=np.float64),
                    )
                )
                continue
            check = verify_cell(
                cell,
                query,
                route_signature=route_signature,
                candidate=int(candidate),
            )
            checks.append(check)
            if check.certified and certified_cell_id is None:
                certified_cell_id = cell.cell_id
        return AtlasQueryResult(
            certified=certified_cell_id is not None,
            certified_cell_id=certified_cell_id,
            checks=tuple(checks),
        )


__all__ = [
    "AtlasCheck",
    "AtlasQueryResult",
    "ProofAtlas",
    "ProofAtlasCell",
    "RouteSignature",
    "build_block_l2_cell",
    "verify_cell",
]

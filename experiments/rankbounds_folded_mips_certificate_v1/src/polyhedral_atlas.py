"""Fail-closed polyhedral cells in factor-query space.

Retrieval is proposal-only.  A proposed cell certifies only after candidate,
factorisation, model/database hashes, strict-margin proof metadata, complete
vocabulary coverage, checksum, and every outward membership inequality pass.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Sequence

import numpy as np


def _sha(value: str, *, name: str) -> str:
    result = str(value).lower()
    if len(result) != 64 or any(ch not in "0123456789abcdef" for ch in result):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return result


def _cell_hash(
    *,
    cell_id: str,
    candidate_id: int,
    factorisation_id: str,
    center: np.ndarray,
    facets: np.ndarray,
    offsets: np.ndarray,
    covered: tuple[int, ...],
    vocabulary_size: int,
    global_tail_proved: bool,
    strict_margin_proved: bool,
    model_sha256: str,
    database_sha256: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(
        (
            f"{cell_id}\0{candidate_id}\0{factorisation_id}\0"
            f"{vocabulary_size}\0{int(global_tail_proved)}\0"
            f"{int(strict_margin_proved)}\0{model_sha256}\0"
            f"{database_sha256}\0"
        ).encode("utf-8")
    )
    for array in (center, facets, offsets):
        value = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
        digest.update(str(value.shape).encode("ascii") + b"\0")
        digest.update(memoryview(value).cast("B"))
    digest.update(",".join(map(str, covered)).encode("ascii"))
    return digest.hexdigest()


@dataclass(frozen=True)
class PolyhedralCell:
    cell_id: str
    candidate_id: int
    factorisation_id: str
    center: np.ndarray
    facets: np.ndarray
    offsets: np.ndarray
    covered_competitors: tuple[int, ...]
    vocabulary_size: int
    global_tail_proved: bool
    strict_margin_proved: bool
    model_sha256: str
    database_sha256: str
    proof_sha256: str

    def __post_init__(self) -> None:
        if not str(self.cell_id) or not str(self.factorisation_id):
            raise ValueError("cell and factorisation IDs must be nonempty")
        center = np.array(self.center, dtype=np.float64, copy=True)
        facets = np.array(self.facets, dtype=np.float64, copy=True)
        offsets = np.array(self.offsets, dtype=np.float64, copy=True)
        if (
            center.ndim != 1
            or center.size == 0
            or facets.ndim != 2
            or facets.shape[1] != center.size
            or facets.shape[0] == 0
            or offsets.shape != (facets.shape[0],)
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(facets))
            or not np.all(np.isfinite(offsets))
        ):
            raise ValueError("polyhedral geometry is invalid")
        vocabulary = int(self.vocabulary_size)
        candidate = int(self.candidate_id)
        if vocabulary <= 1 or not 0 <= candidate < vocabulary:
            raise ValueError("candidate/vocabulary geometry is invalid")
        covered = tuple(sorted(map(int, self.covered_competitors)))
        if (
            len(set(covered)) != len(covered)
            or candidate in covered
            or any(value < 0 or value >= vocabulary for value in covered)
        ):
            raise ValueError("covered competitor IDs are invalid")
        model_sha = _sha(self.model_sha256, name="model_sha256")
        database_sha = _sha(
            self.database_sha256, name="database_sha256"
        )
        expected = _cell_hash(
            cell_id=str(self.cell_id),
            candidate_id=candidate,
            factorisation_id=str(self.factorisation_id),
            center=center,
            facets=facets,
            offsets=offsets,
            covered=covered,
            vocabulary_size=vocabulary,
            global_tail_proved=bool(self.global_tail_proved),
            strict_margin_proved=bool(self.strict_margin_proved),
            model_sha256=model_sha,
            database_sha256=database_sha,
        )
        if str(self.proof_sha256).lower() != expected:
            raise ValueError("polyhedral cell checksum differs")
        for value in (center, facets, offsets):
            value.flags.writeable = False
        object.__setattr__(self, "candidate_id", candidate)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "facets", facets)
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "covered_competitors", covered)
        object.__setattr__(self, "vocabulary_size", vocabulary)
        object.__setattr__(self, "model_sha256", model_sha)
        object.__setattr__(self, "database_sha256", database_sha)
        object.__setattr__(self, "proof_sha256", expected)

    @property
    def dimension(self) -> int:
        return int(self.center.size)

    @property
    def full_vocabulary_covered(self) -> bool:
        explicitly_complete = (
            len(self.covered_competitors) == self.vocabulary_size - 1
        )
        return explicitly_complete or bool(self.global_tail_proved)


def build_polyhedral_cell(
    *,
    cell_id: str,
    candidate_id: int,
    factorisation_id: str,
    center: np.ndarray,
    facets: np.ndarray,
    offsets: np.ndarray,
    covered_competitors: Iterable[int],
    vocabulary_size: int,
    global_tail_proved: bool,
    strict_margin_proved: bool,
    model_sha256: str,
    database_sha256: str,
) -> PolyhedralCell:
    center_value = np.asarray(center, dtype=np.float64)
    facet_value = np.asarray(facets, dtype=np.float64)
    offset_value = np.asarray(offsets, dtype=np.float64)
    covered = tuple(sorted(map(int, covered_competitors)))
    model_sha = _sha(model_sha256, name="model_sha256")
    database_sha = _sha(database_sha256, name="database_sha256")
    proof = _cell_hash(
        cell_id=str(cell_id),
        candidate_id=int(candidate_id),
        factorisation_id=str(factorisation_id),
        center=center_value,
        facets=facet_value,
        offsets=offset_value,
        covered=covered,
        vocabulary_size=int(vocabulary_size),
        global_tail_proved=bool(global_tail_proved),
        strict_margin_proved=bool(strict_margin_proved),
        model_sha256=model_sha,
        database_sha256=database_sha,
    )
    return PolyhedralCell(
        str(cell_id),
        int(candidate_id),
        str(factorisation_id),
        center_value,
        facet_value,
        offset_value,
        covered,
        int(vocabulary_size),
        bool(global_tail_proved),
        bool(strict_margin_proved),
        model_sha,
        database_sha,
        proof,
    )


def membership_upper(cell: PolyhedralCell, query: np.ndarray) -> np.ndarray:
    value = np.asarray(query, dtype=np.float64)
    if value.shape != (cell.dimension,) or not np.all(np.isfinite(value)):
        raise ValueError("query has invalid geometry")
    products = cell.facets * value[np.newaxis, :]
    products = np.nextafter(products, np.inf)
    result = np.zeros(cell.facets.shape[0], dtype=np.float64)
    for coordinate in range(cell.dimension):
        result = np.nextafter(
            result + products[:, coordinate], np.inf
        )
    return result


@dataclass(frozen=True)
class AtlasCellCheck:
    cell_id: str
    metadata_match: bool
    checksum_valid: bool
    membership: bool
    strict_margin_proved: bool
    full_vocabulary_covered: bool
    certified: bool
    reason: str
    facets_checked: int


@dataclass(frozen=True)
class AtlasQueryResult:
    candidate_id: int
    certified: bool
    certified_cell_id: str | None
    checks: tuple[AtlasCellCheck, ...]


class PolyhedralAtlas:
    def __init__(self, cells: Sequence[PolyhedralCell]) -> None:
        records = tuple(cells)
        if not records:
            raise ValueError("atlas requires at least one cell")
        if len({cell.cell_id for cell in records}) != len(records):
            raise ValueError("atlas cell IDs are duplicated")
        if len({cell.dimension for cell in records}) != 1:
            raise ValueError("atlas cell dimensions differ")
        self._cells = records
        self._by_id = {cell.cell_id: cell for cell in records}

    @property
    def cells(self) -> tuple[PolyhedralCell, ...]:
        return self._cells

    @property
    def dimension(self) -> int:
        return self._cells[0].dimension

    def propose_nearest(
        self, query: np.ndarray, *, limit: int = 1
    ) -> tuple[str, ...]:
        value = np.asarray(query, dtype=np.float64)
        if value.shape != (self.dimension,) or not np.all(np.isfinite(value)):
            raise ValueError("query has invalid geometry")
        count = int(limit)
        if count <= 0:
            raise ValueError("limit must be positive")
        ranked = sorted(
            (
                (float(np.linalg.norm(value - cell.center)), cell.cell_id)
                for cell in self.cells
            ),
            key=lambda item: (item[0], item[1]),
        )
        return tuple(cell_id for _, cell_id in ranked[:count])

    def try_certify(
        self,
        query: np.ndarray,
        *,
        candidate_id: int,
        factorisation_id: str,
        model_sha256: str,
        database_sha256: str,
        proposed_cell_ids: Sequence[str],
    ) -> AtlasQueryResult:
        model_sha = _sha(model_sha256, name="model_sha256")
        database_sha = _sha(database_sha256, name="database_sha256")
        value = np.asarray(query, dtype=np.float64)
        checks: list[AtlasCellCheck] = []
        certified_cell: str | None = None
        for proposed in proposed_cell_ids:
            cell = self._by_id.get(str(proposed))
            if cell is None:
                checks.append(
                    AtlasCellCheck(
                        str(proposed),
                        False,
                        False,
                        False,
                        False,
                        False,
                        False,
                        "unknown_cell_id",
                        0,
                    )
                )
                continue
            metadata = (
                cell.candidate_id == int(candidate_id)
                and cell.factorisation_id == str(factorisation_id)
                and cell.model_sha256 == model_sha
                and cell.database_sha256 == database_sha
            )
            expected = _cell_hash(
                cell_id=cell.cell_id,
                candidate_id=cell.candidate_id,
                factorisation_id=cell.factorisation_id,
                center=cell.center,
                facets=cell.facets,
                offsets=cell.offsets,
                covered=cell.covered_competitors,
                vocabulary_size=cell.vocabulary_size,
                global_tail_proved=cell.global_tail_proved,
                strict_margin_proved=cell.strict_margin_proved,
                model_sha256=cell.model_sha256,
                database_sha256=cell.database_sha256,
            )
            checksum = expected == cell.proof_sha256
            try:
                upper = membership_upper(cell, value)
                member = bool(np.all(upper <= cell.offsets))
                facets_checked = cell.facets.shape[0]
            except ValueError:
                member = False
                facets_checked = 0
            certified = bool(
                metadata
                and checksum
                and member
                and cell.strict_margin_proved
                and cell.full_vocabulary_covered
            )
            if not metadata:
                reason = "metadata_mismatch"
            elif not checksum:
                reason = "checksum_mismatch"
            elif not member:
                reason = "query_outside_cell"
            elif not cell.strict_margin_proved:
                reason = "strict_margin_not_proved"
            elif not cell.full_vocabulary_covered:
                reason = "vocabulary_tail_not_proved"
            else:
                reason = "certified"
            checks.append(
                AtlasCellCheck(
                    cell.cell_id,
                    metadata,
                    checksum,
                    member,
                    cell.strict_margin_proved,
                    cell.full_vocabulary_covered,
                    certified,
                    reason,
                    facets_checked,
                )
            )
            if certified and certified_cell is None:
                certified_cell = cell.cell_id
        return AtlasQueryResult(
            int(candidate_id),
            certified_cell is not None,
            certified_cell,
            tuple(checks),
        )


__all__ = [
    "AtlasCellCheck",
    "AtlasQueryResult",
    "PolyhedralAtlas",
    "PolyhedralCell",
    "build_polyhedral_cell",
    "membership_upper",
]

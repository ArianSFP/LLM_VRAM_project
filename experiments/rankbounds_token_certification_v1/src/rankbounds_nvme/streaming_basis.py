"""Bounded-memory flat-basis construction.

The accumulator stores only a width-by-width Gram matrix.  For the largest
gate/up width (2048), one float64 Gram matrix occupies 32 MiB.  Residual rows
are consumed in deterministic chunks; no expert residual pool is concatenated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .bounds import assert_orthonormal, orthonormalize


def _canonicalize_columns(basis: np.ndarray) -> np.ndarray:
    result = np.asarray(basis, dtype=np.float64).copy()
    if result.shape[1]:
        pivots = np.argmax(np.abs(result), axis=0)
        signs = np.sign(result[pivots, np.arange(result.shape[1])])
        signs[signs == 0] = 1
        result *= signs
    return result


@dataclass(slots=True)
class StreamingGram:
    """Deterministic chunked ``sum(row.T @ row)`` accumulator."""

    width: int
    gram: np.ndarray
    rows: int = 0
    chunks: int = 0
    retained_row_limit: int = 512
    _retained_chunks: list[np.ndarray] | None = field(
        default_factory=list, repr=False
    )
    _spectral_basis: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def create(
        cls, width: int, *, retained_row_limit: int = 512
    ) -> "StreamingGram":
        if width <= 0:
            raise ValueError("width must be positive")
        if retained_row_limit < 0:
            raise ValueError("retained_row_limit must be nonnegative")
        return cls(
            width=width,
            gram=np.zeros((width, width), np.float64),
            retained_row_limit=retained_row_limit,
        )

    @property
    def working_bytes(self) -> int:
        retained = (
            0
            if self._retained_chunks is None
            else sum(chunk.nbytes for chunk in self._retained_chunks)
        )
        return int(self.gram.nbytes + retained)

    def _retained_rows(self) -> np.ndarray | None:
        if self._retained_chunks is None:
            return None
        if not self._retained_chunks:
            return np.empty((0, self.width), dtype=np.float64)
        return np.concatenate(self._retained_chunks, axis=0)

    def _invalidate_spectral_cache(self) -> None:
        self._spectral_basis = None

    def update(self, rows: np.ndarray) -> None:
        values = np.asarray(rows, dtype=np.float64)
        if values.ndim == 1:
            values = values[np.newaxis, :]
        if values.ndim != 2 or values.shape[1] != self.width:
            raise ValueError(
                f"rows must have shape [n,{self.width}], got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Gram input must be finite")
        # Symmetrizing each increment prevents tiny BLAS asymmetries from
        # affecting eigenvector selection across resume boundaries.
        increment = values.T @ values
        increment = (increment + increment.T) * 0.5
        self.gram += increment
        self.rows += int(values.shape[0])
        self.chunks += 1
        self._invalidate_spectral_cache()
        if self._retained_chunks is not None:
            retained_rows = sum(
                chunk.shape[0] for chunk in self._retained_chunks
            )
            if retained_rows + values.shape[0] <= self.retained_row_limit:
                self._retained_chunks.append(np.array(values, copy=True))
            else:
                self._retained_chunks = None

    def merge(self, other: "StreamingGram") -> None:
        if self.width != other.width:
            raise ValueError("cannot merge different Gram widths")
        self.gram += other.gram
        self.rows += other.rows
        self.chunks += other.chunks
        self._invalidate_spectral_cache()
        if (
            self._retained_chunks is not None
            and other._retained_chunks is not None
        ):
            combined_rows = sum(
                chunk.shape[0]
                for chunk in (*self._retained_chunks, *other._retained_chunks)
            )
            if combined_rows <= self.retained_row_limit:
                self._retained_chunks.extend(
                    np.array(chunk, copy=True)
                    for chunk in other._retained_chunks
                )
            else:
                self._retained_chunks = None
        else:
            self._retained_chunks = None

    def _thin_spectral_basis(self) -> np.ndarray | None:
        """Return the meaningful eigenspace through a retained thin factor.

        When the accumulator has seen at most ``retained_row_limit`` rows,
        their matrix is an exact thin factor of the Gram matrix.  Its SVD
        avoids a cubic eigendecomposition of a mostly rank-deficient
        2048-by-2048 Gram matrix.  No approximation is introduced.
        """

        retained = self._retained_rows()
        if retained is None:
            return None
        if self._spectral_basis is not None:
            return self._spectral_basis
        if retained.shape[0] != self.rows:
            raise AssertionError("retained-row accounting differs from Gram rows")
        if not retained.shape[0]:
            self._spectral_basis = np.empty(
                (self.width, 0), dtype=np.float64
            )
            return self._spectral_basis
        _left, singular_values, right = np.linalg.svd(
            retained, full_matrices=False
        )
        if singular_values.size and singular_values[0] > 0:
            tolerance = (
                max(retained.shape)
                * np.finfo(np.float64).eps
                * singular_values[0]
            )
            effective_rank = int(np.count_nonzero(singular_values > tolerance))
        else:
            effective_rank = 0
        basis = _canonicalize_columns(right[:effective_rank].T)
        if basis.shape[1]:
            assert_orthonormal(basis, tolerance=1e-9)
        self._spectral_basis = basis
        return basis

    def _complete_basis(
        self, prefix: np.ndarray, rank: int
    ) -> np.ndarray:
        """Deterministically complete a rank-deficient PCA basis."""

        selected = np.asarray(prefix, dtype=np.float64).copy()
        for coordinate in range(self.width):
            if selected.shape[1] >= rank:
                break
            direction = np.zeros(self.width, dtype=np.float64)
            direction[coordinate] = 1.0
            if selected.shape[1]:
                direction -= selected @ (selected.T @ direction)
                direction -= selected @ (selected.T @ direction)
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-11:
                continue
            direction /= norm
            selected = np.column_stack((selected, direction))
        if selected.shape[1] != rank:
            raise ValueError("could not construct deterministic PCA completion")
        selected = _canonicalize_columns(selected)
        assert_orthonormal(selected, tolerance=1e-9)
        return selected

    def principal_basis(self, rank: int) -> np.ndarray:
        if not 0 <= rank <= self.width:
            raise ValueError("invalid rank")
        if rank == 0:
            return np.empty((self.width, 0), dtype=np.float64)
        if self.rows == 0:
            raise ValueError("cannot diagonalize an empty accumulator")
        thin = self._thin_spectral_basis()
        if thin is not None:
            prefix = thin[:, : min(rank, thin.shape[1])]
            if prefix.shape[1] == rank:
                return np.array(prefix, copy=True)
            return self._complete_basis(prefix, rank)
        gram = (self.gram + self.gram.T) * 0.5
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        order = np.argsort(eigenvalues, kind="stable")[::-1][:rank]
        basis = _canonicalize_columns(eigenvectors[:, order])
        assert_orthonormal(basis, tolerance=1e-9)
        return basis

    def quadratic_energies(self, directions: np.ndarray) -> np.ndarray:
        """Return ``diag(D.T @ Gram @ D)`` without unnecessary dense work."""

        values = np.asarray(directions, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != self.width:
            raise ValueError(
                f"directions must have shape [{self.width},n], got {values.shape}"
            )
        retained = self._retained_rows()
        if retained is not None and retained.shape[0] == self.rows:
            projected = retained @ values
            energies = np.sum(projected * projected, axis=0)
        else:
            energies = np.einsum(
                "ij,ij->j", values, self.gram @ values, optimize=True
            )
        return np.maximum(np.asarray(energies, dtype=np.float64), 0.0)

    def state_sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(str(self.width).encode("ascii"))
        digest.update(str(self.rows).encode("ascii"))
        digest.update(str(self.chunks).encode("ascii"))
        digest.update(memoryview(np.ascontiguousarray(self.gram)).cast("B"))
        return digest.hexdigest()


def accumulate_row_chunks(
    chunks: Iterable[np.ndarray],
    *,
    width: int,
) -> StreamingGram:
    accumulator = StreamingGram.create(width)
    for chunk in chunks:
        accumulator.update(chunk)
    return accumulator


def deterministic_random_orthonormal(
    width: int,
    rank: int,
    *,
    seed: int,
) -> np.ndarray:
    if not 0 <= rank <= width:
        raise ValueError("invalid rank")
    if rank == 0:
        return np.empty((width, 0), dtype=np.float64)
    generator = np.random.default_rng(seed)
    return orthonormalize(generator.standard_normal((width, rank)))


def joint_greedy_from_grams(
    activation_gram: StreamingGram,
    residual_gram: StreamingGram,
    rank: int,
    *,
    candidate_multiplier: int = 2,
) -> np.ndarray:
    """Select a cumulative joint basis without materializing source rows."""

    if activation_gram.width != residual_gram.width:
        raise ValueError("activation and residual widths differ")
    width = activation_gram.width
    if not 0 <= rank <= width:
        raise ValueError("invalid rank")
    if rank == 0:
        return np.empty((width, 0), dtype=np.float64)
    candidate_rank = min(width, max(rank, rank * candidate_multiplier))
    candidates = np.concatenate(
        (
            activation_gram.principal_basis(candidate_rank),
            residual_gram.principal_basis(candidate_rank),
        ),
        axis=1,
    )
    # Maintain every candidate's component perpendicular to the selected
    # prefix.  Updating these residuals rank-band by rank-band avoids
    # re-projecting the entire candidate pool and re-evaluating both dense
    # quadratic forms from scratch at every greedy step.
    work = np.array(candidates, copy=True)
    selected = np.empty((width, 0), dtype=np.float64)
    active = np.ones(work.shape[1], dtype=bool)
    activation_rows = activation_gram._retained_rows()
    residual_rows = residual_gram._retained_rows()
    activation_projected = (
        activation_rows @ work if activation_rows is not None else None
    )
    residual_projected = (
        residual_rows @ work if residual_rows is not None else None
    )
    activation_gram_work = (
        None
        if activation_projected is not None
        else activation_gram.gram @ work
    )
    residual_gram_work = (
        None
        if residual_projected is not None
        else residual_gram.gram @ work
    )

    def update_perpendicular(direction: np.ndarray) -> None:
        nonlocal work
        nonlocal activation_projected, residual_projected
        nonlocal activation_gram_work, residual_gram_work
        for _pass in range(2):
            coefficients = direction @ work
            work -= direction[:, np.newaxis] * coefficients
            if activation_projected is not None:
                response = activation_rows @ direction  # type: ignore[operator]
                activation_projected -= (
                    response[:, np.newaxis] * coefficients
                )
            else:
                response = activation_gram.gram @ direction
                activation_gram_work -= (  # type: ignore[operator]
                    response[:, np.newaxis] * coefficients
                )
            if residual_projected is not None:
                response = residual_rows @ direction  # type: ignore[operator]
                residual_projected -= (
                    response[:, np.newaxis] * coefficients
                )
            else:
                response = residual_gram.gram @ direction
                residual_gram_work -= (  # type: ignore[operator]
                    response[:, np.newaxis] * coefficients
                )

    attempts = 0
    while selected.shape[1] < rank:
        attempts += 1
        if attempts > candidates.shape[1] * 2:
            raise ValueError("candidate pool does not span requested rank")
        remaining = np.flatnonzero(active)
        if not remaining.size:
            raise ValueError("candidate pool does not span requested rank")
        norms = np.linalg.norm(work[:, remaining], axis=0)
        tolerance = max(
            1e-11,
            float(np.max(norms, initial=0.0)) * 1e-9,
        )
        valid = norms > tolerance
        if not np.any(valid):
            raise ValueError("candidate pool does not span requested rank")
        valid_remaining = remaining[valid]
        denominators = norms[valid] * norms[valid]
        if activation_projected is not None:
            activation_energy = (
                np.sum(
                    activation_projected[:, valid_remaining] ** 2,
                    axis=0,
                )
                / denominators
            )
        else:
            activation_energy = (
                np.einsum(
                    "ij,ij->j",
                    work[:, valid_remaining],
                    activation_gram_work[:, valid_remaining],  # type: ignore[index]
                    optimize=True,
                )
                / denominators
            )
        if residual_projected is not None:
            residual_energy = (
                np.sum(
                    residual_projected[:, valid_remaining] ** 2,
                    axis=0,
                )
                / denominators
            )
        else:
            residual_energy = (
                np.einsum(
                    "ij,ij->j",
                    work[:, valid_remaining],
                    residual_gram_work[:, valid_remaining],  # type: ignore[index]
                    optimize=True,
                )
                / denominators
            )
        scores = activation_energy * residual_energy
        chosen_index = int(valid_remaining[int(np.argmax(scores))])
        chosen = orthonormalize(
            work[:, chosen_index : chosen_index + 1],
            against=selected,
            tolerance=tolerance,
        )
        active[chosen_index] = False
        if not chosen.shape[1]:
            continue
        chosen = _canonicalize_columns(chosen)
        selected = np.concatenate((selected, chosen), axis=1)
        update_perpendicular(chosen[:, 0])
    selected = _canonicalize_columns(selected)
    assert_orthonormal(selected, tolerance=1e-9)
    return selected


@dataclass(frozen=True, slots=True)
class BasisCheckpoint:
    basis_path: Path
    metadata_path: Path
    sha256: str
    width: int
    rank: int
    method: str
    layer: int
    projection: str


def write_basis_checkpoint(
    root: str | Path,
    basis: np.ndarray,
    *,
    method: str,
    layer: int,
    projection: str,
    training_sequences: Iterable[str],
    seed: int,
    approximation: str,
    source_hashes: Iterable[str],
) -> BasisCheckpoint:
    """Atomically persist one cumulative basis and complete provenance."""

    destination = Path(root)
    destination.mkdir(parents=True, exist_ok=True)
    values = np.asarray(basis, dtype=np.float64)
    assert_orthonormal(values, tolerance=1e-9)
    stem = f"layer-{layer:02d}_{projection}_{method}_r{values.shape[1]:04d}"
    basis_path = destination / f"{stem}.npy"
    temporary_basis = destination / f".{stem}.npy.tmp"
    with temporary_basis.open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
    temporary_basis.replace(basis_path)
    digest = hashlib.sha256(basis_path.read_bytes()).hexdigest()
    metadata = {
        "schema": "rankbounds-basis-checkpoint-v1",
        "method": method,
        "layer": int(layer),
        "projection": projection,
        "width": int(values.shape[0]),
        "rank": int(values.shape[1]),
        "dtype": values.dtype.str,
        "basis_sha256": digest,
        "training_sequences": sorted(set(map(str, training_sequences))),
        "seed": int(seed),
        "approximation": approximation,
        "source_hashes": sorted(set(map(str, source_hashes))),
    }
    metadata_path = destination / f"{stem}.json"
    temporary_metadata = destination / f".{stem}.json.tmp"
    temporary_metadata.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_metadata.replace(metadata_path)
    return BasisCheckpoint(
        basis_path=basis_path,
        metadata_path=metadata_path,
        sha256=digest,
        width=values.shape[0],
        rank=values.shape[1],
        method=method,
        layer=layer,
        projection=projection,
    )


def iter_matrix_row_chunks(
    matrices: Iterable[np.ndarray],
    *,
    chunk_rows: int,
) -> Iterator[np.ndarray]:
    """Yield bounded row chunks from expert matrices in input order."""

    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    for matrix in matrices:
        values = np.asarray(matrix, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("each residual must be a matrix")
        for start in range(0, values.shape[0], chunk_rows):
            yield values[start : start + chunk_rows]

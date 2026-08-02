"""Deterministic basis/codebook training and path-only selectors.

This module intentionally has no sealing API.  Selectors return a path name
and diagnostic score only; :mod:`rankbounds.bounds` and
:mod:`rankbounds.rounding` remain the sole authorities for interval
construction and sealing.

Scientific callers must pass genuine trace activations.  Synthetic arrays are
useful for unit tests, but this module does not attach scientific provenance to
its inputs or outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from .bases import (
    BasisTree,
    activation_pca,
    build_initial_tree,
    joint_greedy_basis,
    residual_svd,
)
from .bounds import assert_orthonormal


TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

ROOT_RANK = 4
BRANCH_RANK = 4
LEAF_RANK = 8
BRANCH_COUNT = 4
LEAVES_PER_BRANCH = 2


def _readonly_indices(values: Iterable[int]) -> np.ndarray:
    result = np.asarray(tuple(values), dtype=np.intp)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class SequenceSplit:
    """Record indices and sequence IDs for a 70/15/15 sequence split."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_sequences: tuple[object, ...]
    validation_sequences: tuple[object, ...]
    test_sequences: tuple[object, ...]

    def __iter__(self):
        """Allow ``train, validation, test = split`` unpacking."""

        yield self.train
        yield self.validation
        yield self.test

    def __getitem__(self, split: str) -> np.ndarray:
        aliases = {"val": "validation", "valid": "validation"}
        name = aliases.get(split, split)
        if name not in ("train", "validation", "test"):
            raise KeyError(split)
        return getattr(self, name)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }

    @property
    def train_indices(self) -> np.ndarray:
        return self.train

    @property
    def validation_indices(self) -> np.ndarray:
        return self.validation

    @property
    def test_indices(self) -> np.ndarray:
        return self.test

    def sequence_dict(self) -> dict[str, tuple[object, ...]]:
        return {
            "train": self.train_sequences,
            "validation": self.validation_sequences,
            "test": self.test_sequences,
        }


def _python_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _sequence_key(value: object) -> tuple[str, str, str]:
    scalar = _python_scalar(value)
    if isinstance(scalar, float) and not np.isfinite(scalar):
        raise ValueError("sequence IDs may not be NaN or infinite")
    kind = type(scalar)
    return (kind.__module__, kind.__qualname__, repr(scalar))


def _split_sequence_counts(sequence_count: int) -> tuple[int, int, int]:
    if sequence_count <= 0:
        raise ValueError("at least one sequence is required")
    if sequence_count == 1:
        return (1, 0, 0)
    if sequence_count == 2:
        return (1, 0, 1)

    # Nearest integer to 70%, while reserving one sequence for each held-out
    # split.  The held-out remainder is divided as evenly as possible, with an
    # odd extra sequence assigned to test.
    train = int(np.floor(sequence_count * TRAIN_FRACTION + 0.5))
    train = min(max(train, 1), sequence_count - 2)
    held_out = sequence_count - train
    validation = held_out // 2
    test = held_out - validation
    return train, validation, test


def deterministic_sequence_split(
    sequence_ids: Sequence[object] | np.ndarray,
    *,
    seed: int = 0,
) -> SequenceSplit:
    """Split records 70/15/15 without allowing a sequence to cross splits.

    Unique sequence IDs are canonicalized and sorted before the seeded
    permutation, so the assignment does not depend on record order.  Returned
    record indices retain their original order.  With at least three unique
    sequences, validation and test are both non-empty.
    """

    identifiers = np.asarray(sequence_ids, dtype=object)
    if identifiers.ndim != 1:
        raise ValueError("sequence_ids must be one-dimensional")
    if identifiers.size == 0:
        raise ValueError("sequence_ids may not be empty")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")

    values_by_key: dict[tuple[str, str, str], object] = {}
    record_keys: list[tuple[str, str, str]] = []
    for raw in identifiers:
        value = _python_scalar(raw)
        key = _sequence_key(value)
        values_by_key.setdefault(key, value)
        record_keys.append(key)

    ordered_keys = sorted(values_by_key)
    rng = np.random.default_rng(int(seed))
    permutation = rng.permutation(len(ordered_keys))
    shuffled = [ordered_keys[int(index)] for index in permutation]
    train_count, validation_count, _ = _split_sequence_counts(len(shuffled))

    train_keys = shuffled[:train_count]
    validation_keys = shuffled[
        train_count : train_count + validation_count
    ]
    test_keys = shuffled[train_count + validation_count :]
    key_sets = tuple(map(set, (train_keys, validation_keys, test_keys)))

    split_indices: list[list[int]] = [[], [], []]
    for index, key in enumerate(record_keys):
        for split_index, keys in enumerate(key_sets):
            if key in keys:
                split_indices[split_index].append(index)
                break
        else:  # pragma: no cover - protected by construction
            raise AssertionError("sequence was not assigned to a split")

    return SequenceSplit(
        train=_readonly_indices(split_indices[0]),
        validation=_readonly_indices(split_indices[1]),
        test=_readonly_indices(split_indices[2]),
        train_sequences=tuple(values_by_key[key] for key in train_keys),
        validation_sequences=tuple(
            values_by_key[key] for key in validation_keys
        ),
        test_sequences=tuple(values_by_key[key] for key in test_keys),
    )


# Readable aliases for callers that prefer an explicit "by sequence" name.
sequence_level_split = deterministic_sequence_split
split_by_sequence = deterministic_sequence_split


def _activation_matrix(activations: np.ndarray) -> np.ndarray:
    result = np.asarray(activations, dtype=np.float64)
    if result.ndim != 2:
        raise ValueError("activations must have shape [samples, width]")
    if result.shape[0] == 0 or result.shape[1] == 0:
        raise ValueError("activations may not be empty")
    if not np.all(np.isfinite(result)):
        raise ValueError("activations must be finite")
    return result


def _residual_array(
    residuals: np.ndarray,
    *,
    width: int | None = None,
) -> np.ndarray:
    result = np.asarray(residuals, dtype=np.float64)
    if result.ndim < 2:
        raise ValueError("residuals must contain matrix rows")
    if result.size == 0:
        raise ValueError("residuals may not be empty")
    if width is not None and result.shape[-1] != width:
        raise ValueError("activation and residual widths differ")
    if not np.all(np.isfinite(result)):
        raise ValueError("residuals must be finite")
    return result


def train_activation_pca(
    activations: np.ndarray,
    rank: int,
) -> np.ndarray:
    """Train the deterministic activation-PCA fixed-basis baseline."""

    return activation_pca(_activation_matrix(activations), rank)


def train_residual_svd(
    residuals: np.ndarray,
    rank: int,
) -> np.ndarray:
    """Train the deterministic residual right-SVD fixed-basis baseline."""

    return residual_svd(_residual_array(residuals), rank)


def train_joint_greedy(
    activations: np.ndarray,
    residuals: np.ndarray,
    rank: int,
    *,
    candidate_multiplier: int = 2,
) -> np.ndarray:
    """Train the deterministic activation/residual joint-greedy baseline."""

    x = _activation_matrix(activations)
    r = _residual_array(residuals, width=x.shape[1])
    return joint_greedy_basis(
        x,
        r,
        rank,
        candidate_multiplier=candidate_multiplier,
    )


def _method_name(method: str) -> str:
    normalized = method.strip().lower().replace("-", "_")
    aliases = {
        "pca": "activation_pca",
        "activation": "activation_pca",
        "svd": "residual_svd",
        "residual": "residual_svd",
        "joint": "joint_greedy",
        "greedy": "joint_greedy",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in ("activation_pca", "residual_svd", "joint_greedy"):
        raise ValueError(f"unknown fixed-basis method: {method}")
    return normalized


def train_fixed_basis(
    method: str,
    activations: np.ndarray,
    residuals: np.ndarray,
    rank: int,
    *,
    candidate_multiplier: int = 2,
) -> np.ndarray:
    """Train one named fixed-basis baseline through a common interface."""

    selected = _method_name(method)
    if selected == "activation_pca":
        return train_activation_pca(activations, rank)
    if selected == "residual_svd":
        return train_residual_svd(residuals, rank)
    return train_joint_greedy(
        activations,
        residuals,
        rank,
        candidate_multiplier=candidate_multiplier,
    )


def train_fixed_bases(
    activations: np.ndarray,
    residuals: np.ndarray,
    rank: int,
    *,
    candidate_multiplier: int = 2,
) -> dict[str, np.ndarray]:
    """Train all three required fixed-basis baselines."""

    return {
        "activation_pca": train_activation_pca(activations, rank),
        "residual_svd": train_residual_svd(residuals, rank),
        "joint_greedy": train_joint_greedy(
            activations,
            residuals,
            rank,
            candidate_multiplier=candidate_multiplier,
        ),
    }


def _canonicalize_direction(direction: np.ndarray) -> np.ndarray:
    pivot = int(np.argmax(np.abs(direction)))
    if direction[pivot] < 0:
        return -direction
    return direction


def _complete_band(
    candidates: np.ndarray,
    rank: int,
    *,
    against: np.ndarray | None = None,
    completion_offset: int = 0,
    tolerance: float = 1e-11,
) -> np.ndarray:
    """Select/reorthogonalize candidates and deterministically fill the band."""

    proposed = np.asarray(candidates, dtype=np.float64)
    if proposed.ndim != 2:
        raise ValueError("basis candidates must be a matrix")
    width = proposed.shape[0]
    prefix = (
        np.empty((width, 0), dtype=np.float64)
        if against is None
        else np.asarray(against, dtype=np.float64)
    )
    if prefix.ndim != 2 or prefix.shape[0] != width:
        raise ValueError("against basis has incompatible shape")
    assert_orthonormal(prefix)
    if rank < 0 or prefix.shape[1] + rank > width:
        raise ValueError("requested band does not fit the path width")

    chosen: list[np.ndarray] = []

    def consider(raw: np.ndarray) -> None:
        if len(chosen) >= rank:
            return
        vector = np.asarray(raw, dtype=np.float64).copy()
        for _ in range(2):
            if prefix.shape[1]:
                vector -= prefix @ (prefix.T @ vector)
            if chosen:
                basis = np.column_stack(chosen)
                vector -= basis @ (basis.T @ vector)
        norm = float(np.linalg.norm(vector))
        threshold = tolerance * max(1.0, float(np.linalg.norm(raw)))
        if norm <= threshold:
            return
        vector /= norm
        chosen.append(_canonicalize_direction(vector))

    for column in range(proposed.shape[1]):
        consider(proposed[:, column])

    # Standard basis vectors span every complement and make rank completion
    # deterministic even for tiny or rank-deficient clusters.
    for offset in range(width):
        axis = (completion_offset + offset) % width
        unit = np.zeros(width, dtype=np.float64)
        unit[axis] = 1.0
        consider(unit)

    if len(chosen) != rank:
        raise ValueError("could not complete the requested orthonormal band")
    band = (
        np.column_stack(chosen)
        if chosen
        else np.empty((width, 0), dtype=np.float64)
    )
    assert_orthonormal(band, against=prefix)
    return band


def _project_rows_away(matrix: np.ndarray, prefix: np.ndarray) -> np.ndarray:
    if prefix.shape[1] == 0:
        return np.asarray(matrix, dtype=np.float64).copy()
    return matrix - (matrix @ prefix) @ prefix.T


def _candidate_basis(
    activations: np.ndarray,
    rank: int,
    *,
    method: str,
    residuals: np.ndarray | None,
) -> np.ndarray:
    width = activations.shape[1]
    selected = _method_name(method)
    if selected == "activation_pca":
        feasible = min(rank, activations.shape[0], width)
        return activation_pca(activations, feasible)
    if residuals is None:
        raise ValueError(f"{selected} training requires residuals")
    rows = residuals.reshape(-1, width)
    if selected == "residual_svd":
        feasible = min(rank, rows.shape[0], width)
        return residual_svd(rows, feasible)
    feasible = min(rank, activations.shape[0], rows.shape[0], width)
    return joint_greedy_basis(activations, rows, feasible)


def _fit_band(
    activations: np.ndarray,
    rank: int,
    *,
    against: np.ndarray,
    method: str,
    residuals: np.ndarray | None,
    completion_offset: int,
) -> np.ndarray:
    projected_x = _project_rows_away(activations, against)
    projected_r = None
    if residuals is not None:
        rows = residuals.reshape(-1, activations.shape[1])
        projected_r = _project_rows_away(rows, against)
    candidates = _candidate_basis(
        projected_x,
        rank,
        method=method,
        residuals=projected_r,
    )
    return _complete_band(
        candidates,
        rank,
        against=against,
        completion_offset=completion_offset,
    )


def _normalized_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1)
    normalized = np.zeros_like(values)
    nonzero = norms > 0
    normalized[nonzero] = values[nonzero] / norms[nonzero, np.newaxis]
    return normalized


def _repair_empty_assignments(
    assignments: np.ndarray,
    scores: np.ndarray,
    cluster_count: int,
) -> np.ndarray:
    result = np.asarray(assignments, dtype=np.intp).copy()
    if result.size < cluster_count:
        return result
    for empty in range(cluster_count):
        if np.any(result == empty):
            continue
        counts = np.bincount(result, minlength=cluster_count)
        movable = np.flatnonzero(counts[result] > 1)
        if movable.size == 0:
            break
        current = scores[movable, result[movable]]
        gain = scores[movable, empty] - current
        chosen = int(movable[int(np.argmax(gain))])
        result[chosen] = empty
    return result


def _direction_clusters(
    values: np.ndarray,
    cluster_count: int,
    *,
    seed: int,
    max_iterations: int,
) -> np.ndarray:
    if cluster_count <= 0:
        raise ValueError("cluster_count must be positive")
    if values.shape[0] < cluster_count:
        raise ValueError("at least one sample per cluster is required")
    normalized = _normalized_rows(values)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, normalized.shape[0]))
    centres = [normalized[first].copy()]
    selected = {first}
    while len(centres) < cluster_count:
        centre_matrix = np.vstack(centres)
        similarities = normalized @ centre_matrix.T
        nearest_distance = 1.0 - np.max(similarities, axis=1)
        nearest_distance[list(selected)] = -np.inf
        index = int(np.argmax(nearest_distance))
        selected.add(index)
        centres.append(normalized[index].copy())

    assignments = np.zeros(normalized.shape[0], dtype=np.intp)
    for _ in range(max_iterations):
        centre_matrix = np.vstack(centres)
        scores = normalized @ centre_matrix.T
        updated = np.argmax(scores, axis=1).astype(np.intp)
        updated = _repair_empty_assignments(updated, scores, cluster_count)
        if np.array_equal(updated, assignments):
            assignments = updated
            break
        assignments = updated
        for cluster in range(cluster_count):
            members = normalized[assignments == cluster]
            if members.size:
                centre = np.mean(members, axis=0)
                norm = float(np.linalg.norm(centre))
                centres[cluster] = centre / norm if norm > 0 else centre
    return assignments


def _sample_residual_subset(
    residuals: np.ndarray | None,
    indices: np.ndarray,
    sample_count: int,
) -> np.ndarray | None:
    if residuals is None:
        return None
    if residuals.ndim >= 3 and residuals.shape[0] == sample_count:
        return residuals[indices]
    return residuals


def _basis_energy_scores(
    activations: np.ndarray,
    bases: Sequence[np.ndarray],
) -> np.ndarray:
    scores = np.empty((activations.shape[0], len(bases)), dtype=np.float64)
    for index, basis in enumerate(bases):
        coefficients = activations @ basis
        scores[:, index] = np.sum(coefficients * coefficients, axis=1)
    return scores


@dataclass(frozen=True)
class FlatCodebook:
    """Unrelated fixed-rank bases and their training assignments."""

    bases: tuple[np.ndarray, ...]
    assignments: np.ndarray
    objective_history: tuple[float, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f"basis{index}" for index in range(len(self.bases)))

    def path_bases(self) -> dict[str, np.ndarray]:
        return dict(zip(self.names, self.bases))

    def validate(self, tolerance: float = 1e-10) -> None:
        if not self.bases:
            raise ValueError("flat codebook may not be empty")
        shape = self.bases[0].shape
        for basis in self.bases:
            if basis.shape != shape:
                raise ValueError("flat-codebook bases have inconsistent shapes")
            assert_orthonormal(basis, tolerance=tolerance)
        if self.assignments.ndim != 1:
            raise ValueError("flat-codebook assignments must be one-dimensional")
        if np.any(self.assignments < 0) or np.any(
            self.assignments >= len(self.bases)
        ):
            raise ValueError("flat-codebook assignment is out of range")


def train_flat_codebook(
    activations: np.ndarray,
    rank: int,
    *,
    codebook_size: int = 8,
    residuals: np.ndarray | None = None,
    method: str = "activation_pca",
    seed: int = 0,
    max_iterations: int = 20,
) -> FlatCodebook:
    """Train unrelated bases by deterministic energy-based reassignment."""

    x = _activation_matrix(activations)
    if rank <= 0 or rank > x.shape[1]:
        raise ValueError("flat-codebook rank must be in [1, width]")
    if codebook_size <= 0 or codebook_size > x.shape[0]:
        raise ValueError("codebook_size must be in [1, samples]")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    r = (
        None
        if residuals is None
        else _residual_array(residuals, width=x.shape[1])
    )
    _method_name(method)

    assignments = _direction_clusters(
        x,
        codebook_size,
        seed=seed,
        max_iterations=max_iterations,
    )
    empty_prefix = np.empty((x.shape[1], 0), dtype=np.float64)
    history: list[float] = []
    bases: list[np.ndarray] = []
    for _ in range(max_iterations):
        bases = []
        for code in range(codebook_size):
            indices = np.flatnonzero(assignments == code)
            if indices.size == 0:
                indices = np.arange(x.shape[0], dtype=np.intp)
            cluster_residuals = _sample_residual_subset(
                r, indices, x.shape[0]
            )
            bases.append(
                _fit_band(
                    x[indices],
                    rank,
                    against=empty_prefix,
                    method=method,
                    residuals=cluster_residuals,
                    completion_offset=code,
                )
            )
        scores = _basis_energy_scores(x, bases)
        updated = np.argmax(scores, axis=1).astype(np.intp)
        updated = _repair_empty_assignments(
            updated, scores, codebook_size
        )
        objective = float(
            np.sum(scores[np.arange(x.shape[0]), updated])
        )
        history.append(objective)
        if np.array_equal(updated, assignments):
            assignments = updated
            break
        assignments = updated

    # Ensure the returned bases were fitted to the returned assignments even
    # when the iteration budget, rather than convergence, ended the loop.
    bases = []
    for code in range(codebook_size):
        indices = np.flatnonzero(assignments == code)
        if indices.size == 0:
            indices = np.arange(x.shape[0], dtype=np.intp)
        bases.append(
            _fit_band(
                x[indices],
                rank,
                against=empty_prefix,
                method=method,
                residuals=_sample_residual_subset(r, indices, x.shape[0]),
                completion_offset=code,
            )
        )

    result = FlatCodebook(
        bases=tuple(bases),
        assignments=np.asarray(assignments, dtype=np.intp),
        objective_history=tuple(history),
    )
    result.validate()
    return result


fit_flat_codebook = train_flat_codebook


PathCostFunction = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _candidate_assignments(
    activations: np.ndarray,
    cumulative_bases: Sequence[np.ndarray],
    *,
    path_cost: PathCostFunction | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    if path_cost is None:
        scores = _basis_energy_scores(activations, cumulative_bases)
        assignments = np.argmax(scores, axis=1).astype(np.intp)
        objective = -float(
            np.sum(scores[np.arange(activations.shape[0]), assignments])
        )
        return assignments, scores, objective

    columns = []
    for basis in cumulative_bases:
        costs = np.asarray(path_cost(activations, basis), dtype=np.float64)
        if costs.shape != (activations.shape[0],):
            raise ValueError("path_cost must return one cost per activation")
        if not np.all(np.isfinite(costs)):
            raise ValueError("path_cost returned a nonfinite value")
        columns.append(costs)
    cost_matrix = np.column_stack(columns)
    assignments = np.argmin(cost_matrix, axis=1).astype(np.intp)
    objective = float(
        np.sum(cost_matrix[np.arange(activations.shape[0]), assignments])
    )
    # Empty-cluster repair maximizes a score, hence negate costs.
    return assignments, -cost_matrix, objective


@dataclass(frozen=True)
class TreeTrainingResult:
    """A trained 4/4/8 tree plus training-only path assignments."""

    tree: BasisTree
    branch_assignments: np.ndarray
    leaf_assignments: np.ndarray
    path_assignments: tuple[str, ...]
    objective_history: tuple[float, ...]

    @property
    def root(self):
        return self.tree.root

    def paths(self) -> dict[str, list[np.ndarray]]:
        return self.tree.paths()

    def validate(self, tolerance: float = 1e-10) -> None:
        self.tree.validate(tolerance=tolerance)
        if self.branch_assignments.shape != self.leaf_assignments.shape:
            raise ValueError("tree assignment shapes differ")
        if len(self.path_assignments) != self.branch_assignments.size:
            raise ValueError("path assignment count differs from samples")
        if np.any(self.branch_assignments < 0) or np.any(
            self.branch_assignments >= BRANCH_COUNT
        ):
            raise ValueError("branch assignment is out of range")
        if np.any(self.leaf_assignments < 0) or np.any(
            self.leaf_assignments >= LEAVES_PER_BRANCH
        ):
            raise ValueError("leaf assignment is out of range")


def fit_initial_tree(
    activations: np.ndarray,
    *,
    residuals: np.ndarray | None = None,
    method: str = "activation_pca",
    seed: int = 0,
    max_iterations: int = 12,
    path_cost: PathCostFunction | None = None,
) -> TreeTrainingResult:
    """Fit the initial four-branch/two-leaf rank-4/4/8 topology.

    The default assignment proxy maximizes captured activation energy.  A
    scientific pipeline may supply ``path_cost(activations, cumulative_basis)``
    to reassign samples using measured metadata/fallback/compute cost.  The
    callback still influences path choice only; it cannot create a seal.
    """

    x = _activation_matrix(activations)
    if x.shape[1] < ROOT_RANK + BRANCH_RANK + LEAF_RANK:
        raise ValueError("initial rank-4/4/8 tree requires width at least 16")
    if x.shape[0] < BRANCH_COUNT:
        raise ValueError("initial tree requires at least four activations")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")
    r = (
        None
        if residuals is None
        else _residual_array(residuals, width=x.shape[1])
    )
    _method_name(method)
    empty = np.empty((x.shape[1], 0), dtype=np.float64)
    root = _fit_band(
        x,
        ROOT_RANK,
        against=empty,
        method=method,
        residuals=r,
        completion_offset=0,
    )

    trunk_residual = _project_rows_away(x, root)
    branch_assignments = _direction_clusters(
        trunk_residual,
        BRANCH_COUNT,
        seed=seed,
        max_iterations=max_iterations,
    )
    branch_bands: list[np.ndarray] = []
    objective_history: list[float] = []

    for _ in range(max_iterations):
        branch_bands = []
        for branch in range(BRANCH_COUNT):
            indices = np.flatnonzero(branch_assignments == branch)
            if indices.size == 0:
                indices = np.arange(x.shape[0], dtype=np.intp)
            branch_bands.append(
                _fit_band(
                    x[indices],
                    BRANCH_RANK,
                    against=root,
                    method=method,
                    residuals=_sample_residual_subset(
                        r, indices, x.shape[0]
                    ),
                    completion_offset=ROOT_RANK + branch,
                )
            )
        cumulative = [
            np.concatenate((root, band), axis=1)
            for band in branch_bands
        ]
        updated, scores, objective = _candidate_assignments(
            x, cumulative, path_cost=path_cost
        )
        updated = _repair_empty_assignments(
            updated, scores, BRANCH_COUNT
        )
        objective_history.append(objective)
        if np.array_equal(updated, branch_assignments):
            branch_assignments = updated
            break
        branch_assignments = updated

    # As with the flat codebook, finish the M-step for the final assignments.
    branch_bands = []
    for branch in range(BRANCH_COUNT):
        indices = np.flatnonzero(branch_assignments == branch)
        if indices.size == 0:  # pragma: no cover - repaired above
            indices = np.arange(x.shape[0], dtype=np.intp)
        branch_bands.append(
            _fit_band(
                x[indices],
                BRANCH_RANK,
                against=root,
                method=method,
                residuals=_sample_residual_subset(r, indices, x.shape[0]),
                completion_offset=ROOT_RANK + branch,
            )
        )

    leaf_bands: list[list[np.ndarray]] = []
    leaf_assignments = np.zeros(x.shape[0], dtype=np.intp)
    for branch in range(BRANCH_COUNT):
        branch_indices = np.flatnonzero(branch_assignments == branch)
        prefix = np.concatenate((root, branch_bands[branch]), axis=1)
        branch_residual = _project_rows_away(x[branch_indices], prefix)
        if branch_indices.size >= LEAVES_PER_BRANCH:
            local_assignments = _direction_clusters(
                branch_residual,
                LEAVES_PER_BRANCH,
                seed=seed + 1 + branch,
                max_iterations=max_iterations,
            )
        else:
            local_assignments = np.zeros(branch_indices.size, dtype=np.intp)

        group: list[np.ndarray] = []
        for _ in range(max_iterations):
            group = []
            for leaf in range(LEAVES_PER_BRANCH):
                local_indices = np.flatnonzero(local_assignments == leaf)
                if local_indices.size == 0:
                    training_indices = branch_indices
                else:
                    training_indices = branch_indices[local_indices]
                if training_indices.size == 0:
                    training_indices = np.arange(x.shape[0], dtype=np.intp)
                group.append(
                    _fit_band(
                        x[training_indices],
                        LEAF_RANK,
                        against=prefix,
                        method=method,
                        residuals=_sample_residual_subset(
                            r, training_indices, x.shape[0]
                        ),
                        completion_offset=(
                            ROOT_RANK
                            + BRANCH_RANK
                            + branch * LEAVES_PER_BRANCH
                            + leaf
                        ),
                    )
                )
            cumulative = [
                np.concatenate((prefix, band), axis=1) for band in group
            ]
            updated, scores, objective = _candidate_assignments(
                x[branch_indices], cumulative, path_cost=path_cost
            )
            if branch_indices.size >= LEAVES_PER_BRANCH:
                updated = _repair_empty_assignments(
                    updated, scores, LEAVES_PER_BRANCH
                )
            objective_history.append(objective)
            if np.array_equal(updated, local_assignments):
                local_assignments = updated
                break
            local_assignments = updated

        # Refit the two extensions to the assignments that are returned.
        group = []
        for leaf in range(LEAVES_PER_BRANCH):
            local_indices = np.flatnonzero(local_assignments == leaf)
            training_indices = (
                branch_indices[local_indices]
                if local_indices.size
                else branch_indices
            )
            if training_indices.size == 0:  # pragma: no cover - branch repair
                training_indices = np.arange(x.shape[0], dtype=np.intp)
            group.append(
                _fit_band(
                    x[training_indices],
                    LEAF_RANK,
                    against=prefix,
                    method=method,
                    residuals=_sample_residual_subset(
                        r, training_indices, x.shape[0]
                    ),
                    completion_offset=(
                        ROOT_RANK
                        + BRANCH_RANK
                        + branch * LEAVES_PER_BRANCH
                        + leaf
                    ),
                )
            )
        leaf_assignments[branch_indices] = local_assignments
        leaf_bands.append(group)

    tree = build_initial_tree(root, branch_bands, leaf_bands)
    paths = tuple(
        f"root/branch{int(branch)}/leaf{int(leaf)}"
        for branch, leaf in zip(branch_assignments, leaf_assignments)
    )
    result = TreeTrainingResult(
        tree=tree,
        branch_assignments=np.asarray(branch_assignments, dtype=np.intp),
        leaf_assignments=leaf_assignments,
        path_assignments=paths,
        objective_history=tuple(objective_history),
    )
    result.validate()
    return result


def train_initial_tree(
    activations: np.ndarray,
    **kwargs: object,
) -> BasisTree:
    """Train and return only the initial topology's :class:`BasisTree`.

    Use :func:`fit_initial_tree` when training assignments and objective
    history are also needed.
    """

    return fit_initial_tree(activations, **kwargs).tree


train_initial_448_tree = train_initial_tree


def cumulative_path_bases(
    paths: BasisTree | TreeTrainingResult | Mapping[str, object],
    *,
    leaves_only: bool = True,
) -> dict[str, np.ndarray]:
    """Normalize a tree/path mapping to cumulative orthonormal bases."""

    if isinstance(paths, TreeTrainingResult):
        paths = paths.tree
    if isinstance(paths, BasisTree):
        raw: Mapping[str, object] = paths.paths()
    elif isinstance(paths, Mapping):
        raw = paths
    else:
        raise TypeError("paths must be a BasisTree or path mapping")
    if not raw:
        raise ValueError("at least one candidate path is required")

    normalized: dict[str, np.ndarray] = {}
    for name, value in raw.items():
        path = str(name)
        if isinstance(value, np.ndarray):
            basis = np.asarray(value, dtype=np.float64)
        else:
            try:
                bands = [np.asarray(band, dtype=np.float64) for band in value]  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValueError(f"path {path} is not a basis or band list") from exc
            if not bands:
                raise ValueError(f"path {path} has no basis bands")
            basis = np.concatenate(bands, axis=1)
        if basis.ndim != 2:
            raise ValueError(f"path {path} basis must be two-dimensional")
        assert_orthonormal(basis)
        normalized[path] = basis

    if leaves_only:
        names = tuple(normalized)
        leaf_names = [
            name
            for name in names
            if not any(other.startswith(name + "/") for other in names)
        ]
        normalized = {name: normalized[name] for name in leaf_names}
    widths = {basis.shape[0] for basis in normalized.values()}
    if len(widths) != 1:
        raise ValueError("candidate paths have inconsistent widths")
    return normalized


@dataclass(frozen=True)
class PathChoice:
    """A selector diagnostic containing path choice only, never a seal."""

    selector: str
    path: str
    score: float


class PathSelector(Protocol):
    """Common interface for efficiency-only path selectors."""

    name: str

    def select_path(
        self,
        activation: np.ndarray,
        paths: BasisTree | TreeTrainingResult | Mapping[str, object],
        **kwargs: object,
    ) -> str: ...


class OracleSelector:
    """Choose the lowest-cost path after full counterfactual evaluation."""

    name = "oracle"

    def choose(
        self,
        activation: np.ndarray,
        paths: BasisTree | TreeTrainingResult | Mapping[str, object],
        *,
        costs: Mapping[str, float] | None = None,
        cost_function: Callable[[str, np.ndarray, np.ndarray], float]
        | None = None,
    ) -> PathChoice:
        candidates = cumulative_path_bases(paths)
        x = np.asarray(activation, dtype=np.float64)
        width = next(iter(candidates.values())).shape[0]
        if x.shape != (width,) or not np.all(np.isfinite(x)):
            raise ValueError("activation has incompatible shape or values")
        if (costs is None) == (cost_function is None):
            raise ValueError("provide exactly one of costs or cost_function")
        evaluated: dict[str, float] = {}
        for path in sorted(candidates):
            value = (
                float(costs[path])  # type: ignore[index]
                if costs is not None
                else float(cost_function(path, candidates[path], x))  # type: ignore[misc]
            )
            if not np.isfinite(value):
                raise ValueError("oracle path costs must be finite")
            evaluated[path] = value
        chosen = min(evaluated, key=lambda path: (evaluated[path], path))
        return PathChoice(self.name, chosen, evaluated[chosen])

    def select_path(
        self,
        activation: np.ndarray,
        paths: BasisTree | TreeTrainingResult | Mapping[str, object],
        **kwargs: object,
    ) -> str:
        return self.choose(activation, paths, **kwargs).path


class ProjectionOnlySelector:
    """Choose the path capturing the most activation energy."""

    name = "projection_only"

    def choose(
        self,
        activation: np.ndarray,
        paths: BasisTree | TreeTrainingResult | Mapping[str, object],
    ) -> PathChoice:
        candidates = cumulative_path_bases(paths)
        x = np.asarray(activation, dtype=np.float64)
        width = next(iter(candidates.values())).shape[0]
        if x.shape != (width,) or not np.all(np.isfinite(x)):
            raise ValueError("activation has incompatible shape or values")
        energies = {
            path: float(np.sum((basis.T @ x) ** 2))
            for path, basis in candidates.items()
        }
        chosen = min(
            energies,
            key=lambda path: (-energies[path], path),
        )
        return PathChoice(self.name, chosen, energies[chosen])

    def select_path(
        self,
        activation: np.ndarray,
        paths: BasisTree | TreeTrainingResult | Mapping[str, object],
        **kwargs: object,
    ) -> str:
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"unexpected selector arguments: {unknown}")
        return self.choose(activation, paths).path


def _tile_edges(width: int, tile_count: int) -> tuple[int, ...]:
    if tile_count <= 0:
        raise ValueError("tile_count must be positive")
    count = min(width, tile_count)
    quotient, remainder = divmod(width, count)
    edges = [0]
    for tile in range(count):
        edges.append(edges[-1] + quotient + (tile < remainder))
    return tuple(edges)


def _tile_features(
    activations: np.ndarray,
    edges: tuple[int, ...],
) -> np.ndarray:
    x = np.asarray(activations, dtype=np.float64)
    single = x.ndim == 1
    if single:
        x = x[np.newaxis, :]
    if x.ndim != 2 or x.shape[1] != edges[-1]:
        raise ValueError("activation width does not match preview tiles")
    features = np.empty((x.shape[0], len(edges) - 1), dtype=np.float64)
    for tile, (start, stop) in enumerate(zip(edges, edges[1:])):
        features[:, tile] = np.linalg.norm(x[:, start:stop], axis=1)
    return features[0] if single else features


@dataclass(frozen=True)
class CompactPreview:
    """Small tile-energy linear model predicting one path's byte cost."""

    tile_edges: tuple[int, ...]
    weights: np.ndarray
    bias: float = 0.0

    def __post_init__(self) -> None:
        edges = tuple(int(edge) for edge in self.tile_edges)
        weights = np.asarray(self.weights, dtype=np.float64)
        if (
            len(edges) < 2
            or edges[0] != 0
            or any(right <= left for left, right in zip(edges, edges[1:]))
        ):
            raise ValueError("preview tile edges must strictly partition width")
        if weights.shape != (len(edges) - 1,):
            raise ValueError("preview weight count differs from tile count")
        if not np.all(np.isfinite(weights)) or not np.isfinite(self.bias):
            raise ValueError("preview parameters must be finite")
        object.__setattr__(self, "tile_edges", edges)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "bias", float(self.bias))

    @property
    def width(self) -> int:
        return self.tile_edges[-1]

    def predict(self, activation: np.ndarray) -> float:
        features = _tile_features(activation, self.tile_edges)
        prediction = self.bias + float(self.weights @ features)
        return max(0.0, prediction)


def train_compact_previews(
    activations: np.ndarray,
    path_costs: Mapping[str, Sequence[float] | np.ndarray],
    *,
    tile_count: int = 8,
    ridge: float = 1e-8,
) -> dict[str, CompactPreview]:
    """Fit compact tile-level cost previews by deterministic ridge regression."""

    x = _activation_matrix(activations)
    if not path_costs:
        raise ValueError("path_costs may not be empty")
    if ridge < 0 or not np.isfinite(ridge):
        raise ValueError("ridge must be finite and nonnegative")
    edges = _tile_edges(x.shape[1], tile_count)
    features = _tile_features(x, edges)
    design = np.column_stack((np.ones(x.shape[0]), features))
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge
    penalty[0, 0] = 0.0
    gram = design.T @ design + penalty

    previews: dict[str, CompactPreview] = {}
    for path in sorted(path_costs):
        target = np.asarray(path_costs[path], dtype=np.float64)
        if target.shape != (x.shape[0],):
            raise ValueError("each preview target must have one cost per sample")
        if np.any(target < 0) or not np.all(np.isfinite(target)):
            raise ValueError("preview costs must be finite and nonnegative")
        right = design.T @ target
        try:
            parameters = np.linalg.solve(gram, right)
        except np.linalg.LinAlgError:
            parameters = np.linalg.lstsq(gram, right, rcond=None)[0]
        previews[str(path)] = CompactPreview(
            tile_edges=edges,
            weights=parameters[1:],
            bias=float(parameters[0]),
        )
    return previews


class CompactPreviewSelector:
    """Choose the path with the lowest compact tile-level predicted cost."""

    name = "preview"

    def __init__(self, previews: Mapping[str, CompactPreview]) -> None:
        if not previews:
            raise ValueError("at least one compact preview is required")
        self.previews = dict(previews)
        widths = {preview.width for preview in self.previews.values()}
        if len(widths) != 1:
            raise ValueError("compact previews have inconsistent widths")

    def choose(
        self,
        activation: np.ndarray,
        paths: BasisTree | TreeTrainingResult | Mapping[str, object] | None = None,
    ) -> PathChoice:
        x = np.asarray(activation, dtype=np.float64)
        width = next(iter(self.previews.values())).width
        if x.shape != (width,) or not np.all(np.isfinite(x)):
            raise ValueError("activation has incompatible shape or values")
        names = set(self.previews)
        if paths is not None:
            names &= set(cumulative_path_bases(paths))
        if not names:
            raise ValueError("no compact preview matches a candidate path")
        costs = {
            path: self.previews[path].predict(x) for path in sorted(names)
        }
        chosen = min(costs, key=lambda path: (costs[path], path))
        return PathChoice(self.name, chosen, costs[chosen])

    def select_path(
        self,
        activation: np.ndarray,
        paths: BasisTree | TreeTrainingResult | Mapping[str, object] | None = None,
        **kwargs: object,
    ) -> str:
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"unexpected selector arguments: {unknown}")
        return self.choose(activation, paths).path


# Terminology used by the tree specification.
PreviewSelector = CompactPreviewSelector


def _choice_path(choice: str | PathChoice) -> str:
    return choice.path if isinstance(choice, PathChoice) else str(choice)


@dataclass(frozen=True)
class BranchOccupancy:
    path: str
    occurrences: int
    occupancy_fraction: float
    unique_sequences: int

    def as_dict(self) -> dict[str, object]:
        return {
            "tree_path": self.path,
            "occurrences": self.occurrences,
            "occupancy_fraction": self.occupancy_fraction,
            "unique_sequences": self.unique_sequences,
        }


def branch_occupancy(
    choices: Sequence[str | PathChoice],
    *,
    sequence_ids: Sequence[object] | np.ndarray | None = None,
    all_paths: Iterable[str] | None = None,
    depth: int | None = None,
) -> tuple[BranchOccupancy, ...]:
    """Summarize path occupancy, optionally collapsed to a path depth."""

    selected = [_choice_path(choice) for choice in choices]
    if not selected:
        raise ValueError("at least one path choice is required")
    if depth is not None and depth <= 0:
        raise ValueError("depth must be positive")

    def collapse(path: str) -> str:
        if depth is None:
            return path
        return "/".join(path.split("/")[:depth])

    selected = [collapse(path) for path in selected]
    if sequence_ids is None:
        sequences = None
    else:
        sequences = np.asarray(sequence_ids, dtype=object)
        if sequences.shape != (len(selected),):
            raise ValueError("sequence_ids must match the number of choices")

    names = set(selected)
    if all_paths is not None:
        names.update(collapse(str(path)) for path in all_paths)
    result = []
    for path in sorted(names):
        indices = [index for index, value in enumerate(selected) if value == path]
        unique_sequences = (
            0
            if sequences is None
            else len({_sequence_key(sequences[index]) for index in indices})
        )
        result.append(
            BranchOccupancy(
                path=path,
                occurrences=len(indices),
                occupancy_fraction=len(indices) / len(selected),
                unique_sequences=unique_sequences,
            )
        )
    return tuple(result)


def branch_occupancy_rows(
    choices: Sequence[str | PathChoice],
    **kwargs: object,
) -> list[dict[str, object]]:
    return [entry.as_dict() for entry in branch_occupancy(choices, **kwargs)]


compute_branch_occupancy = branch_occupancy


def _path_metric_matrix(
    values: Mapping[str, Sequence[float] | np.ndarray],
    *,
    decisions: int,
    label: str,
) -> tuple[tuple[str, ...], np.ndarray]:
    if not values:
        raise ValueError(f"{label} may not be empty")
    names = tuple(sorted(str(name) for name in values))
    columns = []
    for name in names:
        column = np.asarray(values[name], dtype=np.float64)
        if column.shape != (decisions,):
            raise ValueError(f"{label} path {name} has incompatible shape")
        if not np.all(np.isfinite(column)):
            raise ValueError(f"{label} must be finite")
        columns.append(column)
    return names, np.column_stack(columns)


@dataclass(frozen=True)
class SelectorRegret:
    selector: str
    decisions: int
    exact_path_match_fraction: float
    top2_path_coverage: float
    oracle_bytes: float
    selected_bytes: float
    byte_regret_fraction: float
    p50_regret_bytes: float
    p90_regret_bytes: float
    extra_fallback_rows: float

    def as_dict(self) -> dict[str, object]:
        return {
            "selector": self.selector,
            "decisions": self.decisions,
            "exact_path_match_fraction": self.exact_path_match_fraction,
            "top2_path_coverage": self.top2_path_coverage,
            "oracle_bytes": self.oracle_bytes,
            "selected_bytes": self.selected_bytes,
            "byte_regret_fraction": self.byte_regret_fraction,
            "p50_regret_bytes": self.p50_regret_bytes,
            "p90_regret_bytes": self.p90_regret_bytes,
            "extra_fallback_rows": self.extra_fallback_rows,
        }


def selector_regret(
    selected_paths: Sequence[str | PathChoice],
    path_costs: Mapping[str, Sequence[float] | np.ndarray],
    *,
    oracle_paths: Sequence[str | PathChoice] | None = None,
    fallback_rows: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    selector: str = "selected",
) -> SelectorRegret:
    """Compare selected byte costs and fallback rows with the oracle path."""

    selected = tuple(_choice_path(choice) for choice in selected_paths)
    if not selected:
        raise ValueError("at least one selector decision is required")
    names, costs = _path_metric_matrix(
        path_costs, decisions=len(selected), label="path_costs"
    )
    name_to_column = {name: index for index, name in enumerate(names)}
    try:
        selected_columns = np.asarray(
            [name_to_column[path] for path in selected], dtype=np.intp
        )
    except KeyError as exc:
        raise ValueError(f"selected path is missing from path_costs: {exc}") from exc

    oracle_columns = np.argmin(costs, axis=1)
    derived_oracle = tuple(names[index] for index in oracle_columns)
    if oracle_paths is None:
        oracle = derived_oracle
    else:
        oracle = tuple(_choice_path(choice) for choice in oracle_paths)
        if len(oracle) != len(selected):
            raise ValueError("oracle_paths must match selected_paths")
        try:
            supplied_columns = np.asarray(
                [name_to_column[path] for path in oracle], dtype=np.intp
            )
        except KeyError as exc:
            raise ValueError(
                f"oracle path is missing from path_costs: {exc}"
            ) from exc
        supplied_costs = costs[np.arange(len(selected)), supplied_columns]
        minimum_costs = costs[np.arange(len(selected)), oracle_columns]
        if np.any(supplied_costs > minimum_costs + 1e-9):
            raise ValueError("oracle_paths contains a non-minimal path")
        oracle_columns = supplied_columns

    rows = np.arange(len(selected))
    selected_costs = costs[rows, selected_columns]
    oracle_costs = costs[rows, oracle_columns]
    regrets = selected_costs - oracle_costs
    if np.any(regrets < -1e-9):  # pragma: no cover - defensive
        raise AssertionError("selector regret became negative")
    regrets = np.maximum(regrets, 0.0)
    oracle_total = float(np.sum(oracle_costs))
    selected_total = float(np.sum(selected_costs))
    if oracle_total == 0.0:
        regret_fraction = 0.0 if selected_total == 0.0 else float("inf")
    else:
        regret_fraction = (selected_total - oracle_total) / oracle_total

    order = np.argsort(costs, axis=1, kind="stable")
    top = order[:, : min(2, costs.shape[1])]
    top2 = float(
        np.mean(np.any(top == selected_columns[:, np.newaxis], axis=1))
    )

    extra_rows = 0.0
    if fallback_rows is not None:
        row_names, row_matrix = _path_metric_matrix(
            fallback_rows,
            decisions=len(selected),
            label="fallback_rows",
        )
        if row_names != names:
            raise ValueError("fallback_rows paths differ from path_costs")
        differences = (
            row_matrix[rows, selected_columns]
            - row_matrix[rows, oracle_columns]
        )
        extra_rows = float(np.sum(differences))

    return SelectorRegret(
        selector=selector,
        decisions=len(selected),
        exact_path_match_fraction=float(
            np.mean(np.asarray(selected, dtype=object) == np.asarray(oracle, dtype=object))
        ),
        top2_path_coverage=top2,
        oracle_bytes=oracle_total,
        selected_bytes=selected_total,
        byte_regret_fraction=float(regret_fraction),
        p50_regret_bytes=float(np.percentile(regrets, 50)),
        p90_regret_bytes=float(np.percentile(regrets, 90)),
        extra_fallback_rows=extra_rows,
    )


compute_selector_regret = selector_regret


__all__ = [
    "BRANCH_COUNT",
    "BRANCH_RANK",
    "BranchOccupancy",
    "CompactPreview",
    "CompactPreviewSelector",
    "FlatCodebook",
    "LEAF_RANK",
    "LEAVES_PER_BRANCH",
    "OracleSelector",
    "PathChoice",
    "PathSelector",
    "PreviewSelector",
    "ProjectionOnlySelector",
    "ROOT_RANK",
    "SelectorRegret",
    "SequenceSplit",
    "TreeTrainingResult",
    "branch_occupancy",
    "branch_occupancy_rows",
    "compute_branch_occupancy",
    "compute_selector_regret",
    "cumulative_path_bases",
    "deterministic_sequence_split",
    "fit_flat_codebook",
    "fit_initial_tree",
    "selector_regret",
    "sequence_level_split",
    "split_by_sequence",
    "train_activation_pca",
    "train_compact_previews",
    "train_fixed_basis",
    "train_fixed_bases",
    "train_flat_codebook",
    "train_initial_448_tree",
    "train_initial_tree",
    "train_joint_greedy",
    "train_residual_svd",
]

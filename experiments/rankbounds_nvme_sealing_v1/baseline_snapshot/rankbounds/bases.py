"""Deterministic fixed-basis baselines and path-orthogonal tree structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .bounds import assert_orthonormal, orthonormalize


def activation_pca(activations: np.ndarray, rank: int) -> np.ndarray:
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("activations must have shape [samples, width]")
    if not 0 <= rank <= min(x.shape):
        raise ValueError("invalid PCA rank")
    if rank == 0:
        return np.empty((x.shape[1], 0), dtype=np.float64)
    _, _, vh = np.linalg.svd(x, full_matrices=False)
    return orthonormalize(vh[:rank].T)


def residual_svd(residuals: np.ndarray, rank: int) -> np.ndarray:
    """Right singular directions of one or many residual matrices."""

    r = np.asarray(residuals, dtype=np.float64)
    if r.ndim < 2:
        raise ValueError("residuals must contain matrix rows")
    width = r.shape[-1]
    stacked = r.reshape(-1, width)
    if not 0 <= rank <= min(stacked.shape):
        raise ValueError("invalid residual-SVD rank")
    if rank == 0:
        return np.empty((width, 0), dtype=np.float64)
    _, _, vh = np.linalg.svd(stacked, full_matrices=False)
    return orthonormalize(vh[:rank].T)


def joint_greedy_basis(
    activations: np.ndarray,
    residuals: np.ndarray,
    rank: int,
    *,
    candidate_multiplier: int = 2,
) -> np.ndarray:
    """Greedily mix activation and residual singular-vector candidates.

    The deterministic proxy chooses the direction maximizing captured
    activation energy times captured residual-row energy after projection away
    from previously selected directions.
    """

    x = np.asarray(activations, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64).reshape(-1, x.shape[1])
    if rank == 0:
        return np.empty((x.shape[1], 0), dtype=np.float64)
    candidate_rank = min(
        max(rank * candidate_multiplier, rank), x.shape[1], x.shape[0], r.shape[0]
    )
    candidates = np.concatenate(
        (
            activation_pca(x, candidate_rank),
            residual_svd(r, candidate_rank),
        ),
        axis=1,
    )
    selected = np.empty((x.shape[1], 0), dtype=np.float64)
    for _ in range(rank):
        best_score = -np.inf
        best: np.ndarray | None = None
        for column in range(candidates.shape[1]):
            direction = candidates[:, column : column + 1]
            direction = orthonormalize(direction, against=selected)
            if direction.shape[1] == 0:
                continue
            activation_energy = float(np.sum((x @ direction) ** 2))
            residual_energy = float(np.sum((r @ direction) ** 2))
            score = activation_energy * residual_energy
            if score > best_score:
                best_score = score
                best = direction
        if best is None:
            raise ValueError("candidate pool does not span requested joint rank")
        selected = np.concatenate((selected, best), axis=1)
    assert_orthonormal(selected)
    return selected


@dataclass
class BasisNode:
    name: str
    band: np.ndarray
    children: list["BasisNode"] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.band = np.asarray(self.band, dtype=np.float64)
        if self.band.ndim != 2:
            raise ValueError("basis-node band must be two-dimensional")


@dataclass
class BasisTree:
    root: BasisNode

    def paths(self) -> dict[str, list[np.ndarray]]:
        result: dict[str, list[np.ndarray]] = {}

        def visit(node: BasisNode, prefix: list[np.ndarray], names: list[str]) -> None:
            bands = [*prefix, node.band]
            path_name = "/".join([*names, node.name])
            result[path_name] = bands
            for child in node.children:
                visit(child, bands, [*names, node.name])

        visit(self.root, [], [])
        return result

    def validate(self, tolerance: float = 1e-10) -> None:
        for path_name, bands in self.paths().items():
            basis = np.concatenate(bands, axis=1)
            try:
                assert_orthonormal(basis, tolerance=tolerance)
            except ValueError as exc:
                raise ValueError(f"invalid basis path {path_name}: {exc}") from exc


def build_initial_tree(
    root_band: np.ndarray,
    branch_bands: Iterable[np.ndarray],
    leaf_bands: Iterable[Iterable[np.ndarray]],
) -> BasisTree:
    branches = list(branch_bands)
    leaves = [list(group) for group in leaf_bands]
    if len(branches) != 4 or len(leaves) != 4 or any(len(group) != 2 for group in leaves):
        raise ValueError("initial topology requires four branches and two leaves each")
    root = BasisNode("root", np.asarray(root_band, dtype=np.float64))
    for branch_index, (branch_band, leaf_group) in enumerate(zip(branches, leaves)):
        branch = BasisNode(f"branch{branch_index}", np.asarray(branch_band))
        for leaf_index, leaf_band in enumerate(leaf_group):
            branch.children.append(
                BasisNode(f"leaf{leaf_index}", np.asarray(leaf_band))
            )
        root.children.append(branch)
    tree = BasisTree(root)
    tree.validate()
    return tree


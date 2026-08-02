"""A conservative low-dimensional cone tree.

Partitioning uses a deterministic spherical two-seed rule.  Pruning uses a
stronger arithmetic contract than the partition heuristic: every node chooses
one signed coordinate axis as an exactly unit centre direction and stores
outward extrema of the parallel coordinate plus an outward L2 radius for the
orthogonal remainder.  Thus, for every member ``x`` and query ``y``,

    x.y <= max_parallel(x) * y_parallel
           + max_perpendicular_norm * ||y_perpendicular||.

The reported angular radius and norm range are diagnostic metadata; soundness
does not depend on transcendental angle calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np


def _norm_upper_rows(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("norm input must be a matrix")
    result = np.zeros(values.shape[0], dtype=np.float64)
    for row_index, row in enumerate(values):
        absolute = np.abs(row)
        scale = np.max(absolute)
        if scale == 0.0:
            continue
        square_sum = np.float64(0.0)
        for coordinate in absolute:
            if coordinate == 0.0:
                square = np.float64(0.0)
            else:
                ratio = np.nextafter(
                    np.float64(coordinate / scale), np.float64(np.inf)
                )
                square = np.nextafter(
                    np.float64(ratio * ratio), np.float64(np.inf)
                )
            square_sum = np.nextafter(
                np.float64(square_sum + square), np.float64(np.inf)
            )
        root = np.nextafter(
            np.float64(np.sqrt(square_sum)), np.float64(np.inf)
        )
        result[row_index] = np.nextafter(
            np.float64(scale * root), np.float64(np.inf)
        )
    return result


def _norm_upper(vector: np.ndarray) -> float:
    return float(_norm_upper_rows(np.asarray(vector)[None, :])[0])


def _dot_upper(left: np.ndarray, right: np.ndarray) -> float:
    left_value = np.asarray(left, dtype=np.float64)
    right_value = np.asarray(right, dtype=np.float64)
    products = left_value * right_value
    products = np.where(
        (left_value == 0.0) | (right_value == 0.0),
        0.0,
        np.nextafter(products, np.inf),
    )
    total = np.float64(0.0)
    for product in products:
        if np.isnan(product):
            return float(np.inf)
        total = np.nextafter(total + product, np.inf)
    return float(total)


def _up_add(left: float, right: float) -> float:
    nominal = np.float64(left) + np.float64(right)
    if np.isnan(nominal):
        return float(np.inf)
    return float(np.nextafter(nominal, np.float64(np.inf)))


@dataclass(frozen=True)
class ConeNode:
    node_id: int
    depth: int
    row_indices: tuple[int, ...]
    token_ids: tuple[int, ...]
    center_direction: np.ndarray
    angular_radius: float
    minimum_row_norm: float
    maximum_row_norm: float
    axis: int
    axis_sign: int
    alpha_minimum: float
    alpha_maximum: float
    perpendicular_norm_upper: float
    residual_upper: float
    children: tuple["ConeNode", ...] = ()

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def token_count(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class ConeTree:
    features: np.ndarray
    residual_upper: np.ndarray
    token_ids: np.ndarray
    root: ConeNode
    leaf_size: int
    split_method: str = "deterministic_spherical_two_seed"
    bound_method: str = "signed_axis_cone_plus_perpendicular_l2"

    def iter_nodes(self) -> Iterator[ConeNode]:
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))


@dataclass(frozen=True)
class ConeSearchResult:
    candidate_id: int
    candidate_lower: float
    certified: bool
    complete_vocabulary_covered: bool
    surviving_competitors: tuple[int, ...]
    nodes_visited: int
    nodes_pruned: int
    rows_scored: int
    rows_pruned: int
    search_method: str = "signed_axis_cone_tree"


def _angular_radius(rows: np.ndarray, direction: np.ndarray) -> float:
    norms = np.linalg.norm(rows, axis=1)
    nonzero = norms > 0.0
    if not np.any(nonzero):
        return 0.0
    cosine = (rows[nonzero] @ direction) / norms[nonzero]
    angles = np.arccos(np.clip(cosine, -1.0, 1.0))
    return float(np.nextafter(np.max(angles), np.inf))


def _node_metadata(
    features: np.ndarray,
    extras: np.ndarray,
    token_ids: np.ndarray,
    indices: np.ndarray,
    *,
    node_id: int,
    depth: int,
    children: tuple[ConeNode, ...],
) -> ConeNode:
    rows = features[indices]
    maximum_coordinate = np.max(np.abs(rows), axis=0)
    axis = int(np.argmax(maximum_coordinate))
    signed_sum = float(np.sum(rows[:, axis], dtype=np.float64))
    sign = 1 if signed_sum >= 0.0 else -1
    direction = np.zeros(features.shape[1], dtype=np.float64)
    direction[axis] = float(sign)
    direction.flags.writeable = False
    alpha = sign * rows[:, axis]
    perpendicular = np.array(rows, copy=True)
    perpendicular[:, axis] = 0.0
    row_norms = _norm_upper_rows(rows)
    perpendicular_norms = _norm_upper_rows(perpendicular)
    return ConeNode(
        node_id=int(node_id),
        depth=int(depth),
        row_indices=tuple(map(int, indices)),
        token_ids=tuple(map(int, token_ids[indices])),
        center_direction=direction,
        angular_radius=_angular_radius(rows, direction),
        minimum_row_norm=float(
            max(
                0.0,
                np.nextafter(
                    np.min(np.linalg.norm(rows, axis=1)), -np.inf
                ),
            )
        ),
        maximum_row_norm=float(np.max(row_norms)),
        axis=axis,
        axis_sign=sign,
        alpha_minimum=float(np.nextafter(np.min(alpha), -np.inf)),
        alpha_maximum=float(np.nextafter(np.max(alpha), np.inf)),
        perpendicular_norm_upper=float(np.max(perpendicular_norms)),
        residual_upper=float(np.nextafter(np.max(extras[indices]), np.inf)),
        children=children,
    )


def _spherical_partition(
    features: np.ndarray, token_ids: np.ndarray, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    rows = features[indices]
    norms = np.linalg.norm(rows, axis=1)
    normalized = np.zeros_like(rows)
    nonzero = norms > 0.0
    normalized[nonzero] = rows[nonzero] / norms[nonzero, None]
    seed0 = 0
    similarities = normalized @ normalized[seed0]
    seed1 = int(np.argmin(similarities))
    left_similarity = normalized @ normalized[seed0]
    right_similarity = normalized @ normalized[seed1]
    choose_left = left_similarity >= right_similarity
    left = indices[choose_left]
    right = indices[~choose_left]
    if left.size == 0 or right.size == 0:
        # Partition quality affects efficiency only.  Token-ID order is the
        # deterministic and complete fallback.
        ordered = indices[np.argsort(token_ids[indices], kind="stable")]
        midpoint = ordered.size // 2
        left, right = ordered[:midpoint], ordered[midpoint:]
    if left.size == 0 or right.size == 0:
        raise AssertionError("cone partition produced an empty child")
    return left, right


def build_cone_tree(
    features: np.ndarray,
    *,
    residual_upper: np.ndarray | Iterable[float] | None = None,
    token_ids: np.ndarray | Iterable[int] | None = None,
    leaf_size: int = 64,
) -> ConeTree:
    matrix = np.asarray(features, dtype=np.float64)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] == 0
        or not np.all(np.isfinite(matrix))
    ):
        raise ValueError("features must be a nonempty finite matrix")
    ids = (
        np.arange(matrix.shape[0], dtype=np.int64)
        if token_ids is None
        else np.asarray(token_ids, dtype=np.int64)
    )
    if ids.shape != (matrix.shape[0],) or np.any(ids[1:] <= ids[:-1]):
        raise ValueError("token IDs must be strictly ascending")
    extras = (
        np.zeros(matrix.shape[0], dtype=np.float64)
        if residual_upper is None
        else np.asarray(residual_upper, dtype=np.float64)
    )
    if (
        extras.shape != (matrix.shape[0],)
        or np.any(extras < 0.0)
        or not np.all(np.isfinite(extras))
    ):
        raise ValueError("residual_upper must be finite and nonnegative")
    if int(leaf_size) <= 0:
        raise ValueError("leaf_size must be positive")
    frozen = np.array(matrix, copy=True, order="C")
    frozen_extra = np.array(extras, copy=True, order="C")
    frozen_ids = np.array(ids, copy=True, order="C")
    frozen.flags.writeable = False
    frozen_extra.flags.writeable = False
    frozen_ids.flags.writeable = False
    next_id = 0

    def build(indices: np.ndarray, depth: int) -> ConeNode:
        nonlocal next_id
        node_id = next_id
        next_id += 1
        children: tuple[ConeNode, ...] = ()
        if indices.size > int(leaf_size):
            left, right = _spherical_partition(frozen, frozen_ids, indices)
            children = (build(left, depth + 1), build(right, depth + 1))
        return _node_metadata(
            frozen,
            frozen_extra,
            frozen_ids,
            indices,
            node_id=node_id,
            depth=depth,
            children=children,
        )

    root = build(np.arange(matrix.shape[0], dtype=np.int64), 0)
    tree = ConeTree(
        frozen, frozen_extra, frozen_ids, root, int(leaf_size)
    )
    validate_cone_tree(tree)
    return tree


def cone_node_upper(node: ConeNode, query: np.ndarray) -> float:
    value = np.asarray(query, dtype=np.float64)
    if (
        value.shape != node.center_direction.shape
        or not np.all(np.isfinite(value))
    ):
        raise ValueError("query dimension or finiteness differs")
    parallel = float(node.axis_sign) * float(value[node.axis])
    alpha = (
        node.alpha_maximum if parallel >= 0.0 else node.alpha_minimum
    )
    parallel_upper = float(np.nextafter(alpha * parallel, np.inf))
    perpendicular = np.array(value, copy=True)
    perpendicular[node.axis] = 0.0
    tail = float(
        np.nextafter(
            node.perpendicular_norm_upper * _norm_upper(perpendicular),
            np.inf,
        )
    )
    return _up_add(_up_add(parallel_upper, tail), node.residual_upper)


def assert_cone_node_bound(
    tree: ConeTree, node: ConeNode, query: np.ndarray
) -> None:
    upper = cone_node_upper(node, query)
    for row in node.row_indices:
        exact_upper = _dot_upper(tree.features[row], query)
        exact_upper = float(
            np.nextafter(exact_upper + tree.residual_upper[row], np.inf)
        )
        if exact_upper > upper:
            raise AssertionError(
                f"cone node {node.node_id} misses token "
                f"{tree.token_ids[row]}"
            )


def validate_cone_tree(tree: ConeTree) -> None:
    expected = set(map(int, tree.token_ids))
    if set(tree.root.token_ids) != expected:
        raise ValueError("cone root does not cover the vocabulary")
    seen_nodes: set[int] = set()

    def visit(node: ConeNode, depth: int) -> set[int]:
        if node.node_id in seen_nodes or node.depth != depth:
            raise ValueError("cone node ID/depth is invalid")
        seen_nodes.add(node.node_id)
        current = set(node.token_ids)
        if not current:
            raise ValueError("cone node is empty")
        if node.children:
            child_sets = [visit(child, depth + 1) for child in node.children]
            if child_sets[0] & child_sets[1]:
                raise ValueError("cone children overlap")
            if child_sets[0] | child_sets[1] != current:
                raise ValueError("cone children do not cover their parent")
        elif len(current) > tree.leaf_size:
            raise ValueError("oversized cone leaf")
        return current

    visit(tree.root, 0)


def search_cone_tree(
    tree: ConeTree,
    query: np.ndarray,
    *,
    candidate_id: int,
    candidate_lower: float,
) -> ConeSearchResult:
    value = np.asarray(query, dtype=np.float64)
    if (
        value.shape != (tree.features.shape[1],)
        or not np.all(np.isfinite(value))
    ):
        raise ValueError("query has invalid geometry")
    if np.count_nonzero(tree.token_ids == int(candidate_id)) != 1:
        raise ValueError("candidate_id must identify exactly one row")
    threshold = float(candidate_lower)
    if not np.isfinite(threshold):
        raise ValueError("candidate_lower must be finite")

    survivors: list[int] = []
    visited = 0
    pruned = 0
    rows_scored = 0
    rows_pruned = 0
    stack = [tree.root]
    while stack:
        node = stack.pop()
        visited += 1
        upper = cone_node_upper(node, value)
        if upper < threshold:
            pruned += 1
            rows_pruned += node.token_count
            continue
        if node.children:
            stack.extend(reversed(node.children))
            continue
        for row in node.row_indices:
            rows_scored += 1
            token_id = int(tree.token_ids[row])
            score = _dot_upper(tree.features[row], value)
            score = float(
                np.nextafter(score + tree.residual_upper[row], np.inf)
            )
            if token_id != int(candidate_id) and score >= threshold:
                survivors.append(token_id)
    survivor_tuple = tuple(sorted(survivors))
    return ConeSearchResult(
        candidate_id=int(candidate_id),
        candidate_lower=threshold,
        certified=not survivor_tuple,
        complete_vocabulary_covered=True,
        surviving_competitors=survivor_tuple,
        nodes_visited=visited,
        nodes_pruned=pruned,
        rows_scored=rows_scored,
        rows_pruned=rows_pruned,
    )


__all__ = [
    "ConeNode",
    "ConeSearchResult",
    "ConeTree",
    "assert_cone_node_bound",
    "build_cone_tree",
    "cone_node_upper",
    "search_cone_tree",
    "validate_cone_tree",
]

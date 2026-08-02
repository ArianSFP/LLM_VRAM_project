"""Proof-safe synthetic vocabulary branch-and-bound foundations.

The rows in this module are generic route-specific features ``F_j`` and the
runtime vector is a generic query ``q``.  A node stores an exact binary64
centre row and outward block-L2 radii enclosing every member row.  The bound

    centre @ q + sum_b radius_b * ||q_b||_2

therefore encloses every node member.  Retrieval and tree shape are never
trusted: all metadata is validated against the complete supplied feature
matrix before a certificate can be issued.

This is synthetic arithmetic infrastructure only.  It does not load model or
trace data and makes no empirical certification claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

from dual_reference import (
    IntervalVector,
    block_l2_dot_radius,
    block_l2_radii,
    interval_dot,
    subtract_exact_floats,
)


class VocabularyTreeError(RuntimeError):
    """Base class for fail-closed vocabulary-tree errors."""


class TreeValidationError(VocabularyTreeError):
    """Tree structure or coverage is incomplete or inconsistent."""


class NodeContainmentError(VocabularyTreeError):
    """Stored node metadata does not contain all member feature rows."""


def _require(condition: bool, message: str, error: type[Exception] = VocabularyTreeError) -> None:
    if not condition:
        raise error(message)


def _finite_vector(value: np.ndarray, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite one-dimensional binary64 array")
    return result


def _immutable_vector(value: np.ndarray, *, name: str) -> np.ndarray:
    result = np.array(_finite_vector(value, name=name), copy=True)
    result.flags.writeable = False
    return result


def _upward_add(*terms: float) -> float:
    total = 0.0
    for term in terms:
        value = float(term)
        if not math.isfinite(value):
            raise ValueError("outward addition requires finite terms")
        total = float(np.nextafter(np.float64(total + value), np.float64(np.inf)))
        if not math.isfinite(total):
            raise OverflowError("outward upper bound overflowed")
    return total


def _downward_subtract(center: float, radius: float) -> float:
    if not math.isfinite(center) or not math.isfinite(radius) or radius < 0.0:
        raise ValueError("invalid scalar interval")
    result = float(np.nextafter(np.float64(center - radius), np.float64(-np.inf)))
    if not math.isfinite(result):
        raise OverflowError("outward lower bound overflowed")
    return result


def exact_binary64_dot(left: np.ndarray, right: np.ndarray) -> Fraction:
    """Exact-real dot product of finite binary64 input values."""

    a = _finite_vector(left, name="left")
    b = _finite_vector(right, name="right")
    if a.shape != b.shape:
        raise ValueError("dot-product shapes differ")
    total = Fraction(0, 1)
    for left_value, right_value in zip(a, b, strict=True):
        total += Fraction.from_float(float(left_value)) * Fraction.from_float(
            float(right_value)
        )
    return total


def exact_argmax(
    features: np.ndarray,
    query: np.ndarray,
    token_ids: Sequence[int] | None = None,
) -> int:
    """Exact binary-rational argmax with the lowest-token-ID tie rule."""

    matrix = np.asarray(features, dtype=np.float64)
    q = _finite_vector(query, name="query")
    if matrix.ndim != 2 or matrix.shape[1] != q.size:
        raise ValueError("feature/query shape mismatch")
    if not np.all(np.isfinite(matrix)) or matrix.shape[0] == 0:
        raise ValueError("features must be a nonempty finite matrix")
    ids = tuple(range(matrix.shape[0])) if token_ids is None else tuple(int(v) for v in token_ids)
    if len(ids) != matrix.shape[0] or len(set(ids)) != len(ids):
        raise ValueError("token IDs must be unique and match the feature rows")
    best_id: int | None = None
    best_score: Fraction | None = None
    for row, token_id in zip(matrix, ids, strict=True):
        score = exact_binary64_dot(row, q)
        if (
            best_score is None
            or score > best_score
            or (score == best_score and token_id < int(best_id))
        ):
            best_score = score
            best_id = token_id
    assert best_id is not None
    return best_id


def _required_block_radii(
    member_rows: np.ndarray,
    center: np.ndarray,
    block_size: int,
) -> np.ndarray:
    """Outward radii required to contain every member about ``center``."""

    rows = np.asarray(member_rows, dtype=np.float64)
    centre = _finite_vector(center, name="node center")
    if rows.ndim != 2 or rows.shape[1] != centre.size or rows.shape[0] == 0:
        raise ValueError("invalid node member matrix")
    if not np.all(np.isfinite(rows)):
        raise ValueError("node member matrix is nonfinite")
    if block_size <= 0 or centre.size % block_size:
        raise ValueError("invalid feature block size")
    required = np.zeros(centre.size // block_size, dtype=np.float64)
    for row in rows:
        delta = subtract_exact_floats(row, centre)
        coordinate_abs = np.maximum(np.abs(delta.lower), np.abs(delta.upper))
        row_radii = block_l2_radii(coordinate_abs, block_size)
        required = np.maximum(required, row_radii)
    required = np.where(
        required == 0.0,
        0.0,
        np.nextafter(required, np.inf),
    )
    return required


@dataclass(frozen=True)
class VocabularyNode:
    node_id: int
    depth: int
    token_ids: tuple[int, ...]
    center: np.ndarray
    block_radii: np.ndarray
    children: tuple["VocabularyNode", ...] = ()

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def token_count(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class VocabularyTree:
    features: np.ndarray
    token_ids: tuple[int, ...]
    root: VocabularyNode
    block_size: int
    leaf_size: int
    branching_factor: int
    representation: str = "synthetic_block_l2_vocabulary_tree_v1"

    def iter_nodes(self) -> Iterator[VocabularyNode]:
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))

    def token_to_row(self) -> Mapping[int, int]:
        return {token_id: index for index, token_id in enumerate(self.token_ids)}

    def validate(self) -> None:
        validate_vocabulary_tree(self)


def _make_node_metadata(
    features: np.ndarray,
    token_ids: tuple[int, ...],
    row_indices: np.ndarray,
    *,
    node_id: int,
    depth: int,
    block_size: int,
    children: tuple[VocabularyNode, ...],
) -> VocabularyNode:
    # Choosing an actual member row as the centre makes its coordinates exact
    # binary64 inputs; no unchecked mean or centroid rounding is introduced.
    center_index = min(
        (int(index) for index in row_indices),
        key=lambda index: token_ids[index],
    )
    center = _immutable_vector(features[center_index], name="node center")
    radii = _required_block_radii(features[row_indices], center, block_size)
    radii = _immutable_vector(radii, name="node block radii")
    ids = tuple(sorted(token_ids[int(index)] for index in row_indices))
    return VocabularyNode(
        node_id=node_id,
        depth=depth,
        token_ids=ids,
        center=center,
        block_radii=radii,
        children=children,
    )


def build_vocabulary_tree(
    features: np.ndarray,
    *,
    token_ids: Sequence[int] | None = None,
    block_size: int = 8,
    leaf_size: int = 8,
    branching_factor: int = 2,
) -> VocabularyTree:
    """Build and immediately validate a deterministic complete tree."""

    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("features must be a nonempty two-dimensional matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("features contain NaN or infinity")
    if block_size <= 0 or matrix.shape[1] % block_size:
        raise ValueError("feature width must be divisible by block_size")
    if leaf_size <= 0:
        raise ValueError("leaf_size must be positive")
    if branching_factor != 2:
        raise ValueError("the proof pilot currently supports binary trees only")
    ids = (
        tuple(range(matrix.shape[0]))
        if token_ids is None
        else tuple(int(value) for value in token_ids)
    )
    if len(ids) != matrix.shape[0] or len(set(ids)) != len(ids):
        raise ValueError("token IDs must be unique and match feature rows")
    frozen_features = np.array(matrix, copy=True)
    frozen_features.flags.writeable = False
    next_node_id = 0

    def build(indices: np.ndarray, depth: int) -> VocabularyNode:
        nonlocal next_node_id
        node_id = next_node_id
        next_node_id += 1
        children: tuple[VocabularyNode, ...] = ()
        if indices.size > leaf_size:
            local = frozen_features[indices]
            # Partitioning affects efficiency only.  Soundness comes entirely
            # from validated node radii, so ordinary deterministic ordering is
            # sufficient here.
            spreads = np.max(local, axis=0) - np.min(local, axis=0)
            split_coordinate = int(np.argmax(spreads))
            order = np.lexsort(
                (
                    np.asarray([ids[int(index)] for index in indices], dtype=np.int64),
                    local[:, split_coordinate],
                )
            )
            ordered = indices[order]
            midpoint = ordered.size // 2
            _require(midpoint > 0 and midpoint < ordered.size, "tree partition produced an empty child")
            children = (
                build(ordered[:midpoint], depth + 1),
                build(ordered[midpoint:], depth + 1),
            )
        return _make_node_metadata(
            frozen_features,
            ids,
            indices,
            node_id=node_id,
            depth=depth,
            block_size=block_size,
            children=children,
        )

    root = build(np.arange(matrix.shape[0], dtype=np.int64), 0)
    tree = VocabularyTree(
        features=frozen_features,
        token_ids=ids,
        root=root,
        block_size=block_size,
        leaf_size=leaf_size,
        branching_factor=branching_factor,
    )
    tree.validate()
    return tree


def validate_vocabulary_tree(tree: VocabularyTree) -> None:
    matrix = np.asarray(tree.features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or not np.all(np.isfinite(matrix)):
        raise TreeValidationError("tree feature matrix is invalid")
    if len(tree.token_ids) != matrix.shape[0] or len(set(tree.token_ids)) != len(tree.token_ids):
        raise TreeValidationError("tree token IDs are incomplete or duplicated")
    if tree.block_size <= 0 or matrix.shape[1] % tree.block_size:
        raise TreeValidationError("tree block partition is invalid")
    row_for_token = tree.token_to_row()
    expected_root = set(tree.token_ids)
    if set(tree.root.token_ids) != expected_root:
        raise TreeValidationError("root does not cover the complete vocabulary")
    seen_node_ids: set[int] = set()

    def validate_node(node: VocabularyNode, expected_depth: int) -> set[int]:
        if node.node_id in seen_node_ids:
            raise TreeValidationError("node ID is duplicated")
        seen_node_ids.add(node.node_id)
        if node.depth != expected_depth:
            raise TreeValidationError("node depth is inconsistent")
        if not node.token_ids or len(set(node.token_ids)) != len(node.token_ids):
            raise TreeValidationError("node token list is empty or duplicated")
        if any(token_id not in row_for_token for token_id in node.token_ids):
            raise TreeValidationError("node references a token outside the vocabulary")
        center = np.asarray(node.center, dtype=np.float64)
        radii = np.asarray(node.block_radii, dtype=np.float64)
        if (
            center.shape != (matrix.shape[1],)
            or radii.shape != (matrix.shape[1] // tree.block_size,)
            or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(radii))
            or np.any(radii < 0.0)
        ):
            raise TreeValidationError("node metadata has invalid shape or values")
        indices = np.asarray([row_for_token[token_id] for token_id in node.token_ids], dtype=np.int64)
        required = _required_block_radii(matrix[indices], center, tree.block_size)
        if np.any(radii < required):
            block = int(np.flatnonzero(radii < required)[0])
            raise NodeContainmentError(
                f"node {node.node_id} block {block} radius is insufficient"
            )
        if node.children:
            if len(node.children) != tree.branching_factor:
                raise TreeValidationError("internal node has the wrong child count")
            child_sets = [validate_node(child, expected_depth + 1) for child in node.children]
            union: set[int] = set()
            for child_set in child_sets:
                if union & child_set:
                    raise TreeValidationError("child token sets overlap")
                union |= child_set
            if union != set(node.token_ids):
                raise TreeValidationError("children do not exactly cover their parent")
        elif len(node.token_ids) > tree.leaf_size:
            raise TreeValidationError("oversized node was marked as a leaf")
        return set(node.token_ids)

    validate_node(tree.root, 0)


def score_interval(feature: np.ndarray, query: np.ndarray) -> tuple[float, float]:
    row = _finite_vector(feature, name="feature")
    q = _finite_vector(query, name="query")
    if row.shape != q.shape:
        raise ValueError("feature/query shape mismatch")
    center, radius = interval_dot(
        IntervalVector(row, np.zeros_like(row), "exact_binary64_feature"),
        q,
    )
    lower = _downward_subtract(center, radius)
    upper = _upward_add(center, radius)
    return lower, upper


def node_upper_bound(
    node: VocabularyNode,
    query: np.ndarray,
    *,
    block_size: int,
) -> float:
    """Outward node upper bound for one finite query."""

    q = _finite_vector(query, name="query")
    center = np.asarray(node.center, dtype=np.float64)
    if center.shape != q.shape or q.size % block_size:
        raise ValueError("node/query block shape mismatch")
    center_value, center_rounding = interval_dot(
        IntervalVector(center, np.zeros_like(center), "vocabulary_node_center"),
        q,
    )
    tail = block_l2_dot_radius(node.block_radii, q, block_size)
    return _upward_add(center_value, center_rounding, tail)


def assert_node_upper_bound_contains(
    node: VocabularyNode,
    *,
    tree: VocabularyTree,
    query: np.ndarray,
) -> None:
    """Independent exact-dyadic audit of one node/query upper bound."""

    tree.validate()
    q = _finite_vector(query, name="query")
    if q.shape != (tree.features.shape[1],):
        raise ValueError("query width differs from tree features")
    upper = node_upper_bound(node, q, block_size=tree.block_size)
    upper_fraction = Fraction.from_float(upper)
    row_for_token = tree.token_to_row()
    for token_id in node.token_ids:
        score = exact_binary64_dot(tree.features[row_for_token[token_id]], q)
        if score > upper_fraction:
            raise NodeContainmentError(
                f"node {node.node_id} upper bound misses token {token_id}"
            )


@dataclass(frozen=True)
class VocabularyCertificationResult:
    candidate_id: int
    certified: bool
    complete_vocabulary_covered: bool
    containment_validated: bool
    tie_rule: str
    visited_nodes: int
    nodes_eliminated: int
    tokens_eliminated_by_bounds: int
    tokens_exactly_evaluated: int
    total_vocabulary_rows: int
    surviving_competitors: tuple[int, ...]
    failure_reason: str | None
    candidate_lower_bound: float
    candidate_score_exact: Fraction


def _candidate_beats_exact(
    candidate_score: Fraction,
    candidate_id: int,
    competitor_score: Fraction,
    competitor_id: int,
) -> bool:
    return candidate_score > competitor_score or (
        candidate_score == competitor_score and candidate_id < competitor_id
    )


def certify_candidate(
    tree: VocabularyTree,
    query: np.ndarray,
    candidate_id: int,
) -> VocabularyCertificationResult:
    """Fail-closed complete-vocabulary branch-and-bound.

    Unresolved leaves are evaluated with exact binary-rational dots.  Thus a
    successful result covers every vocabulary row even when no internal node
    can be eliminated.  A candidate is never certified from top-K membership.
    """

    tree.validate()
    q = _finite_vector(query, name="query")
    if q.shape != (tree.features.shape[1],):
        raise ValueError("query width differs from tree features")
    row_for_token = tree.token_to_row()
    if int(candidate_id) not in row_for_token:
        raise ValueError("candidate token is outside the vocabulary")
    candidate_id = int(candidate_id)
    candidate_row = tree.features[row_for_token[candidate_id]]
    candidate_lower, _ = score_interval(candidate_row, q)
    candidate_exact = exact_binary64_dot(candidate_row, q)

    visited_nodes = 0
    nodes_eliminated = 0
    bounded_tokens = 0
    exact_tokens = 0
    stack = [tree.root]
    while stack:
        node = stack.pop()
        visited_nodes += 1
        contains_candidate = candidate_id in node.token_ids
        if not contains_candidate:
            upper = node_upper_bound(node, q, block_size=tree.block_size)
            if candidate_lower > upper:
                nodes_eliminated += 1
                bounded_tokens += node.token_count
                continue
        if node.children:
            stack.extend(reversed(node.children))
            continue
        for competitor_id in node.token_ids:
            if competitor_id == candidate_id:
                continue
            exact_tokens += 1
            competitor = tree.features[row_for_token[competitor_id]]
            competitor_exact = exact_binary64_dot(competitor, q)
            if not _candidate_beats_exact(
                candidate_exact,
                candidate_id,
                competitor_exact,
                competitor_id,
            ):
                return VocabularyCertificationResult(
                    candidate_id=candidate_id,
                    certified=False,
                    complete_vocabulary_covered=False,
                    containment_validated=True,
                    tie_rule="lowest_token_id",
                    visited_nodes=visited_nodes,
                    nodes_eliminated=nodes_eliminated,
                    tokens_eliminated_by_bounds=bounded_tokens,
                    tokens_exactly_evaluated=exact_tokens,
                    total_vocabulary_rows=len(tree.token_ids),
                    surviving_competitors=(competitor_id,),
                    failure_reason="exact_competitor_beats_candidate",
                    candidate_lower_bound=candidate_lower,
                    candidate_score_exact=candidate_exact,
                )

    covered_competitors = bounded_tokens + exact_tokens
    _require(
        covered_competitors == len(tree.token_ids) - 1,
        "branch-and-bound did not account for every competitor",
        TreeValidationError,
    )
    return VocabularyCertificationResult(
        candidate_id=candidate_id,
        certified=True,
        complete_vocabulary_covered=True,
        containment_validated=True,
        tie_rule="lowest_token_id",
        visited_nodes=visited_nodes,
        nodes_eliminated=nodes_eliminated,
        tokens_eliminated_by_bounds=bounded_tokens,
        tokens_exactly_evaluated=exact_tokens,
        total_vocabulary_rows=len(tree.token_ids),
        surviving_competitors=(),
        failure_reason=None,
        candidate_lower_bound=candidate_lower,
        candidate_score_exact=candidate_exact,
    )


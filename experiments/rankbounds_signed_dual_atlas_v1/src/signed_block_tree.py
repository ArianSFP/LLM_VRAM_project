"""Proof-safe synthetic signed coordinate-block refinement.

The initial state encloses an unevaluated signed row dot with a blockwise
Cauchy radius.  Splitting a block replaces it with child bounds that are
guaranteed not to widen the parent.  Exactification adds the block's exact
binary-rational signed contribution and removes its uncertainty.  Every state
is checked for nestedness and exact-margin containment.

This module is arithmetic infrastructure only.  It does not load model or
trace data and makes no empirical performance claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Iterator, Sequence

import numpy as np

from dual_reference import IntervalVector, block_l2_radii


SUPPORTED_BLOCK_WIDTHS = (64, 32, 16, 8, 4, 2, 1)


class SignedBlockTreeError(RuntimeError):
    """Base class for fail-closed signed-block errors."""


class SignedBlockContainmentError(SignedBlockTreeError):
    """A stored block radius does not contain the possible contribution."""


class RefinementWouldWiden(SignedBlockTreeError):
    """A proposed refinement cannot prove a nested interval."""


class ExactFallbackUnavailable(SignedBlockTreeError):
    """Exactification was requested without an exact contained coefficient row."""


def _finite_vector(value: np.ndarray, *, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 1 or result.size == 0 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a nonempty finite one-dimensional array")
    return result


def _immutable_vector(value: np.ndarray, *, name: str) -> np.ndarray:
    result = np.array(_finite_vector(value, name=name), copy=True)
    result.flags.writeable = False
    return result


def _exact_dot(left: np.ndarray, right: np.ndarray) -> Fraction:
    a = _finite_vector(left, name="left")
    b = _finite_vector(right, name="right")
    if a.shape != b.shape:
        raise ValueError("exact dot shapes differ")
    total = Fraction(0, 1)
    for av, bv in zip(a, b, strict=True):
        total += Fraction.from_float(float(av)) * Fraction.from_float(float(bv))
    return total


def _float_up(value: Fraction) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise OverflowError("fraction endpoint overflowed binary64")
    if Fraction.from_float(result) < value:
        result = float(np.nextafter(np.float64(result), np.float64(np.inf)))
    return result


def _float_down(value: Fraction) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise OverflowError("fraction endpoint overflowed binary64")
    if Fraction.from_float(result) > value:
        result = float(np.nextafter(np.float64(result), np.float64(-np.inf)))
    return result


def _outward_product(left: float, right: float) -> float:
    if (
        not math.isfinite(left)
        or not math.isfinite(right)
        or left < 0.0
        or right < 0.0
    ):
        raise ValueError("outward product requires finite nonnegative inputs")
    if left == 0.0 or right == 0.0:
        return 0.0
    result = float(np.nextafter(np.float64(left * right), np.float64(np.inf)))
    if not math.isfinite(result):
        raise OverflowError("block contribution bound overflowed")
    return result


def _direct_block_bound(
    reference: IntervalVector,
    activation: np.ndarray,
    start: int,
    stop: int,
) -> float:
    coefficient_abs = np.maximum(
        np.abs(reference.lower[start:stop]),
        np.abs(reference.upper[start:stop]),
    )
    coefficient_norm = float(block_l2_radii(coefficient_abs, stop - start)[0])
    activation_norm = float(
        block_l2_radii(np.abs(activation[start:stop]), stop - start)[0]
    )
    return _outward_product(coefficient_norm, activation_norm)


@dataclass(frozen=True)
class SignedBlockNode:
    node_id: int
    depth: int
    start: int
    stop: int
    direct_bound: float
    contribution_bound: float
    exact_contribution: Fraction | None
    children: tuple["SignedBlockNode", ...] = ()

    @property
    def width(self) -> int:
        return self.stop - self.start

    @property
    def is_leaf(self) -> bool:
        return not self.children


@dataclass(frozen=True)
class SignedBlockTree:
    reference: IntervalVector
    activation: np.ndarray
    root: SignedBlockNode
    exact_coefficients: np.ndarray | None
    representation: str = "synthetic_signed_block_cauchy_tree_v1"

    @property
    def width(self) -> int:
        return int(self.activation.size)

    def iter_nodes(self) -> Iterator[SignedBlockNode]:
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))

    def node_map(self) -> dict[int, SignedBlockNode]:
        return {node.node_id: node for node in self.iter_nodes()}

    def validate(self) -> None:
        validate_signed_block_tree(self)

    def exact_margin(self, base_margin: float = 0.0) -> Fraction:
        if self.exact_coefficients is None:
            raise ExactFallbackUnavailable("tree has no exact contained coefficient row")
        if not math.isfinite(float(base_margin)):
            raise ValueError("base margin must be finite")
        return Fraction.from_float(float(base_margin)) + _exact_dot(
            self.exact_coefficients, self.activation
        )


def build_signed_block_tree(
    reference: IntervalVector,
    activation: np.ndarray,
    *,
    exact_coefficients: np.ndarray | None = None,
) -> SignedBlockTree:
    """Build a complete binary coordinate tree and validate every bound."""

    center = _finite_vector(reference.center, name="reference center")
    radius = _finite_vector(reference.radius, name="reference radius")
    if center.shape != radius.shape or np.any(radius < 0.0):
        raise ValueError("reference interval is invalid")
    x = _immutable_vector(activation, name="activation")
    if x.shape != center.shape:
        raise ValueError("reference/activation shapes differ")
    if center.size & (center.size - 1):
        raise ValueError("synthetic binary block tree width must be a power of two")
    exact: np.ndarray | None = None
    if exact_coefficients is not None:
        exact = _immutable_vector(exact_coefficients, name="exact coefficients")
        if exact.shape != center.shape:
            raise ValueError("exact coefficient shape differs")
        if not np.all(reference.contains(exact)):
            raise SignedBlockContainmentError(
                "exact coefficient row is not contained by the reference interval"
            )
    frozen_reference = IntervalVector(
        _immutable_vector(center, name="reference center"),
        _immutable_vector(radius, name="reference radius"),
        reference.method,
    )
    next_node_id = 0

    def build(start: int, stop: int, depth: int) -> SignedBlockNode:
        nonlocal next_node_id
        node_id = next_node_id
        next_node_id += 1
        children: tuple[SignedBlockNode, ...] = ()
        if stop - start > 1:
            midpoint = (start + stop) // 2
            children = (
                build(start, midpoint, depth + 1),
                build(midpoint, stop, depth + 1),
            )
        direct = _direct_block_bound(frozen_reference, x, start, stop)
        # If outward rounding makes the sum of child bounds infinitesimally
        # larger than the direct Cauchy result, retain the child sum as the
        # parent bound.  This is sound and makes every split provably nested.
        child_sum = (
            sum(
                (Fraction.from_float(child.contribution_bound) for child in children),
                Fraction(0, 1),
            )
            if children
            else Fraction(0, 1)
        )
        direct_fraction = Fraction.from_float(direct)
        stored_fraction = max(direct_fraction, child_sum)
        stored = _float_up(stored_fraction)
        exact_contribution = (
            None
            if exact is None
            else _exact_dot(exact[start:stop], x[start:stop])
        )
        return SignedBlockNode(
            node_id=node_id,
            depth=depth,
            start=start,
            stop=stop,
            direct_bound=direct,
            contribution_bound=stored,
            exact_contribution=exact_contribution,
            children=children,
        )

    tree = SignedBlockTree(
        reference=frozen_reference,
        activation=x,
        root=build(0, center.size, 0),
        exact_coefficients=exact,
    )
    tree.validate()
    return tree


def validate_signed_block_tree(tree: SignedBlockTree) -> None:
    reference = tree.reference
    center = np.asarray(reference.center, dtype=np.float64)
    radius = np.asarray(reference.radius, dtype=np.float64)
    x = np.asarray(tree.activation, dtype=np.float64)
    if (
        center.ndim != 1
        or center.size == 0
        or radius.shape != center.shape
        or x.shape != center.shape
        or np.any(radius < 0.0)
        or not np.all(np.isfinite(center))
        or not np.all(np.isfinite(radius))
        or not np.all(np.isfinite(x))
    ):
        raise SignedBlockTreeError("tree arrays are invalid")
    exact = tree.exact_coefficients
    if exact is not None:
        if exact.shape != center.shape or not np.all(reference.contains(exact)):
            raise SignedBlockContainmentError(
                "tree exact coefficients are outside the reference interval"
            )
    seen_ids: set[int] = set()

    def validate_node(node: SignedBlockNode, start: int, stop: int, depth: int) -> None:
        if node.node_id in seen_ids:
            raise SignedBlockTreeError("node ID is duplicated")
        seen_ids.add(node.node_id)
        if (node.start, node.stop, node.depth) != (start, stop, depth):
            raise SignedBlockTreeError("node coordinate range or depth is inconsistent")
        if (
            not math.isfinite(node.direct_bound)
            or not math.isfinite(node.contribution_bound)
            or node.direct_bound < 0.0
            or node.contribution_bound < 0.0
        ):
            raise SignedBlockTreeError("node bound is invalid")
        required = _direct_block_bound(reference, x, start, stop)
        if node.direct_bound < required or node.contribution_bound < required:
            raise SignedBlockContainmentError(
                f"node {node.node_id} direct contribution bound is insufficient"
            )
        if exact is None:
            if node.exact_contribution is not None:
                raise SignedBlockTreeError("node has an unverified exact contribution")
        else:
            expected = _exact_dot(exact[start:stop], x[start:stop])
            if node.exact_contribution != expected:
                raise SignedBlockTreeError("node exact contribution is inconsistent")
            if abs(expected) > Fraction.from_float(node.contribution_bound):
                raise SignedBlockContainmentError(
                    f"node {node.node_id} bound misses its exact contribution"
                )
        if stop - start == 1:
            if node.children:
                raise SignedBlockTreeError("width-one node has children")
        else:
            if len(node.children) != 2:
                raise SignedBlockTreeError("internal node is not binary")
            midpoint = (start + stop) // 2
            validate_node(node.children[0], start, midpoint, depth + 1)
            validate_node(node.children[1], midpoint, stop, depth + 1)
            child_sum = sum(
                (
                    Fraction.from_float(child.contribution_bound)
                    for child in node.children
                ),
                Fraction(0, 1),
            )
            if child_sum > Fraction.from_float(node.contribution_bound):
                raise RefinementWouldWiden(
                    f"splitting node {node.node_id} would widen its bound"
                )

    if (tree.root.start, tree.root.stop) != (0, center.size):
        raise SignedBlockTreeError("root does not cover every coordinate")
    validate_node(tree.root, 0, center.size, 0)


@dataclass(frozen=True)
class RefinementAction:
    kind: str
    node_id: int
    start: int
    stop: int
    previous_radius: Fraction
    new_radius: Fraction
    previous_lower: Fraction
    previous_upper: Fraction
    new_lower: Fraction
    new_upper: Fraction


@dataclass(frozen=True)
class SignedRefinementState:
    tree: SignedBlockTree
    base_margin: Fraction
    evaluated_center: Fraction
    frontier: tuple[int, ...]
    exactified: tuple[int, ...]
    remaining_radius: Fraction
    actions: tuple[RefinementAction, ...] = ()

    @property
    def lower(self) -> Fraction:
        return self.evaluated_center - self.remaining_radius

    @property
    def upper(self) -> Fraction:
        return self.evaluated_center + self.remaining_radius

    @property
    def lower_float(self) -> float:
        return _float_down(self.lower)

    @property
    def upper_float(self) -> float:
        return _float_up(self.upper)

    @property
    def center_float(self) -> float:
        return float(self.evaluated_center)

    @property
    def radius_float_upper(self) -> float:
        return _float_up(self.remaining_radius)

    @property
    def certified_positive(self) -> bool:
        return self.lower > 0

    @property
    def certified_nonpositive(self) -> bool:
        return self.upper <= 0

    @property
    def exact_complete(self) -> bool:
        return not self.frontier

    def contains_exact_margin(self) -> bool:
        exact = self.tree.exact_margin(float(self.base_margin))
        return self.lower <= exact <= self.upper


def _node_ranges_cover(
    nodes: Sequence[SignedBlockNode],
    width: int,
) -> bool:
    covered = np.zeros(width, dtype=np.int8)
    for node in nodes:
        if not (0 <= node.start < node.stop <= width):
            return False
        covered[node.start : node.stop] += 1
    return bool(np.all(covered == 1))


def _make_state(
    tree: SignedBlockTree,
    *,
    base_margin: Fraction,
    evaluated_center: Fraction,
    frontier: Sequence[int],
    exactified: Sequence[int],
    actions: Sequence[RefinementAction],
) -> SignedRefinementState:
    node_map = tree.node_map()
    if any(node_id not in node_map for node_id in (*frontier, *exactified)):
        raise SignedBlockTreeError("state references an unknown node")
    if set(frontier) & set(exactified):
        raise SignedBlockTreeError("a node is both unresolved and exactified")
    nodes = [node_map[node_id] for node_id in (*frontier, *exactified)]
    if not _node_ranges_cover(nodes, tree.width):
        raise SignedBlockTreeError("state blocks do not cover every coordinate exactly once")
    remaining = sum(
        (
            Fraction.from_float(node_map[node_id].contribution_bound)
            for node_id in frontier
        ),
        Fraction(0, 1),
    )
    state = SignedRefinementState(
        tree=tree,
        base_margin=base_margin,
        evaluated_center=evaluated_center,
        frontier=tuple(frontier),
        exactified=tuple(exactified),
        remaining_radius=remaining,
        actions=tuple(actions),
    )
    if tree.exact_coefficients is not None and not state.contains_exact_margin():
        raise SignedBlockContainmentError("refinement state misses the exact margin")
    return state


def initial_refinement_state(
    tree: SignedBlockTree,
    *,
    base_margin: float = 0.0,
) -> SignedRefinementState:
    tree.validate()
    if not math.isfinite(float(base_margin)):
        raise ValueError("base margin must be finite")
    base = Fraction.from_float(float(base_margin))
    return _make_state(
        tree,
        base_margin=base,
        evaluated_center=base,
        frontier=(tree.root.node_id,),
        exactified=(),
        actions=(),
    )


def _assert_nested(
    previous: SignedRefinementState,
    current: SignedRefinementState,
) -> None:
    if (
        current.remaining_radius > previous.remaining_radius
        or current.lower < previous.lower
        or current.upper > previous.upper
    ):
        raise RefinementWouldWiden("refinement widened the certified margin interval")


def split_frontier_node(
    state: SignedRefinementState,
    node_id: int,
) -> SignedRefinementState:
    node_map = state.tree.node_map()
    node_id = int(node_id)
    if node_id not in state.frontier:
        raise SignedBlockTreeError("only an unresolved frontier node can be split")
    node = node_map[node_id]
    if not node.children:
        raise SignedBlockTreeError("width-one node cannot be split")
    child_bound = sum(
        (
            Fraction.from_float(child.contribution_bound)
            for child in node.children
        ),
        Fraction(0, 1),
    )
    if child_bound > Fraction.from_float(node.contribution_bound):
        raise RefinementWouldWiden(
            f"children of node {node_id} do not prove a nonwidening split"
        )
    frontier = list(state.frontier)
    index = frontier.index(node_id)
    frontier[index : index + 1] = [child.node_id for child in node.children]
    candidate = _make_state(
        state.tree,
        base_margin=state.base_margin,
        evaluated_center=state.evaluated_center,
        frontier=frontier,
        exactified=state.exactified,
        actions=state.actions,
    )
    action = RefinementAction(
        kind="split",
        node_id=node_id,
        start=node.start,
        stop=node.stop,
        previous_radius=state.remaining_radius,
        new_radius=candidate.remaining_radius,
        previous_lower=state.lower,
        previous_upper=state.upper,
        new_lower=candidate.lower,
        new_upper=candidate.upper,
    )
    result = SignedRefinementState(
        **{**candidate.__dict__, "actions": (*state.actions, action)}
    )
    _assert_nested(state, result)
    return result


def refine_to_block_width(
    state: SignedRefinementState,
    block_width: int,
) -> SignedRefinementState:
    width = int(block_width)
    if width not in SUPPORTED_BLOCK_WIDTHS:
        raise ValueError(f"block width must be one of {SUPPORTED_BLOCK_WIDTHS}")
    if state.tree.width % width:
        raise ValueError("tree width is not divisible by requested block width")
    result = state
    while True:
        node_map = result.tree.node_map()
        oversized = [
            node_map[node_id]
            for node_id in result.frontier
            if node_map[node_id].width > width
        ]
        if not oversized:
            break
        node = min(oversized, key=lambda item: (item.start, item.node_id))
        result = split_frontier_node(result, node.node_id)
    if any(result.tree.node_map()[node_id].width != width for node_id in result.frontier):
        raise SignedBlockTreeError("refinement did not reach the requested uniform width")
    return result


def exactify_frontier_node(
    state: SignedRefinementState,
    node_id: int,
) -> SignedRefinementState:
    if state.tree.exact_coefficients is None:
        raise ExactFallbackUnavailable("exact coefficient row is unavailable")
    node_map = state.tree.node_map()
    node_id = int(node_id)
    if node_id not in state.frontier:
        raise SignedBlockTreeError("only an unresolved frontier node can be exactified")
    node = node_map[node_id]
    if node.exact_contribution is None:
        raise ExactFallbackUnavailable("node has no exact contribution")
    frontier = list(state.frontier)
    frontier.remove(node_id)
    exactified = (*state.exactified, node_id)
    candidate = _make_state(
        state.tree,
        base_margin=state.base_margin,
        evaluated_center=state.evaluated_center + node.exact_contribution,
        frontier=frontier,
        exactified=exactified,
        actions=state.actions,
    )
    action = RefinementAction(
        kind="exactify",
        node_id=node_id,
        start=node.start,
        stop=node.stop,
        previous_radius=state.remaining_radius,
        new_radius=candidate.remaining_radius,
        previous_lower=state.lower,
        previous_upper=state.upper,
        new_lower=candidate.lower,
        new_upper=candidate.upper,
    )
    result = SignedRefinementState(
        **{**candidate.__dict__, "actions": (*state.actions, action)}
    )
    _assert_nested(state, result)
    return result


def exactify_largest_block(state: SignedRefinementState) -> SignedRefinementState:
    if not state.frontier:
        return state
    node_map = state.tree.node_map()
    node = max(
        (node_map[node_id] for node_id in state.frontier),
        key=lambda item: (
            item.contribution_bound,
            item.width,
            -item.start,
        ),
    )
    return exactify_frontier_node(state, node.node_id)


def exactify_all(state: SignedRefinementState) -> SignedRefinementState:
    result = state
    while result.frontier:
        result = exactify_largest_block(result)
    if result.remaining_radius != 0:
        raise SignedBlockTreeError("exact fallback retained nonzero uncertainty")
    exact = result.tree.exact_margin(float(result.base_margin))
    if result.evaluated_center != exact or result.lower != exact or result.upper != exact:
        raise SignedBlockContainmentError("exact fallback does not equal exact margin")
    return result


def exactify_until_decided(state: SignedRefinementState) -> SignedRefinementState:
    result = state
    while (
        not result.certified_positive
        and not result.certified_nonpositive
        and result.frontier
    ):
        result = exactify_largest_block(result)
    return result


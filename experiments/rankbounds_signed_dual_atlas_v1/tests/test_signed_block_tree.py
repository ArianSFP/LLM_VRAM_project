from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import sys
from pathlib import Path

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from dual_reference import IntervalVector  # noqa: E402
from signed_block_tree import (  # noqa: E402
    ExactFallbackUnavailable,
    SUPPORTED_BLOCK_WIDTHS,
    SignedBlockContainmentError,
    build_signed_block_tree,
    exactify_all,
    exactify_frontier_node,
    exactify_until_decided,
    initial_refinement_state,
    refine_to_block_width,
)


def _synthetic_row() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260730)
    coefficients = rng.integers(-32, 33, size=512).astype(np.float64) / 32.0
    activation = rng.integers(-16, 17, size=512).astype(np.float64) / 16.0
    return coefficients, activation


def _exact_reference(coefficients: np.ndarray) -> IntervalVector:
    return IntervalVector(
        coefficients.copy(),
        np.zeros_like(coefficients),
        "synthetic_exact_binary64_row",
    )


def test_all_required_block_widths_shrink_monotonically() -> None:
    coefficients, activation = _synthetic_row()
    tree = build_signed_block_tree(
        _exact_reference(coefficients),
        activation,
        exact_coefficients=coefficients,
    )
    state = initial_refinement_state(tree, base_margin=0.125)
    exact_margin = tree.exact_margin(0.125)
    assert state.lower <= exact_margin <= state.upper
    previous_radius = state.remaining_radius
    previous_lower = state.lower
    previous_upper = state.upper
    for width in SUPPORTED_BLOCK_WIDTHS:
        state = refine_to_block_width(state, width)
        assert all(tree.node_map()[node_id].width == width for node_id in state.frontier)
        assert state.remaining_radius <= previous_radius
        assert state.lower >= previous_lower
        assert state.upper <= previous_upper
        assert state.lower <= exact_margin <= state.upper
        previous_radius = state.remaining_radius
        previous_lower = state.lower
        previous_upper = state.upper


def test_exactify_one_block_is_nested_and_signed() -> None:
    coefficients, activation = _synthetic_row()
    tree = build_signed_block_tree(
        _exact_reference(coefficients),
        activation,
        exact_coefficients=coefficients,
    )
    state = refine_to_block_width(initial_refinement_state(tree), 16)
    node_id = state.frontier[3]
    node = tree.node_map()[node_id]
    refined = exactify_frontier_node(state, node_id)
    assert refined.remaining_radius < state.remaining_radius
    assert refined.lower >= state.lower
    assert refined.upper <= state.upper
    assert refined.evaluated_center == state.evaluated_center + node.exact_contribution
    assert refined.contains_exact_margin()
    assert refined.actions[-1].kind == "exactify"


def test_exactify_fallback_resolves_margin_low_bit_bound_cannot_clear() -> None:
    coefficients, activation = _synthetic_row()
    exact_dot = sum(
        (
            Fraction.from_float(float(coefficient))
            * Fraction.from_float(float(value))
            for coefficient, value in zip(coefficients, activation, strict=True)
        ),
        Fraction(0, 1),
    )
    # Pick a positive exact margin while leaving the initial symmetric bound
    # unresolved.  The base is binary64 and is included exactly.
    base_margin = float(-exact_dot) + 0.25
    tree = build_signed_block_tree(
        _exact_reference(coefficients),
        activation,
        exact_coefficients=coefficients,
    )
    state = refine_to_block_width(
        initial_refinement_state(tree, base_margin=base_margin),
        8,
    )
    assert not state.certified_positive
    repaired = exactify_until_decided(state)
    if repaired.frontier:
        repaired = exactify_all(repaired)
    assert repaired.exact_complete
    assert repaired.remaining_radius == 0
    assert repaired.lower == repaired.upper == tree.exact_margin(base_margin)
    assert repaired.certified_positive


def test_exactify_all_has_zero_radius_and_exact_value() -> None:
    coefficients, activation = _synthetic_row()
    tree = build_signed_block_tree(
        _exact_reference(coefficients),
        activation,
        exact_coefficients=coefficients,
    )
    state = refine_to_block_width(initial_refinement_state(tree, base_margin=-0.5), 64)
    final = exactify_all(state)
    assert final.exact_complete
    assert final.remaining_radius == 0
    assert final.evaluated_center == tree.exact_margin(-0.5)
    assert final.lower_float <= float(final.evaluated_center) <= final.upper_float


def test_exactify_without_exact_row_fails_closed() -> None:
    coefficients, activation = _synthetic_row()
    tree = build_signed_block_tree(_exact_reference(coefficients), activation)
    state = initial_refinement_state(tree)
    with pytest.raises(ExactFallbackUnavailable):
        exactify_frontier_node(state, tree.root.node_id)


def test_reference_that_misses_exact_row_is_rejected() -> None:
    coefficients, activation = _synthetic_row()
    radius = np.zeros_like(coefficients)
    reference = IntervalVector(
        coefficients.copy(),
        radius,
        "incorrect_exact_reference",
    )
    wrong = coefficients.copy()
    wrong[17] = np.nextafter(wrong[17], np.inf)
    with pytest.raises(SignedBlockContainmentError, match="not contained"):
        build_signed_block_tree(
            reference,
            activation,
            exact_coefficients=wrong,
        )


def test_tampered_insufficient_bound_fails_before_refinement() -> None:
    coefficients, activation = _synthetic_row()
    tree = build_signed_block_tree(
        _exact_reference(coefficients),
        activation,
        exact_coefficients=coefficients,
    )
    bad_root = replace(
        tree.root,
        direct_bound=0.0,
        contribution_bound=0.0,
    )
    bad_tree = replace(tree, root=bad_root)
    with pytest.raises(SignedBlockContainmentError, match="insufficient"):
        bad_tree.validate()
    with pytest.raises(SignedBlockContainmentError):
        initial_refinement_state(bad_tree)


def test_unsupported_block_width_fails_closed() -> None:
    coefficients, activation = _synthetic_row()
    tree = build_signed_block_tree(
        _exact_reference(coefficients),
        activation,
        exact_coefficients=coefficients,
    )
    with pytest.raises(ValueError, match="block width"):
        refine_to_block_width(initial_refinement_state(tree), 3)


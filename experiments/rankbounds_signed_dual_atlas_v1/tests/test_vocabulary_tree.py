from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import sys
from pathlib import Path

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from vocabulary_tree import (  # noqa: E402
    NodeContainmentError,
    assert_node_upper_bound_contains,
    build_vocabulary_tree,
    certify_candidate,
    exact_argmax,
    exact_binary64_dot,
)


def _features() -> np.ndarray:
    rng = np.random.default_rng(20260730)
    # Dyadic scaling keeps the independent Fraction audit compact.
    return rng.integers(-16, 17, size=(31, 16)).astype(np.float64) / 8.0


def test_vocabulary_node_upper_bound_contains_every_member() -> None:
    features = _features()
    tree = build_vocabulary_tree(features, block_size=4, leaf_size=3)
    rng = np.random.default_rng(101)
    for query in rng.integers(-9, 10, size=(5, 16)).astype(np.float64) / 4.0:
        for node in tree.iter_nodes():
            assert_node_upper_bound_contains(node, tree=tree, query=query)


def test_full_vocabulary_elimination_matches_exact_argmax() -> None:
    features = _features()
    token_ids = tuple(1000 + 3 * index for index in range(features.shape[0]))
    query = np.arange(-8, 8, dtype=np.float64) / 8.0
    tree = build_vocabulary_tree(
        features,
        token_ids=token_ids,
        block_size=4,
        leaf_size=2,
    )
    candidate = exact_argmax(features, query, token_ids)
    result = certify_candidate(tree, query, candidate)
    assert result.certified
    assert result.complete_vocabulary_covered
    assert result.containment_validated
    assert result.tie_rule == "lowest_token_id"
    assert (
        result.tokens_eliminated_by_bounds + result.tokens_exactly_evaluated
        == features.shape[0] - 1
    )
    assert result.surviving_competitors == ()


def test_tail_token_beating_shadow_topk_fails_closed() -> None:
    # The approximate/shadow list ranks tokens 10 and 11 first.  Token 99 is
    # outside that top-K but is the exact full-vocabulary winner.
    token_ids = (10, 11, 12, 13, 99)
    features = np.asarray(
        [
            [4.0, 0.0, 0.0, 0.0],
            [3.5, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [5.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    query = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    shadow_top2 = (10, 11)
    assert 99 not in shadow_top2
    tree = build_vocabulary_tree(
        features,
        token_ids=token_ids,
        block_size=2,
        leaf_size=1,
    )
    wrong = certify_candidate(tree, query, shadow_top2[0])
    assert not wrong.certified
    assert not wrong.complete_vocabulary_covered
    assert wrong.failure_reason == "exact_competitor_beats_candidate"
    assert 99 == exact_argmax(features, query, token_ids)

    correct = certify_candidate(tree, query, 99)
    assert correct.certified
    assert correct.complete_vocabulary_covered


def test_lowest_token_id_wins_exact_tie() -> None:
    features = np.asarray(
        [[1.0, 2.0], [1.0, 2.0], [0.0, 0.0]], dtype=np.float64
    )
    token_ids = (7, 3, 9)
    query = np.asarray([2.0, -1.0], dtype=np.float64)
    tree = build_vocabulary_tree(
        features,
        token_ids=token_ids,
        block_size=1,
        leaf_size=1,
    )
    assert exact_argmax(features, query, token_ids) == 3
    assert certify_candidate(tree, query, 3).certified
    losing_tie = certify_candidate(tree, query, 7)
    assert not losing_tie.certified
    assert losing_tie.surviving_competitors == (3,)


def test_insufficient_node_radius_is_rejected_before_search() -> None:
    features = _features()
    tree = build_vocabulary_tree(features, block_size=4, leaf_size=3)
    bad_radii = np.zeros_like(tree.root.block_radii)
    bad_root = replace(tree.root, block_radii=bad_radii)
    bad_tree = replace(tree, root=bad_root)
    with pytest.raises(NodeContainmentError, match="radius is insufficient"):
        bad_tree.validate()
    with pytest.raises(NodeContainmentError):
        certify_candidate(
            bad_tree,
            np.ones(features.shape[1], dtype=np.float64),
            tree.token_ids[0],
        )


def test_exact_score_audit_is_binary_rational() -> None:
    left = np.asarray([0.5, -0.25, 2.0], dtype=np.float64)
    right = np.asarray([0.25, 4.0, -0.5], dtype=np.float64)
    assert exact_binary64_dot(left, right) == Fraction(-15, 8)


def test_nonfinite_query_is_rejected() -> None:
    tree = build_vocabulary_tree(_features(), block_size=4, leaf_size=3)
    query = np.ones(16, dtype=np.float64)
    query[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        certify_candidate(tree, query, tree.token_ids[0])


from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, localcontext
from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from cone_tree import (  # noqa: E402
    assert_cone_node_bound,
    build_cone_tree,
    search_cone_tree,
)
from maxscore_wand import (  # noqa: E402
    block_max_wand_search,
    build_block_max_index,
    maxscore_search,
    wand_search,
)
from polyhedral_atlas import (  # noqa: E402
    PolyhedralAtlas,
    build_polyhedral_cell,
    membership_upper,
)
from threshold_search import (  # noqa: E402
    AdditiveScoreModel,
    threshold_search,
)
from upper_hull import (  # noqa: E402
    build_upper_hull_proposal,
    query_upper_hull_proposal,
)
from vocabulary_scan import (  # noqa: E402
    _down_margin,
    _up_margin,
    complete_vocabulary_scan,
    lowest_id_argmax,
)


MODEL_SHA = "a" * 64
DATABASE_SHA = "b" * 64


def _controlled_model() -> AdditiveScoreModel:
    # The second coefficient is negative.  Token 2 is a strict survivor and
    # token 4 is an exact equality, which must also survive.
    values = np.asarray(
        [
            [10.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, -3.0, 0.5],
            [6.0, 0.0, 3.0],
            [1.0, -4.0, 1.0],
            [9.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [2.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    return AdditiveScoreModel.create(
        values,
        np.asarray([1.0, -2.0, 1.0]),
        term_names=("base", "negative_factor", "residual_upper"),
    )


def _scan_for_model(
    model: AdditiveScoreModel, *, candidate_id: int, threshold: float
):
    return complete_vocabulary_scan(
        model.row_scores(),
        np.zeros(model.rows, dtype=np.float64),
        candidate_id=candidate_id,
        candidate_center=threshold,
        chunk_rows=3,
    )


def _box_cell(
    *,
    cell_id: str,
    candidate_id: int,
    center: np.ndarray,
    covered: tuple[int, ...],
    vocabulary_size: int = 4,
    global_tail_proved: bool = False,
    strict_margin_proved: bool = True,
):
    facets = np.asarray(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    )
    return build_polyhedral_cell(
        cell_id=cell_id,
        candidate_id=candidate_id,
        factorisation_id="joint-r4",
        center=np.asarray(center, dtype=np.float64),
        facets=facets,
        offsets=np.ones(4, dtype=np.float64),
        covered_competitors=covered,
        vocabulary_size=vocabulary_size,
        global_tail_proved=global_tail_proved,
        strict_margin_proved=strict_margin_proved,
        model_sha256=MODEL_SHA,
        database_sha256=DATABASE_SHA,
    )


def test_complete_scan_covers_every_row_and_preserves_strict_ties():
    token_ids = np.asarray([2, 5, 9, 12], dtype=np.int64)
    centers = np.asarray([3.0, 5.0, 5.0, 0.0])
    radii = np.asarray([0.0, 123.0, 0.0, 6.0])
    result = complete_vocabulary_scan(
        centers,
        radii,
        candidate_id=5,
        token_ids=token_ids,
        chunk_rows=2,
    )
    repeated = complete_vocabulary_scan(
        centers,
        radii,
        candidate_id=5,
        token_ids=token_ids,
        chunk_rows=2,
    )

    assert not result.certified
    assert result.complete_vocabulary_covered
    assert result.rows_covered == 4
    assert result.competitor_rows_covered == 3
    assert result.surviving_competitors == (9, 12)
    assert result.chunks == 2
    assert sum(chunk.rows_covered for chunk in result.chunk_checksums) == 4
    assert all(len(chunk.sha256) == 64 for chunk in result.chunk_checksums)
    assert result.chunk_checksums == repeated.chunk_checksums


def test_scan_outward_margin_contains_high_precision_arithmetic():
    candidate = float.fromhex("0x1.0000000000001p+0")
    competitor = np.asarray([float.fromhex("0x1.0000000000000p+0")])
    radius = np.asarray([float.fromhex("0x1.0000000000000p-54")])
    lower = float(_down_margin(candidate, competitor, radius)[0])
    upper = float(_up_margin(candidate, competitor, radius)[0])
    with localcontext() as context:
        context.prec = 100
        exact = (
            Decimal.from_float(candidate)
            - Decimal.from_float(float(competitor[0]))
        )
        exact_lower = exact - Decimal.from_float(float(radius[0]))
        exact_upper = exact + Decimal.from_float(float(radius[0]))
    assert Decimal.from_float(lower) <= exact_lower
    assert Decimal.from_float(upper) >= exact_upper


def test_lowest_id_argmax_and_input_order_contract():
    assert lowest_id_argmax([1.0, 7.0, 7.0], [10, 20, 30]) == 20
    with pytest.raises(ValueError, match="strictly ascending"):
        lowest_id_argmax([1.0, 2.0], [5, 4])


def test_threshold_exactly_matches_complete_scan():
    model = _controlled_model()
    scan = _scan_for_model(model, candidate_id=0, threshold=10.0)
    result = threshold_search(
        model, candidate_id=0, candidate_lower=10.0
    )
    assert scan.surviving_competitors == (2, 4)
    assert result.surviving_competitors == scan.surviving_competitors
    assert result.complete_vocabulary_covered
    assert result.exact_survivors
    assert not result.certified
    assert result.negative_term_count == 1
    assert result.reversed_term_names == ("negative_factor",)


def test_threshold_uses_reversed_list_for_negative_coefficient():
    # If the second list were traversed in descending raw-value order, depth
    # zero would have a frontier below 30 and would miss token 1's score 32.
    model = AdditiveScoreModel.create(
        np.asarray(
            [
                [30.0, 0.0],
                [0.0, -16.0],
                [5.0, 2.0],
                [4.0, 1.0],
                [3.0, 0.5],
            ]
        ),
        [1.0, -2.0],
        term_names=("positive", "must_reverse"),
    )
    negative_order = model.sorted_orders()[1]
    assert tuple(model.token_ids[negative_order]) == (1, 0, 4, 3, 2)
    result = threshold_search(
        model, candidate_id=0, candidate_lower=30.0
    )
    assert 1 in result.surviving_competitors
    assert result.reversed_term_names == ("must_reverse",)


def test_threshold_strict_frontier_can_certify_without_touching_all_rows():
    model = AdditiveScoreModel.create(
        np.asarray(
            [
                [100.0, 0.0],
                [9.0, 9.0],
                [8.0, 8.0],
                [7.0, 7.0],
                [6.0, 6.0],
            ]
        ),
        [1.0, 1.0],
    )
    result = threshold_search(
        model, candidate_id=0, candidate_lower=100.0
    )
    assert result.certified
    assert result.surviving_competitors == ()
    assert result.termination_threshold < 100.0
    assert result.unique_rows_touched < model.rows
    assert result.complete_vocabulary_covered


@pytest.mark.parametrize(
    "search",
    [maxscore_search, wand_search],
    ids=["maxscore", "wand"],
)
def test_maxscore_and_dense_wand_match_complete_scan(search):
    model = _controlled_model()
    scan = _scan_for_model(model, candidate_id=0, threshold=10.0)
    result = search(model, candidate_id=0, candidate_lower=10.0)
    assert result.surviving_competitors == scan.surviving_competitors
    assert result.complete_vocabulary_covered
    assert result.conservative
    assert result.rows_scored + result.rows_pruned == model.rows


def test_block_max_wand_keeps_true_winner_and_prunes_low_blocks():
    model = AdditiveScoreModel.create(
        np.asarray(
            [
                [30.0, 0.0],
                [0.0, -16.0],
                [5.0, 2.0],
                [4.0, 1.0],
                [3.0, 0.5],
                [2.0, 0.0],
                [1.0, 1.0],
                [0.0, 2.0],
            ]
        ),
        [1.0, -2.0],
    )
    index = build_block_max_index(model, block_size=2)
    scan = _scan_for_model(model, candidate_id=0, threshold=30.0)
    result = block_max_wand_search(
        model,
        index,
        candidate_id=0,
        candidate_lower=30.0,
    )
    assert scan.surviving_competitors == (1,)
    assert result.surviving_competitors == scan.surviving_competitors
    assert result.blocks_visited >= 1
    assert result.blocks_pruned >= 1
    assert result.rows_scored + result.rows_pruned == model.rows


def test_cone_node_bounds_and_near_boundary_survivor():
    features = np.asarray(
        [
            [5.0, 0.0],
            [5.0, 0.0],
            [4.0, 0.0],
            [-3.0, 0.0],
            [0.0, 2.0],
            [0.0, -2.0],
            [3.0, 1.0],
            [-1.0, 3.0],
        ]
    )
    extras = np.zeros(features.shape[0], dtype=np.float64)
    query = np.asarray([1.0, 0.0])
    tree = build_cone_tree(
        features, residual_upper=extras, leaf_size=2
    )
    for node in tree.iter_nodes():
        assert_cone_node_bound(tree, node, query)
        assert_cone_node_bound(tree, node, np.asarray([-0.5, 1.25]))

    scan = complete_vocabulary_scan(
        features @ query,
        extras,
        candidate_id=0,
        candidate_center=5.0,
        chunk_rows=3,
    )
    result = search_cone_tree(
        tree, query, candidate_id=0, candidate_lower=5.0
    )
    assert scan.surviving_competitors == (1,)
    assert result.surviving_competitors == scan.surviving_competitors
    assert result.complete_vocabulary_covered
    assert result.rows_scored + result.rows_pruned == features.shape[0]


def test_cone_tree_residual_upper_matches_complete_scan():
    rng = np.random.default_rng(20260730)
    features = rng.normal(size=(31, 5))
    extras = rng.uniform(0.0, 0.05, size=31)
    query = rng.normal(size=5)
    threshold = 1.25
    tree = build_cone_tree(
        features, residual_upper=extras, leaf_size=4
    )
    for node in tree.iter_nodes():
        assert_cone_node_bound(tree, node, query)
    scan = complete_vocabulary_scan(
        features @ query,
        extras,
        candidate_id=0,
        candidate_center=threshold,
        chunk_rows=7,
    )
    result = search_cone_tree(
        tree, query, candidate_id=0, candidate_lower=threshold
    )
    assert result.surviving_competitors == scan.surviving_competitors


def test_upper_hull_is_proposal_only_until_complete_scan_is_attached():
    features = np.asarray(
        [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [1.5, 1.5]]
    )
    proposal = build_upper_hull_proposal(features, maximum_rows=2)
    query = np.asarray([1.0, 1.0])
    heuristic = query_upper_hull_proposal(proposal, query)
    assert not proposal.exact_hull
    assert not proposal.certificate_capable
    assert not heuristic.certified
    assert not heuristic.exact_scan_attached

    certified_scan = complete_vocabulary_scan(
        [10.0, 1.0, 2.0, 3.0],
        np.zeros(4),
        candidate_id=0,
    )
    attached = query_upper_hull_proposal(
        proposal, query, exact_scan=certified_scan
    )
    assert attached.certified
    assert attached.certificate_source == "complete_sequential_scan"

    unresolved_scan = complete_vocabulary_scan(
        [10.0, 10.0, 2.0, 3.0],
        np.zeros(4),
        candidate_id=0,
    )
    unresolved = query_upper_hull_proposal(
        proposal, query, exact_scan=unresolved_scan
    )
    assert not unresolved.certified


def test_polyhedral_membership_and_complete_cell_certificate():
    cell = _box_cell(
        cell_id="candidate-0",
        candidate_id=0,
        center=np.zeros(2),
        covered=(1, 2, 3),
    )
    upper = membership_upper(cell, np.asarray([0.25, -0.5]))
    assert np.all(upper <= cell.offsets)
    assert cell.full_vocabulary_covered
    atlas = PolyhedralAtlas([cell])
    result = atlas.try_certify(
        np.asarray([0.25, -0.5]),
        candidate_id=0,
        factorisation_id="joint-r4",
        model_sha256=MODEL_SHA,
        database_sha256=DATABASE_SHA,
        proposed_cell_ids=("candidate-0",),
    )
    assert result.certified
    assert result.certified_cell_id == "candidate-0"
    assert result.checks[0].reason == "certified"
    assert result.checks[0].facets_checked == 4


def test_polyhedral_wrong_lookup_and_unproved_tail_fail_closed():
    correct = _box_cell(
        cell_id="correct",
        candidate_id=0,
        center=np.asarray([5.0, 5.0]),
        covered=(1, 2, 3),
    )
    wrong = _box_cell(
        cell_id="wrong-nearest",
        candidate_id=1,
        center=np.zeros(2),
        covered=(0, 2, 3),
    )
    incomplete = _box_cell(
        cell_id="incomplete",
        candidate_id=0,
        center=np.zeros(2),
        covered=(1,),
    )
    atlas = PolyhedralAtlas([correct, wrong, incomplete])
    proposed = atlas.propose_nearest(np.zeros(2), limit=1)
    assert proposed == ("incomplete",) or proposed == ("wrong-nearest",)
    wrong_result = atlas.try_certify(
        np.zeros(2),
        candidate_id=0,
        factorisation_id="joint-r4",
        model_sha256=MODEL_SHA,
        database_sha256=DATABASE_SHA,
        proposed_cell_ids=("wrong-nearest",),
    )
    assert not wrong_result.certified
    assert wrong_result.checks[0].reason == "metadata_mismatch"

    tail_result = atlas.try_certify(
        np.zeros(2),
        candidate_id=0,
        factorisation_id="joint-r4",
        model_sha256=MODEL_SHA,
        database_sha256=DATABASE_SHA,
        proposed_cell_ids=("incomplete",),
    )
    assert not tail_result.certified
    assert tail_result.checks[0].reason == "vocabulary_tail_not_proved"

    unknown_result = atlas.try_certify(
        np.zeros(2),
        candidate_id=0,
        factorisation_id="joint-r4",
        model_sha256=MODEL_SHA,
        database_sha256=DATABASE_SHA,
        proposed_cell_ids=("does-not-exist",),
    )
    assert not unknown_result.certified
    assert unknown_result.checks[0].reason == "unknown_cell_id"


def test_polyhedral_outside_cell_and_checksum_tampering_fail_closed():
    cell = _box_cell(
        cell_id="cell",
        candidate_id=0,
        center=np.zeros(2),
        covered=(1, 2, 3),
    )
    atlas = PolyhedralAtlas([cell])
    outside = atlas.try_certify(
        np.asarray([2.0, 0.0]),
        candidate_id=0,
        factorisation_id="joint-r4",
        model_sha256=MODEL_SHA,
        database_sha256=DATABASE_SHA,
        proposed_cell_ids=("cell",),
    )
    assert not outside.certified
    assert outside.checks[0].reason == "query_outside_cell"
    with pytest.raises(ValueError, match="checksum"):
        replace(cell, offsets=np.asarray([2.0, 1.0, 1.0, 1.0]))

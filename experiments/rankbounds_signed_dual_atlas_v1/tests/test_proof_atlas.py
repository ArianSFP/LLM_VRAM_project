from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dual_reference import IntervalVector
from proof_atlas import (
    ProofAtlas,
    RouteSignature,
    build_block_l2_cell,
    verify_cell,
)


MODEL_SHA = "a" * 64
TRACE_SHA = "b" * 64


def _route(*experts: int) -> RouteSignature:
    return RouteSignature(
        experts,
        "captured_order_normalized_sum_one",
        MODEL_SHA,
        TRACE_SHA,
    )


def _exact_row(values: list[float]) -> IntervalVector:
    value = np.asarray(values, dtype=np.float64)
    return IntervalVector(value, np.zeros_like(value), "exact_pair_row")


def test_blockwise_l2_cell_containment_and_certificate() -> None:
    route = _route(3, 7)
    cell = build_block_l2_cell(
        cell_id="valid",
        route_signature=route,
        candidate=10,
        center=np.array([1.0, 0.0, 1.0, 0.0]),
        block_size=2,
        query_block_radii=np.array([0.25, 0.25]),
        pair_rows={
            20: _exact_row([2.0, 0.0, 1.0, 0.0]),
            30: _exact_row([1.0, 0.0, 2.0, 0.0]),
        },
    )
    assert cell.valid
    assert np.all(cell.certified_lower_margins > 0.0)

    inside = np.array([1.125, 0.0, 0.875, 0.0])
    check = verify_cell(
        cell, inside, route_signature=route, candidate=10
    )
    assert check.metadata_match
    assert check.contained
    assert check.certified

    outside = np.array([1.5, 0.0, 1.0, 0.0])
    rejected = verify_cell(
        cell, outside, route_signature=route, candidate=10
    )
    assert not rejected.contained
    assert not rejected.certified
    assert rejected.reason == "query_outside_cell"


def test_nonpositive_polytope_margin_never_certifies() -> None:
    route = _route(3, 7)
    cell = build_block_l2_cell(
        cell_id="invalid",
        route_signature=route,
        candidate=10,
        center=np.array([1.0, 0.0, 0.0, 0.0]),
        block_size=2,
        query_block_radii=np.array([0.125, 0.0]),
        pair_rows={20: _exact_row([-1.0, 0.0, 0.0, 0.0])},
    )
    assert not cell.valid
    check = verify_cell(
        cell, cell.center, route_signature=route, candidate=10
    )
    assert check.contained
    assert not check.certified
    assert check.reason == "cell_not_strictly_inside_candidate_polytope"


def test_wrong_nearest_cell_fails_closed() -> None:
    route = _route(3, 7)
    wrong_candidate_cell = build_block_l2_cell(
        cell_id="00_wrong_candidate",
        route_signature=route,
        candidate=99,
        center=np.array([2.0, 0.0, 0.0, 0.0]),
        block_size=2,
        query_block_radii=np.array([0.125, 0.0]),
        pair_rows={98: _exact_row([1.0, 0.0, 0.0, 0.0])},
    )
    correct_cell = build_block_l2_cell(
        cell_id="10_correct",
        route_signature=route,
        candidate=10,
        center=np.array([3.0, 0.0, 0.0, 0.0]),
        block_size=2,
        query_block_radii=np.array([1.125, 0.0]),
        pair_rows={20: _exact_row([1.0, 0.0, 0.0, 0.0])},
    )
    atlas = ProofAtlas((wrong_candidate_cell, correct_cell))
    query = np.array([2.0, 0.0, 0.0, 0.0])
    nearest = atlas.propose_nearest(query, limit=1)
    assert nearest == ("00_wrong_candidate",)

    failed = atlas.try_certify(
        query,
        route_signature=route,
        candidate=10,
        proposed_cell_ids=nearest,
    )
    assert not failed.certified
    assert failed.checks[0].contained
    assert not failed.checks[0].metadata_match
    assert failed.checks[0].reason == "route_or_candidate_mismatch"

    recovered = atlas.try_certify(
        query,
        route_signature=route,
        candidate=10,
        proposed_cell_ids=("00_wrong_candidate", "10_correct"),
    )
    assert recovered.certified
    assert recovered.certified_cell_id == "10_correct"


def test_expert_order_is_part_of_route_signature() -> None:
    stored_route = _route(3, 7)
    permuted_route = _route(7, 3)
    cell = build_block_l2_cell(
        cell_id="ordered",
        route_signature=stored_route,
        candidate=10,
        center=np.array([2.0, 0.0]),
        block_size=2,
        query_block_radii=np.array([0.25]),
        pair_rows={20: _exact_row([1.0, 0.0])},
    )
    check = verify_cell(
        cell, cell.center, route_signature=permuted_route, candidate=10
    )
    assert not check.metadata_match
    assert not check.certified


def test_cell_checksum_rejects_modified_proof_metadata() -> None:
    route = _route(3, 7)
    cell = build_block_l2_cell(
        cell_id="checksummed",
        route_signature=route,
        candidate=10,
        center=np.array([2.0, 0.0]),
        block_size=2,
        query_block_radii=np.array([0.25]),
        pair_rows={20: _exact_row([1.0, 0.0])},
    )
    changed = np.array(cell.certified_lower_margins, copy=True)
    changed[0] = np.nextafter(changed[0], np.inf)
    with pytest.raises(ValueError, match="checksum mismatch"):
        replace(cell, certified_lower_margins=changed)

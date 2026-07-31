from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from atlas_study import (
    _contains_query_interval,
    _query_distance_to_center,
    make_query_interval,
)
from dual_reference import IntervalVector
from proof_atlas import build_block_l2_cell


def _token() -> SimpleNamespace:
    return SimpleNamespace(
        selected_experts=np.arange(8, dtype=np.int64),
        routing_weights=np.full(8, 0.125, dtype=np.float64),
        x_down=np.arange(8 * 512, dtype=np.float64).reshape(8, 512)
        * 2.0**-20,
        trace_payload_sha256="1" * 64,
    )


def _state() -> SimpleNamespace:
    return SimpleNamespace(
        h0=IntervalVector(
            np.ones(2048),
            np.full(2048, 2.0**-50),
            "h0",
        )
    )


def test_route_query_preserves_captured_expert_order() -> None:
    token = _token()
    query = make_query_interval(token, _state(), 10)
    assert query.center.shape == (6144,)
    assert query.route.expert_ids == tuple(range(8))
    reversed_token = _token()
    reversed_token.selected_experts = reversed_token.selected_experts[::-1]
    reversed_query = make_query_interval(reversed_token, _state(), 10)
    assert reversed_query.route != query.route


def test_training_query_interval_is_contained_by_minimal_cell() -> None:
    query = make_query_interval(_token(), _state(), 10)
    block_size = 32
    uncertainty = np.nextafter(
        _query_distance_to_center(query, query.center, block_size),
        np.inf,
    )
    pair = IntervalVector(
        np.ones(query.center.size),
        np.zeros(query.center.size),
        "positive_pair",
    )
    cell = build_block_l2_cell(
        cell_id="cell",
        route_signature=query.route,
        candidate=10,
        center=query.center,
        block_size=block_size,
        query_block_radii=uncertainty,
        pair_rows={11: pair},
    )
    contained, _distances = _contains_query_interval(cell, query)
    assert contained

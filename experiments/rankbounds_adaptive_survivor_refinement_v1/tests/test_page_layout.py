from __future__ import annotations

from pathlib import Path
import sys

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from page_layout import (  # noqa: E402
    LayoutError,
    load_pair_stage_sets,
    load_survivor_sets,
    page_round,
    parse_competitor_ids,
    simulate_competitor_bundle_survivors,
    simulate_competitor_bundle_cascade,
    simulate_expert_major_coarse,
    simulate_expert_major_cascade,
    simulate_expert_major_survivors,
    simulate_named_ranges,
    simulate_route_bundle_coarse,
    simulate_route_bundle_cascade,
    simulate_route_bundle_survivors,
)


def test_named_ranges_union_shared_pages_in_same_file_only() -> None:
    same = simulate_named_ranges(
        [("a", 0, 10), ("a", 100, 10)], logical_bytes=20
    )
    separate = simulate_named_ranges(
        [("a", 0, 10), ("b", 100, 10)], logical_bytes=20
    )
    assert same.pages_4k == 1
    assert separate.pages_4k == 2


def test_coarse_streams_charge_packed_pages_not_pages_per_scalar() -> None:
    result = simulate_expert_major_coarse(
        vocabulary_rows=248_319,
        selected_experts=8,
        blocks_per_expert=1,
        bytes_per_value=2,
        stream_header_bytes=64,
        stream_checksum_bytes=32,
    )
    assert result.requested_records == 248_319 * 8
    assert result.pages_4k < result.requested_records / 100
    assert result.logical_bytes == 8 * (96 + 248_319 * 2)


def test_route_bundle_coarse_saves_only_alignment_for_same_payload() -> None:
    expert = simulate_expert_major_coarse(vocabulary_rows=248_319)
    route = simulate_route_bundle_coarse(vocabulary_rows=248_319)
    assert route.logical_bytes <= expert.logical_bytes
    assert route.pages_4k <= expert.pages_4k
    assert "projection" in route.assumptions


def test_route_bundle_materially_reduces_random_d4_pages() -> None:
    ids = [11, 13, 25, 30, 79, 198, 220]
    expert = simulate_expert_major_survivors(
        ids, vocabulary_rows=248_320, record_bytes=264
    )
    route = simulate_route_bundle_survivors(
        ids, vocabulary_rows=248_320, record_bytes=264
    )
    assert expert.logical_bytes == route.logical_bytes
    assert route.pages_4k < expert.pages_4k


def test_competitor_bundle_all_experts_is_not_assumed_perfectly_packed() -> None:
    ids = [1, 1000, 200000]
    packed_all = simulate_competitor_bundle_survivors(
        ids,
        vocabulary_rows=248_320,
        selected_expert_ids=[1, 7, 19, 55, 101, 173, 201, 255],
        record_bytes=32,
    )
    route = simulate_route_bundle_survivors(
        ids, vocabulary_rows=248_320, record_bytes=32
    )
    assert packed_all.pages_4k >= route.pages_4k
    assert packed_all.static_bytes > route.static_bytes


def test_page_packing_can_change_preferred_action() -> None:
    ids = list(range(24))
    random_d4 = simulate_expert_major_survivors(
        ids, vocabulary_rows=248_320, record_bytes=264
    )
    packed_d4 = simulate_route_bundle_survivors(
        ids, vocabulary_rows=248_320, record_bytes=264
    )
    finer_norm = simulate_route_bundle_survivors(
        ids, vocabulary_rows=248_320, record_bytes=32
    )
    assert random_d4.physical_page_bytes > finer_norm.physical_page_bytes
    assert packed_d4.physical_page_bytes < random_d4.physical_page_bytes


def test_cascade_layout_reuses_only_explicitly_shared_pages() -> None:
    stages = {"D4": [11, 13, 25], "D6": [13, 25], "DEXACT": [25]}
    sizes = {"D4": 264, "D6": 392, "DEXACT": 8192}
    expert = simulate_expert_major_cascade(
        stages, vocabulary_rows=248_320, stage_record_bytes=sizes
    )
    all_expert = simulate_competitor_bundle_cascade(
        stages,
        vocabulary_rows=248_320,
        selected_expert_ids=[1, 7, 19, 55, 101, 173, 201, 255],
        stage_record_bytes=sizes,
    )
    route = simulate_route_bundle_cascade(
        stages, vocabulary_rows=248_320, stage_record_bytes=sizes
    )
    expected = 8 * (3 * 264 + 2 * 392 + 8192)
    assert expert.logical_bytes == all_expert.logical_bytes == route.logical_bytes == expected
    assert route.pages_4k <= all_expert.pages_4k <= expert.pages_4k
    with pytest.raises(LayoutError):
        simulate_route_bundle_cascade(
            {"D4": [1], "D6": [2], "DEXACT": []},
            vocabulary_rows=10,
            stage_record_bytes=sizes,
        )


def test_invalid_layout_requests_fail_closed() -> None:
    with pytest.raises(LayoutError):
        simulate_expert_major_survivors([1, 1], vocabulary_rows=10, record_bytes=2)
    with pytest.raises(LayoutError):
        simulate_expert_major_survivors([10], vocabulary_rows=10, record_bytes=2)
    assert page_round(0) == 0
    assert page_round(4097) == 8192


def test_aggregate_survivor_and_pair_stage_tables(tmp_path: Path) -> None:
    routes = {("s", 3, 9): [1, 2, 3, 4, 5, 6, 7, 8]}
    survivors = tmp_path / "survivors.csv"
    survivors.write_text(
        "sequence,token_position,candidate,starting_width,D_stage,survivor_count,survivor_ids\n"
        "s,3,9,512,D0,3,1;5;7\n",
        encoding="utf-8",
    )
    assert load_survivor_sets(survivors, routes, starting_width=512) == {
        ("s", 3, 9): (1, 5, 7)
    }
    stages = tmp_path / "pair.csv"
    stages.write_text(
        "sequence,token_position,candidate,competitor,D_stage\n"
        "s,3,9,1,D4\n"
        "s,3,9,5,D4\n"
        "s,3,9,7,D4\n"
        "s,3,9,5,D6\n"
        "s,3,9,7,D6\n"
        "s,3,9,7,DEXACT\n",
        encoding="utf-8",
    )
    loaded = load_pair_stage_sets(stages, routes)[("s", 3, 9)]
    assert loaded == {"D4": {1, 5, 7}, "D6": {5, 7}, "DEXACT": {7}}
    assert parse_competitor_ids("") == ()
    with pytest.raises(LayoutError):
        parse_competitor_ids("1;1")

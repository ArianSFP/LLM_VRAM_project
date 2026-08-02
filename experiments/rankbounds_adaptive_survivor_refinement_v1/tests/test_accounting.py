from pathlib import Path
import sys

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import accounting as a  # noqa: E402


def test_source_width_byte_identities() -> None:
    assert a.resident_base_score_interval_bytes() == 3_973_120
    expected = {
        512: (1_986_552, 7_946_208, 11_919_328),
        256: (3_973_104, 15_892_416, 19_865_536),
        128: (7_946_208, 31_784_832, 35_757_952),
        64: (15_892_416, 63_569_664, 67_542_784),
        32: (31_784_832, 127_139_328, 131_112_448),
    }
    for width, (count, norm_bytes, source_bytes) in expected.items():
        assert a.coarse_norm_value_count(width) == count
        assert a.coarse_norm_logical_bytes(width) == norm_bytes
        assert a.source_coarse_logical_bytes(width) == source_bytes


def test_exact_q8_0_baseline() -> None:
    values = 2_048 * 512
    assert a.q8_0_bytes(values) == 1_114_112
    assert a.complete_selected_down_q8_0_bytes() == 8_912_896
    assert a.traffic(8_912_896).pages_4k == 2_176
    assert a.traffic(8_912_896).extents_64k == 136


def test_declared_six_bit_baseline_decomposition() -> None:
    raw = a.packed_bits_bytes(8 * 2_048 * 512, 6)
    assert raw == 6_291_456
    assert a.complete_selected_down_packed_residual_bytes(6) == raw + 64 == 6_291_520
    per_expert = a.packed_bits_bytes(2_048 * 512, 6) + 8
    assert per_expert == 786_440
    assert 8 * a.ceil_div(per_expert, a.PAGE_BYTES) * a.PAGE_BYTES == 6_324_224


def test_direct_d_source_format_bytes_and_pages() -> None:
    assert a.direct_d_stage_bytes_per_survivor("D4") == 2_112
    assert a.direct_d_stage_bytes_per_survivor("D6") == 3_136
    assert a.direct_d_stage_bytes_per_survivor("DEXACT") == 65_536
    assert a.direct_d_pages_per_survivor("D4") == 8
    assert a.direct_d_pages_per_survivor("D6") == 8
    assert a.direct_d_pages_per_survivor("DEXACT") == 16
    assert a.direct_d_pages_per_survivor("D4", layout="route_bundle") == 1
    assert a.direct_d_pages_per_survivor("D6", layout="route_bundle") == 1
    assert a.direct_d_pages_per_survivor("DEXACT", layout="route_bundle") == 16


def test_expert_major_and_packed_page_layouts_are_distinct() -> None:
    assert a.packed_route_stream_pages(512) == 1_940
    assert a.expert_major_stream_pages(512) == 1_944
    assert a.packed_route_stream_pages(512, bytes_per_norm=2) == 970
    assert a.expert_major_stream_pages(512, bytes_per_norm=2) == 976


@pytest.mark.parametrize("width", [0, 3, 513])
def test_invalid_block_width_fails_closed(width: int) -> None:
    with pytest.raises(ValueError):
        a.blocks_per_row(width)


def test_logical_cannot_exceed_physical() -> None:
    with pytest.raises(ValueError):
        a.useful_fraction(2, 1)


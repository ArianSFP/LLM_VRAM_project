from __future__ import annotations

import pytest

from src.traffic_accounting import (
    DownGeometry,
    cascade_traffic,
    incremental_stage_row_bytes,
    norm_metadata_accounting,
    q8_row_bytes,
    residual_row_payload_bytes,
    static_down_storage,
    traffic_baselines,
)


def test_q8_and_six_bit_baselines_match_authenticated_geometry() -> None:
    result = traffic_baselines()
    assert result.coefficient_only_six_bit_per_layer_bytes == 6_291_456
    assert result.stream_header_six_bit_per_layer_bytes == 64
    assert result.complete_six_bit_residual_per_layer_bytes == 6_291_520
    assert result.split_three_band_residual_per_layer_bytes == 6_291_648
    assert result.complete_q8_per_layer_bytes == 8_912_896
    assert result.complete_six_bit_residual_all_layers_bytes == 251_660_800
    assert result.complete_q8_all_layers_bytes == 356_515_840


def test_row_payload_derivations_are_exact() -> None:
    assert q8_row_bytes() == 16 * 34 == 544
    assert residual_row_payload_bytes(6) == 384
    assert incremental_stage_row_bytes("D4") == 128
    assert incremental_stage_row_bytes("D6") == 128
    assert incremental_stage_row_bytes("Q8") == 128


def test_norm_metadata_accounts_row_and_activation_norms() -> None:
    result = norm_metadata_accounting(512, "float16_upward")
    assert result.block_count == 1
    assert result.residual_row_norm_entries == 8 * 2048
    assert result.activation_norm_entries == 8
    assert result.logical_runtime_bytes == 64 + (8 * 2048 + 8) * 2
    assert result.page_padded_runtime_bytes % 4096 == 0
    assert result.static_all_expert_bytes == 40 * 256 * 2048 * 2


def test_static_down_storage_is_not_nominal() -> None:
    result = static_down_storage()
    assert result.q8_down_bytes == 11_408_506_880
    assert result.q2_resident_bytes == 3_355_525_120
    assert result.residual_six_bit_monolithic_bytes == 8_053_145_600
    assert result.residual_three_split_bands_bytes == 8_053_309_440


def test_nested_cascade_counts_metadata_indexes_and_page_effects() -> None:
    result = cascade_traffic(
        [0, 1],
        [1],
        [1],
        metadata_logical_bytes=100,
        layout_kind="aggregate_coordinate_bundle",
    )
    assert result.d4.coefficient_payload_bytes == 2 * 8 * 128
    assert result.d6.coefficient_payload_bytes == 8 * 128
    assert result.q8.coefficient_payload_bytes == 8 * 128
    assert result.d4.index_page_bytes == 4096
    assert result.d6.index_page_bytes == 4096
    assert result.q8.index_page_bytes == 4096
    assert result.logical_total_bytes == 100 + 4096 + (2 * 4 + 4 + 4)
    assert result.page_total_bytes == 7 * 4096
    assert result.page_total_bytes >= result.logical_total_bytes
    assert result.ratio_to_complete_six_bit == pytest.approx(
        result.logical_total_bytes / 6_291_520
    )


def test_ambiguity_sets_may_not_grow() -> None:
    with pytest.raises(ValueError, match="grows"):
        cascade_traffic([0], [0, 1], [0], metadata_logical_bytes=0)
    with pytest.raises(ValueError, match="grows"):
        cascade_traffic([0, 1], [0], [0, 1], metadata_logical_bytes=0)


def test_geometry_rejects_non_q8_row_width() -> None:
    with pytest.raises(ValueError):
        DownGeometry(input_columns=511)

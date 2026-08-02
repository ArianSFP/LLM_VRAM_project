from __future__ import annotations

import pytest

from accounting import (
    ArrayEncoding,
    account_exact_repairs,
    account_rank_band,
    account_shared_affine_core,
    align_up,
    build_storage_layout,
    packed_bytes,
)


def test_packed_bytes_and_alignment_are_exact() -> None:
    assert packed_bytes(1, 1) == 1
    assert packed_bytes(9, 1) == 2
    assert packed_bytes(3, 6) == 3
    assert align_up(0, 64) == 0
    assert align_up(1, 64) == 64
    assert align_up(64, 64) == 64


def test_storage_layout_counts_scales_alignment_and_padding() -> None:
    layout = build_storage_layout(
        (
            ArrayEncoding("plain", (3,), "float32"),
            ArrayEncoding(
                "scaled", (2, 3), "int16_row_scaled", scale_count=2
            ),
        ),
        fixed_components=(("header", 5, "shared"),),
        alignment=16,
    )
    assert layout.component("plain").payload_bytes == 12
    # six int16 values plus two float16 scales
    assert layout.component("scaled").payload_bytes == 16
    assert layout.component("scaled").scale_bytes == 4
    assert layout.component("header").payload_bytes == 5
    assert layout.total_bytes % 16 == 0
    assert (
        layout.payload_bytes
        + layout.inter_component_padding_bytes
        + layout.final_padding_bytes
        == layout.total_bytes
    )


def test_row_scaled_array_requires_scale_metadata() -> None:
    with pytest.raises(ValueError, match="declares no scales"):
        build_storage_layout(
            (ArrayEncoding("bad", (2, 3), "int16_row_scaled"),)
        )


def test_shared_affine_core_full_storage_and_work_are_explicit() -> None:
    result = account_shared_affine_core(
        right_rank=8,
        output_rank=16,
        core_precision="int16_row_scaled",
        residency_scenario="all_expert_data_resident",
    )
    assert result.static_bytes_per_layer == result.layout.total_bytes
    assert result.static_bytes_for_experts == result.expert_specific_bytes
    assert result.resident_bytes == result.static_bytes_per_layer
    # Resident data needs no expert stream, but selector bytes are still sent.
    assert result.streamed_bytes_per_token == 8
    assert result.total_macs_per_token == (
        result.alpha_macs_per_token
        + result.beta_macs_per_token
        + result.core_bilinear_macs_per_token
        + result.residual_bound_macs_per_token
    )
    core = result.layout.component("expert_cores_C")
    assert core.element_count == 256 * 16 * 8
    assert core.scale_count == 256 * 16


def test_residency_scenarios_change_transfer_not_static_storage() -> None:
    resident = account_shared_affine_core(
        right_rank=4,
        output_rank=4,
        residency_scenario="all_expert_data_resident",
    )
    streamed = account_shared_affine_core(
        right_rank=4,
        output_rank=4,
        residency_scenario="all_expert_data_streamed",
    )
    hot = account_shared_affine_core(
        right_rank=4,
        output_rank=4,
        residency_scenario="hot_expert_data_resident",
        hot_experts=32,
        selected_hot_experts=3,
    )
    assert resident.static_bytes_per_layer == streamed.static_bytes_per_layer
    assert hot.static_bytes_per_layer == streamed.static_bytes_per_layer
    assert resident.streamed_bytes_per_token < hot.streamed_bytes_per_token
    assert hot.streamed_bytes_per_token < streamed.streamed_bytes_per_token
    assert resident.resident_bytes > hot.resident_bytes > streamed.resident_bytes


def test_exact_repair_known_q8_and_six_bit_payloads() -> None:
    result = account_exact_repairs()
    assert result.six_bit_residual_bytes_per_expert == 2048 * 512 * 6 // 8
    assert result.q8_bytes_per_expert == 2048 * (512 // 32) * 34
    assert result.six_bit_residual_bytes_per_token == (
        8 * result.six_bit_residual_bytes_per_expert
    )
    assert result.exact_scalar_macs_per_token > (
        result.exact_projection_macs_per_token
    )
    assert result.exact_scalar_result_bytes == 8 * 2 * 8
    assert result.exact_projection_result_bytes == 8 * 2048 * 4


def test_rank_band_int16_scales_and_bytes_are_not_omitted() -> None:
    result = account_rank_band(rank=16)
    assert result.basis_bytes == 512 * 16 * 4
    assert result.coefficient_bytes_all_experts == 256 * 2048 * 16 * 2
    assert result.coefficient_scale_bytes == 256 * 2048 * 2
    assert result.static_bytes >= (
        result.basis_bytes
        + result.coefficient_bytes_all_experts
        + result.coefficient_scale_bytes
        + result.radius_bytes
        + result.header_bytes
    )
    assert result.streamed_bytes_per_token > 0


def test_invalid_hot_expert_counts_fail_closed() -> None:
    with pytest.raises(ValueError, match="inconsistent"):
        account_shared_affine_core(
            right_rank=4,
            output_rank=4,
            residency_scenario="hot_expert_data_resident",
            hot_experts=2,
            selected_hot_experts=3,
        )

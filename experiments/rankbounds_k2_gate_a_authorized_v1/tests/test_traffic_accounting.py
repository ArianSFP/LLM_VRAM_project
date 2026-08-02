from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import traffic_accounting as traffic  # noqa: E402
from common import ContractError  # noqa: E402


def test_authenticated_tensor_inventory_and_exact_source_offsets() -> None:
    bindings = traffic.authenticate_tensor_inventory()
    assert bindings == dict(traffic.DECLARED_DOWN_TENSOR_BINDINGS)
    assert bindings[38].absolute_offset == 35_142_791_392
    assert bindings[39].absolute_offset == 36_042_046_432
    assert bindings[38].per_expert_encoded_bytes == 1_114_112
    assert bindings[39].per_expert_encoded_bytes == 1_114_112

    slices = traffic.selected_expert_q8_slices(
        bindings[38], traffic.AUTHENTICATED_SELECTED_EXPERTS[38]
    )
    assert len(slices) == 8
    assert slices[0].expert == 209
    assert slices[0].absolute_offset == 35_142_791_392 + 209 * 1_114_112
    assert all(item.encoded_bytes == 1_114_112 for item in slices)


def test_one_layer_complete_q8_exact_accounting() -> None:
    result = traffic.derive_layer_breakdown(traffic.STAGE_Q8, layer=38)
    assert result.coefficients_per_expert == 1_048_576
    assert result.coefficient_payload_bytes == 8_388_608
    assert result.scale_bytes == 524_288
    assert result.interval_radius_bytes == 0
    assert result.header_bytes == 0
    assert result.alignment_padding_bytes == 0
    assert result.logical_bytes == 8_912_896
    assert result.macs == 8_388_608
    assert result.packed_page_rounded_bytes == 8_912_896
    assert result.expert_major_page_rounded_bytes == 8_912_896
    # Each selected GGUF slice is page-sized but begins 224 bytes into a page,
    # so its exact source-page footprint is 273 pages rather than 272.
    assert result.source_offset_page_rounded_bytes == 8 * 273 * 4_096
    assert result.page_rounded_bytes == 8_945_664
    assert len(result.source_slices) == 8


def test_one_layer_complete_six_bit_exact_accounting() -> None:
    result = traffic.derive_layer_breakdown(traffic.STAGE_SIX_BIT, layer=39)
    assert result.coefficient_payload_bytes == 6_291_456
    assert result.scale_bytes == 64
    assert result.interval_radius_bytes == 0
    assert result.header_bytes == 0
    assert result.alignment_padding_bytes == 0
    assert result.logical_bytes == 6_291_520
    assert result.macs == 8_388_608
    assert result.packed_page_rounded_bytes == 6_295_552
    assert result.expert_major_page_rounded_bytes == 6_324_224
    assert result.source_offset_page_rounded_bytes is None
    assert result.page_rounded_bytes == 6_324_224


@pytest.mark.parametrize(
    ("stage", "payload", "scales", "logical", "packed", "expert_major"),
    [
        (traffic.STAGE_D4, 2_048, 64, 2_112, 4_096, 32_768),
        (traffic.STAGE_D6, 3_072, 64, 3_136, 4_096, 32_768),
        (traffic.STAGE_EXACT, 65_536, 0, 65_536, 65_536, 65_536),
    ],
)
def test_one_layer_directional_record_accounting(
    stage: str,
    payload: int,
    scales: int,
    logical: int,
    packed: int,
    expert_major: int,
) -> None:
    result = traffic.derive_layer_breakdown(stage, layer=38)
    assert result.coefficients_per_expert == 512
    assert result.coefficient_payload_bytes == payload
    assert result.scale_bytes == scales
    assert result.interval_radius_bytes == 0
    assert result.header_bytes == 0
    assert result.alignment_padding_bytes == 0
    assert result.logical_bytes == logical
    assert result.macs == 4_096
    assert result.packed_page_rounded_bytes == packed
    assert result.expert_major_page_rounded_bytes == expert_major
    assert result.page_rounded_bytes == expert_major
    assert result.source_slices == ()


def test_exact_directional_stores_two_float64_endpoints() -> None:
    result = traffic.derive_layer_breakdown(traffic.STAGE_EXACT, layer=39)
    expected = 8 * 512 * 2 * 8
    assert result.coefficient_payload_bytes == expected == 65_536
    assert any("lower and upper" in assumption for assumption in result.assumptions)


def test_k2_exact_baselines_are_sums_of_independent_layers() -> None:
    k2 = traffic.derive_k2_baselines()
    assert k2[traffic.STAGE_Q8].logical_bytes == 17_825_792
    assert k2[traffic.STAGE_SIX_BIT].logical_bytes == 12_583_040
    assert k2[traffic.STAGE_D4].logical_bytes == 4_224
    assert k2[traffic.STAGE_D6].logical_bytes == 6_272
    assert k2[traffic.STAGE_EXACT].logical_bytes == 131_072

    assert k2[traffic.STAGE_Q8].coefficient_payload_bytes == 16_777_216
    assert k2[traffic.STAGE_Q8].scale_bytes == 1_048_576
    assert k2[traffic.STAGE_SIX_BIT].coefficient_payload_bytes == 12_582_912
    assert k2[traffic.STAGE_SIX_BIT].scale_bytes == 128
    assert k2[traffic.STAGE_Q8].source_offset_page_rounded_bytes == 17_891_328
    assert k2[traffic.STAGE_Q8].page_rounded_bytes == 17_891_328
    assert k2[traffic.STAGE_SIX_BIT].packed_page_rounded_bytes == 12_591_104
    assert k2[traffic.STAGE_SIX_BIT].expert_major_page_rounded_bytes == 12_648_448
    assert k2[traffic.STAGE_D4].page_rounded_bytes == 65_536
    assert k2[traffic.STAGE_D6].page_rounded_bytes == 65_536
    assert k2[traffic.STAGE_EXACT].page_rounded_bytes == 131_072


def test_k2_macs_are_doubled() -> None:
    k2 = traffic.derive_k2_baselines()
    assert k2[traffic.STAGE_Q8].macs == 16_777_216
    assert k2[traffic.STAGE_SIX_BIT].macs == 16_777_216
    assert k2[traffic.STAGE_D4].macs == 8_192
    assert k2[traffic.STAGE_D6].macs == 8_192
    assert k2[traffic.STAGE_EXACT].macs == 8_192


def test_proof_record_multiplication_and_ratios() -> None:
    k2 = traffic.derive_k2_baselines()
    d4_for_31_competitors = traffic.proof_bytes_for_records(
        k2[traffic.STAGE_D4], 31
    )
    assert d4_for_31_competitors == 4_224 * 31
    ratios = traffic.proof_ratios(
        d4_for_31_competitors,
        k2[traffic.STAGE_SIX_BIT].logical_bytes,
        k2[traffic.STAGE_Q8].logical_bytes,
    )
    assert ratios["proof_to_six_bit_ratio"] == pytest.approx(
        (4_224 * 31) / 12_583_040
    )
    assert ratios["proof_to_q8_ratio"] == pytest.approx(
        (4_224 * 31) / 17_825_792
    )


def test_per_layer_shares_and_distribution_helpers() -> None:
    shares = traffic.per_layer_traffic_shares({38: 1_000, 39: 3_000})
    assert shares == {38: 0.25, 39: 0.75}

    summary = traffic.p50_p95([0, 10, 20, 30])
    assert summary["count"] == 4
    assert summary["p50"] == 15.0
    assert summary["p95"] == pytest.approx(28.5)
    assert summary["mean"] == 15.0

    layer_summary = traffic.per_layer_share_summary(
        [{38: 1, 39: 3}, {38: 2, 39: 2}, {38: 3, 39: 1}]
    )
    assert layer_summary[38]["p50"] == 0.5
    assert layer_summary[39]["p50"] == 0.5
    assert layer_summary[38]["p95"] == pytest.approx(0.725)

    ratio_summary = traffic.ratio_summary([1, 2, 3, 4], 2)
    assert ratio_summary["p50"] == 1.25
    assert ratio_summary["p95"] == pytest.approx(1.925)


def test_table_rows_include_every_stage_and_explicit_byte_fields() -> None:
    rows = traffic.traffic_table_rows(traffic.derive_k2_baselines())
    assert [row["precision_stage"] for row in rows] == list(traffic.STAGES)
    required = {
        "coefficient_payload_bytes",
        "scale_bytes",
        "interval_radius_bytes",
        "header_bytes",
        "alignment_padding_bytes",
        "logical_bytes",
        "packed_page_rounded_bytes",
        "expert_major_page_rounded_bytes",
        "source_offset_page_rounded_bytes",
        "page_rounded_bytes",
    }
    assert all(required <= set(row) for row in rows)


def test_wrong_geometry_source_offsets_and_routes_fail_closed() -> None:
    declared = traffic.DECLARED_DOWN_TENSOR_BINDINGS[38]
    with pytest.raises(ContractError, match="encoded byte count mismatch"):
        replace(declared, encoded_bytes=declared.encoded_bytes - 1).validate()
    with pytest.raises(ContractError, match="GGUF data offset changed"):
        replace(declared, absolute_offset=declared.absolute_offset + 32).validate()
    with pytest.raises(ContractError, match="source binding mismatch"):
        traffic.derive_layer_breakdown(
            traffic.STAGE_Q8,
            layer=38,
            binding=replace(declared, index=700),
        )
    with pytest.raises(ContractError, match="not unique"):
        traffic.selected_expert_q8_slices(declared, [0] * 8)
    with pytest.raises(ContractError, match="outside tensor"):
        traffic.selected_expert_q8_slices(declared, [0, 1, 2, 3, 4, 5, 6, 256])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_values_fail_closed(value: float) -> None:
    with pytest.raises(ContractError, match="nonfinite"):
        traffic.proof_ratios(value, 1, 1)
    with pytest.raises(ContractError, match="nonfinite"):
        traffic.per_layer_traffic_shares({38: 1, 39: value})
    with pytest.raises(ContractError, match="nonfinite"):
        traffic.p50_p95([1, value])


def test_invalid_denominators_empty_inputs_and_layer_changes_fail_closed() -> None:
    with pytest.raises(ContractError, match="denominator"):
        traffic.proof_ratios(1, 0, 1)
    with pytest.raises(ContractError, match="empty"):
        traffic.p50_p95([])
    with pytest.raises(ContractError, match="total layer traffic"):
        traffic.per_layer_traffic_shares({38: 0, 39: 0})
    with pytest.raises(ContractError, match="layer set changed"):
        traffic.per_layer_share_summary([{38: 1, 39: 1}, {38: 1}])
    with pytest.raises(ContractError, match="different lengths"):
        traffic.ratio_summary([1, 2], [1])


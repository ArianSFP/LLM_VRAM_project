from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nested_precision import (  # noqa: E402
    NestedPrecisionError,
    PRECISION_ORDER,
    apply_block_scales,
    audit_complete_codebook,
    encode_nested_q8,
    stored_information,
)


ALL_CODES = np.arange(-128, 128, dtype=np.int16).astype(np.int8)


def test_p2_matches_inherited_high2_centered_semantics_for_all_codes() -> None:
    encoding = encode_nested_q8(ALL_CODES)
    raw = ALL_CODES.view(np.uint8)
    prefix = raw >> np.uint8(6)
    low6 = raw & np.uint8(0x3F)
    unsigned_base = prefix.astype(np.int16) * 64
    truncated_signed = np.where(unsigned_base >= 128, unsigned_base - 256, unsigned_base)
    expected_base = truncated_signed.astype(np.float64) + 31.5
    expected_residual = low6.astype(np.float64) - 31.5

    p2 = encoding.stage("P2")
    assert np.array_equal(p2.centre_units, expected_base)
    assert np.array_equal(ALL_CODES.astype(np.float64), expected_base + expected_residual)
    assert np.array_equal(p2.correction_from_p2_units, np.zeros(256))


def test_p2_cross_checks_immutable_source_codec_for_all_codes() -> None:
    source_python = (
        REPO_ROOT
        / "experiments"
        / "rankbounds_token_certification_v1"
        / "src"
    )
    if str(source_python) not in sys.path:
        sys.path.append(str(source_python))
    from rankbounds_nvme.codecs import get_codec

    inherited = get_codec("high2_centered").split_codes(ALL_CODES)
    encoding = encode_nested_q8(ALL_CODES)
    p2 = encoding.stage("P2")
    p8 = encoding.stage("P8")

    assert np.array_equal(p2.centre_units, inherited.base_units)
    assert np.array_equal(
        p8.centre_units - p2.centre_units, inherited.residual_units
    )
    assert np.array_equal(p8.centre_units, inherited.reconstructed_units())


def test_every_stage_contains_and_nests_for_complete_int8_codebook() -> None:
    encoding = encode_nested_q8(ALL_CODES)
    stages = [encoding.stage(name) for name in PRECISION_ORDER]

    assert all(stage.contains_source() for stage in stages)
    for parent, child in zip(stages, stages[1:]):
        assert np.all(parent.lower_units <= child.lower_units)
        assert np.all(child.upper_units <= parent.upper_units)
        assert child.remaining_radius_units < parent.remaining_radius_units

    assert np.array_equal(stages[-1].centre_units, ALL_CODES.astype(np.float64))
    assert np.array_equal(stages[-1].lower_units, stages[-1].upper_units)


def test_signed_incremental_centres_do_not_drop_carries() -> None:
    codes = np.array([-128, -127, -65, -64, -63, -1, 0, 1, 63, 64, 127], dtype=np.int8)
    encoding = encode_nested_q8(codes)
    p2 = encoding.stage("P2")
    p4 = encoding.stage("P4")
    p6 = encoding.stage("P6")
    p8 = encoding.stage("P8")

    assert np.array_equal(p4.centre_units, p2.centre_units + p4.correction_from_previous_units)
    assert np.array_equal(p6.centre_units, p4.centre_units + p6.correction_from_previous_units)
    assert np.array_equal(p8.centre_units, p6.centre_units + p8.correction_from_previous_units)
    assert np.array_equal(p8.centre_units, codes.astype(np.float64))

    expected_p2 = np.array(
        [-96.5, -96.5, -96.5, -32.5, -32.5, -32.5, 31.5, 31.5, 31.5, 95.5, 95.5]
    )
    assert np.array_equal(p2.centre_units, expected_p2)
    # The -65/-64 and -1/0 transitions change the high-two-bit prefix.  Exact
    # reconstruction demonstrates that unsigned low bits were not decoded as
    # an independent signed integer.
    assert p8.centre_units[2] == -65.0
    assert p8.centre_units[3] == -64.0
    assert p8.centre_units[5] == -1.0
    assert p8.centre_units[6] == 0.0


def test_two_bit_band_corrections_have_exact_signed_alphabets() -> None:
    encoding = encode_nested_q8(ALL_CODES)
    assert set(np.unique(encoding.stage("P4").correction_from_previous_units)) == {
        -24.0,
        -8.0,
        8.0,
        24.0,
    }
    assert set(np.unique(encoding.stage("P6").correction_from_previous_units)) == {
        -6.0,
        -2.0,
        2.0,
        6.0,
    }
    assert set(np.unique(encoding.stage("P8").correction_from_previous_units)) == {
        -1.5,
        -0.5,
        0.5,
        1.5,
    }


def test_information_accounting_separates_storage_from_derived_values() -> None:
    expected = {
        "P2": (2_621_440, 2_621_440),
        "P4": (4_718_592, 2_097_152),
        "P6": (6_815_744, 2_097_152),
        "P8": (8_912_896, 2_097_152),
    }
    for precision, (cumulative, incremental) in expected.items():
        accounting = stored_information(
            precision, weight_count=8_388_608, q8_block_count=262_144
        )
        assert accounting.cumulative_stored_bytes == cumulative
        assert accounting.incremental_stored_bytes == incremental
        assert accounting.complete_q8_reference_bytes == 8_912_896
        assert accounting.derived_centre_bytes_stored == 0
        assert accounting.derived_interval_bytes_stored == 0
        assert accounting.arithmetic_runtime_measured is False


def test_information_accounting_requires_complete_q8_blocks() -> None:
    with pytest.raises(NestedPrecisionError, match=r"32 \* q8_block_count"):
        stored_information("P4", weight_count=31, q8_block_count=1)
    with pytest.raises(NestedPrecisionError, match="nonnegative"):
        stored_information("P4", weight_count=-32, q8_block_count=-1)


def test_signed_block_scales_preserve_interval_order_and_containment() -> None:
    codes = np.stack((np.arange(-128, -96, dtype=np.int16), np.arange(96, 128, dtype=np.int16))).astype(np.int8)
    stage = encode_nested_q8(codes).stage("P4")
    scaled = apply_block_scales(stage, np.array([-0.5, 2.0]))

    assert scaled.contains_source()
    assert np.all(scaled.lower <= scaled.upper)
    assert np.array_equal(scaled.source[0], codes[0].astype(np.float64) * -0.5)
    assert np.array_equal(scaled.source[1], codes[1].astype(np.float64) * 2.0)


def test_invalid_code_inputs_and_precision_fail_closed() -> None:
    with pytest.raises(NestedPrecisionError, match="integer dtype"):
        encode_nested_q8(np.array([1.0]))
    with pytest.raises(NestedPrecisionError, match=r"\[-128, 127\]"):
        encode_nested_q8(np.array([128], dtype=np.int16))
    with pytest.raises(NestedPrecisionError, match="unknown nested precision"):
        encode_nested_q8(np.array([0], dtype=np.int8)).stage("P3")


def test_complete_codebook_audit_is_codec_only_not_a_candidate_claim() -> None:
    audit = audit_complete_codebook()
    assert audit["codes"] == 256
    assert audit["exact_p8_reconstruction"] is True
    assert audit["monotone_nested_enclosures"] is True
    assert audit["complete_int8_codebook"] is True
    assert audit["scientific_candidate_claim"] is False

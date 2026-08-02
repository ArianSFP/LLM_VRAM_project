from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from compact_norms import (  # noqa: E402
    BlockScaleU16Encoding,
    CompactNormError,
    decode_block_scale_u16_upper,
    decode_float16_upper,
    decode_log_u16_upper,
    decode_shared_exponent_u16_upper,
    encode_block_scale_u16_upper,
    encode_float16_upper,
    encode_log_u16_upper,
    encode_shared_exponent_u16_upper,
    encoded_payload_bytes,
    verify_upper_decode,
)


EDGE_VALUES = np.array(
    [
        0.0,
        np.nextafter(0.0, np.inf),
        float(np.nextafter(np.float16(0), np.float16(np.inf))),
        2.0**-100,
        0.1,
        1.0,
        np.nextafter(1.0, np.inf),
        65504.0,
        np.nextafter(65504.0, np.inf),
        np.finfo(np.float64).max,
        np.inf,
    ],
    dtype=np.float64,
)


def test_float16_upward_handles_zero_subnormal_overflow_and_infinity() -> None:
    encoded = encode_float16_upper(EDGE_VALUES)
    decoded = decode_float16_upper(encoded)
    verify_upper_decode(EDGE_VALUES, decoded)
    assert decoded[0] == 0.0
    assert decoded[1] > 0.0
    assert np.isposinf(decoded[-3:]).sum() >= 2


def test_float16_explicit_nextafter_repairs_default_round_to_nearest() -> None:
    reference = np.array([1.0001], dtype=np.float64)
    nearest = reference.astype(np.float16).astype(np.float64)
    assert nearest[0] < reference[0]
    decoded = decode_float16_upper(encode_float16_upper(reference))
    assert decoded[0] >= reference[0]


def test_log_u16_upward_handles_full_edge_library() -> None:
    encoding = encode_log_u16_upper(EDGE_VALUES)
    decoded = decode_log_u16_upper(encoding)
    verify_upper_decode(EDGE_VALUES, decoded)
    assert encoded_payload_bytes(encoding) == EDGE_VALUES.size * 2
    assert decoded[0] == 0.0
    assert decoded[1] >= 2.0**-1022
    assert np.isposinf(decoded[-1])


@pytest.mark.parametrize("group_size", [1, 3, 8, 128])
def test_shared_exponent_is_upward_for_mixed_dynamic_ranges(group_size: int) -> None:
    reference = np.concatenate([EDGE_VALUES[:-1], np.linspace(0.0, 17.0, 29)])
    encoding = encode_shared_exponent_u16_upper(reference, group_size=group_size)
    decoded = decode_shared_exponent_u16_upper(encoding)
    verify_upper_decode(reference, decoded)
    assert encoded_payload_bytes(encoding) >= reference.size * 2


@pytest.mark.parametrize("group_size", [1, 3, 8, 128])
def test_block_scale_is_upward_for_mixed_dynamic_ranges(group_size: int) -> None:
    reference = np.concatenate([EDGE_VALUES, np.geomspace(2.0**-40, 2.0**40, 41)])
    encoding = encode_block_scale_u16_upper(reference, group_size=group_size)
    decoded = decode_block_scale_u16_upper(encoding)
    verify_upper_decode(reference, decoded)
    assert encoded_payload_bytes(encoding) >= reference.size * 2


def test_malformed_block_scale_payload_fails_closed() -> None:
    good = encode_block_scale_u16_upper([1.0, 2.0], group_size=2)
    bad = BlockScaleU16Encoding(
        good.codes,
        np.array([np.nan], dtype=np.float32),
        good.overflow_groups,
        good.group_size,
        good.original_shape,
    )
    with pytest.raises(CompactNormError, match="invalid block scale"):
        decode_block_scale_u16_upper(bad)


def test_negative_nan_and_explicit_underestimate_are_rejected() -> None:
    for bad in ([-1.0], [np.nan]):
        with pytest.raises(CompactNormError):
            encode_float16_upper(bad)
    with pytest.raises(CompactNormError, match="underestimates"):
        verify_upper_decode([1.0], [np.nextafter(1.0, -np.inf)])


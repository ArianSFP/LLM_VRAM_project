from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = WORK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from accounting import (  # noqa: E402
    PAGE_BYTES,
    project_candidate_major_norm_database,
    project_pair_norm_build_operations,
    project_runtime_norm_reads,
)
from blockwise_bounds import (  # noqa: E402
    SUPPORTED_BLOCK_WIDTHS,
    all_blockwise_direct_pair_bounds,
    blockwise_direct_pair_bound,
    combine_weighted_expert_bounds,
    width_one_absolute_product_bound,
)
from compact_norms import (  # noqa: E402
    LOG_FINITE_CODE_MAX,
    LogU16Encoding,
    compact_decode_contains,
    decode_float16_upper,
    decode_float32_upper,
    decode_log_u16_upper,
    decode_shared_exponent_u16_upper,
    encode_float16_upper,
    encode_float32_upper,
    encode_log_u16_upper,
    encode_shared_exponent_u16_upper,
)
from direct_pair_norms import (  # noqa: E402
    BoundArithmeticError,
    cast_nonnegative_upper,
    direct_pair_difference,
    direct_pair_l2_dot_bound,
    direct_pair_l2_norms_upper,
    lp_norms_upper,
    nonnegative_add_upper,
    nonnegative_multiply_upper,
    rowwise_triangle_l2_norms_upper,
)
from holder_bounds import (  # noqa: E402
    HOLDER_PAIRS,
    global_holder_bounds_from_absolute_upper,
    holder_bound_from_absolute_upper,
    holder_pair,
    minimum_of_valid_bounds,
    per_block_best_holder_bound_from_absolute_upper,
)


def _fraction(value: float) -> Fraction:
    numerator, denominator = float(value).as_integer_ratio()
    return Fraction(numerator, denominator)


def _exact_dot(left: np.ndarray, right: np.ndarray) -> Fraction:
    return sum(
        (_fraction(a) * _fraction(b) for a, b in zip(left, right, strict=True)),
        Fraction(0, 1),
    )


def _assert_float_upper(value: float, exact: Fraction) -> None:
    assert not np.isnan(value)
    if np.isposinf(value):
        return
    assert _fraction(value) >= exact


def test_binary32_cast_add_and_product_round_up() -> None:
    one = np.float32(1.0)
    successor = np.nextafter(one, np.float32(np.inf))
    midpoint = (float(one) + float(successor)) / 2.0
    cast = cast_nonnegative_upper(midpoint, np.float32)
    assert np.float32(cast) == successor

    tiny = np.nextafter(np.float32(0.0), np.float32(np.inf))
    added = nonnegative_add_upper(one, tiny, np.float32)
    multiplied = nonnegative_multiply_upper(tiny, tiny, np.float32)
    assert np.float32(added) > one
    assert np.float32(multiplied) >= 0.0
    _assert_float_upper(float(added), _fraction(float(one)) + _fraction(float(tiny)))
    _assert_float_upper(
        float(multiplied), _fraction(float(tiny)) * _fraction(float(tiny))
    )


def test_direct_pair_interval_and_float32_l2_contain_exact_rows() -> None:
    candidate = np.zeros(512, dtype=np.float64)
    competitor = np.zeros(512, dtype=np.float64)
    candidate[0] = np.nextafter(1.0, np.inf)
    competitor[0] = 1.0
    candidate[1:6] = [3.0, -4.0, 2.0**-500, 2.0**400, -7.0]
    competitor[1:6] = [3.0, -4.0, -2.0**-500, 2.0**400, 5.0]
    candidate_radius = np.zeros(512)
    competitor_radius = np.zeros(512)
    candidate_radius[6] = 2.0**-40
    competitor_radius[6] = 2.0**-41

    pair = direct_pair_difference(
        candidate,
        competitor,
        candidate_radius=candidate_radius,
        competitor_radius=competitor_radius,
        dtype=np.float32,
    )
    exact_centre = candidate - competitor
    exact_magnitude_with_radius = (
        np.abs(exact_centre) + candidate_radius + competitor_radius
    )
    assert np.all(pair.absolute_upper.astype(np.float64) >= exact_magnitude_with_radius)

    norm = direct_pair_l2_norms_upper(
        candidate,
        competitor,
        candidate_radius=candidate_radius,
        competitor_radius=competitor_radius,
        dtype=np.float32,
    )
    square_sum = sum(
        (_fraction(value) ** 2 for value in exact_magnitude_with_radius),
        Fraction(0, 1),
    )
    _assert_float_upper(float(norm) ** 2, square_sum)


def test_direct_pair_is_materially_tighter_than_rowwise_triangle() -> None:
    base = np.linspace(-2.0, 2.0, 512, dtype=np.float64)
    candidate = base.copy()
    competitor = base.copy()
    competitor[17] = np.nextafter(competitor[17], np.inf)
    direct = float(direct_pair_l2_norms_upper(candidate, competitor))
    rowwise = float(rowwise_triangle_l2_norms_upper(candidate, competitor))
    assert direct > 0.0
    assert direct < rowwise * 1e-12


def test_candidate_major_batch_shapes_and_pointwise_selection() -> None:
    candidate = np.zeros(512)
    competitors = np.zeros((3, 512))
    competitors[0, 0] = 1.0
    competitors[1, 1:3] = [1.0, -2.0]
    competitors[2, 3:6] = [3.0, 4.0, -5.0]
    activation = np.linspace(-1.0, 1.0, 512)
    pair = direct_pair_difference(candidate, competitors)
    assert pair.absolute_upper.shape == (3, 512)
    norms = np.asarray(direct_pair_l2_norms_upper(candidate, competitors))
    assert norms.shape == (3,)
    block = blockwise_direct_pair_bound(
        candidate, competitors, activation, 32
    )
    assert block.pair_block_norms.shape == (3, 16)
    assert np.asarray(block.radius_upper).shape == (3,)
    holder = global_holder_bounds_from_absolute_upper(
        pair.absolute_upper, activation
    )
    assert np.asarray(holder.selection.value_upper).shape == (3,)
    assert np.asarray(holder.selection.winner).shape == (3,)
    for row, radius in zip(competitors, block.radius_upper, strict=True):
        exact = abs(_exact_dot(candidate - row, activation))
        _assert_float_upper(float(radius), exact)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_every_block_width_contains_adversarial_exact_dot(dtype: object) -> None:
    candidate = np.zeros(512, dtype=np.float64)
    competitor = np.zeros(512, dtype=np.float64)
    activation = np.zeros(512, dtype=np.float64)
    for index in range(512):
        exponent = (index % 31) - 15
        candidate[index] = ((-1.0) ** index) * (index % 7 + 1) * 2.0**exponent
        competitor[index] = (
            candidate[index]
            - ((-1.0) ** (index // 3)) * 2.0 ** (exponent - 20)
        )
        activation[index] = ((-1.0) ** (index // 5)) * (index % 11 + 1) / 16.0
    exact = abs(_exact_dot(candidate - competitor, activation))
    schedule = all_blockwise_direct_pair_bounds(
        candidate, competitor, activation, dtype=dtype
    )
    assert tuple(schedule) == SUPPORTED_BLOCK_WIDTHS
    for width, result in schedule.items():
        assert result.block_width == width
        _assert_float_upper(float(result.radius_upper), exact)
    _assert_float_upper(
        float(width_one_absolute_product_bound(candidate, competitor, activation, dtype=dtype)),
        exact,
    )
    assert float(schedule[1].radius_upper) <= float(schedule[512].radius_upper)


def test_interval_uncertainty_dominates_cancelled_centre_and_stays_sound() -> None:
    candidate = np.ones(512)
    competitor = np.ones(512)
    candidate_radius = np.full(512, 2.0**-20)
    competitor_radius = np.full(512, 2.0**-21)
    activation = np.where(np.arange(512) % 2, -1.0, 1.0)
    bound = float(
        blockwise_direct_pair_bound(
            candidate,
            competitor,
            activation,
            16,
            candidate_radius=candidate_radius,
            competitor_radius=competitor_radius,
        ).radius_upper
    )
    # Adversarial endpoints choose each uncertain pair coefficient to have the
    # activation sign, attaining the componentwise interval maximum.
    exact_endpoint_dot = sum(
        (
            _fraction(float(candidate_radius[index] + competitor_radius[index]))
            * abs(_fraction(float(activation[index])))
            for index in range(512)
        ),
        Fraction(0, 1),
    )
    _assert_float_upper(bound, exact_endpoint_dot)


def test_all_tested_holder_pairs_and_their_minimum_contain_exact_dot() -> None:
    residual = np.asarray([1.0, -2.0, 3.0, -0.25, 2.0**-40])
    activation = np.asarray([-4.0, 0.5, 2.0, 8.0, -2.0**40])
    exact = abs(_exact_dot(residual, activation))
    evaluation = global_holder_bounds_from_absolute_upper(
        np.abs(residual), activation
    )
    assert tuple(evaluation.bounds) == tuple(pair.label for pair in HOLDER_PAIRS)
    for radius in evaluation.bounds.values():
        _assert_float_upper(float(radius), exact)
    _assert_float_upper(float(evaluation.selection.value_upper), exact)


@pytest.mark.parametrize(
    ("residual", "activation", "winner"),
    [
        ([1.0, 0.0, 0.0], [1.0, 1.0, 1.0], "p1_qinf"),
        ([1.0, 1.0, 1.0], [1.0, 0.0, 0.0], "pinf_q1"),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], "p2_q2"),
    ],
)
def test_holder_library_selects_l1_linf_and_l2_adversaries(
    residual: list[float], activation: list[float], winner: str
) -> None:
    evaluation = global_holder_bounds_from_absolute_upper(
        np.abs(np.asarray(residual)), np.asarray(activation)
    )
    assert evaluation.selection.winner == winner


def test_per_block_holder_choice_and_min_of_safe_families_are_sound() -> None:
    residual = np.zeros(512)
    activation = np.zeros(512)
    residual[:128] = 1.0
    activation[0] = 1.0  # p=inf wins this sparse-activation block.
    residual[128] = 1.0
    activation[128:256] = 1.0  # p=1 wins this sparse-residual block.
    residual[256:384] = np.linspace(1.0, 2.0, 128)
    activation[256:384] = residual[256:384]  # p=2 is tight here.
    exact = abs(_exact_dot(residual, activation))
    per_block = per_block_best_holder_bound_from_absolute_upper(
        np.abs(residual), activation, 128
    )
    _assert_float_upper(float(per_block.radius_upper), exact)
    assert set(per_block.winning_pair.tolist()) >= {
        "p1_qinf",
        "p2_q2",
        "pinf_q1",
    }

    l2 = float(lp_norms_upper(residual, 2.0)) * float(
        lp_norms_upper(activation, 2.0)
    )
    width_one = float(
        width_one_absolute_product_bound(
            residual, np.zeros(512), activation
        )
    )
    selection = minimum_of_valid_bounds(
        {"global_l2": np.nextafter(l2, np.inf), "width_one": width_one}
    )
    _assert_float_upper(float(selection.value_upper), exact)
    assert selection.winner == "width_one"


def test_weighted_expert_sum_is_outward() -> None:
    bounds = np.asarray([[1.0, 2.0, 3.0], [2.0**-1000, 4.0, 8.0]])
    weights = np.asarray([0.125, 0.25, 0.5])
    combined = np.asarray(combine_weighted_expert_bounds(bounds, weights))
    for row, radius in zip(bounds, combined, strict=True):
        exact = sum(
            (_fraction(a) * _fraction(b) for a, b in zip(row, weights, strict=True)),
            Fraction(0, 1),
        )
        _assert_float_upper(float(radius), exact)


def test_compact_float_and_log_decoders_are_elementwise_upper() -> None:
    minimum = np.nextafter(0.0, np.inf)
    values = np.asarray(
        [
            0.0,
            minimum,
            2.0**-1022,
            np.nextafter(1.0, np.inf),
            65504.0,
            65505.0,
            1.0e20,
            np.finfo(np.float64).max,
        ]
    )
    f32 = decode_float32_upper(encode_float32_upper(values))
    f16 = decode_float16_upper(encode_float16_upper(values))
    log = decode_log_u16_upper(encode_log_u16_upper(values))
    assert compact_decode_contains(values, f32)
    assert compact_decode_contains(values, f16)
    assert compact_decode_contains(values, log)
    assert np.isposinf(f16[5])
    assert np.isposinf(log[-1])


def test_shared_exponent_decoder_is_upward_across_groups_and_subnormals() -> None:
    values = np.asarray(
        [
            0.0,
            np.nextafter(0.0, np.inf),
            2.0**-900,
            0.1,
            1.0,
            np.nextafter(1.0, np.inf),
            1000.0,
            1.0e100,
            1.0e200,
        ]
    )
    encoded = encode_shared_exponent_u16_upper(values, group_size=3)
    decoded = decode_shared_exponent_u16_upper(encoded)
    assert encoded.codes.dtype == np.uint16
    assert encoded.exponents.dtype == np.int16
    assert encoded.exponents.size == 3
    assert compact_decode_contains(values, decoded)


def test_reserved_log_code_fails_closed_instead_of_decoding() -> None:
    encoding = LogU16Encoding(
        codes=np.asarray([LOG_FINITE_CODE_MAX + 1], dtype=np.uint16),
        original_shape=(1,),
    )
    with pytest.raises(BoundArithmeticError):
        decode_log_u16_upper(encoding)


def test_accounting_includes_group_metadata_padding_and_runtime_pages() -> None:
    projection = project_candidate_major_norm_database(
        vocabulary_rows=17,
        candidates=2,
        experts=3,
        blocks_per_row=4,
        scalar_representation="uint16_shared_exponent",
        shard_rows=8,
        group_size=5,
        header_bytes_per_shard=64,
        checksum_bytes_per_shard=32,
        index_bytes_per_shard=16,
        candidate_index_bytes=24,
    )
    assert projection.value_count == 17 * 2 * 3 * 4
    assert projection.shard_count == 2 * 3 * 3
    assert projection.scale_bytes > 0
    assert projection.overflow_metadata_bytes > 0
    assert projection.padding_bytes >= 0
    assert projection.pages_4k == (projection.total_bytes + PAGE_BYTES - 1) // PAGE_BYTES

    runtime = project_runtime_norm_reads(
        rows_touched=7,
        experts_touched=8,
        blocks_per_row=16,
        scalar_representation="uint16_log_radius",
    )
    assert runtime.logical_value_bytes == 7 * 8 * 16 * 2
    assert runtime.physical_page_bytes == runtime.pages_4k * PAGE_BYTES

    operations = project_pair_norm_build_operations(
        vocabulary_rows=17,
        candidates=2,
        experts=3,
        residual_width=512,
        blocks_per_row=16,
    )
    assert operations.pair_coefficients == 17 * 2 * 3 * 512
    assert operations.block_reductions == 17 * 2 * 3 * 16


def test_invalid_negative_or_nan_inputs_are_rejected() -> None:
    with pytest.raises(BoundArithmeticError):
        cast_nonnegative_upper([-1.0])
    with pytest.raises(BoundArithmeticError):
        encode_log_u16_upper([np.nan])
    with pytest.raises(BoundArithmeticError):
        direct_pair_l2_dot_bound(
            np.zeros(512), np.zeros(512), np.full(512, np.nan)
        )
    with pytest.raises(TypeError):
        holder_bound_from_absolute_upper(
            np.ones(3), np.ones(3), holder_pair("p2_q2"), dtype=np.float16
        )

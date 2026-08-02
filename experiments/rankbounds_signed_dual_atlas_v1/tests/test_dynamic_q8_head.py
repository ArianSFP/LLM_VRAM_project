from __future__ import annotations

from fractions import Fraction

from dynamic_q8_head import (
    FP16_MAX_FINITE_BITS,
    FP16_OVERFLOW_THRESHOLD,
    FP16_POSITIVE_INFINITY_BITS,
    RationalInterval,
    SyntheticQ8Contract,
    analyze_dynamic_q8_block,
    certify_lowest_token_id_winner,
    common_positive_scale_invariance,
    fp16_bits_to_fraction,
    lowest_token_id_argmax,
    possible_amax_indices,
    possible_fp16_scale_values,
    quantize_fraction_with_scale,
    round_fraction_to_fp16_bits,
    round_fraction_to_integer,
    select_exact_amax_index,
)


def test_common_positive_scale_invariance_is_exact_and_preserves_ties() -> None:
    audit = common_positive_scale_invariance(
        [Fraction(3, 2), Fraction(-3, 2), Fraction(1, 4), 0],
        Fraction(7, 3),
    )
    assert audit.invariant
    assert audit.original_ratios == audit.scaled_ratios
    assert audit.original_amax_indices == (0, 1)
    assert audit.scaled_amax_indices == (0, 1)

    zero = common_positive_scale_invariance([0, 0, 0], Fraction(11, 7))
    assert zero.invariant
    assert zero.original_ratios == (0, 0, 0)


def test_fp16_midpoint_ties_select_even_significand() -> None:
    one = 0x3C00
    next_one = one + 1
    following = one + 2
    first_midpoint = (
        fp16_bits_to_fraction(one) + fp16_bits_to_fraction(next_one)
    ) / 2
    second_midpoint = (
        fp16_bits_to_fraction(next_one)
        + fp16_bits_to_fraction(following)
    ) / 2
    assert round_fraction_to_fp16_bits(first_midpoint) == one
    assert round_fraction_to_fp16_bits(second_midpoint) == following

    minimum_subnormal = fp16_bits_to_fraction(1)
    assert round_fraction_to_fp16_bits(minimum_subnormal / 2) == 0
    assert (
        round_fraction_to_fp16_bits(
            minimum_subnormal / 2 + Fraction(1, 1 << 40)
        )
        == 1
    )


def test_fp16_scale_interval_enumerates_both_sides_of_threshold() -> None:
    lower_bits = 0x3C00
    upper_bits = lower_bits + 1
    midpoint = (
        fp16_bits_to_fraction(lower_bits)
        + fp16_bits_to_fraction(upper_bits)
    ) / 2
    epsilon = Fraction(1, 1 << 30)
    scales = possible_fp16_scale_values(
        (midpoint - epsilon) * 127,
        (midpoint + epsilon) * 127,
    )
    assert scales.bits == (lower_bits, upper_bits)
    assert scales.ambiguous

    tied = possible_fp16_scale_values(midpoint * 127, midpoint * 127)
    assert tied.bits == (lower_bits,)


def test_fp16_overflow_threshold_and_integer_saturation() -> None:
    assert (
        round_fraction_to_fp16_bits(
            FP16_OVERFLOW_THRESHOLD - Fraction(1, 1 << 20)
        )
        == FP16_MAX_FINITE_BITS
    )
    assert (
        round_fraction_to_fp16_bits(FP16_OVERFLOW_THRESHOLD)
        == FP16_POSITIVE_INFINITY_BITS
    )

    contract = SyntheticQ8Contract()
    positive = quantize_fraction_with_scale(
        200, 0x3C00, contract=contract
    )
    negative = quantize_fraction_with_scale(
        -200, 0x3C00, contract=contract
    )
    assert (positive.code, positive.rounded_before_clamp) == (127, 200)
    assert (negative.code, negative.rounded_before_clamp) == (-127, -200)
    assert positive.saturated and negative.saturated


def test_integer_threshold_ties_follow_declared_rounding_contract() -> None:
    assert round_fraction_to_integer(Fraction(1, 2), mode="nearest_even") == 0
    assert round_fraction_to_integer(Fraction(3, 2), mode="nearest_even") == 2
    assert round_fraction_to_integer(Fraction(-1, 2), mode="nearest_even") == 0
    assert round_fraction_to_integer(Fraction(-3, 2), mode="nearest_even") == -2
    assert (
        round_fraction_to_integer(
            Fraction(1, 2), mode="half_away_from_zero"
        )
        == 1
    )
    assert (
        round_fraction_to_integer(
            Fraction(-1, 2), mode="half_away_from_zero"
        )
        == -1
    )


def test_ambiguous_code_sets_are_finite_and_stable_coordinates_are_explicit() -> None:
    analysis = analyze_dynamic_q8_block(
        [
            RationalInterval.exact(127),
            RationalInterval(Fraction(49, 100), Fraction(51, 100)),
            RationalInterval(Fraction(-8, 5), Fraction(8, 5)),
        ]
    )
    assert analysis.scales.bits == (0x3C00,)
    assert analysis.coordinate_codes[0].codes == (127,)
    assert analysis.coordinate_codes[1].codes == (0, 1)
    assert analysis.coordinate_codes[2].codes == (-2, -1, 0, 1, 2)
    assert analysis.stable_coordinate_count == 1
    assert analysis.ambiguous_coordinate_count == 2
    assert all(
        isinstance(code, int)
        for result in analysis.coordinate_codes
        for code in result.codes
    )


def test_amax_ties_and_zero_scale_block_are_explicit() -> None:
    tied = [
        RationalInterval.exact(3),
        RationalInterval.exact(-3),
        RationalInterval.exact(2),
    ]
    assert possible_amax_indices(tied) == (0, 1)
    assert select_exact_amax_index([3, -3, 2]) == 0

    zero = analyze_dynamic_q8_block(
        [RationalInterval.exact(0), RationalInterval.exact(0)]
    )
    assert zero.scales.bits == (0,)
    assert all(result.codes == (0,) for result in zero.coordinate_codes)
    assert all(
        result.degenerate_scale_possible for result in zero.coordinate_codes
    )


def test_lowest_token_id_tie_rule_requires_strictness_only_for_lower_ids() -> None:
    assert lowest_token_id_argmax({9: 3, 2: 3, 1: 2}) == 2
    intervals = {
        1: RationalInterval.exact(2),
        2: RationalInterval.exact(3),
        9: RationalInterval.exact(3),
    }
    assert certify_lowest_token_id_winner(2, intervals)
    assert not certify_lowest_token_id_winner(9, intervals)

    lower_id_tie = {
        1: RationalInterval.exact(3),
        2: RationalInterval.exact(3),
    }
    assert not certify_lowest_token_id_winner(2, lower_id_tie)
    assert certify_lowest_token_id_winner(1, lower_id_tie)

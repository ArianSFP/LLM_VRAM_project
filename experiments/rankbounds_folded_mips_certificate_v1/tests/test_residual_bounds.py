from __future__ import annotations

from decimal import Decimal, localcontext
from pathlib import Path
import math
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from holder_bounds import (  # noqa: E402
    HOLDER_PAIRS,
    best_holder_bound,
    blockwise_holder_bound,
    holder_bound,
    per_block_best_holder_bound,
)
from metric_bounds import (  # noqa: E402
    mahalanobis_bound,
    metric_from_log,
    metric_library_bound,
    validate_positive_diagonal,
)
from multi_view_intervals import (  # noqa: E402
    EmptyIntersectionError,
    MarginInterval,
    intersect_interval_arrays,
    intersect_intervals,
    interval_from_center_radius,
)
from residual_pairs import (  # noqa: E402
    blockwise_pair_l2_radius,
    decode_upper_float,
    direct_pair_l2_norm_upper,
    direct_pair_l2_radius,
    distance_formula_pair_l2_upper,
    dot_interval,
    encode_log_radius_upper,
    encode_shared_exponent_upper,
    encode_upper_float,
    nonnegative_add_upper,
    nonnegative_multiply_upper,
    rowwise_l2_radius,
    weighted_radius_sum,
    width_one_absolute_product_radius,
)


def decimal_dot(left: np.ndarray, right: np.ndarray) -> Decimal:
    with localcontext() as context:
        context.prec = 100
        return sum(
            (
                Decimal.from_float(float(a)) * Decimal.from_float(float(b))
                for a, b in zip(left, right, strict=True)
            ),
            Decimal(0),
        )


def decimal_l2(vector: np.ndarray) -> Decimal:
    with localcontext() as context:
        context.prec = 100
        square = sum(
            (
                Decimal.from_float(float(value))
                * Decimal.from_float(float(value))
                for value in vector
            ),
            Decimal(0),
        )
        return square.sqrt()


def assert_upper(actual: Decimal, upper: float) -> None:
    assert not math.isnan(upper)
    assert Decimal.from_float(float(upper)) >= actual


def test_nextafter_arithmetic_is_outward() -> None:
    left = np.float64(0.1)
    right = np.float64(0.2)
    exact_sum = Decimal.from_float(float(left)) + Decimal.from_float(float(right))
    exact_product = (
        Decimal.from_float(float(left)) * Decimal.from_float(float(right))
    )
    assert_upper(exact_sum, float(nonnegative_add_upper(left, right)))
    assert_upper(
        exact_product, float(nonnegative_multiply_upper(left, right))
    )
    assert nonnegative_add_upper(0.0, 0.0) == 0.0
    assert nonnegative_multiply_upper(0.0, np.inf) == 0.0


def test_direct_pair_is_much_tighter_than_rowwise_triangle() -> None:
    candidate = np.array([1.0e6, -1.0e6, 3.0, -7.0])
    competitor = np.array([1.0e6 - 0.25, -1.0e6 + 0.5, 3.0, -7.0])
    activation = np.array([2.0, -3.0, 5.0, 11.0])
    direct = direct_pair_l2_radius(candidate, competitor, activation)
    rowwise = rowwise_l2_radius(candidate, competitor, activation)
    exact_pair = candidate.astype(object) - competitor.astype(object)
    exact_dot = abs(decimal_dot(candidate - competitor, activation))
    assert_upper(exact_dot, direct)
    assert direct < rowwise * 1.0e-5


def test_direct_pair_and_distance_formula_contain_exact_norm() -> None:
    candidate = np.array([2.0**40, -3.5, 7.25, 2.0**-40])
    competitor = np.array([2.0**40 - 1.0, 4.5, -1.25, -2.0**-40])
    difference_decimal = [
        Decimal.from_float(float(a)) - Decimal.from_float(float(b))
        for a, b in zip(candidate, competitor, strict=True)
    ]
    with localcontext() as context:
        context.prec = 100
        exact = sum((value * value for value in difference_decimal), Decimal(0)).sqrt()
    assert_upper(exact, direct_pair_l2_norm_upper(candidate, competitor))
    assert_upper(exact, distance_formula_pair_l2_upper(candidate, competitor))


def test_signed_dot_interval_contains_cancellation() -> None:
    left = np.array([2.0**50, 2.0**50, 1.0, -1.0])
    right = np.array([1.0, -1.0, 0.1, 0.1])
    lower, upper = dot_interval(left, right)
    exact = decimal_dot(left, right)
    assert Decimal.from_float(lower) <= exact <= Decimal.from_float(upper)


def test_all_declared_block_widths_contain_exact_dot() -> None:
    rng = np.random.default_rng(20260730)
    candidate = rng.normal(size=128)
    competitor = candidate + rng.normal(scale=0.01, size=128)
    activation = rng.normal(size=128)
    exact = abs(decimal_dot(candidate - competitor, activation))
    for width in (128, 64, 32, 16, 8, 4, 2, 1):
        assert_upper(
            exact,
            blockwise_pair_l2_radius(
                candidate, competitor, activation, width
            ),
        )


def test_width_one_can_eliminate_block_cauchy_slack() -> None:
    candidate = np.array([1.0, 0.0])
    competitor = np.zeros(2)
    activation = np.array([0.0, 1.0])
    block_two = blockwise_pair_l2_radius(
        candidate, competitor, activation, 2
    )
    width_one = width_one_absolute_product_radius(
        candidate, competitor, activation
    )
    assert block_two >= 1.0
    assert width_one == 0.0


def test_every_holder_pair_contains_exact_dot() -> None:
    vector = np.array([1.5, -2.0, 0.25, 7.0, -3.0])
    activation = np.array([-4.0, 0.5, 9.0, 0.125, 2.0])
    exact = abs(decimal_dot(vector, activation))
    for p, _q in HOLDER_PAIRS:
        assert_upper(exact, holder_bound(vector, activation, p))


@pytest.mark.parametrize(
    ("vector", "activation", "winning_p"),
    [
        (np.array([1.0, 0.0, 0.0]), np.ones(3), 1.0),
        (np.array([1.0, 2.0]), np.array([1.0, 2.0]), 2.0),
        (np.ones(3), np.array([1.0, 0.0, 0.0]), math.inf),
    ],
)
def test_l1_l2_and_linf_adversarial_winners(
    vector: np.ndarray, activation: np.ndarray, winning_p: float
) -> None:
    selection = best_holder_bound(vector, activation)
    assert selection.p == winning_p


def test_per_block_holder_choice_is_sound_and_tighter() -> None:
    vector = np.array([1.0, 0.0, 1.0, 1.0])
    activation = np.array([1.0, 1.0, 1.0, 0.0])
    exact = abs(decimal_dot(vector, activation))
    selected = per_block_best_holder_bound(vector, activation, 2)
    global_best = best_holder_bound(vector, activation)
    assert_upper(exact, selected.bound)
    assert selected.bound <= global_best.bound
    assert selected.winners[0][0] == 1.0
    assert selected.winners[1][0] == math.inf


def test_blockwise_holder_for_each_p_is_sound() -> None:
    vector = np.array([1.0, -2.0, 3.0, -4.0, 5.0])
    activation = np.array([5.0, 4.0, -3.0, -2.0, 1.0])
    exact = abs(decimal_dot(vector, activation))
    for p, _q in HOLDER_PAIRS:
        assert_upper(exact, blockwise_holder_bound(vector, activation, 2, p))


def test_learned_diagonal_metric_recovers_width_one_oracle() -> None:
    residual = np.array([1.0, 4.0, 2.0])
    activation = np.array([9.0, 1.0, 3.0])
    ideal_diagonal = np.abs(activation / residual)
    metric = metric_from_log(
        np.log(ideal_diagonal), metric_id="ideal", enforce_zero_sum_gauge=True
    )
    result = mahalanobis_bound(residual, activation, metric)
    oracle = sum(
        (
            abs(Decimal.from_float(float(v)) * Decimal.from_float(float(x)))
            for v, x in zip(residual, activation, strict=True)
        ),
        Decimal(0),
    )
    assert_upper(oracle, result.bound)
    relative_slack = float(Decimal.from_float(result.bound) / oracle - 1)
    assert relative_slack < 1.0e-12
    assert abs(float(np.sum(metric.log_diagonal))) < 1.0e-14


def test_wrong_metric_remains_sound_but_loose_and_library_selects_tight() -> None:
    residual = np.array([1.0, 4.0, 2.0])
    activation = np.array([9.0, 1.0, 3.0])
    ideal = metric_from_log(
        np.log(np.abs(activation / residual)), metric_id="ideal"
    )
    wrong = metric_from_log(
        -np.log(np.abs(activation / residual)), metric_id="wrong"
    )
    exact = abs(decimal_dot(residual, activation))
    wrong_bound = mahalanobis_bound(residual, activation, wrong)
    assert_upper(exact, wrong_bound.bound)
    selected = metric_library_bound(
        residual, activation, (wrong, ideal)
    )
    assert selected.metric_id == "ideal"
    assert selected.bound < wrong_bound.bound


@pytest.mark.parametrize(
    "metric",
    [
        np.array([1.0, 0.0]),
        np.array([1.0, -1.0]),
        np.array([1.0, np.inf]),
        np.array([1.0, np.nan]),
    ],
)
def test_nonpositive_or_nonfinite_metric_is_rejected(metric: np.ndarray) -> None:
    with pytest.raises(ValueError):
        validate_positive_diagonal(metric)


def test_float32_and_float16_upper_encodings() -> None:
    values = np.array(
        [
            0.0,
            np.nextafter(0.0, 1.0),
            1.0e-8,
            0.1,
            1.00000001,
            65504.0,
            65505.0,
            1.0e100,
            np.inf,
        ]
    )
    for dtype in (np.float32, np.float16):
        encoded = encode_upper_float(values, dtype)
        decoded = decode_upper_float(encoded)
        assert np.all(decoded >= values)
    assert np.isinf(
        decode_upper_float(encode_upper_float(values, np.float16))[6]
    )


def test_uint16_log_radius_encoding_contains() -> None:
    values = np.array(
        [
            0.0,
            np.nextafter(0.0, 1.0),
            2.0**-500,
            0.1,
            1.0,
            3.141592653589793,
            2.0**500,
            np.inf,
        ]
    )
    encoded = encode_log_radius_upper(values)
    decoded = encoded.decode_upper()
    assert encoded.codes.dtype == np.uint16
    assert np.all(decoded >= values)
    assert decoded[0] == 0.0
    assert np.isinf(decoded[-1])


def test_uint16_shared_exponent_encoding_contains_by_block() -> None:
    values = np.array(
        [
            0.0,
            np.nextafter(0.0, 1.0),
            0.1,
            1.0,
            65504.5,
            1.0e100,
            3.0,
            np.inf,
        ]
    )
    encoded = encode_shared_exponent_upper(values, block_size=4)
    decoded = encoded.decode_upper()
    assert encoded.mantissas.dtype == np.uint16
    assert encoded.exponents.dtype == np.int16
    assert np.all(decoded >= values)
    assert decoded[0] == 0.0
    assert np.isinf(decoded[-1])


def test_weighted_expert_radius_uses_absolute_routes() -> None:
    radii = np.array([1.0, 2.0, 3.0])
    weights = np.array([0.5, -2.0, 0.0])
    result = weighted_radius_sum(radii, weights)
    assert result >= 4.5


def test_interval_intersection_tightens_and_records_active_sources() -> None:
    intervals = (
        MarginInterval(-10.0, 10.0, "output_head"),
        MarginInterval(1.0, 9.0, "correction"),
        MarginInterval(2.0, 4.0, "minimax"),
    )
    result = intersect_intervals(intervals)
    assert result.interval.lower == 2.0
    assert result.interval.upper == 4.0
    assert result.active_lower_source == "minimax"
    assert result.active_upper_source == "minimax"
    assert result.interval.contains(3.0)


def test_negative_width_scalar_intersection_is_blocking() -> None:
    with pytest.raises(EmptyIntersectionError):
        intersect_intervals(
            (
                MarginInterval(0.0, 1.0, "first"),
                MarginInterval(2.0, 3.0, "second"),
            )
        )


def test_array_intersection_tracks_per_pair_active_factor() -> None:
    result = intersect_interval_arrays(
        {
            "svd": (
                np.array([-5.0, 1.0, 0.0]),
                np.array([8.0, 9.0, 3.0]),
            ),
            "minimax": (
                np.array([-2.0, 0.0, 2.0]),
                np.array([7.0, 4.0, 5.0]),
            ),
            "candidate": (
                np.array([-3.0, 2.0, 1.0]),
                np.array([6.0, 6.0, 4.0]),
            ),
        }
    )
    assert np.array_equal(result.lower, np.array([-2.0, 2.0, 2.0]))
    assert np.array_equal(result.upper, np.array([6.0, 4.0, 3.0]))
    assert result.active_lower_source.tolist() == [
        "minimax",
        "candidate",
        "minimax",
    ]
    assert result.active_upper_source.tolist() == [
        "candidate",
        "minimax",
        "svd",
    ]


def test_negative_width_array_intersection_is_blocking() -> None:
    with pytest.raises(EmptyIntersectionError):
        intersect_interval_arrays(
            {
                "left": (np.array([0.0]), np.array([1.0])),
                "right": (np.array([2.0]), np.array([3.0])),
            }
        )


def test_center_radius_interval_is_outward_and_equality_ambiguous() -> None:
    interval = interval_from_center_radius(0.3, 0.2, source="factor")
    exact_lower = Decimal.from_float(0.3) - Decimal.from_float(0.2)
    exact_upper = Decimal.from_float(0.3) + Decimal.from_float(0.2)
    assert Decimal.from_float(interval.lower) <= exact_lower
    assert Decimal.from_float(interval.upper) >= exact_upper
    point = MarginInterval(1.0, 1.0, "point")
    assert point.contains(1.0)

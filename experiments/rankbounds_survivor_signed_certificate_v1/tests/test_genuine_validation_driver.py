from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from genuine_validation import (  # noqa: E402
    MIN_SUBNORMAL,
    add_signed_centres_errors,
    deployed_cascade_accounting,
    model_survivor_direct_d_payload,
    nonnegative_matmul_upper,
    nonnegative_sum_upper,
    scale_signed_centre_error,
    signed_matvec_centre_error,
    signed_reduction_error_upper,
    write_stage_contract,
    write_csv,
)


def _fraction(value: float) -> Fraction:
    numerator, denominator = float(value).as_integer_ratio()
    return Fraction(numerator, denominator)


def test_nonnegative_sum_upper_contains_exact_binary_sum() -> None:
    values = np.asarray([2.0**-1074, 2.0**-1074, 0.1, 0.2, 1e100], dtype=np.float64)
    exact = sum((_fraction(value) for value in values), Fraction())
    observed = float(nonnegative_sum_upper(values))
    assert _fraction(observed) >= exact


def test_nonnegative_matmul_upper_contains_exact_binary_products() -> None:
    left = np.asarray([[0.1, 2.0**-1022, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    right = np.asarray([[7.0, 8.0], [9.0, 10.0], [0.2, 12.0]], dtype=np.float64)
    observed = nonnegative_matmul_upper(left, right)
    for row in range(left.shape[0]):
        for column in range(right.shape[1]):
            exact = sum(
                (_fraction(left[row, inner]) * _fraction(right[inner, column]) for inner in range(left.shape[1])),
                Fraction(),
            )
            assert _fraction(float(observed[row, column])) >= exact


def test_signed_reduction_error_includes_absolute_underflow_allowance() -> None:
    error = float(signed_reduction_error_upper(np.asarray(0.0), 7))
    assert error >= 7 * float(MIN_SUBNORMAL)


def test_signed_matvec_audit_interval_contains_exact_fraction_result() -> None:
    matrix = np.asarray(
        [[0.1, -0.2, 2.0**-1022], [1e100, -1e100, 3.0]], dtype=np.float64
    )
    vector = np.asarray([0.3, 0.4, 2.0**-52], dtype=np.float64)
    centre, error = signed_matvec_centre_error(matrix, vector)
    for row in range(matrix.shape[0]):
        exact = sum(
            (_fraction(matrix[row, column]) * _fraction(vector[column]) for column in range(vector.size)),
            Fraction(),
        )
        assert _fraction(float(centre[row] - error[row])) <= exact
        assert _fraction(float(centre[row] + error[row])) >= exact


def test_weighted_route_audit_accumulation_contains_adversarial_cancellation() -> None:
    first = np.asarray([1e100, 2.0**-1074], dtype=np.float64)
    second = np.asarray([-1e100, 2.0**-1074], dtype=np.float64)
    zero = np.zeros(2, dtype=np.float64)
    first_scaled, first_error = scale_signed_centre_error(first, zero, 0.5)
    second_scaled, second_error = scale_signed_centre_error(second, zero, 0.5)
    centre, radius = add_signed_centres_errors(
        first_scaled, first_error, second_scaled, second_error
    )
    exact = [
        _fraction(first[index]) * _fraction(0.5)
        + _fraction(second[index]) * _fraction(0.5)
        for index in range(2)
    ]
    for index in range(2):
        assert _fraction(float(centre[index] - radius[index])) <= exact[index]
        assert _fraction(float(centre[index] + radius[index])) >= exact[index]


def test_csv_writer_accepts_stable_union_schema(tmp_path: Path) -> None:
    path = tmp_path / "union.csv"
    write_csv(path, [{"a": 1}, {"a": 2, "b": 3}])
    text = path.read_text("utf-8")
    assert text.splitlines()[0] == "a,b"
    assert text.splitlines()[1] == "1,"
    assert text.splitlines()[2] == "2,3"


def test_survivor_direct_d_payload_model_is_conservative_and_strict() -> None:
    at_declared_p95 = model_survivor_direct_d_payload(128.0)
    assert at_declared_p95["model_stage"] == "complete_nested_D6"
    assert at_declared_p95["modeled_p95_survivor_count"] == 128
    assert at_declared_p95["per_expert_d6_runtime_bytes_page_rounded"] == 4096
    assert at_declared_p95["modeled_p95_survivor_direct_d_bytes"] == 4 * 2**20
    assert at_declared_p95["complete_selected_final_down_q8_0_repair_bytes"] == 8_912_896
    assert at_declared_p95["survivor_direct_d_payload_below_complete_repair"] is True

    too_many = model_survivor_direct_d_payload(272.0)
    assert too_many["modeled_p95_survivor_direct_d_bytes"] == 8_912_896
    assert too_many["survivor_direct_d_payload_below_complete_repair"] is False


def test_survivor_direct_d_payload_rounds_fractional_p95_up() -> None:
    modeled = model_survivor_direct_d_payload(128.01)
    assert modeled["modeled_p95_survivor_count"] == 129


def test_deployed_cascade_charges_incremental_active_rows_and_stops() -> None:
    labels = ("D4", "DS4", "D6")
    survivors = {"D4": [20], "DS4": [], "D6": []}
    incremental = {
        10: {"D4": 100, "DS4": 20, "D6": 30},
        20: {"D4": 100, "DS4": 20, "D6": 30},
    }
    rows, total = deployed_cascade_accounting(
        [10, 20], labels, survivors, incremental
    )
    assert rows["D4"]["runtime_incremental_logical_bytes"] == 200
    assert rows["DS4"]["runtime_incremental_logical_bytes"] == 20
    assert rows["DS4"]["runtime_cumulative_logical_bytes"] == 220
    assert rows["D6"]["runtime_stage_executed"] is False
    assert rows["D6"]["runtime_incremental_logical_bytes"] == 0
    assert total == 220


def test_deployed_cascade_rejects_survivor_growth() -> None:
    with np.testing.assert_raises_regex(ValueError, "survivor set grew"):
        deployed_cascade_accounting(
            [10],
            ("D4",),
            {"D4": [10, 20]},
            {10: {"D4": 100}},
        )


def test_stage_contract_binds_executing_driver_sha(tmp_path: Path) -> None:
    driver_sha = "a" * 64
    write_stage_contract(
        tmp_path,
        "stage",
        {"status": "complete"},
        executing_driver_sha256=driver_sha,
    )
    summary = json.loads((tmp_path / "runs/stage/summary.json").read_text("utf-8"))
    provenance = json.loads(
        (tmp_path / "runs/stage/provenance.json").read_text("utf-8")
    )
    assert summary["executing_driver_sha256"] == driver_sha
    assert provenance["executing_driver_sha256"] == driver_sha

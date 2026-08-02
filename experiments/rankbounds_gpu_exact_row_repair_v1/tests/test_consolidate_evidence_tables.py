from __future__ import annotations

from src.consolidate_evidence_tables import (
    build_cache_rows,
    build_gate_rows,
    build_rounding_rows,
    build_trace_rows,
    build_zero_failure_rows,
)
from src.reporting import COMMON_COLUMNS


def test_consolidated_row_counts_and_common_schema() -> None:
    tables = {
        "gate": build_gate_rows(),
        "cache": build_cache_rows(),
        "trace": build_trace_rows(),
        "rounding": build_rounding_rows(),
        "failure": build_zero_failure_rows(),
    }
    assert {name: len(rows) for name, rows in tables.items()} == {
        "gate": 69,
        "cache": 7,
        "trace": 70,
        "rounding": 8,
        "failure": 1,
    }
    for rows in tables.values():
        assert rows
        assert all(set(COMMON_COLUMNS) <= set(row) for row in rows)
        assert all(row["status"] != "UNAVAILABLE_NOT_RUN" for row in rows)


def test_zero_failure_row_is_status_not_fabricated_reproduction() -> None:
    row = build_zero_failure_rows()[0]
    assert row["status"] == "AUDITED_ZERO_FAILURES"
    assert row["failure_id"] == "NONE_ZERO_FAILURES"
    assert row["centre"] == "not_applicable_no_failure"
    assert row["containment_failures"] == 0
    assert row["continuous_false_seals"] == 0


def test_rounding_rows_cover_required_edge_classes() -> None:
    rows = build_rounding_rows()
    cases = {row["case_id"] for row in rows}
    assert {"positive_zero", "negative_zero", "smallest_positive_subnormal"} <= cases
    assert {"ties_even_one", "ties_odd_nextafter_one"} <= cases
    assert {"positive_infinity", "negative_infinity", "positive_zero_ftz"} <= cases
    assert all(row["containment_status"] == "pass" for row in rows)

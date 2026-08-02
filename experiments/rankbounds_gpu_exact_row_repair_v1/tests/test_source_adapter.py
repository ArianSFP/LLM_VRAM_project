from __future__ import annotations

from pathlib import Path
import sys


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from source_adapter import (  # noqa: E402
    EXPECTED_TRACE_MANIFEST_SHA256,
    audit_backend_orders,
    authenticate_trace,
    verify_instrumentation_equivalence,
)


def test_authenticated_smoke_trace_counts_hashes_and_replay_inputs() -> None:
    trace = authenticate_trace()
    assert trace.manifest_sha256 == EXPECTED_TRACE_MANIFEST_SHA256
    assert trace.authentication["callback_tensor_records"] == 174
    assert trace.authentication["callback_payload_bytes"] == 21_111_260
    assert trace.authentication["replay_input_records"] == 5
    assert trace.authentication["replay_input_payload_bytes"] == 5_152
    assert trace.authentication["dropped_records"] == 0


def test_instrumentation_facts_are_exact_and_enabled_payloads_recomputed() -> None:
    result = verify_instrumentation_equivalence(authenticate_trace())
    assert result["status"] == "pass"
    assert result["comparison_count"] == result["exact_comparison_count"] == 15
    assert result["maximum_absolute_error"] == 0.0
    assert result["maximum_relative_error"] == 0.0
    assert result["maximum_ulp"] == 0
    assert result["dropped_records"] == 0
    assert result["raw_payload_comparisons_recomputed"] == 7


def test_route_and_residual_orders_reproduce_every_stored_word() -> None:
    result = audit_backend_orders(authenticate_trace())
    assert result["status"] == "pass"
    assert [row["layer"] for row in result["rows"]] == [38, 39]
    for row in result["rows"]:
        assert row["route_multiply_exact"] is True
        assert row["route_add_nodes_exact"] == 7
        assert row["shared_add_exact"] is True
        assert row["residual_add_exact"] is True
        assert row["target_stored_dtype"] == "float32"


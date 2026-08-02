from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

import baseline_reproduction as baseline  # noqa: E402


def _pair(
    *,
    sequence: str,
    position: int,
    candidate: int,
    competitor: int,
    clear: bool,
) -> dict[str, object]:
    return {
        "trace_sha": "trace",
        "sequence": sequence,
        "token_position": str(position),
        "candidate": str(candidate),
        "competitor": str(competitor),
        "_clear": clear,
    }


def test_even_median_uses_two_central_pair_rows() -> None:
    assert baseline.median_even([4.0, 1.0, 3.0, 2.0]) == 2.5


def test_token_clear_requires_both_distinct_competitors() -> None:
    rows = [
        _pair(sequence="a", position=0, candidate=10, competitor=20, clear=True),
        _pair(sequence="a", position=0, candidate=10, competitor=21, clear=True),
        _pair(sequence="a", position=1, candidate=11, competitor=22, clear=True),
        _pair(sequence="a", position=1, candidate=11, competitor=23, clear=False),
    ]
    assert baseline.aggregate_two_competitor_tokens(rows, clear_field="_clear") == {
        "pairs": 4,
        "pair_clear": 3,
        "tokens": 2,
        "token_clear": 1,
    }


def test_duplicate_competitor_fails_closed() -> None:
    rows = [
        _pair(sequence="a", position=0, candidate=10, competitor=20, clear=True),
        _pair(sequence="a", position=0, candidate=10, competitor=20, clear=True),
    ]
    with pytest.raises(baseline.BaselineFailure, match="duplicate_competitor"):
        baseline.aggregate_two_competitor_tokens(rows, clear_field="_clear")


def test_missing_competitor_row_fails_closed() -> None:
    rows = [_pair(sequence="a", position=0, candidate=10, competitor=20, clear=True)]
    with pytest.raises(baseline.BaselineFailure, match="bad_competitor_count"):
        baseline.aggregate_two_competitor_tokens(rows, clear_field="_clear")


def test_boolean_parser_rejects_truthy_non_boolean_text() -> None:
    with pytest.raises(baseline.BaselineFailure, match="invalid_boolean"):
        baseline.parse_bool("yes", field="flag")


def test_nonfinite_float_fails_closed() -> None:
    with pytest.raises(baseline.BaselineFailure, match="nonfinite_float"):
        baseline.parse_float("nan", field="value")


def test_test_shard_path_is_rejected() -> None:
    trace_root = REPO_ROOT / "experiments" / "rankbounds_token_certification_v1"
    forbidden = (
        trace_root
        / "traces"
        / "pilot_128_q8_contract_20260730"
        / "code_test_01__offset_000"
        / "tensors.bin"
    )
    with pytest.raises(baseline.BaselineFailure, match="test_payload_access_forbidden"):
        baseline.assert_no_test_payload_path(forbidden, trace_root=trace_root)


def test_allow_list_contains_no_test_shard_descendant() -> None:
    reader = baseline.EvidenceReader(
        REPO_ROOT / "experiments" / "rankbounds_affine_certificate_v1",
        REPO_ROOT / "experiments" / "rankbounds_token_certification_v1",
    )
    for name in baseline.EVIDENCE_SPECS:
        path = reader.path_for(name)
        baseline.assert_no_test_payload_path(path, trace_root=reader.roots["trace"])


def test_metric_csv_schema_is_complete_and_deterministic() -> None:
    row = baseline.metric_row(
        1,
        "metric",
        {"b": 2, "a": 1},
        {"a": 1, "b": 2},
        evidence=("one",),
        evidence_grade="provenance",
    )
    first = baseline.render_metrics_csv([row])
    second = baseline.render_metrics_csv([row])
    assert first == second
    assert first.splitlines()[0].split(",") == baseline.METRIC_COLUMNS
    assert row["status"] == "pass"


def test_canonical_json_rejects_nan() -> None:
    with pytest.raises(ValueError):
        baseline.canonical_json({"value": float("nan")})


def test_full_baseline_recomputation_is_exact_and_test_closed() -> None:
    result = baseline.compute_baseline(REPO_ROOT)
    assert result["status"] == "pass"
    assert result["baseline_gate_passed"] is True
    assert result["facts_passed"] == 10
    assert result["facts_failed"] == 0
    assert result["test_opened"] is False
    assert result["test_payload_files_read"] == 0
    assert result["details"]["validation_rank64_geometry"] == {
        "rows": 64,
        "tokens": 32,
        "G_cs": 28.231983363234505,
        "G_cancel": 2.2000149383344887,
        "G_total": 61.60540702076942,
    }
    assert result["details"]["validation_rank64_oracles"][
        "oracle_0_global_cauchy"
    ]["token_clear"] == 3
    assert result["details"]["validation_rank64_oracles"][
        "oracle_1_exact_absolute_experts"
    ]["token_clear"] == 31
    assert result["details"]["validation_rank64_oracles"][
        "oracle_2_signed_expert_aggregation"
    ]["token_clear"] == 31
    assert result["details"]["width_one"]["token_clear"] == 14
    assert result["details"]["shared_affine_core"]["selected"]["token_clear"] == 0
    assert result["details"]["soundness"]["containment_failures"] == 0
    assert all(not item["test_payload"] for item in result["evidence_access_log"])


def test_result_summary_serialization_is_repeatable() -> None:
    result = baseline.compute_baseline(REPO_ROOT)
    summary = {
        "status": result["status"],
        "facts_passed": result["facts_passed"],
        "details": result["details"],
    }
    assert baseline.canonical_json(summary) == baseline.canonical_json(
        json.loads(baseline.canonical_json(summary))
    )

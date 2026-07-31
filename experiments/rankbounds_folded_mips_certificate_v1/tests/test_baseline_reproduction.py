from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = WORK_DIR / "src" / "baseline_reproduction.py"

SPEC = importlib.util.spec_from_file_location("folded_mips_baseline_reproduction", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
baseline = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = baseline
SPEC.loader.exec_module(baseline)


def test_boolean_parser_is_fail_closed() -> None:
    assert baseline.parse_bool("True", field="x") is True
    assert baseline.parse_bool("False", field="x") is False
    with pytest.raises(baseline.BaselineFailure):
        baseline.parse_bool("", field="x")
    with pytest.raises(baseline.BaselineFailure):
        baseline.parse_bool("false", field="x")
    with pytest.raises(baseline.BaselineFailure):
        baseline.parse_bool(0, field="x")


def test_linear_quantile_matches_declared_payload_contract() -> None:
    values = [36864] * 26 + [39936] * 5 + [100864]
    assert baseline.median(values) == 36864.0
    assert baseline.linear_quantile(values, 0.95) == 39936.0
    assert baseline.linear_quantile(values, 0.0) == 36864.0
    assert baseline.linear_quantile(values, 1.0) == 100864.0


def test_trace_allowlist_contains_only_aggregate_metadata() -> None:
    assert baseline.ALLOWED_TRACE_METADATA_PATHS == {
        "corpus/split_manifest.json",
        "traces/pilot_128_q8_contract_20260730/capture_set.json",
    }
    forbidden_suffixes = {
        "manifest.json",
        "tensors.bin",
        "tensors.jsonl",
        "final_logits.f32",
        "final_logits.jsonl",
        "greedy_targets.jsonl",
    }
    for relative in baseline.ALLOWED_TRACE_METADATA_PATHS:
        assert "__offset_" not in relative
        assert Path(relative).name not in forbidden_suffixes


def test_work_dir_guard_rejects_wrong_experiment(tmp_path: Path) -> None:
    with pytest.raises(baseline.BaselineFailure):
        baseline.validate_work_dir(REPO_ROOT, tmp_path)


def test_real_hash_pinned_evidence_reproduces_all_twelve_facts() -> None:
    baseline.validate_work_dir(REPO_ROOT, WORK_DIR)
    evidence, inventory = baseline.load_pinned_evidence(REPO_ROOT)
    assert set(evidence) == set(baseline.EVIDENCE_SPECS)
    assert set(inventory) == set(baseline.EVIDENCE_SPECS)
    summary = baseline.aggregate_baseline(
        evidence,
        source_commit=baseline.SOURCE_COMMIT,
    )
    assert summary["status"] == "pass"
    assert summary["baseline_gate_passed"] is True
    assert summary["facts_passed"] == 12
    assert summary["facts_failed"] == 0
    assert summary["test_opened"] is False
    assert summary["test_payload_files_read"] == 0
    assert [fact["fact_id"] for fact in summary["facts"]] == list(range(1, 13))
    assert all(fact["status"] == "pass" for fact in summary["facts"])
    assert summary["headline"]["containment_failures"] == 0
    assert summary["headline"]["false_certificates"] == 0
    assert summary["headline"]["grade_b2_certificates"] == 0


def test_source_commit_is_frozen() -> None:
    evidence, _ = baseline.load_pinned_evidence(REPO_ROOT)
    with pytest.raises(baseline.BaselineFailure) as caught:
        baseline.aggregate_baseline(evidence, source_commit="0" * 40)
    assert caught.value.code == "source_commit_mismatch"


def test_csv_header_contracts_are_explicit() -> None:
    evidence, inventory = baseline.load_pinned_evidence(REPO_ROOT)
    del evidence
    for name, required in baseline.REQUIRED_COLUMNS.items():
        observed = set(inventory[name]["csv_columns"])
        assert required <= observed

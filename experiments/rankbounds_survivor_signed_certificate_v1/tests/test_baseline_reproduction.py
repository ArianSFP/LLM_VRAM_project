from __future__ import annotations

import sys
from pathlib import Path


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
SOURCE_DIR = REPO_ROOT / "experiments" / "rankbounds_folded_mips_certificate_v1"
TRACE_DIR = REPO_ROOT / "experiments" / "rankbounds_token_certification_v1"
sys.path.insert(0, str(WORK_DIR / "src"))

from baseline_reproduction import reproduce  # noqa: E402


def _by_metric(facts: list[dict]) -> dict[str, dict]:
    return {fact["metric"]: fact for fact in facts}


def test_all_requested_baseline_facts_reproduce() -> None:
    facts, provenance = reproduce(SOURCE_DIR, TRACE_DIR)
    assert len(facts) == 11
    assert all(fact["status"] == "pass" for fact in facts)
    assert set(provenance) == {
        "trace_split", "capture_set", "source_baseline", "direct_pair_summary",
        "direct_pair_table", "factor_summary", "final_soundness",
    }


def test_corpus_and_split_are_whole_sequence_isolated() -> None:
    facts, _ = reproduce(SOURCE_DIR, TRACE_DIR)
    metrics = _by_metric(facts)
    assert metrics["corpus_counts"]["observed"] == {
        "train": {"sequences": 8, "positions": 64},
        "validation": {"sequences": 4, "positions": 32},
        "test": {"sequences": 4, "positions": 32},
    }
    assert metrics["whole_sequence_split_isolation"]["observed"]["cross_split_overlap"] == 0


def test_affected_prior_metrics_reproduce_but_are_grade_b_oracles() -> None:
    facts, _ = reproduce(SOURCE_DIR, TRACE_DIR)
    metrics = _by_metric(facts)
    l2 = metrics["previous_aggregate_correction_direct_pair_l2"]
    width1 = metrics["previous_aggregate_correction_width_one"]
    oracle = metrics["exact_activation_contracted_residual_oracle"]
    assert l2["observed"]["certificates"] == 3
    assert l2["observed"]["maximum_survivors"] == 1293
    assert width1["observed"]["certificates"] == 12
    assert width1["observed"]["maximum_survivors"] == 95
    assert oracle["observed"] == {"conditional_clearance": 1.0, "deployable": False}
    assert l2["evidence_grade"] == "GRADE_B_activation_contracted_oracle"
    assert width1["evidence_grade"] == "GRADE_B_activation_contracted_oracle"


def test_test_payload_is_not_an_input() -> None:
    facts, provenance = reproduce(SOURCE_DIR, TRACE_DIR)
    unopened = _by_metric(facts)["new_method_test_unopened"]["observed"]
    assert unopened == {"test_opened": False, "test_payload_files_read": 0}
    trace_paths = {Path(record["path"]).name for record in provenance.values()
                   if record["access_class"] == "aggregate_metadata_only"}
    assert trace_paths == {"split_manifest.json", "capture_set.json"}

from __future__ import annotations

import sys
from pathlib import Path

import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = WORK_DIR.parents[1]
SOURCE_DIR = REPO_ROOT / "experiments" / "rankbounds_folded_mips_certificate_v1"
DUAL_SOURCE_DIR = REPO_ROOT / "experiments" / "rankbounds_signed_dual_atlas_v1"
sys.path.insert(0, str(WORK_DIR / "src"))

from evidence_audit import (  # noqa: E402
    CORRECTED_GRADE,
    EvidenceAuditFailure,
    reclassify_source_tables,
    reject_unavailable_deployable_inputs,
    scan_source_uses,
)


def test_grade_b2_input_guard_accepts_runtime_available_contract() -> None:
    reject_unavailable_deployable_inputs(
        {
            "h0": [1.0], "x_e": [[2.0]], "routing_weights": [0.5],
            "selected_experts": [7], "shadow_candidate_ids": [42],
        }
    )


@pytest.mark.parametrize(
    "key", [
        "full_hidden", "direct_full_hidden", "correction_hidden",
        "exact_final_residual_correction", "target_logits",
    ]
)
def test_grade_b2_input_guard_rejects_unavailable_or_target_inputs(key: str) -> None:
    with pytest.raises(EvidenceAuditFailure, match=key):
        reject_unavailable_deployable_inputs({"nested": {key: [1.0]}})


def test_source_scan_finds_exact_correction_derivation_and_runtime_use() -> None:
    rows = scan_source_uses(
        (SOURCE_DIR / "src", DUAL_SOURCE_DIR / "src"), REPO_ROOT
    )
    assert any(
        row["source_file"].endswith("genuine_bound_pilot.py")
        and row["source_line"] == 64
        and "full_hidden_minus_base_hidden" in row["matched_terms"]
        for row in rows
    )
    assert any(
        row["source_file"].endswith("genuine_bound_pilot.py")
        and row["source_line"] == 138
        and row["use_class"] == "forbidden_validation_runtime_vector"
        for row in rows
    )


def test_all_primary_affected_rows_are_reclassified_as_oracle() -> None:
    rows = reclassify_source_tables(SOURCE_DIR)
    assert len(rows) > 100
    assert {row["corrected_label"] for row in rows} == {CORRECTED_GRADE}
    assert any(
        row["source_table"].endswith("bound_family_selection.csv")
        and row["bound_family"] == "direct_pair_l2"
        and '"grade_b2_certificates":"3"' in row["affected_headline_metrics"]
        for row in rows
    )
    assert any(
        row["source_table"].endswith("certification_by_rank.csv")
        and row["bound_family"] == "exact_activation_contracted_residual_abs_oracle"
        for row in rows
    )


def test_emitted_audit_schema_includes_required_identifiers() -> None:
    rows = reclassify_source_tables(SOURCE_DIR)[:2]
    required = {
        "run_id", "source_commit", "model_sha", "trace_sha", "split",
        "sequence", "token_position", "candidate", "competitor", "expert",
        "evidence_grade", "factorisation", "rank", "bound_family",
        "full_vocabulary_status", "containment_status", "source_row",
    }
    assert required.issubset(rows[0])

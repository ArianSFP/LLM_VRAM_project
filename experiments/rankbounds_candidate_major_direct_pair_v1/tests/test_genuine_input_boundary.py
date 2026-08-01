from __future__ import annotations

import dataclasses
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from genuine_inputs import AuditToken, DeploymentToken


def test_deployment_token_has_no_oracle_or_target_fields() -> None:
    fields = {field.name for field in dataclasses.fields(DeploymentToken)}
    forbidden = {
        "full_hidden",
        "direct_full_hidden",
        "correction_hidden",
        "exact_final_residual_correction",
        "target",
        "target_token",
        "target_logits",
    }
    assert not fields.intersection(forbidden)
    assert "exact_scores" not in fields


def test_audit_token_is_structurally_separate() -> None:
    fields = {field.name for field in dataclasses.fields(AuditToken)}
    assert "exact_scores" in fields
    assert "selected_experts" not in fields


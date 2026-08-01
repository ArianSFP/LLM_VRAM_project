from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest


WORK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK_DIR / "src"))

from frozen_test_runner import (
    FrozenRunnerFailure,
    _coarse_logical_bytes,
    assert_deployment_boundary,
    preflight,
)


def _allowed_token() -> SimpleNamespace:
    return SimpleNamespace(
        split="validation",
        sequence="s",
        position=0,
        trace_sha="a" * 64,
        candidate=1,
        h0=np.zeros(1),
        h0_radius=np.zeros(1),
        selected_experts=np.zeros(8),
        routing_weights=np.zeros(8),
        activations=np.zeros((8, 1)),
        base_scores=np.zeros(1),
        base_error=np.zeros(1),
    )


def test_deployment_boundary_rejects_exact_route_and_hidden_inputs() -> None:
    assert_deployment_boundary(_allowed_token())
    token = _allowed_token()
    token.correction_hidden = np.ones(1)
    with pytest.raises(FrozenRunnerFailure, match="evidence boundary"):
        assert_deployment_boundary(token)
    token = _allowed_token()
    token.route_centres = np.ones(1)
    with pytest.raises(FrozenRunnerFailure, match="evidence boundary"):
        assert_deployment_boundary(token)


def test_norm_only_coarse_accounting_excludes_vocabulary_base_scores() -> None:
    selection = {"selected_norm_encoding": "FLOAT32_UPWARD"}
    observed = _coarse_logical_bytes(selection, 1)
    assert observed == (248_320 - 1) * 8 * 4
    assert observed == 7_946_208
    assert _coarse_logical_bytes({"selected_norm_encoding": "FLOAT16_UPWARD"}, 1) == 3_973_104


def test_preflight_authenticates_dependencies_without_trace_discovery() -> None:
    result = preflight(WORK_DIR)
    assert result["ready"]
    assert result["test_payload_reads"] == 0
    assert result["trace_payload_discovery_performed"] is False


def test_source_adapter_defers_exact_route_effects_to_post_decision_audit() -> None:
    source = (WORK_DIR / "src/frozen_test_runner.py").read_text(encoding="utf-8")
    assert "Exact route effects are intentionally deferred" in source
    assert "post-decision audit" in source
    assert 'namespace["load_genuine_test_inputs"] = _deployment_only_test_inputs' in source


def test_pinned_runner_accepts_the_reported_h0_fixed_path() -> None:
    source = (WORK_DIR / "src/frozen_test_runner.py").read_text(encoding="utf-8")
    assert 'f"H0:{width}->D4->D6->DEXACT"' in source

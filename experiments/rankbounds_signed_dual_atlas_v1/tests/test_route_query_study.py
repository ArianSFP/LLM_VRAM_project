from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dual_reference import IntervalVector
from route_query_study import (
    MODEL_SHA256,
    require_genuine_dual_pass,
    route_query_identity_interval,
    route_signature_payload,
    route_signature_sha256,
)


def _interval(
    values: list[float] | np.ndarray,
    radius: float = 0.0,
    method: str = "test",
) -> IntervalVector:
    center = np.asarray(values, dtype=np.float64)
    return IntervalVector(
        center,
        np.full(center.shape, radius, dtype=np.float64),
        method,
    )


def _identity_case() -> dict[str, object]:
    folded = _interval([1.0, 0.0, 0.0])
    h0 = _interval([0.0, 0.0, 0.0])
    activations = np.array([[1.0, 0.0], [0.0, 1.0]])
    weights = (1.0, 1.0)
    t_first = _interval([1.0, 0.0])
    t_second = _interval([0.0, 2.0])
    full = _interval([3.0, 0.0, 0.0])
    return {
        "folded_row": folded,
        "h0": h0,
        "full_hidden": full,
        "routing_weights": weights,
        "activations": activations,
        "t_rows_in_route_order": (t_first, t_second),
    }


def test_formal_blockwise_and_direct_route_identity_overlap() -> None:
    result = route_query_identity_interval(**_identity_case())
    assert result.identity_contained
    assert result.formal_blockwise_overlap
    assert result.formal_direct_overlap
    assert result.blockwise_direct_overlap
    assert result.query_center.shape == (7,)
    assert result.feature_center.shape == (7,)
    assert abs(result.formal_center - 3.0) < 1e-15
    assert abs(result.direct_center - 3.0) < 1e-15


def test_interval_uncertainties_are_not_cancelled() -> None:
    case = _identity_case()
    case["h0"] = _interval([0.0, 0.0, 0.0], 1e-12)
    case["full_hidden"] = _interval([3.0, 0.0, 0.0], 1e-12)
    case["t_rows_in_route_order"] = (
        _interval([1.0, 0.0], 1e-12),
        _interval([0.0, 2.0], 1e-12),
    )
    result = route_query_identity_interval(**case)
    assert result.identity_contained
    assert result.formal_radius > 0.0
    assert result.direct_radius > 0.0


def test_silent_expert_reordering_breaks_identity_and_fails_closed() -> None:
    case = _identity_case()
    first, second = case["t_rows_in_route_order"]
    case["t_rows_in_route_order"] = (second, first)
    result = route_query_identity_interval(**case)
    assert result.formal_blockwise_overlap
    assert not result.formal_direct_overlap
    assert not result.blockwise_direct_overlap
    assert not result.identity_contained


def test_route_signature_commits_to_captured_expert_order() -> None:
    base = SimpleNamespace(
        selected_experts=np.array([3, 7, 11, 13, 17, 19, 23, 29]),
        routing_weights=np.array(
            [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04],
            dtype=np.float32,
        ),
        trace_manifest_sha256="a" * 64,
        trace_payload_sha256="b" * 64,
    )
    permuted = SimpleNamespace(
        selected_experts=np.array([7, 3, 11, 13, 17, 19, 23, 29]),
        routing_weights=base.routing_weights,
        trace_manifest_sha256=base.trace_manifest_sha256,
        trace_payload_sha256=base.trace_payload_sha256,
    )
    assert route_signature_payload(base)["expert_ids_in_captured_order"][:2] == [
        3,
        7,
    ]
    assert route_signature_sha256(base) != route_signature_sha256(permuted)


def _write(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, sort_keys=True) + "\n"
    path.write_text(content, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_genuine_gate_rejects_directory_or_nonpass_summary(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "dual_pilot_k8"
    run_dir.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="summary is absent"):
        require_genuine_dual_pass(tmp_path)
    _write(
        run_dir / "summary.json",
        {
            "schema": "rankbounds-signed-dual-pilot-v1",
            "run_id": "dual_pilot_k8",
            "status": "running",
        },
    )
    with pytest.raises(RuntimeError, match="PASS contract"):
        require_genuine_dual_pass(tmp_path)


def test_genuine_gate_accepts_only_complete_authenticated_pass(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs" / "dual_pilot_k8"
    inventory_hash = _write(
        run_dir / "tables" / "dual_row_inventory.csv", "inventory"
    )
    resolved_hash = _write(
        run_dir / "resolved_config.json",
        {
            "maximum_k": 8,
            "train_limit": None,
            "validation_limit": None,
            "test_selectable": False,
            "test_opened": False,
        },
    )
    provenance_hash = _write(run_dir / "provenance.json", {"test_opened": False})
    _write(
        run_dir / "summary.json",
        {
            "schema": "rankbounds-signed-dual-pilot-v1",
            "run_id": "dual_pilot_k8",
            "status": "pass",
            "model_sha256": MODEL_SHA256,
            "new_method_test_opened": False,
            "grade_b2_certificate_claim": False,
            "tokens": {"total": 96, "train": 64, "validation": 32},
            "soundness": {
                "pair_containment_failures": 0,
                "high_precision_audit_failures": 0,
                "false_certificates": 0,
                "hidden_containment_failures": 0,
            },
            "outputs": {
                "tables/dual_row_inventory.csv": inventory_hash,
                "resolved_config.json": resolved_hash,
                "provenance.json": provenance_hash,
            },
        },
    )
    gate = require_genuine_dual_pass(tmp_path)
    assert gate["summary"]["status"] == "pass"
    assert gate["inventory_sha256"] == inventory_hash

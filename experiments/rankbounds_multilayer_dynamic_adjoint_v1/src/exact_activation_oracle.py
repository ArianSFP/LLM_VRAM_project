"""Exact-activation local geometry and fail-closed suffix capability report."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .suffix_certificate import (
    StageAuthenticationError,
    authenticate_stage_a,
    authenticate_stage_b,
    authenticated_k1_metrics,
)


DEPTHS = (1, 2, 4, 8, 16, 40)
SCOPES = ("down_residual_only", "complete_routed_moe")
GRADE_B1 = "GRADE_B1_exact_activation_local_certificate"


def local_signed_effect(q: np.ndarray, residual: np.ndarray, x: np.ndarray) -> float:
    adjoint = np.asarray(q, dtype=np.float64)
    operator = np.asarray(residual, dtype=np.float64)
    activation = np.asarray(x, dtype=np.float64)
    if adjoint.ndim != 1 or activation.ndim != 1 or operator.shape != (adjoint.size, activation.size):
        raise ValueError("q, R, and x shapes are incompatible")
    return float(adjoint @ (operator @ activation))


def exact_activation_sum(sites: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    """Grade-B/B1 diagnostic sum; callers explicitly supply exact local states."""

    return float(sum(local_signed_effect(q, residual, x) for q, residual, x in sites))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("refusing to emit an empty table")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def emit_capability(work_dir: Path) -> dict[str, Any]:
    experiment = json.loads((work_dir / "config" / "experiment.json").read_text(encoding="utf-8"))
    trace = json.loads((work_dir / "runs" / "trace_capability_audit" / "summary.json").read_text(encoding="utf-8"))
    trace_sha = trace["trace_corpus_aggregate_sha256"]
    common = {
        "run_id": "exact_activation_oracle",
        "source_commit": experiment["source_commit"],
        "model_sha": experiment["model_sha256"],
        "trace_sha": trace_sha,
        "split": "train_validation_capability_audit",
        "sequence": "aggregate",
        "token_position": "not_materialized",
        "candidate": "not_materialized",
        "competitor_count": "not_materialized",
        "evidence_grade": GRADE_B1,
        "layer": "suffix",
        "projection": "scope_dependent",
        "expert": "selected_8",
        "basis": "none_exact_local_adjoint",
        "rank": "not_applicable",
        "landmark_count": "not_applicable",
        "storage_budget": "not_applicable",
        "precision_stage": "not_executed",
        "complete_vocabulary_status": "not_evaluated",
        "containment_status": "not_evaluated",
        "test_opened_status": False,
    }
    stage_b = authenticate_stage_b(work_dir)
    if stage_b is None:
        stage_c_state = "pending_stage_B_execution"
        stage_c_authorized = False
        stage_a = None
        k1_by_scope: dict[str, dict[str, Any]] = {}
    else:
        # Authenticate the completed artifact first, but do not require a
        # normalized conditional rate merely to observe that its declared gate
        # failed.  In particular, zero correct candidates makes the conditional
        # rate mathematically undefined rather than zero.
        if stage_b.get("stage_B_gate_passed") is not True:
            stage_c_state = "blocked_stage_B_gate_failed"
            stage_c_authorized = False
            stage_a = None
            k1_by_scope = {}
        else:
            stage_b_metrics = authenticated_k1_metrics(stage_b, scope="complete_moe")
            stage_a = authenticate_stage_a(work_dir)
            if stage_a is None:
                raise StageAuthenticationError(
                    "Stage B passed but its required completed Stage A result is absent"
                )
            stage_c_state = "authorized_by_stage_B_gate"
            stage_c_authorized = True
            k1_by_scope = {
                "down_residual_only": authenticated_k1_metrics(
                    stage_a, scope="down_only"
                ),
                "complete_routed_moe": stage_b_metrics,
            }

    rows = []
    for depth in DEPTHS:
        for scope in SCOPES:
            row = dict(common)
            metrics = k1_by_scope.get(scope) if depth == 1 else None
            if metrics is not None:
                status = "complete_authenticated_K1_reference"
                reason = (
                    "K=1 metrics are copied from an authenticated genuine completed "
                    "Stage A/B result. This Grade-B1 view does not promote nominal "
                    "local geometry to a deployable multilayer claim."
                )
            elif depth == 1:
                status = stage_c_state
                reason = (
                    "final-layer expert activations and the static G_d-G_j adjoint are "
                    "available, but Stage C is not authorized because Stage B is pending"
                    if stage_c_state == "pending_stage_B_execution"
                    else "Stage B completed but failed its continuation gate"
                )
            else:
                status = "blocked_missing_multilayer_activations"
                reason = "existing corpus captures routed-MoE activations only for layer 39"
            row.update(
                {
                    "suffix_depth": depth,
                    "uncertainty_scope": scope,
                    "status": status,
                    "blocker_or_readiness": reason,
                    "positions": (
                        metrics["positions"] if metrics is not None else "unavailable_not_executed"
                    ),
                    "candidate_agreement": (
                        metrics["candidate_agreement"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "conditional_certification": (
                        metrics["conditional_certification"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "unconditional_certification": (
                        metrics["unconditional_certification"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "proof_bytes": (
                        metrics["median_proof_bytes"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "p95_proof_bytes": (
                        metrics["p95_proof_bytes"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "proof_exact_residual_ratio": (
                        metrics["proof_six_bit_ratio"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "first_clear_stage": (
                        metrics["first_clear_summary"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "containment_failures": (
                        metrics["containment_failures"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "false_certificates": (
                        metrics["false_certificates"]
                        if metrics is not None
                        else "unavailable_not_executed"
                    ),
                    "metric_origin": (
                        "authenticated_stage_A_deployable_result"
                        if metrics is not None and scope == "down_residual_only"
                        else "authenticated_stage_B_rigorous_B5_result_no_D4_D6"
                        if metrics is not None
                        else "unavailable_stage_not_authorized"
                    ),
                    "exact_local_signed_effect": "unavailable_not_recorded_by_source_stage",
                }
            )
            rows.append(row)
    local_rows = []
    for scope in SCOPES:
        metrics = k1_by_scope.get(scope)
        local_rows.append(
            {
                **common,
                "suffix_depth": 1,
                "uncertainty_scope": scope,
                "status": (
                    "complete_authenticated_K1_reference"
                    if metrics is not None
                    else stage_c_state
                ),
                "exact_local_inputs_available": True,
                "nominal_downstream_adjoints_available": True,
                "adjoint_kind": "static_final_head_G_candidate_minus_G_competitor",
                "signed_local_effect": "unavailable_not_recorded_by_source_stage",
                "traffic_bytes": (
                    metrics["median_proof_bytes"]
                    if metrics is not None
                    else "unavailable_not_executed"
                ),
                "conditional_certification": (
                    metrics["conditional_certification"]
                    if metrics is not None
                    else "unavailable_not_executed"
                ),
                "first_clear_stage": (
                    metrics["first_clear_summary"]
                    if metrics is not None
                    else "unavailable_not_executed"
                ),
                "blocker_or_readiness": (
                    "authenticated K=1 source-stage metrics; exact local signed effect "
                    "was not emitted and is not invented"
                    if metrics is not None
                    else stage_c_state
                ),
            }
        )
    run_dir = work_dir / "runs" / "exact_activation_oracle"
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    _write_csv(run_dir / "tables" / "exact_activation_oracle_by_depth.csv", rows)
    _write_csv(run_dir / "tables" / "local_layer_geometry.csv", local_rows)
    summary = {
        "schema": "rankbounds-exact-activation-oracle-capability-v1",
        "status": (
            "complete_K1_references_blocked_K2_plus"
            if stage_c_authorized
            else f"{stage_c_state}_K2_plus_blocked"
        ),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "K1_local_activation_support": True,
        "K1_nominal_adjoint_support": True,
        "K2_plus_support": False,
        "stage_C_authorized": stage_c_authorized,
        "stage_C_gate_state": stage_c_state,
        "numeric_K1_reference_results": bool(k1_by_scope),
        "numeric_oracle_signed_effect_results": False,
        "test_opened": False,
        "blocker": (
            "K2+ lacks downstream adjoints and routed-MoE activations for layers 0-38"
            if stage_c_authorized
            else f"K1 {stage_c_state}; K2+ also lacks downstream adjoints and layers 0-38 activations"
        ),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "resolved_config.json").write_text(
        (work_dir / "config" / "suffix_depths.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (run_dir / "provenance.json").write_text(
        json.dumps({"model_sha256": experiment["model_sha256"], "source_commit": experiment["source_commit"], "trace_sha256": trace_sha, "test_payload_opened": False}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (run_dir / "STATUS.md").write_text(
        f"# Status\n\nK=1 stage state: `{stage_c_state}`. K>=2 is blocked "
        "by final-layer-only traces.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        "# Exact-activation suffix oracle\n\n"
        f"Stage-C state is `{stage_c_state}`. When Stage B passes, the table "
        "authenticates the available K=1 certification/traffic metrics from Stages "
        "A and B as Grade B1 diagnostics. It does not invent an exact signed local "
        "effect or a Stage-B D4/D6 cascade. K>=2 requires genuine downstream VJPs "
        "and routed-MoE activation traces for layers 0--38. Missing results are "
        "recorded as unavailable, never zero.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(emit_capability(args.work_dir.resolve()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

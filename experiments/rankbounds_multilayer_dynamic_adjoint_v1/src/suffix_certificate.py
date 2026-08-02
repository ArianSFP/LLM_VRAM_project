"""Fail-closed suffix capability gate and controlled propagation harness."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .backward_affine import UnsupportedRigorousOperation, execute_fail_closed
from .hybrid_uncertainty import HybridUncertainty


GRADE_B2 = "GRADE_B2_deployable_continuous_suffix_certificate"
FINAL_DOWN_SIX_BIT_BYTES = 6_291_520
FINAL_MOE_SIX_BIT_BYTES = 18_874_560


class StageAuthenticationError(RuntimeError):
    """A completed upstream stage failed content authentication."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def authenticate_completed_stage(
    work_dir: Path, run_id: str, *, required_selected_key: str
) -> dict[str, Any] | None:
    """Authenticate a genuine completed Stage-A/B result.

    ``None`` means that the stage is genuinely pending.  A present but
    incomplete or inconsistent result is an error, never a numeric result and
    never silently treated as pending.
    """

    work = Path(work_dir).resolve()
    summary_path = work / "runs" / run_id / "summary.json"
    if not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_sha = _sha256_file(summary_path)
    experiment = json.loads(
        (work / "config" / "experiment.json").read_text(encoding="utf-8")
    )
    if summary.get("status") != "complete":
        raise StageAuthenticationError(f"{run_id} summary is present but incomplete")
    expected = {
        "source_commit": experiment["source_commit"],
        "model_sha": experiment["model_sha256"],
        "positions": 32,
        "sequences": 4,
        "test_opened": False,
    }
    for field, value in expected.items():
        if summary.get(field) != value:
            raise StageAuthenticationError(
                f"{run_id} summary field {field!r} failed authentication"
            )
    selected = summary.get(required_selected_key)
    if not isinstance(selected, Mapping):
        raise StageAuthenticationError(
            f"{run_id} lacks authenticated {required_selected_key} metrics"
        )
    hashes = summary.get("table_hashes")
    if not isinstance(hashes, Mapping) or not hashes:
        raise StageAuthenticationError(f"{run_id} has no declared table hashes")
    table_root = (work / "runs" / run_id / "tables").resolve()
    for raw_name, raw_digest in hashes.items():
        name = str(raw_name)
        if Path(name).name != name:
            raise StageAuthenticationError(f"unsafe declared table path: {name}")
        path = (table_root / name).resolve()
        if path.parent != table_root or not path.is_file():
            raise StageAuthenticationError(f"declared table is missing: {name}")
        if _sha256_file(path) != str(raw_digest):
            raise StageAuthenticationError(f"declared table hash differs: {name}")
    complete_path = work / "runs" / run_id / "checkpoints" / "complete.json"
    provenance_path = work / "runs" / run_id / "provenance.json"
    if not complete_path.is_file() or not provenance_path.is_file():
        raise StageAuthenticationError(f"{run_id} completion binding is absent")
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if (
        complete.get("status") != "complete"
        or complete.get("summary_sha256") != summary_sha
        or provenance.get("summary_sha256") != summary_sha
    ):
        raise StageAuthenticationError(f"{run_id} summary hash is not completion-bound")
    proof_digest = summary.get("proof_decision_digest")
    boundary = summary.get("evidence_boundary_event")
    if (
        not isinstance(proof_digest, str)
        or len(proof_digest) != 64
        or not isinstance(boundary, Mapping)
        or boundary.get("proof_decision_digest") != proof_digest
    ):
        raise StageAuthenticationError(f"{run_id} proof/audit boundary is not authenticated")
    return summary


def authenticate_stage_a(work_dir: Path) -> dict[str, Any] | None:
    return authenticate_completed_stage(
        work_dir, "float16_final_down", required_selected_key="selected_metrics"
    )


def authenticate_stage_b(work_dir: Path) -> dict[str, Any] | None:
    return authenticate_completed_stage(
        work_dir, "final_moe_scope_sweep", required_selected_key="selected_B5"
    )


def _number(mapping: Mapping[str, Any], name: str) -> float:
    value = mapping.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StageAuthenticationError(f"selected metric {name!r} is not numeric")
    return float(value)


def authenticated_k1_metrics(
    summary: Mapping[str, Any], *, scope: str
) -> dict[str, Any]:
    """Normalize only metrics actually present in an authenticated stage."""

    if scope == "down_only":
        selected_key = "selected_metrics"
        gate_key = "stage_A_gate_passed"
        baseline = FINAL_DOWN_SIX_BIT_BYTES
    elif scope == "complete_moe":
        selected_key = "selected_B5"
        gate_key = "stage_B_gate_passed"
        baseline = FINAL_MOE_SIX_BIT_BYTES
    else:
        raise ValueError(scope)
    selected = summary.get(selected_key)
    if not isinstance(selected, Mapping):
        raise StageAuthenticationError(f"missing {selected_key}")
    positions = int(_number(selected, "positions"))
    correct = int(_number(selected, "correct_candidates"))
    raw_conditional = selected.get("conditional_certification")
    if isinstance(raw_conditional, bool):
        raise StageAuthenticationError(
            "selected metric 'conditional_certification' is not numeric"
        )
    if isinstance(raw_conditional, (int, float)):
        conditional: float | str = float(raw_conditional)
    elif (
        correct == 0
        and raw_conditional == "unavailable_no_correct_candidates"
    ):
        # Conditional certification has no denominator in this genuine edge
        # case.  Preserve the explicit unavailable value; never coerce it to
        # zero merely to make a downstream table numeric.
        conditional = str(raw_conditional)
    else:
        raise StageAuthenticationError(
            "selected metric 'conditional_certification' is neither numeric "
            "nor the authenticated zero-correct-candidate sentinel"
        )
    unconditional = _number(selected, "unconditional_certification")
    median = _number(selected, "median_logical_bytes")
    p95 = _number(selected, "p95_logical_bytes")
    containment = int(_number(selected, "containment_failures"))
    false_certificates = int(_number(selected, "false_certificates"))
    if scope == "complete_moe" and selected.get("gate_traffic_contract") != (
        "low_memory_actual_full_folded_G_interval_pass"
    ):
        raise StageAuthenticationError(
            "Stage-B K=1 handoff lacks the low-memory folded-G gate contract"
        )
    if positions != 32 or correct < 0 or correct > positions:
        raise StageAuthenticationError("K=1 corpus metrics differ")
    raw_certificates = selected.get("certificates")
    if isinstance(raw_certificates, bool):
        raise StageAuthenticationError("selected metric 'certificates' is invalid")
    if isinstance(raw_certificates, (int, float)):
        certificates = int(raw_certificates)
    elif isinstance(conditional, float):
        certificates = int(round(conditional * correct))
    else:
        raise StageAuthenticationError(
            "zero-correct-candidate result must record its certificate count"
        )
    if certificates < 0 or certificates > positions:
        raise StageAuthenticationError("certificate count is outside the corpus")
    raw_projected = selected.get("refinement_not_executed_projected", 0)
    if isinstance(raw_projected, bool) or not isinstance(raw_projected, (int, float)):
        raise StageAuthenticationError(
            "selected metric 'refinement_not_executed_projected' is invalid"
        )
    refinement_not_executed_projected = int(raw_projected)
    if refinement_not_executed_projected < 0 or refinement_not_executed_projected > positions:
        raise StageAuthenticationError(
            "projected refinement-stop count is outside the corpus"
        )
    return {
        "positions": positions,
        "correct_candidates": correct,
        "candidate_agreement": correct / positions,
        "conditional_certification": conditional,
        "unconditional_certification": unconditional,
        "certificates": certificates,
        "median_proof_bytes": median,
        "p95_proof_bytes": p95,
        "proof_six_bit_ratio": median / baseline,
        "p95_proof_six_bit_ratio": p95 / baseline,
        "containment_failures": containment,
        "false_certificates": false_certificates,
        "refinement_not_executed_projected": refinement_not_executed_projected,
        "stage_gate_passed": summary.get(gate_key) is True,
        "source_stage_gate_passed": summary.get(gate_key) is True,
        "coarse_survivor_p50": selected.get("coarse_survivor_p50", selected.get("survivor_p50", "unavailable_not_recorded")),
        "coarse_survivor_p95": selected.get("coarse_survivor_p95", selected.get("survivor_p95", "unavailable_not_recorded")),
        "coarse_survivor_max": selected.get("coarse_survivor_max", selected.get("survivor_max", "unavailable_not_recorded")),
        "source_precision_stage": selected.get("precision_stage", "stage_specific"),
        "source_margin_bound_mode": selected.get("margin_bound_mode", "not_recorded"),
        "source_gate_traffic_contract": selected.get(
            "gate_traffic_contract", "stage_A_candidate_major_stream_contract"
        ),
        "first_clear_summary": (
            "not_executed_projected_due_to_survivor_traffic_stop"
            if scope == "complete_moe"
            and refinement_not_executed_projected > 0
            else {
                "D0": selected.get("coarse_certificates", "unavailable_not_recorded"),
                "D4": selected.get("first_certified_D4", "unavailable_not_recorded"),
                "D6": selected.get("first_certified_D6", "unavailable_not_recorded"),
                "DEXACT": selected.get("first_certified_exact_D", "unavailable_not_recorded"),
            }
            if scope == "down_only"
            or str(selected.get("precision_stage", "")).endswith(
                "survivor_D4_D6_DEXACT"
            )
            else "not_available_stage_B_has_no_progressive_D_precision_cascade"
        ),
    }


def suffix_progression_gate(metrics: Mapping[str, Any], *, scope: str) -> dict[str, Any]:
    """Evaluate the declared suffix gate using logical proof payload only.

    The authenticated Stage-A/B gate and the later suffix-scaling gate are
    distinct.  Page-rounded traffic is intentionally absent from this helper.
    """

    conditional = metrics.get("conditional_certification")
    conditional_numeric = (
        float(conditional)
        if isinstance(conditional, (int, float)) and not isinstance(conditional, bool)
        else None
    )
    median_ratio = _number(metrics, "proof_six_bit_ratio")
    p95_ratio = _number(metrics, "p95_proof_six_bit_ratio")
    if scope == "down_only":
        conditional_threshold = 0.90
        median_threshold = 0.40
        p95_threshold = 0.70
    elif scope == "complete_moe":
        conditional_threshold = 0.85
        median_threshold = 0.50
        p95_threshold = 0.80
    else:
        raise ValueError(scope)
    checks = {
        "logical_payload_only": True,
        "containment_failures_zero": metrics.get("containment_failures") == 0,
        "false_certificates_zero": metrics.get("false_certificates") == 0,
        "conditional_certification_threshold": (
            conditional_numeric is not None
            and conditional_numeric >= conditional_threshold
        ),
        "median_logical_proof_ratio_threshold": median_ratio <= median_threshold,
        "p95_logical_proof_ratio_threshold": p95_ratio <= p95_threshold,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "conditional_threshold": conditional_threshold,
        "median_ratio_threshold": median_threshold,
        "p95_ratio_threshold": p95_threshold,
    }


@dataclass(frozen=True)
class CapabilityDecision:
    depth: int
    scope: str
    available: bool
    evidence_grade: str
    status: str
    reason: str


def decide_capability(trace_summary: dict[str, Any], depth: int, scope: str) -> CapabilityDecision:
    if depth <= 0:
        raise ValueError("suffix depth must be positive")
    if scope not in ("down_only", "complete_moe"):
        raise ValueError("scope must be down_only or complete_moe")
    layers = tuple(int(value) for value in trace_summary.get("captured_operator_layers", []))
    if depth == 1 and layers == (39,):
        if scope == "down_only":
            return CapabilityDecision(
                depth,
                scope,
                True,
                "GRADE_B2_deployable_continuous_suffix_certificate",
                "available_existing_final_down_primitive",
                "exact suffix entrance and final selected-down inputs are captured",
            )
        return CapabilityDecision(
            depth,
            scope,
            True,
            "GRADE_B2_deployable_continuous_suffix_certificate",
            "available_final_layer_pending_stage_B_execution",
            "final gate/up/down inputs are captured; nonlinear certificate must still run",
        )
    return CapabilityDecision(
        depth,
        scope,
        False,
        "GRADE_B2_deployable_continuous_suffix_certificate",
        "blocked_missing_multilayer_bound_audit_activations",
        "existing corpus covers operator layer 39 only; exact-state resets are forbidden",
    )


def run_controlled_suffix(
    initial: HybridUncertainty,
    operations: Iterable[tuple[str, Callable[[HybridUncertainty], HybridUncertainty] | None]],
) -> HybridUncertainty:
    """Apply every declared bound transformer or raise at the first gap."""

    result, _ = execute_fail_closed(initial, operations)
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def emit_capability(work_dir: Path, scope: str) -> dict[str, Any]:
    experiment = json.loads((work_dir / "config" / "experiment.json").read_text(encoding="utf-8"))
    trace = json.loads((work_dir / "runs" / "trace_capability_audit" / "summary.json").read_text(encoding="utf-8"))
    depths = (1, 2, 4, 8, 16) if scope == "down_only" else (1, 2, 4, 8)
    decisions = [decide_capability(trace, depth, scope) for depth in depths]
    stage_run_id = "float16_final_down" if scope == "down_only" else "final_moe_scope_sweep"
    stage_summary = (
        authenticate_stage_a(work_dir)
        if scope == "down_only"
        else authenticate_stage_b(work_dir)
    )
    k1_metrics = (
        authenticated_k1_metrics(stage_summary, scope=scope)
        if stage_summary is not None
        else None
    )
    k1_progression = (
        suffix_progression_gate(k1_metrics, scope=scope)
        if k1_metrics is not None
        else None
    )
    stage_summary_path = work_dir / "runs" / stage_run_id / "summary.json"
    stage_summary_sha = (
        _sha256_file(stage_summary_path)
        if stage_summary is not None
        else "unavailable_stage_pending"
    )
    common = {
        "run_id": f"{scope}_suffix",
        "source_commit": experiment["source_commit"],
        "model_sha": experiment["model_sha256"],
        "trace_sha": trace["trace_corpus_aggregate_sha256"],
        "split": "validation_capability",
        "sequence": "aggregate",
        "token_position": "not_executed",
        "candidate": "not_executed",
        "competitor_count": "not_executed",
        "uncertainty_scope": scope,
        "layer": "suffix",
        "projection": "down" if scope == "down_only" else "gate_up_down",
        "expert": "selected_8",
        "basis": "not_trained",
        "rank": "not_selected",
        "landmark_count": "not_selected",
        "storage_budget": "not_selected",
        "precision_stage": "not_executed",
        "complete_vocabulary_status": "not_evaluated",
        "containment_status": "not_evaluated",
        "test_opened_status": False,
    }
    rows: list[dict[str, Any]] = []
    growth_rows: list[dict[str, Any]] = []
    survivor_rows: list[dict[str, Any]] = []
    for decision in decisions:
        row = dict(common)
        if decision.depth == 1 and k1_metrics is not None:
            status = (
                "complete_gate_passed"
                if k1_metrics["stage_gate_passed"]
                else "complete_gate_failed"
            )
            row.update(
                {
                    "suffix_depth": 1,
                    "evidence_grade": GRADE_B2,
                    "status": status,
                    "capability_available": True,
                    "numeric_result_available": True,
                    "reason": f"authenticated genuine K=1 result from {stage_run_id}",
                    "positions": k1_metrics["positions"],
                    "correct_candidates": k1_metrics["correct_candidates"],
                    "candidate_agreement": k1_metrics["candidate_agreement"],
                    "certificates": k1_metrics["certificates"],
                    "conditional_certification": k1_metrics["conditional_certification"],
                    "unconditional_certification": k1_metrics["unconditional_certification"],
                    "proof_bytes": k1_metrics["median_proof_bytes"],
                    "median_proof_bytes": k1_metrics["median_proof_bytes"],
                    "p95_proof_bytes": k1_metrics["p95_proof_bytes"],
                    "proof_six_bit_ratio": k1_metrics["proof_six_bit_ratio"],
                    "p95_proof_six_bit_ratio": k1_metrics["p95_proof_six_bit_ratio"],
                    "containment_failures": k1_metrics["containment_failures"],
                    "false_certificates": k1_metrics["false_certificates"],
                    "stage_gate_passed": k1_metrics["stage_gate_passed"],
                    "source_stage_gate_passed": k1_metrics["source_stage_gate_passed"],
                    "suffix_progression_gate_passed": k1_progression["passed"],
                    "suffix_progression_gate_checks": k1_progression["checks"],
                    "traffic_gate_basis": "logical_proof_payload_bytes_only",
                    "source_stage_run_id": stage_run_id,
                    "source_stage_summary_sha256": stage_summary_sha,
                    "source_precision_stage": k1_metrics["source_precision_stage"],
                    "source_margin_bound_mode": k1_metrics["source_margin_bound_mode"],
                    "source_gate_traffic_contract": k1_metrics[
                        "source_gate_traffic_contract"
                    ],
                    "complete_vocabulary_status": "complete_0_through_248319_exactly_once",
                    "containment_status": (
                        "contained"
                        if k1_metrics["containment_failures"] == 0
                        else "failure"
                    ),
                    "first_failing_operation": "none_at_K1",
                }
            )
        else:
            pending_k1 = decision.depth == 1 and stage_summary is None
            row.update(
                {
                    "suffix_depth": decision.depth,
                    "evidence_grade": decision.evidence_grade,
                    "status": (
                        f"pending_{stage_run_id}"
                        if pending_k1
                        else decision.status
                    ),
                    "capability_available": decision.available,
                    "numeric_result_available": False,
                    "reason": (
                        f"{stage_run_id} has not completed"
                        if pending_k1
                        else decision.reason
                    ),
                    "positions": "unavailable_not_executed",
                    "conditional_certification": "unavailable_not_executed",
                    "unconditional_certification": "unavailable_not_executed",
                    "proof_bytes": "unavailable_not_executed",
                    "median_proof_bytes": "unavailable_not_executed",
                    "p95_proof_bytes": "unavailable_not_executed",
                    "proof_six_bit_ratio": "unavailable_not_executed",
                    "p95_proof_six_bit_ratio": "unavailable_not_executed",
                    "containment_failures": "unavailable_not_executed",
                    "false_certificates": "unavailable_not_executed",
                    "stage_gate_passed": "unavailable_stage_pending",
                    "source_stage_run_id": stage_run_id,
                    "source_stage_summary_sha256": stage_summary_sha,
                    "first_failing_operation": (
                        "trace_capability"
                        if not decision.available
                        else "stage_not_yet_executed"
                    ),
                }
            )
        rows.append(row)
        growth_status = str(row["status"])
        growth_rows.append(
            {
                **common,
                "suffix_depth": decision.depth,
                "evidence_grade": decision.evidence_grade,
                "status": growth_status,
                "affine_generators": "unavailable_not_executed",
                "tail_radius": "unavailable_not_executed",
                "radius_growth": "unavailable_not_executed",
                "first_unsupported_operation": (
                    "missing_layers_0_38"
                    if not decision.available
                    else "not_applicable_single_layer_result"
                    if k1_metrics is not None and decision.depth == 1
                    else "stage_not_yet_executed"
                ),
            }
        )
        if decision.depth == 1 and k1_metrics is not None:
            initial_survivors: object = k1_metrics["coarse_survivor_p50"]
            dynamic_survivors: object = k1_metrics["coarse_survivor_p95"]
            final_survivors: object = "unavailable_not_aggregated_by_source_stage"
            vocabulary_covered: object = 248_320
        else:
            initial_survivors = dynamic_survivors = final_survivors = (
                "unavailable_not_executed"
            )
            vocabulary_covered = "unavailable_not_executed"
        survivor_rows.append(
            {
                **common,
                "suffix_depth": decision.depth,
                "evidence_grade": decision.evidence_grade,
                "status": growth_status,
                "initial_survivors": initial_survivors,
                "dynamic_adjoint_survivors": dynamic_survivors,
                "final_survivors": final_survivors,
                "vocabulary_rows_covered": vocabulary_covered,
            }
        )
    run_id = f"{scope}_suffix"
    run_dir = work_dir / "runs" / run_id
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    prefix = "down_suffix" if scope == "down_only" else "full_moe_suffix"
    _write_csv(run_dir / "tables" / f"{prefix}_certification.csv", rows)
    _write_csv(run_dir / "tables" / f"{prefix}_traffic.csv", rows)
    if scope == "down_only":
        _write_csv(run_dir / "tables" / "down_suffix_bound_growth.csv", growth_rows)
    else:
        nonlinear = []
        for row in growth_rows:
            nonlinear.append(
                {
                    **row,
                    "swiglu_remainder": "unavailable_not_executed",
                    "down_weight_input_interaction": "unavailable_not_executed",
                    "rmsnorm_contribution": "unavailable_not_executed",
                    "attention_gdn_contribution": "unavailable_not_executed",
                }
            )
        _write_csv(run_dir / "tables" / "full_moe_suffix_nonlinear_budget.csv", nonlinear)
    _write_csv(run_dir / "tables" / "vocabulary_survivors_by_depth.csv", survivor_rows)
    k1_status = str(rows[0]["status"])
    conditional_rate_available = bool(
        k1_metrics is not None
        and isinstance(k1_metrics.get("conditional_certification"), (int, float))
        and not isinstance(k1_metrics.get("conditional_certification"), bool)
    )
    summary = {
        "schema": "rankbounds-rigorous-suffix-capability-v1",
        "scope": scope,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            f"{k1_status}_K2_plus_blocked"
            if k1_metrics is not None
            else f"{k1_status}_K2_plus_blocked"
        ),
        "K1_status": k1_status,
        "K2_plus_status": "blocked_missing_multilayer_bound_audit_activations",
        "numeric_results": conditional_rate_available,
        "authenticated_completed_K1_result": k1_metrics is not None,
        "partial_numeric_metrics_available": k1_metrics is not None,
        "conditional_rate_available": conditional_rate_available,
        "K1_metrics": k1_metrics if k1_metrics is not None else "unavailable_stage_pending",
        "K1_stage_gate_passed": (
            k1_metrics["stage_gate_passed"]
            if k1_metrics is not None
            else "unavailable_stage_pending"
        ),
        "K1_source_stage_gate_passed": (
            k1_metrics["source_stage_gate_passed"]
            if k1_metrics is not None
            else "unavailable_stage_pending"
        ),
        "K1_suffix_progression_gate_passed": (
            k1_progression["passed"]
            if k1_progression is not None
            else "unavailable_stage_pending"
        ),
        "K1_suffix_progression_gate": (
            k1_progression
            if k1_progression is not None
            else "unavailable_stage_pending"
        ),
        "progression_traffic_basis": "logical_proof_payload_bytes_only",
        "authenticated_source_stage": stage_run_id,
        "authenticated_source_stage_summary_sha256": stage_summary_sha,
        "test_opened": False,
        "note": (
            "K=1 is copied only from an authenticated genuine completed stage; "
            "K>=2 remains unavailable and is never encoded as zero"
        ),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "resolved_config.json").write_text((work_dir / "config" / "rigorous_suffix.json").read_text(encoding="utf-8"), encoding="utf-8")
    (run_dir / "provenance.json").write_text(json.dumps({"source_commit": experiment["source_commit"], "model_sha256": experiment["model_sha256"], "trace_sha256": trace["trace_corpus_aggregate_sha256"], "test_payload_opened": False}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "STATUS.md").write_text(
        f"# Status\n\n{scope}: K=1 `{k1_status}`; K>=2 blocked by "
        "final-layer-only traces.\n",
        encoding="utf-8",
    )
    (run_dir / "REPORT.md").write_text(
        f"# {scope.replace('_', ' ').title()} suffix capability\n\n"
        f"K=1 status is `{k1_status}`. When numeric, it is authenticated from "
        f"`{stage_run_id}` and remains Grade B2. K>=2 lacks the multilayer "
        "activations and graph state required for deployable propagation. No "
        "unavailable suffix metric is encoded as zero and exact-activation reset "
        "is not used as a substitute.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--scope", choices=("down_only", "complete_moe"), required=True)
    args = parser.parse_args()
    print(json.dumps(emit_capability(args.work_dir.resolve(), args.scope), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

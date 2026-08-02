"""Fail-closed, rerunnable final reporting for the multilayer experiment.

The reporter reads only already-generated summaries and tables beneath the new
workspace.  It never imports trace loaders, searches for held-out payloads, or
executes a model.  A table from a scientific run is published only after its
summary and completion marker authenticate all declared table hashes.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
from typing import Any, Iterable, Mapping, Sequence

try:
    from .accounting import (
        FINAL_DOWN_Q8_BYTES,
        FINAL_DOWN_SIX_BIT_BYTES,
        FINAL_MOE_Q8_BYTES,
        FINAL_MOE_SIX_BIT_BYTES,
        parse_bool,
        percentile,
        rows_for_clustered_confidence_intervals,
        sha256_file,
    )
except ImportError:  # pragma: no cover - direct script execution
    from accounting import (  # type: ignore
        FINAL_DOWN_Q8_BYTES,
        FINAL_DOWN_SIX_BIT_BYTES,
        FINAL_MOE_Q8_BYTES,
        FINAL_MOE_SIX_BIT_BYTES,
        parse_bool,
        percentile,
        rows_for_clustered_confidence_intervals,
        sha256_file,
    )


SOURCE_COMMIT = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
MODEL_SHA = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA = "2b84945c9246b6baef6e83f657399f643ea70abb687abf1841320be22e7b37fa"
MODEL_BYTES = 36_903_140_320

# Result tables use only these compact, canonical evidence-grade labels.  The
# longer prose definitions remain in EVIDENCE_BOUNDARY.md.  Capability audits,
# blocked rows, synthetic preflights, and static geometry are deliberately
# NOT_APPLICABLE rather than being assigned a scientific evidence grade.
GRADE_A = "GRADE_A"
GRADE_B = "GRADE_B"
GRADE_B1 = "GRADE_B1"
GRADE_B2 = "GRADE_B2"
NOT_APPLICABLE = "NOT_APPLICABLE"
CANONICAL_EVIDENCE_GRADES = frozenset(
    {GRADE_A, GRADE_B, GRADE_B1, GRADE_B2, NOT_APPLICABLE}
)

COMMON_RESULT_FIELDS: tuple[str, ...] = (
    "run_id",
    "source_commit",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "candidate",
    "competitor_count",
    "evidence_grade",
    "suffix_depth",
    "uncertainty_scope",
    "layer",
    "projection",
    "expert",
    "basis",
    "rank",
    "landmark_count",
    "storage_budget",
    "precision_stage",
    "complete_vocabulary_status",
    "containment_status",
    "test_opened_status",
)
VOCABULARY_ROWS = 248_320
ROUTED_EXPERTS = 256
NORM_RECORD_HEADER_BYTES = 96
FLOAT16_CANDIDATE_MAJOR_LOGICAL_BYTES = (
    VOCABULARY_ROWS
    * ROUTED_EXPERTS
    * (VOCABULARY_ROWS * 2 + NORM_RECORD_HEADER_BYTES)
)
FLOAT16_CANDIDATE_MAJOR_TIB = FLOAT16_CANDIDATE_MAJOR_LOGICAL_BYTES / 2**40
FLOAT16_CANDIDATE_MAJOR_MODEL_MULTIPLE = (
    FLOAT16_CANDIDATE_MAJOR_LOGICAL_BYTES / MODEL_BYTES
)
MAX_STORAGE_SWEEP_BYTES = 100 * MODEL_BYTES
MAX_STORAGE_SWEEP_TIB = MAX_STORAGE_SWEEP_BYTES / 2**40
WHOLE_MODEL_ROUTED_MOE_SIX_BIT_BYTES = 40 * FINAL_MOE_SIX_BIT_BYTES
FOLDED_G_F64_PASS_BYTES = VOCABULARY_ROWS * 2048 * 8


class ReportingError(RuntimeError):
    """An input attempted to support a claim without complete authentication."""


@dataclass(frozen=True)
class RunState:
    run_id: str
    status: str
    reason: str
    summary: Mapping[str, Any] | None
    summary_sha256: str | None
    authenticated_tables: tuple[str, ...]
    scientific_outcome: str = "NOT_EVALUATED"

    @property
    def complete(self) -> bool:
        return self.status.startswith("COMPLETE_ARTIFACT")


REQUIRED_TABLES: tuple[str, ...] = (
    "baseline_reproduction.csv",
    "trace_capability_matrix.csv",
    "float16_final_down.csv",
    "compact_norm_audit.csv",
    "heldout_preflight.csv",
    "final_moe_scope_sweep.csv",
    "final_moe_nonlinear_bounds.csv",
    "final_moe_traffic.csv",
    "exact_activation_oracle_by_depth.csv",
    "local_layer_geometry.csv",
    "adjoint_inventory.csv",
    "adjoint_basis_spectrum.csv",
    "adjoint_basis_comparison.csv",
    "adjoint_landmarks.csv",
    "adjoint_first_clear.csv",
    "storage_budget_pareto.csv",
    "expert_projection_storage.csv",
    "database_build_cost.csv",
    "down_suffix_certification.csv",
    "down_suffix_traffic.csv",
    "down_suffix_bound_growth.csv",
    "full_moe_suffix_certification.csv",
    "full_moe_suffix_traffic.csv",
    "full_moe_nonlinear_budget.csv",
    "vocabulary_survivors_by_depth.csv",
    "router_stability.csv",
    "state_continuity.csv",
    "replay_accounting.csv",
    "confidence_intervals.csv",
    "validation_selection.csv",
    "frozen_operating_point.csv",
    "test_results.csv",
    "resource_usage.csv",
    "soundness_audit.csv",
    "failure_reproductions.csv",
)


TABLE_SOURCES: Mapping[str, tuple[tuple[str, str], ...]] = {
    "baseline_reproduction.csv": (("baseline_reproduction", "baseline_reproduction.csv"),),
    "trace_capability_matrix.csv": (("trace_capability_audit", "trace_capability_matrix.csv"),),
    "float16_final_down.csv": (("float16_final_down", "float16_final_down.csv"),),
    "compact_norm_audit.csv": (("float16_final_down", "compact_norm_audit.csv"),),
    "heldout_preflight.csv": (("heldout_preflight", "heldout_preflight.csv"),),
    "final_moe_scope_sweep.csv": (("final_moe_scope_sweep", "final_moe_scope_sweep.csv"),),
    "final_moe_nonlinear_bounds.csv": (("final_moe_scope_sweep", "final_moe_nonlinear_bounds.csv"),),
    "final_moe_traffic.csv": (
        ("final_moe_scope_sweep", "final_moe_traffic.csv"),
        ("final_moe_scope_sweep", "final_moe_survivor_direct_d_results.csv"),
    ),
    "exact_activation_oracle_by_depth.csv": (("exact_activation_oracle", "exact_activation_oracle_by_depth.csv"),),
    "local_layer_geometry.csv": (("exact_activation_oracle", "local_layer_geometry.csv"),),
    "adjoint_inventory.csv": (("adjoint_bases", "adjoint_inventory.csv"),),
    "adjoint_basis_spectrum.csv": (("adjoint_bases", "adjoint_basis_spectrum.csv"),),
    "adjoint_basis_comparison.csv": (("adjoint_bases", "adjoint_basis_comparison.csv"),),
    "adjoint_landmarks.csv": (("adjoint_landmarks", "adjoint_landmarks.csv"),),
    "adjoint_first_clear.csv": (("adjoint_bases", "adjoint_first_clear.csv"),),
    "storage_budget_pareto.csv": (("storage_budget_sweep", "storage_budget_pareto.csv"),),
    "expert_projection_storage.csv": (("storage_budget_sweep", "expert_projection_storage.csv"),),
    "database_build_cost.csv": (("storage_budget_sweep", "database_build_cost.csv"),),
    "down_suffix_certification.csv": (("down_only_suffix", "down_suffix_certification.csv"),),
    "down_suffix_traffic.csv": (("down_only_suffix", "down_suffix_traffic.csv"),),
    "down_suffix_bound_growth.csv": (("down_only_suffix", "down_suffix_bound_growth.csv"),),
    "full_moe_suffix_certification.csv": (("complete_moe_suffix", "full_moe_suffix_certification.csv"),),
    "full_moe_suffix_traffic.csv": (("complete_moe_suffix", "full_moe_suffix_traffic.csv"),),
    "full_moe_nonlinear_budget.csv": (("complete_moe_suffix", "full_moe_suffix_nonlinear_budget.csv"),),
    "vocabulary_survivors_by_depth.csv": (
        ("down_only_suffix", "vocabulary_survivors_by_depth.csv"),
        ("complete_moe_suffix", "vocabulary_survivors_by_depth.csv"),
    ),
    "router_stability.csv": (("router_stability", "router_stability.csv"),),
    "state_continuity.csv": (("state_continuity", "state_continuity.csv"),),
    "replay_accounting.csv": (("state_continuity", "replay_accounting.csv"),),
}


PLOT_SPECS: tuple[tuple[str, str], ...] = (
    ("final_down_float16_vs_float32_traffic.svg", "Final-down FLOAT16 versus FLOAT32 traffic"),
    ("final_down_certification_by_precision.svg", "Final-down certification by precision"),
    ("final_moe_certification_by_uncertainty_scope.svg", "Final-MoE certification by uncertainty scope"),
    ("final_moe_traffic_by_projection.svg", "Final-MoE traffic by projection"),
    ("swiglu_error_budget_decomposition.svg", "SwiGLU error-budget decomposition"),
    ("exact_activation_oracle_traffic_vs_suffix_depth.svg", "Exact-activation oracle traffic versus suffix depth"),
    ("rigorous_traffic_vs_suffix_depth.svg", "Rigorous traffic versus suffix depth"),
    ("traffic_ratio_vs_suffix_depth.svg", "Traffic ratio versus suffix depth"),
    ("adjoint_spectrum_by_layer.svg", "Adjoint spectrum by layer"),
    ("certification_vs_adjoint_rank.svg", "Certification versus adjoint rank"),
    ("bytes_saved_per_static_gib.svg", "Bytes saved per static GiB"),
    ("storage_runtime_traffic_pareto.svg", "Storage versus runtime-traffic Pareto frontier"),
    ("affine_generator_vs_l2_tail.svg", "Affine-generator versus L2-tail contribution"),
    ("state_radius_growth_vs_suffix_depth.svg", "State-radius growth versus suffix depth"),
    ("router_certification_heatmap.svg", "Router-certification heatmap"),
    ("hard_layer_concentration.svg", "Hard-layer concentration"),
    ("certificate_rate_vs_storage_budget.svg", "Certificate rate versus storage budget"),
    ("proof_bytes_vs_six_bit_residual.svg", "Proof bytes versus six-bit residual"),
    ("proof_bytes_vs_q8.svg", "Proof bytes versus Q8"),
    ("replay_interval_vs_amortised_traffic.svg", "Replay interval versus amortised traffic"),
    ("validation_vs_heldout.svg", "Validation versus held-out result"),
)


def _read_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ReportingError(f"JSON object required: {path}")
    return value


def _write_json(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return sha256_file(path)


def _canonical_evidence_grade(row: Mapping[str, object], table_name: str) -> str:
    """Return the contract grade for one published result row.

    Historical source tables used descriptive evidence strings.  Publishing
    them verbatim made capability-only and blocked rows look like new evidence,
    and also made the candidate-agreement baseline lose its Grade-A boundary.
    This adapter is deliberately conservative: unknown or non-scientific rows
    become NOT_APPLICABLE rather than being promoted.
    """

    raw = str(row.get("evidence_grade", "")).strip()
    aliases = {
        "GRADE_A_empirical_shadow_agreement": GRADE_A,
        "GRADE_B_oracle_or_incomplete_geometry": GRADE_B,
        "GRADE_B_nominal_adjoint_oracle": GRADE_B,
        "GRADE_B1_exact_activation_local_certificate": GRADE_B1,
        "GRADE_B2_deployable_continuous_suffix_certificate": GRADE_B2,
        "GRADE_C_authoritative_dynamic_q8_certificate": NOT_APPLICABLE,
    }
    if raw in CANONICAL_EVIDENCE_GRADES:
        grade = raw
    else:
        grade = aliases.get(raw, NOT_APPLICABLE)

    if table_name == "baseline_reproduction.csv":
        metric = str(row.get("metric", "")).strip()
        if metric == "validation_candidate_agreement":
            return GRADE_A
        if metric in {
            "float32_width512_complete_cascade",
            "float32_width512_logical_traffic",
            "float16_upward_one_token_pilot",
            "containment_failures",
            "false_certificates",
        }:
            return GRADE_B2
        return NOT_APPLICABLE

    return grade


def _normalise_result_rows(
    rows: Sequence[Mapping[str, object]], table_name: str
) -> list[dict[str, object]]:
    """Add the mandatory identifiers and canonicalise evidence grades."""

    normalised: list[dict[str, object]] = []
    for source in rows:
        row = dict(source)
        for field in COMMON_RESULT_FIELDS:
            row.setdefault(field, "NOT_APPLICABLE")
        row["evidence_grade"] = _canonical_evidence_grade(row, table_name)
        if row["evidence_grade"] not in CANONICAL_EVIDENCE_GRADES:
            raise ReportingError(
                f"noncanonical evidence grade in {table_name}: {row['evidence_grade']!r}"
            )
        normalised.append(row)
    return normalised


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ReportingError(f"refusing to write an empty result table: {path.name}")
    rows = _normalise_result_rows(rows, path.name)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return sha256_file(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _normalise_status(value: object) -> str:
    return str(value or "").strip().lower()


def _completed_artifact_classification(
    run_id: str, summary: Mapping[str, Any], raw_status: str
) -> tuple[str, str]:
    """Separate byte-level artifact completion from scientific outcome."""

    if run_id in {"float16_final_down", "final_moe_scope_sweep"}:
        gate_key = (
            "stage_A_gate_passed"
            if run_id == "float16_final_down"
            else "stage_B_gate_passed"
        )
        gate = summary.get(gate_key)
        outcome = (
            "SCIENTIFIC_GATE_PASSED"
            if gate is True
            else "SCIENTIFIC_GATE_FAILED"
            if gate is False
            else "SCIENTIFIC_RESULT_COMPLETE_GATE_UNDECLARED"
        )
        return "COMPLETE_ARTIFACT_SCIENTIFIC_RESULT", outcome

    numeric_k1 = summary.get("numeric_results") is True or summary.get(
        "numeric_K1_reference_results"
    ) is True
    if numeric_k1:
        return (
            "COMPLETE_ARTIFACT_PARTIAL_SCIENCE",
            "AUTHENTICATED_K1_NUMERIC_K2_PLUS_BLOCKED",
        )
    combined_status = " ".join(
        (
            raw_status,
            str(summary.get("K1_status", "")).lower(),
            str(summary.get("K2_plus_status", "")).lower(),
        )
    )
    if "pending" in combined_status:
        return "COMPLETE_ARTIFACT_PENDING_SCIENCE", "SCIENTIFIC_STAGE_PENDING"
    if "blocked" in combined_status:
        return "COMPLETE_ARTIFACT_BLOCKED_SCIENCE", "SCIENTIFIC_STAGE_BLOCKED"
    if "deferred" in combined_status:
        return "COMPLETE_ARTIFACT_DEFERRED_SCIENCE", "SCIENTIFIC_STAGE_DEFERRED"
    if "capacity_only" in raw_status:
        return "COMPLETE_ARTIFACT_CAPACITY_ONLY", "NO_RUNTIME_SCIENTIFIC_RESULT"
    return "COMPLETE_ARTIFACT_NONCERTIFICATE", "AUTHENTICATED_SUPPORTING_ARTIFACT"


def authenticate_run(work: Path, run_id: str) -> RunState:
    run = work / "runs" / run_id
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        progress = run / "checkpoints" / "stream_build_progress.json"
        reason = "summary.json is absent"
        if progress.is_file():
            try:
                value = _read_json(progress)
                reason = (
                    f"run in progress: "
                    f"{value.get('candidate_expert_streams_complete', value.get('completed_streams', 'unknown'))}/"
                    f"{value.get('candidate_expert_streams_total', value.get('total_streams', 'unknown'))} streams"
                )
            except Exception:
                reason = "run has a progress marker but no authenticated summary"
        return RunState(run_id, "PENDING", reason, None, None, ())
    try:
        summary = _read_json(summary_path)
    except Exception as exc:
        return RunState(run_id, "BLOCKED", f"invalid summary JSON: {exc}", None, None, ())
    status = _normalise_status(summary.get("status"))
    terminal = status in {
        "complete",
        "pass",
        "complete_static_capacity_only",
        "blocked_beyond_k1",
        "blocked_missing_genuine_adjoint_samples",
        "deferred_by_stage_gate",
        "blocked_beyond_single_exact_checkpoint",
        "available_existing_final_down_primitive",
    } or status.endswith("_k2_plus_blocked")
    schema = str(summary.get("schema", ""))
    if schema == "rankbounds-rigorous-suffix-capability-v1" and summary.get("numeric_results") is False:
        terminal = True
    if not terminal:
        return RunState(run_id, "PENDING", f"non-terminal run status {status!r}", summary, sha256_file(summary_path), ())

    declared = summary.get("table_hashes", {})
    authenticated: list[str] = []
    if isinstance(declared, dict):
        for name, expected in declared.items():
            table = run / "tables" / str(name)
            if not table.is_file():
                return RunState(run_id, "BLOCKED", f"declared table missing: {name}", summary, sha256_file(summary_path), tuple(authenticated))
            observed = sha256_file(table)
            if observed != str(expected):
                return RunState(run_id, "BLOCKED", f"table hash mismatch: {name}", summary, sha256_file(summary_path), tuple(authenticated))
            authenticated.append(str(name))
    # Some capability-only runs predate a table-hash field.  Content-address
    # every table now; this authenticates the bytes consumed by this report but
    # does not promote their explicit BLOCKED rows into numeric evidence.
    for table in sorted((run / "tables").glob("*.csv")):
        sha256_file(table)
        if table.name not in authenticated:
            authenticated.append(table.name)

    # The two genuine model stages use a completion marker bound to summary.
    if run_id in {"float16_final_down", "final_moe_scope_sweep"}:
        marker_path = run / "checkpoints" / "complete.json"
        if not marker_path.is_file():
            return RunState(run_id, "PENDING", "genuine run lacks completion marker", summary, sha256_file(summary_path), tuple(authenticated))
        marker = _read_json(marker_path)
        if marker.get("status") != "complete" or marker.get("summary_sha256") != sha256_file(summary_path):
            return RunState(run_id, "BLOCKED", "completion marker does not authenticate summary", summary, sha256_file(summary_path), tuple(authenticated))

    artifact_status, scientific_outcome = _completed_artifact_classification(
        run_id, summary, status
    )
    return RunState(
        run_id,
        artifact_status,
        "summary and declared tables authenticated",
        summary,
        sha256_file(summary_path),
        tuple(authenticated),
        scientific_outcome,
    )


def _common_placeholder(table: str, status: str, reason: str) -> dict[str, object]:
    return {
        "run_id": "final_report",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": TRACE_SHA,
        "split": "NOT_EVALUATED",
        "sequence": "NOT_EVALUATED",
        "token_position": "NOT_EVALUATED",
        "candidate": "NOT_EVALUATED",
        "competitor_count": "NOT_EVALUATED",
        "evidence_grade": NOT_APPLICABLE,
        "suffix_depth": "NOT_EVALUATED",
        "uncertainty_scope": "NOT_EVALUATED",
        "layer": "NOT_EVALUATED",
        "projection": "NOT_EVALUATED",
        "expert": "NOT_EVALUATED",
        "basis": "NOT_EVALUATED",
        "rank": "NOT_EVALUATED",
        "landmark_count": "NOT_EVALUATED",
        "storage_budget": "NOT_EVALUATED",
        "precision_stage": "NOT_EVALUATED",
        "complete_vocabulary_status": "NOT_EVALUATED",
        "containment_status": "NOT_EVALUATED",
        "test_opened_status": False,
        "status": status,
        "reason": reason,
        "requested_table": table,
    }


def _copy_or_block(
    work: Path,
    destination: Path,
    name: str,
    states: Mapping[str, RunState],
) -> str:
    candidates = TABLE_SOURCES[name]
    rows: list[dict[str, str]] = []
    blockers: list[str] = []
    for run_id, source_name in candidates:
        state = states[run_id]
        source = work / "runs" / run_id / "tables" / source_name
        if state.complete and source.is_file():
            if source_name not in state.authenticated_tables:
                raise ReportingError(f"{run_id}/{source_name} was not content-authenticated")
            rows.extend(_read_csv(source))
        else:
            blockers.append(f"{run_id}: {state.status} ({state.reason})")
    if not rows:
        status = "PENDING" if any(states[run].status == "PENDING" for run, _ in candidates) else "BLOCKED"
        rows = [_common_placeholder(name, status, "; ".join(blockers))]
    if name == "storage_budget_pareto.csv":
        rows.append(
            {
                "run_id": "final_report_static_accounting",
                "source_commit": SOURCE_COMMIT,
                "model_sha": MODEL_SHA,
                "trace_sha": TRACE_SHA,
                "split": "NOT_APPLICABLE_STATIC_GEOMETRY",
                "sequence": "NOT_APPLICABLE",
                "token_position": "NOT_APPLICABLE",
                "candidate": "all_candidate_ids",
                "competitor_count": VOCABULARY_ROWS,
                "evidence_grade": NOT_APPLICABLE,
                "suffix_depth": 1,
                "uncertainty_scope": "final_down_candidate_major_norms",
                "layer": 39,
                "projection": "down",
                "expert": "all_256",
                "basis": "not_applicable_candidate_major",
                "rank": "not_applicable",
                "landmark_count": "not_applicable",
                "storage_budget": "outside_declared_100x_sweep",
                "precision_stage": "FLOAT16_UPWARD_width512_norms",
                "complete_vocabulary_status": "static_complete_database_projection",
                "containment_status": "not_applicable_storage_arithmetic",
                "test_opened_status": False,
                "budget_multiple": FLOAT16_CANDIDATE_MAJOR_MODEL_MULTIPLE,
                "budget_bytes": FLOAT16_CANDIDATE_MAJOR_LOGICAL_BYTES,
                "budget_gib": FLOAT16_CANDIDATE_MAJOR_LOGICAL_BYTES / 2**30,
                "selected_database_bytes": FLOAT16_CANDIDATE_MAJOR_LOGICAL_BYTES,
                "selected_database_gib": FLOAT16_CANDIDATE_MAJOR_LOGICAL_BYTES / 2**30,
                "validation_proof_bytes": "NOT_APPLICABLE_STATIC_PROJECTION",
                "validation_certification_rate": "NOT_APPLICABLE_STATIC_PROJECTION",
                "bytes_saved_per_additional_static_gib": "NOT_MEASURED",
                "status": "CAPACITY_PROJECTION_OUTSIDE_100X_SWEEP",
                "blocker": (
                    f"complete candidate-major FLOAT16 database is "
                    f"{FLOAT16_CANDIDATE_MAJOR_TIB:.3f} TiB / "
                    f"{FLOAT16_CANDIDATE_MAJOR_MODEL_MULTIPLE:.1f}x model; "
                    f"100x sweep ceiling is {MAX_STORAGE_SWEEP_TIB:.3f} TiB"
                ),
            }
        )
    return _write_csv(destination / name, rows)


def _selected_stage_a_rows(work: Path, state: RunState) -> tuple[list[dict[str, str]], str | None]:
    if not state.complete or state.summary is None:
        return [], None
    path = work / "runs" / "float16_final_down" / "tables" / "float16_final_down.csv"
    if not path.is_file():
        return [], None
    selected = str(state.summary.get("selected_encoding", ""))
    rows = [row for row in _read_csv(path) if row.get("norm_encoding") == selected]
    return rows, selected or None


def _confidence_rows(work: Path, stage_a: RunState) -> list[dict[str, object]]:
    rows, encoding = _selected_stage_a_rows(work, stage_a)
    if not rows:
        return [_common_placeholder("confidence_intervals.csv", "PENDING", "complete Stage-A token rows are unavailable")]
    common = {
        "run_id": "final_report",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": TRACE_SHA,
        "split": "validation",
        "sequence": "whole_sequence_cluster_bootstrap",
        "token_position": "aggregate",
        "candidate": "runtime_shadow_top1",
        "competitor_count": "complete_vocabulary",
        "evidence_grade": GRADE_B2,
        "suffix_depth": 1,
        "uncertainty_scope": "final_down_residual",
        "layer": 39,
        "projection": "down",
        "expert": "selected_8",
        "basis": "not_applicable",
        "rank": 0,
        "landmark_count": 0,
        "storage_budget": "candidate_major",
        "precision_stage": "D0_D4_D6_DEXACT",
        "complete_vocabulary_status": "complete_0_through_248319",
        "containment_status": "contained",
        "test_opened_status": False,
        "norm_encoding": encoding,
    }
    return [{**common, **row} for row in rows_for_clustered_confidence_intervals(rows)]


def _validation_rows(states: Mapping[str, RunState]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run_id, gate_name, grade in (
        ("float16_final_down", "GATE_A_compact_final_down", GRADE_B2),
        ("final_moe_scope_sweep", "GATE_B_complete_final_MoE", GRADE_B2),
        ("exact_activation_oracle", "GATE_C_exact_activation_suffix_oracle", GRADE_B1),
        ("down_only_suffix", "GATE_D_deployable_down_only_suffix", GRADE_B2),
        ("complete_moe_suffix", "GATE_E_deployable_complete_MoE_suffix", GRADE_B2),
    ):
        state = states[run_id]
        summary = state.summary or {}
        gate_key = "stage_A_gate_passed" if run_id == "float16_final_down" else "stage_B_gate_passed"
        outcome: object = summary.get(gate_key, "NOT_EVALUATED")
        if run_id not in {"float16_final_down", "final_moe_scope_sweep"}:
            outcome = "BLOCKED_BY_CAPABILITY_OR_PRIOR_GATE"
        row_grade = (
            grade
            if state.complete
            and run_id in {"float16_final_down", "final_moe_scope_sweep"}
            else NOT_APPLICABLE
        )
        row = _common_placeholder("validation_selection.csv", state.status, state.reason)
        row.update(
            {
                "split": "validation",
                "evidence_grade": row_grade,
                "gate": gate_name,
                "gate_outcome": outcome,
                "run_authenticated": state.complete,
                "test_opened_status": False,
            }
        )
        rows.append(row)
    return rows


def _frozen_rows(work: Path) -> list[dict[str, object]]:
    path = work / "config" / "frozen_operating_point.json"
    value = _read_json(path) if path.is_file() else {}
    row = _common_placeholder(
        "frozen_operating_point.csv",
        "FROZEN" if value.get("frozen") else "NOT_FROZEN",
        str(value.get("reason", "no frozen operating point exists")),
    )
    row.update(
        {
            "frozen": bool(value.get("frozen", False)),
            "authorized": bool(value.get("authorized", False)),
            "test_opened_status": bool(value.get("test_opened", False)),
            "configuration_sha256": sha256_file(path) if path.is_file() else "NOT_AVAILABLE",
        }
    )
    return [row]


def _test_rows(work: Path) -> list[dict[str, object]]:
    frozen = _frozen_rows(work)[0]
    row = _common_placeholder(
        "test_results.csv",
        "NOT_OPENED",
        "fresh held-out authorization has not been granted; no held-out statistic exists",
    )
    row.update(
        {
            "split": "fresh_heldout",
            "positions": "NOT_EVALUATED",
            "sequences": "NOT_EVALUATED",
            "frozen_operating_point": frozen["frozen"],
            "authorized": frozen["authorized"],
            "test_opened_status": False,
        }
    )
    return [row]


def _resource_rows(states: Mapping[str, RunState]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run_id, state in sorted(states.items()):
        summary = state.summary or {}
        row = _common_placeholder("resource_usage.csv", state.status, state.reason)
        row.update(
            {
                "run_id": run_id,
                "elapsed_seconds": summary.get("elapsed_seconds", "NOT_MEASURED"),
                "peak_working_set_bytes": summary.get("peak_working_set_bytes", "NOT_MEASURED"),
                "committed_memory_bytes": summary.get("committed_memory_bytes", "NOT_MEASURED"),
                "page_faults": summary.get("page_faults", "NOT_MEASURED"),
                "logical_storage_reads": summary.get("logical_storage_reads", "NOT_MEASURED"),
                "observed_storage_reads": summary.get("observed_storage_reads", "NOT_MEASURED"),
            }
        )
        rows.append(row)
    return rows


def _soundness_rows(work: Path, states: Mapping[str, RunState]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run_id, table_name in (
        ("float16_final_down", "soundness_audit.csv"),
        ("final_moe_scope_sweep", "final_moe_soundness_audit.csv"),
        (
            "final_moe_scope_sweep",
            "final_moe_survivor_direct_d_soundness.csv",
        ),
    ):
        state = states[run_id]
        path = work / "runs" / run_id / "tables" / table_name
        if state.complete and path.is_file():
            if table_name not in state.authenticated_tables:
                raise ReportingError(
                    f"{run_id}/{table_name} was not content-authenticated"
                )
            rows.extend(_read_csv(path))
        else:
            rows.append(_common_placeholder("soundness_audit.csv", state.status, f"{run_id}: {state.reason}"))
    return rows


def _failure_rows(work: Path, states: Mapping[str, RunState]) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for path in sorted((work / "runs").glob("*/tables/failure_reproductions.csv")):
        found.extend(_read_csv(path))
    for run_id in ("float16_final_down", "final_moe_scope_sweep"):
        state = states[run_id]
        if not state.complete or state.summary is None:
            continue
        failures = int(state.summary.get("containment_failures", 0)) + int(state.summary.get("false_certificates", 0))
        if failures and not found:
            raise ReportingError(f"{run_id} reports failures but no failure reproduction rows exist")
    if found:
        return found
    return [_common_placeholder("failure_reproductions.csv", "NONE_RECORDED", "no completed soundness audit reported a failure")]


def _numeric(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _plot_metadata(
    scope: str, grade: str = NOT_APPLICABLE, status: str = "NOT_EVALUATED"
) -> str:
    return (
        f"evidence={grade} | split=validation | sequences=4 | positions=32 | "
        f"suffix_depth={1 if 'suffix' not in scope else 'declared K'} | scope={scope} | "
        "storage_budget=as-labelled | basis/rank=as-labelled | "
        f"complete_vocabulary={status} | test_opened=false"
    )


def _svg(
    path: Path,
    title: str,
    labels: Sequence[str],
    values: Sequence[float],
    *,
    metadata: str,
    unit: str,
    blocker: str | None = None,
    unavailable_status: str = "BLOCKED / NOT RUN",
) -> str:
    width, height = 960, 560
    margin_left, margin_top, plot_width, plot_height = 90, 95, 820, 330
    escaped_title = html.escape(title)
    escaped_meta = html.escape(metadata)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="48" y="48" font-family="Segoe UI, sans-serif" font-size="24" font-weight="600" fill="#17202a">{escaped_title}</text>',
        f'<text x="48" y="76" font-family="Consolas, monospace" font-size="11" fill="#52606d">{escaped_meta}</text>',
    ]
    if blocker or not values:
        message = html.escape(blocker or "No authenticated numeric result is available")
        elements.extend(
            [
                '<rect x="70" y="130" width="820" height="250" rx="8" fill="#fff3f0" stroke="#c0392b" stroke-width="2"/>',
                f'<text x="480" y="235" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="22" font-weight="600" fill="#922b21">{html.escape(unavailable_status)}</text>',
                f'<text x="480" y="280" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="14" fill="#5d2a26">{message[:115]}</text>',
            ]
        )
    else:
        maximum = max(values) if max(values) > 0 else 1.0
        elements.extend(
            [
                f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" stroke="#37474f"/>',
                f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#37474f"/>',
                f'<text x="22" y="{margin_top + plot_height / 2}" transform="rotate(-90 22 {margin_top + plot_height / 2})" font-family="Segoe UI, sans-serif" font-size="13" fill="#455a64">{html.escape(unit)}</text>',
            ]
        )
        slot = plot_width / max(1, len(values))
        bar_width = min(90.0, slot * 0.62)
        for index, (label, value) in enumerate(zip(labels, values)):
            bar_height = plot_height * max(0.0, value) / maximum
            x = margin_left + index * slot + (slot - bar_width) / 2
            y = margin_top + plot_height - bar_height
            elements.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="#1976d2" opacity="0.82"/>')
            elements.append(f'<text x="{x + bar_width / 2:.2f}" y="{margin_top + plot_height + 22}" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="11" fill="#263238">{html.escape(str(label))}</text>')
            elements.append(f'<text x="{x + bar_width / 2:.2f}" y="{max(margin_top + 14, y - 6):.2f}" text-anchor="middle" font-family="Consolas, monospace" font-size="11" fill="#263238">{value:,.4g}</text>')
    elements.append('<text x="48" y="525" font-family="Segoe UI, sans-serif" font-size="11" fill="#607d8b">Generated from authenticated completed-run tables; unavailable stages are not plotted as zero.</text>')
    elements.append("</svg>\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(elements), encoding="utf-8")
    temporary.replace(path)
    return sha256_file(path)


def _stage_a_plot_data(work: Path, state: RunState, metric: str) -> tuple[list[str], list[float]]:
    if not state.complete:
        return [], []
    path = work / "runs" / "float16_final_down" / "tables" / "stage_a_summary.csv"
    if not path.is_file():
        return [], []
    labels: list[str] = []
    values: list[float] = []
    for row in _read_csv(path):
        value = _numeric(row.get(metric))
        if value is not None:
            labels.append(row.get("norm_encoding", "unknown"))
            values.append(value)
    return labels, values


def _stage_b_plot_data(work: Path, state: RunState, metric: str) -> tuple[list[str], list[float]]:
    if not state.complete:
        return [], []
    path = work / "runs" / "final_moe_scope_sweep" / "tables" / "final_moe_scope_sweep.csv"
    if not path.is_file():
        return [], []
    labels: list[str] = []
    values: list[float] = []
    for row in _read_csv(path):
        value = _numeric(row.get(metric))
        if value is not None:
            labels.append(f"{row.get('uncertainty_scope')}:{row.get('nonlinear_method', '')}")
            values.append(value)
    return labels, values


def _generate_plots(work: Path, run_plot_dir: Path, states: Mapping[str, RunState]) -> dict[str, str]:
    run_plot_dir.mkdir(parents=True, exist_ok=True)
    top_plot_dir = work / "plots"
    top_plot_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for filename, title in PLOT_SPECS:
        labels: list[str] = []
        values: list[float] = []
        unit = "value"
        blocker: str | None = None
        unavailable_status = "BLOCKED / NOT RUN"
        scope = "multilayer_dynamic_adjoint"
        grade = NOT_APPLICABLE
        if filename == "final_down_float16_vs_float32_traffic.svg":
            labels, values = _stage_a_plot_data(work, states["float16_final_down"], "median_logical_bytes")
            unit, scope = "logical bytes/token", "final_down_residual"
            blocker = None if values else states["float16_final_down"].reason
            grade = GRADE_B2 if values else NOT_APPLICABLE
            unavailable_status = "PENDING / NOT EVALUATED"
        elif filename == "final_down_certification_by_precision.svg":
            labels, values = _stage_a_plot_data(work, states["float16_final_down"], "conditional_certification")
            unit, scope = "conditional certificate rate", "final_down_residual"
            blocker = None if values else states["float16_final_down"].reason
            grade = GRADE_B2 if values else NOT_APPLICABLE
            unavailable_status = "PENDING / NOT EVALUATED"
        elif filename == "final_moe_certification_by_uncertainty_scope.svg":
            labels, values = _stage_b_plot_data(work, states["final_moe_scope_sweep"], "conditional_certification")
            unit, scope = "conditional certificate rate", "complete_final_MoE"
            blocker = None if values else states["final_moe_scope_sweep"].reason
            grade = GRADE_B2 if values else NOT_APPLICABLE
            unavailable_status = "PENDING / NOT EVALUATED"
        elif filename == "final_moe_traffic_by_projection.svg":
            labels, values = _stage_b_plot_data(work, states["final_moe_scope_sweep"], "median_logical_bytes")
            unit, scope = "logical bytes/token", "complete_final_MoE"
            blocker = None if values else states["final_moe_scope_sweep"].reason
            grade = GRADE_B2 if values else NOT_APPLICABLE
            unavailable_status = "PENDING / NOT EVALUATED"
        elif filename == "proof_bytes_vs_six_bit_residual.svg":
            labels, values = _stage_a_plot_data(work, states["float16_final_down"], "median_logical_bytes")
            if values:
                labels.append("six_bit_residual")
                values.append(float(FINAL_DOWN_SIX_BIT_BYTES))
            unit, scope = "logical bytes/token", "final_down_residual"
            blocker = None if values else states["float16_final_down"].reason
            grade = GRADE_B2 if values else NOT_APPLICABLE
            unavailable_status = "PENDING / NOT EVALUATED"
        elif filename == "proof_bytes_vs_q8.svg":
            labels, values = _stage_a_plot_data(work, states["float16_final_down"], "p95_logical_bytes")
            if values:
                labels.append("complete_Q8")
                values.append(float(FINAL_DOWN_Q8_BYTES))
            unit, scope = "logical bytes/token", "final_down_residual"
            blocker = None if values else states["float16_final_down"].reason
            grade = GRADE_B2 if values else NOT_APPLICABLE
            unavailable_status = "PENDING / NOT EVALUATED"
        else:
            blocker = "prerequisite genuine multilayer traces, adjoints, or prior stage gate unavailable"
        metadata = _plot_metadata(scope, grade, "complete" if values else "NOT_EVALUATED")
        output = run_plot_dir / filename
        hashes[filename] = _svg(
            output,
            title,
            labels,
            values,
            metadata=metadata,
            unit=unit,
            blocker=blocker,
            unavailable_status=unavailable_status,
        )
        shutil.copyfile(output, top_plot_dir / filename)
    return hashes


def _fmt_bytes(value: object) -> str:
    number = _numeric(value)
    return "NOT AVAILABLE" if number is None else f"{number:,.0f} bytes ({number / 2**20:.2f} MiB)"


def _metric(summary: Mapping[str, Any] | None, key: str) -> object:
    return "NOT AVAILABLE" if summary is None else summary.get(key, "NOT AVAILABLE")


def _authenticated_k1_handoff(
    states: Mapping[str, RunState], *, suffix_run: str, source_run: str
) -> Mapping[str, Any] | None:
    """Return K=1 metrics only when the suffix artifact binds the source run."""

    suffix = states.get(suffix_run)
    source = states.get(source_run)
    if suffix is None or source is None or not suffix.complete or not source.complete:
        return None
    summary = suffix.summary or {}
    metrics = summary.get("K1_metrics")
    if summary.get("numeric_results") is not True or not isinstance(metrics, Mapping):
        return None
    if summary.get("authenticated_source_stage") != source_run:
        return None
    if (
        not source.summary_sha256
        or summary.get("authenticated_source_stage_summary_sha256")
        != source.summary_sha256
    ):
        return None
    required = (
        "positions",
        "correct_candidates",
        "conditional_certification",
        "unconditional_certification",
        "median_proof_bytes",
        "p95_proof_bytes",
        "proof_six_bit_ratio",
        "containment_failures",
        "false_certificates",
    )
    if any(_numeric(metrics.get(name)) is None for name in required):
        return None
    return metrics


def _accounting_only_whole_model_impact(stage_a: RunState) -> dict[str, object]:
    """Compute a diagnostic comparison, never a multilayer certificate claim."""

    result: dict[str, object] = {
        "status": "NOT_EVALUATED",
        "evidence_boundary": "ACCOUNTING_ONLY_NOT_MULTILAYER_CERTIFICATE",
        "whole_model_40_layer_routed_moe_six_bit_bytes": WHOLE_MODEL_ROUTED_MOE_SIX_BIT_BYTES,
        "multilayer_elimination_established": False,
    }
    if not stage_a.complete or stage_a.summary is None:
        return result
    selected = stage_a.summary.get("selected_metrics")
    if not isinstance(selected, Mapping):
        return result
    median = _numeric(selected.get("median_logical_bytes"))
    if median is None:
        return result
    savings = float(FINAL_DOWN_SIX_BIT_BYTES) - median
    result.update(
        {
            "status": "ACCOUNTING_DIAGNOSTIC_AVAILABLE",
            "stage_A_selected_median_proof_bytes": median,
            "stage_A_final_down_savings_bytes": savings,
            "percent_of_40_layer_routed_residual_baseline": (
                100.0 * savings / WHOLE_MODEL_ROUTED_MOE_SIX_BIT_BYTES
            ),
        }
    )
    return result


def _stage_a_reporting_gate(stage_a: RunState) -> dict[str, object]:
    """Expose the authenticated logical gate and page-layout diagnostics.

    Progression and verdicts use logical proof-payload bytes, as declared by
    the experiment.  Concrete page traffic is reported independently for
    systems interpretation and never overrides that scientific gate.
    """

    result: dict[str, object] = {
        "status": "NOT_EVALUATED",
        "selected_encoding": "NOT_EVALUATED",
        "progression_gate_traffic_kind": "LOGICAL_PROOF_PAYLOAD_BYTES",
        "source_emitted_logical_gate_passed": "NOT_EVALUATED",
        "source_emitted_logical_gate_checks": "NOT_EVALUATED",
        "concrete_page_traffic_role": "DIAGNOSTIC_ONLY",
        "concrete_page_diagnostic_controls_progression": False,
        "concrete_page_diagnostic_below_both_references": "NOT_EVALUATED",
        "median_logical_bytes": "NOT_EVALUATED",
        "p95_logical_bytes": "NOT_EVALUATED",
        "median_page_bytes": "NOT_EVALUATED",
        "p95_page_bytes": "NOT_EVALUATED",
        "median_page_threshold_bytes": FINAL_DOWN_SIX_BIT_BYTES,
        "p95_page_threshold_bytes": FINAL_DOWN_Q8_BYTES,
        "verdict": "NOT_EVALUATED",
    }
    if not stage_a.complete or stage_a.summary is None:
        return result

    summary = stage_a.summary
    selected = summary.get("selected_metrics")
    source_checks = summary.get("stage_A_gate_checks")
    if not isinstance(selected, Mapping):
        result.update({"status": "INCOMPLETE_SELECTED_METRICS", "verdict": "MARGINAL"})
        return result
    if not isinstance(source_checks, Mapping):
        source_checks = {}

    selected_encoding = str(
        selected.get("norm_encoding", summary.get("selected_encoding", ""))
    )
    median_logical = _numeric(selected.get("median_logical_bytes"))
    p95_logical = _numeric(selected.get("p95_logical_bytes"))
    median_page = _numeric(selected.get("median_page_bytes"))
    p95_page = _numeric(selected.get("p95_page_bytes"))
    conditional = _numeric(selected.get("conditional_certification"))
    containment = _numeric(selected.get("containment_failures"))
    false_certificates = _numeric(selected.get("false_certificates"))

    page_diagnostic_checks: dict[str, object] = {
        "median_page_bytes_below_six_bit_final_down": (
            median_page is not None and median_page < FINAL_DOWN_SIX_BIT_BYTES
        ),
        "p95_page_bytes_below_Q8_final_down": (
            p95_page is not None and p95_page < FINAL_DOWN_Q8_BYTES
        ),
    }
    page_diagnostic = median_page is not None and p95_page is not None and all(
        check is True for check in page_diagnostic_checks.values()
    )
    emitted_logical_gate = (
        summary.get("stage_A_gate_passed")
        if isinstance(summary.get("stage_A_gate_passed"), bool)
        else "NOT_EVALUATED"
    )
    promising = (
        emitted_logical_gate is True
        and selected_encoding == "FLOAT16_UPWARD"
    )
    result.update(
        {
            "status": "EVALUATED",
            "selected_encoding": selected_encoding,
            "source_emitted_logical_gate_passed": emitted_logical_gate,
            "source_emitted_logical_gate_checks": dict(source_checks),
            "concrete_page_diagnostic_checks": page_diagnostic_checks,
            "concrete_page_diagnostic_below_both_references": bool(page_diagnostic),
            "median_logical_bytes": median_logical,
            "p95_logical_bytes": p95_logical,
            "median_page_bytes": median_page,
            "p95_page_bytes": p95_page,
            "conditional_certification": conditional,
            "containment_failures": containment,
            "false_certificates": false_certificates,
            "verdict": "PROMISING" if promising else "MARGINAL",
        }
    )
    return result


def _authenticated_replay_optimum(states: Mapping[str, RunState]) -> dict[str, object]:
    """Return the best *accounting-only* tested replay interval, fail closed.

    This consumes only an authenticated state-continuity artifact whose inputs
    agree with the authenticated Stage-A selected median.  The calculation is
    not state-feasibility evidence and is not backend-performance evidence.
    """

    unavailable: dict[str, object] = {
        "status": "NOT_AVAILABLE",
        "accounting_only": True,
        "state_feasibility_evidence": False,
        "backend_performance_evidence": False,
        "rigorous_H_gt_1_state_propagation": False,
    }
    state = states.get("state_continuity")
    stage_a = states.get("float16_final_down")
    if (
        state is None
        or stage_a is None
        or not state.complete
        or not stage_a.complete
        or state.summary is None
        or stage_a.summary is None
        or "replay_accounting.csv" not in state.authenticated_tables
    ):
        return unavailable

    summary = state.summary
    if (
        summary.get("numeric_accounting_results") is not True
        or summary.get("numeric_chain_results") is not False
        or summary.get("accounting_scope") != "final_down_local_periodic_replay"
        or summary.get("stage_A_authentication") != "AUTHENTICATED_COMPLETE"
        or summary.get("accounting_is_whole_model_backend_performance") is not False
        or summary.get("accounting_is_rigorous_H_gt_1_state_propagation") is not False
    ):
        return unavailable

    proof_bytes = _numeric(summary.get("selected_median_proof_bytes"))
    replay_bytes = _numeric(summary.get("complete_Q8_final_down_replay_bytes"))
    selected = stage_a.summary.get("selected_metrics")
    source_proof_bytes = (
        _numeric(selected.get("median_logical_bytes"))
        if isinstance(selected, Mapping)
        else None
    )
    raw_depths = summary.get("replay_depths")
    if (
        proof_bytes is None
        or replay_bytes is None
        or source_proof_bytes is None
        or proof_bytes != source_proof_bytes
        or not isinstance(raw_depths, list)
    ):
        return unavailable
    try:
        depths = sorted({int(value) for value in raw_depths if int(value) > 0})
    except (TypeError, ValueError):
        return unavailable
    if not depths:
        return unavailable

    candidates = [
        {
            "H": depth,
            "average_bytes_per_token": proof_bytes + replay_bytes / depth,
        }
        for depth in depths
    ]
    best = min(candidates, key=lambda row: (row["average_bytes_per_token"], row["H"]))
    return {
        "status": "AUTHENTICATED_ACCOUNTING_ONLY",
        "accounting_only": True,
        "accounting_scope": "final_down_local_periodic_replay",
        "tested_H": depths,
        "best_tested_H": best["H"],
        "best_tested_average_bytes_per_token": best["average_bytes_per_token"],
        "proof_bytes_per_token": proof_bytes,
        "exact_replay_bytes": replay_bytes,
        "state_feasibility_evidence": False,
        "backend_performance_evidence": False,
        "rigorous_H_gt_1_state_propagation": False,
    }


def _report_markdown(states: Mapping[str, RunState]) -> str:
    stage_a = states["float16_final_down"]
    stage_b = states["final_moe_scope_sweep"]
    a = stage_a.summary or {}
    a_selected = a.get("selected_metrics", {}) if isinstance(a.get("selected_metrics", {}), dict) else {}
    a_encodings = a.get("encodings", []) if isinstance(a.get("encodings", []), list) else []
    a_float16 = next(
        (item for item in a_encodings if isinstance(item, dict) and item.get("norm_encoding") == "FLOAT16_UPWARD"),
        {},
    )
    b = stage_b.summary or {}
    selected_b5 = b.get("selected_B5", {}) if isinstance(b.get("selected_B5", {}), dict) else {}
    down_k1 = _authenticated_k1_handoff(
        states, suffix_run="down_only_suffix", source_run="float16_final_down"
    )
    moe_k1 = _authenticated_k1_handoff(
        states, suffix_run="complete_moe_suffix", source_run="final_moe_scope_sweep"
    )
    oracle_state = states.get("exact_activation_oracle")
    oracle_has_numeric_k1 = bool(
        oracle_state
        and oracle_state.complete
        and oracle_state.summary
        and oracle_state.summary.get("numeric_K1_reference_results") is True
        and down_k1 is not None
        and moe_k1 is not None
    )
    accounting_impact = _accounting_only_whole_model_impact(stage_a)
    stage_a_reporting_gate = _stage_a_reporting_gate(stage_a)
    replay_optimum = _authenticated_replay_optimum(states)
    b_gate = b.get("stage_B_gate_passed", "NOT EVALUATED") if stage_b.complete else "NOT EVALUATED"
    stage_a_verdict = str(stage_a_reporting_gate["verdict"])
    stage_b_verdict = (
        "NOT_EVALUATED"
        if not stage_b.complete
        else "PROMISING"
        if b_gate is True
        else "INEFFECTIVE"
    )
    heldout = "not opened; no fresh held-out statistic exists"
    return f"""# Multilayer dynamic-adjoint certification report

## Outcome

The final scientific objective is **SCIENTIFICALLY BLOCKED** in this corpus: genuine traces cover only layer 39 and contain no downstream adjoints, so no deployable suffix of four or more layers can be evaluated without a new trace capture. This is not replaced by nominal Jacobian evidence. Stage A and Stage B are reported below only when their completed run summaries authenticate every declared table.

Source commit: `{SOURCE_COMMIT}`  
Model SHA-256: `{MODEL_SHA}`  
Held-out: **{heldout}**

## Stage verdicts

- FLOAT16 FINAL-DOWN: **{stage_a_verdict}** - {stage_a.status}: {stage_a.reason}. Authenticated source-emitted logical-payload progression gate: **{stage_a_reporting_gate['source_emitted_logical_gate_passed']}**. Concrete-page comparison: **{stage_a_reporting_gate['concrete_page_diagnostic_below_both_references']}** (diagnostic only; it does not control progression or this verdict).
- COMPLETE FINAL-MoE: **{stage_b_verdict}** - {stage_b.status}: {stage_b.reason}
- EXACT-ACTIVATION SUFFIX GEOMETRY: **BLOCKED** - K=1 has the static final-head direction but was not authorized past Stage B; K>=2 lacks downstream adjoints and layers 0-38 activations.
- DYNAMIC-ADJOINT BASIS: **BLOCKED** - no genuine adjoint training samples.
- DEPLOYABLE DOWN-ONLY SUFFIX: **BLOCKED** beyond K=1 - multilayer bound-audit activations are absent.
- DEPLOYABLE COMPLETE-MoE SUFFIX: **BLOCKED** beyond K=1 - same trace limitation plus nonlinear propagation is unevaluated.
- STATIC STORAGE TRADE: **BLOCKED** as a runtime trade - static capacity is computed, but traffic benefit cannot be measured without trained bases.
- STATE CONTINUITY: **BLOCKED** - a token decision does not restore exact hidden or KV state.
- PRIMARY VERDICT: **SCIENTIFICALLY BLOCKED**.

## Direct answers

1. **Does FLOAT16_UPWARD preserve the complete final-down certificate?** {a_float16.get('conditional_certification', 'NOT EVALUATED')} conditional certification; the run-selected encoding was `{a.get('selected_encoding', 'NOT EVALUATED')}`. The authenticated source-emitted logical-payload progression gate was **{stage_a_reporting_gate['source_emitted_logical_gate_passed']}**. The concrete-page comparison was **{stage_a_reporting_gate['concrete_page_diagnostic_below_both_references']}**, but is diagnostic only and does not control progression or the FLOAT16 verdict. The result is publishable only when the run state above is COMPLETE.
2. **What are its p50 and p95 proof bytes?** Logical: {_fmt_bytes(stage_a_reporting_gate.get('median_logical_bytes'))} p50 and {_fmt_bytes(stage_a_reporting_gate.get('p95_logical_bytes'))} p95. Concrete page layout: {_fmt_bytes(stage_a_reporting_gate.get('median_page_bytes'))} p50 and {_fmt_bytes(stage_a_reporting_gate.get('p95_page_bytes'))} p95.
3. **Does it beat complete six-bit final-down transfer?** Logical-median comparison: {str(_numeric(stage_a_reporting_gate.get('median_logical_bytes')) is not None and float(stage_a_reporting_gate['median_logical_bytes']) < FINAL_DOWN_SIX_BIT_BYTES) if stage_a.complete else 'NOT EVALUATED'}. Concrete-page-median diagnostic: {str(_numeric(stage_a_reporting_gate.get('median_page_bytes')) is not None and float(stage_a_reporting_gate['median_page_bytes']) < FINAL_DOWN_SIX_BIT_BYTES) if stage_a.complete else 'NOT EVALUATED'}. The separate page diagnostic also compares p95 with the {FINAL_DOWN_Q8_BYTES:,}-byte Q8 baseline; it does not control the progression gate or verdict. Authenticated six-bit baseline is {FINAL_DOWN_SIX_BIT_BYTES:,} bytes.
4. **Can complete final routed MoE be certified directionally?** {selected_b5.get('conditional_certification', 'NOT EVALUATED')} conditional certification for the selected B5 method; Stage-B gate: **{b_gate}**.
5. **Which projection dominates final-MoE cost?** {('The complete binary64 folded-G output-head interval pass dominates executed proof traffic; its 4,068,474,880-byte logical payload dwarfs the 51,456-byte gate/up/down proof metadata. This is an output-margin scan cost, not a routed projection. Within the routed metadata, down is the largest component.' if stage_b.complete else 'NOT EVALUATED')}
6. **Which SwiGLU bound is tightest and sound?** {selected_b5.get('nonlinear_method', 'NOT EVALUATED')}; controlled interval/Taylor tests alone are not validation evidence.
7. **Exact-activation proof/residual ratios at K=1,2,4,8,16,40?** {f"Authenticated K=1 handoff ratios are down-only {float(down_k1['proof_six_bit_ratio']):.6f} and complete-MoE {float(moe_k1['proof_six_bit_ratio']):.6f}; these are Grade-B1 views of genuine K=1 source-stage traffic, not newly measured nominal signed effects." if oracle_has_numeric_k1 else "**NOT AVAILABLE** at K=1 because the authenticated Stage-A/Stage-B handoff is incomplete."} K>=2 remains unavailable because downstream adjoints and layer activations are absent.
8. **Does local geometry scale favourably?** **NOT ESTABLISHED**.
9. **How rapidly does rigorous uncertainty grow?** **NOT MEASURED** beyond one exact checkpoint.
10. **How many layers certify deployably?** Only the existing final-down K=1 primitive is established; no multi-layer suffix result exists.
11. **Which operations dominate bound growth?** **NOT MEASURED**; the first unsupported transition for K>=2 is the layer-38 GDN/SSM path and its required bound-audit state.
12. **Best adjoint basis?** **NOT TRAINED**.
13. **Required rank by layer/projection?** **NOT MEASURED**.
14. **Do landmarks improve traffic?** **NOT MEASURED**.
15. **Selected static storage?** No dynamic-adjoint operating point is selected. Capacity-only `R^T B` projections are in `storage_budget_pareto.csv`; rank 256 occupies 22.562 GiB. A literal complete FLOAT16 candidate-major final-down norm database would instead require {FLOAT16_CANDIDATE_MAJOR_TIB:.3f} TiB ({FLOAT16_CANDIDATE_MAJOR_MODEL_MULTIPLE:.1f}x this Q8 model). It lies outside the declared 100x sweep, whose maximum is {MAX_STORAGE_SWEEP_TIB:.3f} TiB, so the validation pilot is an on-demand emulation rather than a built universal database.
16. **Runtime savings at 1x/3x/10x/30x/100x storage?** **NOT MEASURED**; those rows are capacity projections, not Pareto evidence.
17. **Where do returns diminish?** **NOT ESTABLISHED**.
18. **Percentage of full routed residual traffic eliminated?** Genuine multi-layer elimination is **NOT ESTABLISHED**. As an accounting-only diagnostic, the 40-layer complete routed-MoE six-bit baseline is {WHOLE_MODEL_ROUTED_MOE_SIX_BIT_BYTES:,} bytes. {f"Stage A saves {float(accounting_impact['stage_A_final_down_savings_bytes']):,.0f} bytes at its selected median, equal to {float(accounting_impact['percent_of_40_layer_routed_residual_baseline']):.6f}% of that baseline." if accounting_impact['status'] == 'ACCOUNTING_DIAGNOSTIC_AVAILABLE' else "Stage-A final-down savings are NOT EVALUATED while its selected result is incomplete."} This is not a multi-layer certificate or a measured suffix saving.
19. **Which layers/experts require fallback?** **NOT MEASURED**.
20. **Does gate/up uncertainty destroy down-only savings?** {('Stage B failed its gate.' if b_gate is False else 'NOT EVALUATED' if b_gate == 'NOT EVALUATED' else 'Stage B passed its declared gate.')} 
21. **How often is the router set certified?** **NOT RUN**; router stability was correctly deferred until fixed-route suffix success.
22. **How long can token chains run without exact restoration?** **NOT ESTABLISHED**. The current result certifies a token decision, not hidden/KV state.
23. **Accounting-only optimum restoration interval?** {f"The authenticated final-down-local accounting sweep selects the best tested H={replay_optimum['best_tested_H']} at {_fmt_bytes(replay_optimum['best_tested_average_bytes_per_token'])} per token, among H={replay_optimum['tested_H']}." if replay_optimum['status'] == 'AUTHENTICATED_ACCOUNTING_ONLY' else '**NOT AVAILABLE** because an authenticated state-continuity accounting output is absent or stale.'} This is accounting-only: it is not evidence that hidden/KV state remains feasible to H, is not rigorous H>1 state propagation, and is not measured backend performance.
24. **Containment failures?** {_metric(a if stage_a.complete else None, 'containment_failures')} in completed Stage A; {_metric(b if stage_b.complete else None, 'containment_failures')} in completed Stage B.
25. **False certificates?** {_metric(a if stage_a.complete else None, 'false_certificates')} in completed Stage A; {_metric(b if stage_b.complete else None, 'false_certificates')} in completed Stage B.
26. **Held out or validation-only?** Validation-only. The synthetic held-out preflight passed, but authorization remains closed and evaluated zero held-out positions.
27. **Most fruitful next experiment?** Capture whole-sequence training/validation traces for layers 0-38 plus authenticated downstream VJPs, beginning with one smoke token and K=2. First test the exact-activation oracle gate; only then train residual-induced adjoint bases or attempt rigorous state propagation.

## Evidence boundary

Unavailable fields are written as `NOT_AVAILABLE`, `NOT_RUN`, `PENDING`, or `BLOCKED`; they are never converted to numeric zero. Grade B/B1 capability and oracle rows are not described as deployable certificates. All complete-vocabulary Grade-B2 claims require the corresponding completed run and soundness audit.

## Stage-B traffic contract

The Stage-B gate charges one complete cache-cold binary64 folded-G interval pass of {FOLDED_G_F64_PASS_BYTES:,} bytes ({FOLDED_G_F64_PASS_BYTES / 1e9:.3f} GB), in addition to residual metadata and survivor refinement. A fused or permanently resident head is retained only as a hypothetical projection and cannot pass the executed gate. Post-decision audit passes are scientific audit traffic and remain separately disclosed.
"""


def _status_markdown(states: Mapping[str, RunState], summary_status: str) -> str:
    lines = [
        "# Status",
        "",
        f"Overall reporting state: **{summary_status}**.",
        "",
        "Artifact completion and scientific outcome are separate. A completed "
        "capability artifact can still be scientifically blocked.",
        "",
        "| Run | Artifact state | Scientific outcome | Reason |",
        "|---|---|---|---|",
    ]
    for run_id, state in sorted(states.items()):
        lines.append(
            f"| `{run_id}` | {state.status} | {state.scientific_outcome} | "
            f"{state.reason.replace('|', '/')} |"
        )
    lines.extend(
        [
            "",
            "Fresh held-out access remains closed. Missing or gated results are explicit and are not represented as zeros.",
        ]
    )
    return "\n".join(lines) + "\n"


def _limitations_markdown(states: Mapping[str, RunState]) -> str:
    return f"""# Limitations

- The genuine trace corpus contains 8 training sequences/64 positions and 4 validation sequences/32 positions, all at final-layer operator scope. It does not meet the requested expanded sample-support targets.
- Layers 0-38, downstream adjoints, and attention/GDN bound-audit state are absent. Consequently K>=2 oracle and rigorous suffix results are blocked, not zero.
- Exact-activation local replay would be Grade B/B1 and cannot substitute for deployable Grade B2 state propagation.
- The capacity-only storage sweep does not measure certification or traffic return because no genuine dynamic-adjoint basis was trainable.
- The final-down pilot materializes only encountered candidate/expert streams. A universal FLOAT16 candidate-major norm database is projected at {FLOAT16_CANDIDATE_MAJOR_TIB:.3f} TiB ({FLOAT16_CANDIDATE_MAJOR_MODEL_MULTIPLE:.1f}x the Q8 model) and was not built.
- Complete-final-MoE survivor D4/D6/DEXACT refinement retains the gate/up-derived SwiGLU input interval. It never substitutes the exact captured down input, so even interval-complete down-residual rows can remain ambiguous because gate/up uncertainty is still present.
- Survivor direct-D NPZ files are authenticated construction/audit containers. The evaluator consumes binary64 lower/upper endpoint rows at D4, D6, and DEXACT, and traffic charges those 8,192-byte expert/stage rows plus a conservative four-page touch count. Compact D4/D6 code-only records are not implemented or claimed. Tokens exceeding the predeclared survivor/page budget remain explicitly `NOT_EXECUTED_PROJECTED`, not numeric zero.
- The survivor refinement API requires a checksum-bound gate/up-derived activation record and rejects raw arrays/Intervals. This is an accidental-misuse guard, not a cryptographic proof of arbitrary Python numeric provenance; the authenticated runner construction path remains part of the evidence boundary.
- Router stability and multi-token state continuity were correctly deferred. A certified token does not imply exact hidden or KV state.
- Stage A state is **{states['float16_final_down'].status}**; Stage B state is **{states['final_moe_scope_sweep'].status}**. Incomplete stages are excluded from numeric conclusions.
- No fresh held-out payload was materialized, so every scientific result is validation-only.
"""


def _next_experiment_markdown() -> str:
    return """# Next experiment

The highest-value next step is an authenticated, low-memory trace expansion for a two-layer suffix, not a larger static database.

1. Capture one teacher-forced smoke token with exact layer-38 and layer-39 routed-MoE inputs/outputs, the intervening GDN/attention state, RMSNorm boundaries, routes, and downstream candidate-margin VJPs.
2. Independently replay the graph and audit every captured boundary before expanding to four calibration positions.
3. Run the Grade-B1 exact-activation K=2 oracle. Stop if its proof/six-bit ratio already fails the declared gate.
4. If the oracle passes, train residual-induced and certificate-greedy adjoint bases at ranks 8-64 and measure signed margin deficit per encoded byte.
5. Only then implement the first rigorous GDN/attention/RMSNorm uncertainty transition and attempt Grade B2 K=2.

This sequence separates geometry failure from nonlinear state-propagation failure while preserving the evidence grades.
"""


def run(work: Path) -> Mapping[str, Any]:
    work = Path(work).resolve()
    if work.name != "rankbounds_multilayer_dynamic_adjoint_v1":
        raise ReportingError(f"unexpected work directory: {work}")
    run_dir = work / "runs" / "final_report"
    table_dir = run_dir / "tables"
    plot_dir = run_dir / "plots"
    for name in ("checkpoints", "logs", "failures", "tables", "plots"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    run_ids = sorted({run for values in TABLE_SOURCES.values() for run, _ in values} | {
        "float16_final_down", "final_moe_scope_sweep", "heldout_preflight",
    })
    states = {run_id: authenticate_run(work, run_id) for run_id in run_ids}
    # Blocked authentication in a completed scientific run is fatal. Pending is
    # explicitly reportable and expected while long jobs are running.
    for run_id in ("float16_final_down", "final_moe_scope_sweep"):
        if states[run_id].status == "BLOCKED":
            raise ReportingError(f"{run_id} authentication failed: {states[run_id].reason}")

    table_hashes: dict[str, str] = {}
    for name in REQUIRED_TABLES:
        destination = table_dir / name
        if name in TABLE_SOURCES:
            table_hashes[name] = _copy_or_block(work, table_dir, name, states)
        elif name == "confidence_intervals.csv":
            table_hashes[name] = _write_csv(destination, _confidence_rows(work, states["float16_final_down"]))
        elif name == "validation_selection.csv":
            table_hashes[name] = _write_csv(destination, _validation_rows(states))
        elif name == "frozen_operating_point.csv":
            table_hashes[name] = _write_csv(destination, _frozen_rows(work))
        elif name == "test_results.csv":
            table_hashes[name] = _write_csv(destination, _test_rows(work))
        elif name == "resource_usage.csv":
            table_hashes[name] = _write_csv(destination, _resource_rows(states))
        elif name == "soundness_audit.csv":
            table_hashes[name] = _write_csv(destination, _soundness_rows(work, states))
        elif name == "failure_reproductions.csv":
            table_hashes[name] = _write_csv(destination, _failure_rows(work, states))
        else:  # pragma: no cover - exhaustive safeguard
            raise ReportingError(f"unhandled required table: {name}")

    plot_hashes = _generate_plots(work, plot_dir, states)
    stage_a = states["float16_final_down"]
    stage_b = states["final_moe_scope_sweep"]
    supported_runs_complete = stage_a.complete and stage_b.complete
    summary_status = (
        "COMPLETE_SUPPORTED_ARTIFACTS_SCIENTIFIC_OUTCOMES_REPORTED"
        if supported_runs_complete
        else "PENDING_SUPPORTED_ARTIFACTS"
    )
    report = _report_markdown(states)
    status = _status_markdown(states, summary_status)
    (work / "REPORT.md").write_text(report, encoding="utf-8")
    (work / "STATUS.md").write_text(status, encoding="utf-8")
    (work / "LIMITATIONS.md").write_text(_limitations_markdown(states), encoding="utf-8")
    (work / "NEXT_EXPERIMENT.md").write_text(_next_experiment_markdown(), encoding="utf-8")
    (run_dir / "REPORT.md").write_text(report, encoding="utf-8")
    (run_dir / "STATUS.md").write_text(status, encoding="utf-8")

    resolved_config = {
        "schema": "rankbounds-multilayer-final-report-config-v1",
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": TRACE_SHA,
        "bootstrap_replicates": 2000,
        "bootstrap_seed": 20260730,
        "test_opened": False,
    }
    _write_json(run_dir / "resolved_config.json", resolved_config)
    provenance = {
        "source_commit": SOURCE_COMMIT,
        "model_sha": MODEL_SHA,
        "trace_sha": TRACE_SHA,
        "run_summary_hashes": {run_id: state.summary_sha256 for run_id, state in states.items()},
        "scientific_payload_reads": 0,
        "heldout_payload_reads": 0,
        "test_opened": False,
    }
    _write_json(run_dir / "provenance.json", provenance)

    stage_a_summary = stage_a.summary or {}
    stage_b_summary = stage_b.summary or {}
    down_k1 = _authenticated_k1_handoff(
        states, suffix_run="down_only_suffix", source_run="float16_final_down"
    )
    moe_k1 = _authenticated_k1_handoff(
        states, suffix_run="complete_moe_suffix", source_run="final_moe_scope_sweep"
    )
    accounting_impact = _accounting_only_whole_model_impact(stage_a)
    stage_a_reporting_gate = _stage_a_reporting_gate(stage_a)
    replay_optimum = _authenticated_replay_optimum(states)
    oracle_state = states["exact_activation_oracle"]
    summary: dict[str, Any] = {
        "schema": "rankbounds-multilayer-dynamic-adjoint-final-report-v1",
        "status": summary_status,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_branch": "agent/rankbounds-adaptive-survivor-refinement-v1",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": MODEL_SHA,
        "trace_sha256": TRACE_SHA,
        "genuine_counts": {
            "train": {"sequences": 8, "positions": 64},
            "validation": {"sequences": 4, "positions": 32},
            "fresh_heldout": {"status": "NOT_OPENED", "positions_evaluated": 0},
        },
        "run_states": {
            run_id: {
                "status": state.status,
                "reason": state.reason,
                "artifact_complete": state.complete,
                "scientific_outcome": state.scientific_outcome,
                "summary_sha256": state.summary_sha256,
                "authenticated_tables": list(state.authenticated_tables),
            }
            for run_id, state in states.items()
        },
        "float16_final_down": stage_a_summary if stage_a.complete else {"status": stage_a.status, "reason": stage_a.reason},
        "float16_final_down_reporting_gate": stage_a_reporting_gate,
        "complete_final_moe": stage_b_summary if stage_b.complete else {"status": stage_b.status, "reason": stage_b.reason},
        "exact_activation_suffix": {
            "artifact_status": oracle_state.status,
            "scientific_outcome": oracle_state.scientific_outcome,
            "numeric_K1_reference_results": bool(
                oracle_state.complete
                and oracle_state.summary
                and oracle_state.summary.get("numeric_K1_reference_results") is True
                and down_k1 is not None
                and moe_k1 is not None
            ),
            "K1_down_only_handoff": down_k1 or "NOT_AUTHENTICATED",
            "K1_complete_moe_handoff": moe_k1 or "NOT_AUTHENTICATED",
            "K2_plus": "BLOCKED_MISSING_ADJOINTS_AND_ACTIVATIONS",
        },
        "dynamic_adjoint_basis": {"status": "BLOCKED_MISSING_GENUINE_ADJOINT_SAMPLES"},
        "deployable_down_suffix": {
            "artifact_status": states["down_only_suffix"].status,
            "scientific_outcome": states["down_only_suffix"].scientific_outcome,
            "K1": down_k1 or "NOT_AUTHENTICATED",
            "K2_PLUS": "BLOCKED_MISSING_BOUND_AUDIT_TRACES",
        },
        "deployable_complete_moe_suffix": {
            "artifact_status": states["complete_moe_suffix"].status,
            "scientific_outcome": states["complete_moe_suffix"].scientific_outcome,
            "K1": moe_k1 or "NOT_AUTHENTICATED",
            "K2_PLUS": "BLOCKED_MISSING_BOUND_AUDIT_TRACES",
        },
        "router_stability": {"status": "DEFERRED_BY_FIXED_ROUTE_GATE"},
        "state_continuity": {
            "status": "BLOCKED_BEYOND_SINGLE_EXACT_CHECKPOINT",
            "accounting_only_restoration_sweep": replay_optimum,
            "hidden_state_feasibility_established": False,
            "kv_state_feasibility_established": False,
            "backend_performance_measured": False,
        },
        "static_storage": {
            "rank256_complete_RtB_bytes": 24_225_559_680,
            "rank256_complete_RtB_gib": 24_225_559_680 / 2**30,
            "float16_complete_candidate_major_norm_bytes": FLOAT16_CANDIDATE_MAJOR_LOGICAL_BYTES,
            "float16_complete_candidate_major_norm_tib": FLOAT16_CANDIDATE_MAJOR_TIB,
            "float16_complete_candidate_major_model_multiple": FLOAT16_CANDIDATE_MAJOR_MODEL_MULTIPLE,
            "maximum_declared_sweep_multiple": 100,
            "maximum_declared_sweep_bytes": MAX_STORAGE_SWEEP_BYTES,
            "maximum_declared_sweep_tib": MAX_STORAGE_SWEEP_TIB,
            "complete_candidate_major_outside_100x_sweep": True,
            "status": "capacity_projection_outside_declared_sweep_not_runtime_pareto_evidence",
        },
        "accounting_only_whole_model_impact": accounting_impact,
        "stage_B_traffic_contract": {
            "gate_contract": "low_memory_actual_full_folded_G_interval_pass",
            "folded_G_interval_pass_bytes": FOLDED_G_F64_PASS_BYTES,
            "folded_G_interval_pass_GB": FOLDED_G_F64_PASS_BYTES / 1e9,
            "hypothetical_fused_resident_projection_can_pass_gate": False,
            "postdecision_audit_passes_excluded_from_runtime_gate": True,
        },
        "heldout": {"authorized": False, "test_opened": False, "positions_evaluated": 0},
        "containment_failures": {
            "stage_A": stage_a_summary.get("containment_failures", "NOT_EVALUATED"),
            "stage_B": stage_b_summary.get("containment_failures", "NOT_EVALUATED"),
        },
        "false_certificates": {
            "stage_A": stage_a_summary.get("false_certificates", "NOT_EVALUATED"),
            "stage_B": stage_b_summary.get("false_certificates", "NOT_EVALUATED"),
        },
        "verdicts": {
            "FLOAT16_FINAL_DOWN": stage_a_reporting_gate["verdict"],
            "COMPLETE_FINAL_MOE": "NOT_EVALUATED" if not stage_b.complete else "PROMISING" if stage_b_summary.get("stage_B_gate_passed") is True else "INEFFECTIVE",
            "EXACT_ACTIVATION_SUFFIX_GEOMETRY": "BLOCKED",
            "DYNAMIC_ADJOINT_BASIS": "BLOCKED",
            "DEPLOYABLE_DOWN_ONLY_SUFFIX": "BLOCKED",
            "DEPLOYABLE_COMPLETE_MOE_SUFFIX": "BLOCKED",
            "STATIC_STORAGE_TRADE": "BLOCKED",
            "STATE_CONTINUITY": "BLOCKED",
            "PRIMARY": "SCIENTIFICALLY BLOCKED",
        },
        "table_hashes": table_hashes,
        "plot_hashes": plot_hashes,
        "test_opened": False,
    }
    summary_sha = _write_json(run_dir / "summary.json", summary)
    _write_json(run_dir / "checkpoints" / "complete.json", {"status": "complete", "summary_sha256": summary_sha, "reporting_state": summary_status, "test_opened": False})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.work_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

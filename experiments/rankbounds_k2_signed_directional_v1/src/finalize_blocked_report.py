"""Materialize a final fail-closed bundle when Gate A blocks science.

Completed observations are recorded, while downstream quantities remain
explicitly unavailable.  Numeric zero is never substituted for an unrun
experiment, and gross replay sentinels are never promoted to Gate-A evidence.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence


SOURCE_PARENT_COMMIT = "f957a5f78faa1cf66cfbec487daf4590e0b1956b"
SOURCE_EXPERIMENT_HEAD = "39206f5afaf96474f6edb5bbb7c2bc831c4e88ac"
MODEL_SHA256 = "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
TRACE_SHA256 = "915e187e0cea5f5dd6db4384dd0061acbd4d70cb491c5eab47df03ca9488aeee"
RUN_ID = "final-report-20260802"
EXPECTED_BRANCH = "agent/rankbounds-k2-signed-directional-v1"
BLOCK_REASON = (
    "Gate A did not pass: the authenticated one-token replay completed only "
    "gross semantic sentinels, no a-priori replay-agreement threshold was "
    "selected, and the output head covered 8 of 248320 rows."
)

REQUIRED_TABLES: tuple[str, ...] = (
    "baseline_reproduction.csv",
    "trace_capability_matrix.csv",
    "trace_coverage.csv",
    "instrumentation_equivalence.csv",
    "replay_boundary_agreement.csv",
    "vjp_finite_difference_audit.csv",
    "vjp_inventory.csv",
    "k2_down_oracle.csv",
    "k2_layer_contributions.csv",
    "k2_precision_progression.csv",
    "k2_oracle_traffic.csv",
    "final_moe_asymmetric_precision.csv",
    "final_moe_candidate_agreement.csv",
    "final_moe_traffic.csv",
    "signed_swiglu_methods.csv",
    "signed_swiglu_error_budget.csv",
    "signed_down_interaction.csv",
    "adjoint_training_inventory.csv",
    "adjoint_basis_spectrum.csv",
    "adjoint_basis_comparison.csv",
    "adjoint_landmarks.csv",
    "expert_basis_storage.csv",
    "k2_fixed_route_certificate.csv",
    "k2_operation_bound_growth.csv",
    "k2_vocabulary_survivors.csv",
    "router_stability.csv",
    "database_scalability.csv",
    "storage_accounting.csv",
    "resource_usage.csv",
    "confidence_intervals.csv",
    "validation_selection.csv",
    "frozen_operating_point.csv",
    "heldout_results.csv",
    "soundness_audit.csv",
    "failure_reproductions.csv",
)

REQUIRED_PLOTS: tuple[tuple[str, str], ...] = (
    ("trace_coverage_by_layer_and_tensor.svg", "Trace coverage by layer and tensor"),
    ("replay_error_by_operation.svg", "Replay error by operation"),
    ("vjp_finite_difference_agreement.svg", "VJP finite-difference agreement"),
    ("k1_vs_k2_oracle_traffic.svg", "K=1 versus K=2 oracle traffic"),
    ("k2_contribution_by_layer.svg", "K=2 contribution by layer"),
    ("d4_d6_first_clear_histogram.svg", "D4/D6 first-clear histogram"),
    ("proof_residual_ratio.svg", "Proof/residual ratio"),
    ("final_moe_candidate_agreement.svg", "Final-MoE candidate agreement"),
    ("asymmetric_precision_traffic.svg", "Traffic by asymmetric precision"),
    ("gate_up_down_sensitivity.svg", "Gate versus up versus down sensitivity"),
    ("signed_swiglu_radius_decomposition.svg", "Signed SwiGLU radius decomposition"),
    ("coordinate_vs_signed_bound.svg", "Coordinate-box versus signed-directional bound"),
    ("curvature_cross_terms.svg", "Curvature and cross-term distributions"),
    ("adjoint_spectrum.svg", "Adjoint spectrum by layer and projection"),
    ("clearance_vs_adjoint_rank.svg", "Clearance versus adjoint rank"),
    ("traffic_vs_rank.svg", "Traffic versus rank"),
    ("static_storage_vs_runtime_traffic.svg", "Static storage versus runtime traffic"),
    ("k2_bound_growth_by_operation.svg", "K=2 fixed-route bound growth"),
    ("route_certificate_margin.svg", "Route certificate margin"),
    ("vocabulary_survivor_counts.svg", "Complete-vocabulary survivor counts"),
    ("validation_vs_heldout.svg", "Validation versus held-out result"),
    ("traffic_pareto_frontier.svg", "Traffic Pareto frontier"),
)

IDENTITY_FIELDS: tuple[str, ...] = (
    "run_id",
    "source_parent_commit",
    "source_experiment_head",
    "new_experiment_head",
    "model_sha",
    "trace_sha",
    "split",
    "sequence",
    "token_position",
    "evidence_grade",
    "layer",
    "projection",
    "expert",
    "candidate",
    "competitor",
    "competitor_count",
    "precision",
    "method",
    "basis",
    "rank",
    "complete_vocabulary_status",
    "route_status",
    "containment_status",
    "heldout_opened_status",
)


class FinalizationError(RuntimeError):
    """Raised when finalization would overwrite or overstate evidence."""


def _read_json(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise FinalizationError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _git_head(repository: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


def _git_output(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


def _authenticate_current_head(repository: Path, work_dir: Path) -> str:
    head = _git_head(repository)
    if _git_output(repository, "branch", "--show-current") != EXPECTED_BRANCH:
        raise FinalizationError("final report is not running on the pinned experiment branch")
    relative = work_dir.relative_to(repository).as_posix()
    dirty = _git_output(
        repository,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--",
        relative,
    )
    if dirty:
        raise FinalizationError("WORK_DIR must be clean before final report generation")
    if _git_output(repository, "merge-base", SOURCE_EXPERIMENT_HEAD, head) != SOURCE_EXPERIMENT_HEAD:
        raise FinalizationError("new experiment head is not a descendant of source_experiment_head")
    counts = _git_output(
        repository,
        "rev-list",
        "--left-right",
        "--count",
        f"{SOURCE_EXPERIMENT_HEAD}...{head}",
    ).split()
    if len(counts) != 2 or int(counts[0]) != 0 or int(counts[1]) < 1:
        raise FinalizationError("new experiment head is not a strict descendant")
    changed = _git_output(
        repository,
        "diff",
        "--name-only",
        f"{SOURCE_EXPERIMENT_HEAD}..{head}",
        "--",
    ).splitlines()
    prefix = relative.rstrip("/") + "/"
    if not changed or any(not item.replace("\\", "/").startswith(prefix) for item in changed):
        raise FinalizationError("new experiment commit range changed files outside WORK_DIR")
    return head


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise FinalizationError(f"authenticated evidence differs for {label}: {actual!r}")


def _validated_evidence(work_dir: Path) -> dict[str, Any]:
    baseline = _read_json(work_dir / "artifacts" / "baseline_reproduction.json")
    _require_equal(baseline.get("status"), "pass", "baseline status")
    _require_equal(baseline.get("facts_failed"), 0, "baseline failures")
    _require_equal(baseline.get("model_sha256"), MODEL_SHA256, "baseline model")
    _require_equal(baseline.get("source_parent_commit"), SOURCE_PARENT_COMMIT, "baseline parent")
    _require_equal(baseline.get("source_experiment_head"), SOURCE_EXPERIMENT_HEAD, "baseline source head")
    facts = {
        item.get("metric"): item.get("observed")
        for item in baseline.get("facts", [])
        if isinstance(item, dict) and item.get("status") == "pass"
    }
    expected_fact_names = {
        "float16_validation_candidate_agreement",
        "float16_conditional_certification",
        "float16_logical_proof_bytes",
        "final_down_transfer_baselines",
        "float16_soundness",
        "complete_final_moe_candidate_agreement",
    }
    if not expected_fact_names.issubset(facts):
        raise FinalizationError("baseline evidence lacks required authenticated facts")
    source_trace_sha = baseline.get("trace_sha256")
    if not isinstance(source_trace_sha, str) or len(source_trace_sha) != 64:
        raise FinalizationError("baseline source trace SHA-256 is missing")
    with (work_dir / "artifacts" / "trace_capability_matrix.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        trace_capability = list(csv.DictReader(stream))
    if not trace_capability or {row.get("layer") for row in trace_capability} != {
        "38", "39", "final_head"
    }:
        raise FinalizationError("source trace capability matrix has unexpected layer coverage")

    instrumentation = _read_json(work_dir / "artifacts" / "instrumentation_equivalence.json")
    for key, expected in (
        ("comparisons_exact_passed", 15),
        ("comparisons_exact_required", 15),
        ("maximum_absolute_error", 0.0),
        ("maximum_relative_error", 0.0),
        ("maximum_ulp_error", 0),
        ("callback_disabled_root_dropped_records", 0),
        ("callback_disabled_retained_dropped_records", 0),
        ("callback_enabled_root_dropped_records", 0),
        ("callback_enabled_retained_dropped_records", 0),
    ):
        _require_equal(instrumentation.get(key), expected, f"instrumentation {key}")
    comparisons = instrumentation.get("comparisons")
    if not isinstance(comparisons, list) or len(comparisons) != 15:
        raise FinalizationError("instrumentation evidence must contain exactly 15 comparison rows")
    for index, comparison in enumerate(comparisons):
        if not isinstance(comparison, dict):
            raise FinalizationError(f"instrumentation comparison {index} is not an object")
        for key, expected in (
            ("exact_pass", True),
            ("exact_match_fraction", 1.0),
            ("absolute_error_max", 0.0),
            ("relative_error_max", 0.0),
            ("ulp_max", 0),
        ):
            _require_equal(
                comparison.get(key), expected, f"instrumentation comparison {index} {key}"
            )
        for key, value in comparison.items():
            if key.startswith(("absolute_error_", "relative_error_", "ulp_")) and value != 0:
                raise FinalizationError(
                    f"instrumentation comparison {index} has nonzero {key}: {value!r}"
                )

    manifest_path = (
        work_dir
        / "traces"
        / "k2_smoke"
        / "replay-inputs-20260802-01"
        / "enabled"
        / "manifest.json"
    )
    manifest_bytes = manifest_path.read_bytes()
    _require_equal(sha256(manifest_bytes).hexdigest(), TRACE_SHA256, "capture manifest SHA-256")
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    if not isinstance(manifest, dict):
        raise FinalizationError("capture manifest is not an object")
    for key, expected in (
        ("run_status", "complete"),
        ("observed_model_sha256", MODEL_SHA256),
        ("records_written", 174),
        ("payload_bytes_written", 21111260),
        ("final_logits_written", True),
    ):
        _require_equal(manifest.get(key), expected, f"capture manifest {key}")
    _require_equal(manifest.get("queue", {}).get("dropped_record_count"), 0, "capture dropped records")
    sidecars = manifest.get("replay_input_capture", {})
    _require_equal(sidecars.get("record_count"), 5, "replay sidecar records")
    _require_equal(sidecars.get("total_payload_bytes"), 5152, "replay sidecar bytes")
    capture_map = _read_json(
        work_dir
        / "runs"
        / "graph_enumeration"
        / "smoke-20260802-01"
        / "tables"
        / "k2_suffix_capture_map.json"
    )
    entries = capture_map.get("entries")
    if not isinstance(entries, list) or len(entries) != 174:
        raise FinalizationError("capture map does not contain exactly 174 payload entries")
    _require_equal(capture_map.get("model_sha256"), MODEL_SHA256, "capture-map model")

    replay = _read_json(
        work_dir / "runs" / "k2_replay" / "genuine-20260802-07" / "summary.json"
    )
    for key, expected in (
        ("input_authentication_passed", True),
        ("model_reverified_after_replay", True),
        ("model_sha256", MODEL_SHA256),
        ("manifest_sha256", TRACE_SHA256),
        ("gate_a_replay_agreement_passed", False),
        ("scientific_use_authorized", False),
        ("semantic_sentinel_passed", True),
        ("complete_final_logits", False),
    ):
        _require_equal(replay.get(key), expected, f"run07 {key}")
    audits = replay.get("boundary_audits")
    if not isinstance(audits, list) or len(audits) != 67:
        raise FinalizationError("run07 does not contain exactly 67 boundary audits")
    if any(item.get("semantic_sentinel_status") != "pass" for item in audits):
        raise FinalizationError("run07 contains a failed semantic sentinel")
    _require_equal(len(replay.get("requested_output_rows", [])), 8, "run07 output rows")

    local_tests = _read_json(work_dir / "provenance" / "local_test_execution_20260802.json")
    _require_equal(local_tests.get("result", {}).get("failed"), 0, "local test failures")
    _require_equal(local_tests.get("result", {}).get("errors"), 0, "local test errors")
    remote_vjp = _read_json(work_dir / "provenance" / "remote_vjp_autograd_validation.json")
    _require_equal(remote_vjp.get("result", {}).get("status"), "pass", "remote VJP validation")
    _require_equal(remote_vjp.get("scientific_use_authorized"), False, "remote VJP science boundary")
    remote_model = _read_json(work_dir / "provenance" / "remote_model_sha256_20260802.json")
    _require_equal(remote_model.get("status"), "pass", "remote model verification")
    _require_equal(remote_model.get("sha256"), MODEL_SHA256, "remote model SHA-256")
    launch = _read_json(
        work_dir / "runs" / "k2_replay" / "genuine-20260802-07" / "launch_provenance.json"
    )
    _require_equal(launch.get("scientific_use_authorized"), False, "run07 launch science boundary")
    replay_runs = [
        _read_json(
            work_dir
            / "runs"
            / "k2_replay"
            / f"genuine-20260802-{index:02d}"
            / "summary.json"
        )
        for index in range(1, 8)
    ]
    return {
        "facts": facts,
        "source_trace_sha": source_trace_sha,
        "trace_capability": trace_capability,
        "capture_entries": entries,
        "instrumentation": instrumentation,
        "manifest": manifest,
        "replay": replay,
        "local_tests": local_tests,
        "remote_vjp": remote_vjp,
        "launch": launch,
        "replay_runs": replay_runs,
    }


def _identity(new_head: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": RUN_ID,
        "source_parent_commit": SOURCE_PARENT_COMMIT,
        "source_experiment_head": SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": new_head,
        "model_sha": MODEL_SHA256,
        "trace_sha": TRACE_SHA256,
        "split": "smoke",
        "sequence": "replay-inputs-20260802-01",
        "token_position": "0",
        "evidence_grade": "not_applicable_pre_gate_a_semantic_diagnostic",
        "layer": "38-39",
        "projection": "suffix",
        "expert": "aggregate",
        "candidate": "not_evaluated",
        "competitor": "not_evaluated",
        "competitor_count": "not_evaluated",
        "precision": "continuous_dequantized_q8_float64",
        "method": "gate_a_fail_closed",
        "basis": "not_evaluated",
        "rank": "not_evaluated",
        "complete_vocabulary_status": "incomplete_8_of_248320_output_rows",
        "route_status": "sets_match_layer39_order_differs",
        "containment_status": "not_evaluated",
        "heldout_opened_status": False,
    }
    row.update(overrides)
    for field in IDENTITY_FIELDS:
        if field not in row or row[field] is None or row[field] == "":
            raise FinalizationError(f"empty required identity field: {field}")
    return row


def _blocked_row(new_head: str, table_name: str) -> dict[str, Any]:
    stem = table_name.removesuffix(".csv")
    overrides: dict[str, Any] = {"method": stem}
    if stem.startswith("final_moe_"):
        overrides.update(layer="39", projection="gate_up_down", route_status="authenticated_layer39_route_not_certified")
    elif stem.startswith("signed_swiglu") or stem == "signed_down_interaction":
        overrides.update(layer="39", projection="gate_up_swiglu_down", route_status="authenticated_layer39_route_not_certified")
    elif stem.startswith("adjoint_") or stem == "expert_basis_storage":
        overrides.update(projection="dynamic_adjoint", precision="exact_nominal_adjoint_not_computed")
    elif stem.startswith("k2_fixed_route") or stem.startswith("k2_operation_bound"):
        overrides.update(projection="down", evidence_grade="GRADE_B2_FR_not_entered", route_status="fixed_route_stage_not_entered")
    elif stem == "k2_vocabulary_survivors":
        overrides.update(projection="output_head", complete_vocabulary_status="not_evaluated")
    elif stem == "router_stability":
        overrides.update(layer="39", projection="router", route_status="not_evaluated")
    elif stem in {"database_scalability", "storage_accounting"}:
        overrides.update(
            split="not_applicable", sequence="not_applicable", token_position="not_applicable",
            layer="0-39", projection="gate_up_down", precision="not_selected",
            complete_vocabulary_status="not_evaluated", route_status="not_applicable",
        )
    elif stem in {"validation_selection", "frozen_operating_point", "confidence_intervals"}:
        overrides.update(
            split="validation", sequence="aggregate_not_run", token_position="not_evaluated",
            projection="operating_point_selection", precision="not_selected",
            complete_vocabulary_status="not_evaluated", route_status="not_evaluated",
        )
    elif stem == "heldout_results":
        overrides.update(
            split="heldout_closed", sequence="not_opened", token_position="not_opened",
            projection="not_evaluated", precision="not_selected",
            complete_vocabulary_status="not_evaluated", route_status="not_evaluated",
        )
    elif stem.startswith("k2_"):
        overrides.update(projection="down", evidence_grade="GRADE_B1_not_entered")
    return {
        **_identity(new_head, **overrides),
        "availability": "unavailable",
        "metric": "stage_result",
        "value": "",
        "reason": BLOCK_REASON,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise FinalizationError(f"refusing empty table: {path.name}")
    fields = list(rows[0].keys())
    if any(list(row.keys()) != fields for row in rows):
        raise FinalizationError(f"row schema differs: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _actual_rows(new_head: str, evidence: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    facts = evidence["facts"]
    agreement = facts["float16_validation_candidate_agreement"]
    proof = facts["float16_logical_proof_bytes"]
    transfer = facts["final_down_transfer_baselines"]
    soundness = facts["float16_soundness"]
    moe = facts["complete_final_moe_candidate_agreement"]
    baseline = (
        ("float16_positions", agreement["positions"]),
        ("float16_correct_shadow_candidates", agreement["correct"]),
        ("float16_conditional_certification", facts["float16_conditional_certification"]),
        ("float16_p50_logical_proof_bytes", proof["p50"]),
        ("float16_p95_logical_proof_bytes", proof["p95"]),
        ("six_bit_final_down_baseline_bytes", transfer["complete_six_bit_residual_bytes"]),
        ("q8_final_down_baseline_bytes", transfer["complete_q8_bytes"]),
        ("containment_failures", soundness["containment_failures"]),
        ("false_certificates", soundness["false_certificates"]),
        ("complete_final_moe_down_only_correct", moe["down_only"]),
        ("complete_final_moe_up_only_correct", moe["up_only"]),
        ("complete_final_moe_gate_only_correct", moe["gate_only"]),
        ("complete_final_moe_gate_up_correct", moe["gate_up"]),
        ("complete_final_moe_gate_up_down_correct", moe["gate_up_down"]),
    )
    baseline_rows = [
        {
            **_identity(
                new_head,
                split="source_validation_aggregate",
                sequence="authenticated_source_aggregate",
                token_position="aggregate",
                evidence_grade="authenticated_baseline_reproduction",
                layer="39",
                projection="final_down_or_final_moe",
                complete_vocabulary_status="source_declared_per_metric",
                route_status="source_declared_per_metric",
                containment_status="source_declared_per_metric",
                method="content_addressed_aggregate_authentication",
                trace_sha=evidence["source_trace_sha"],
            ),
            "availability": "available",
            "metric": metric,
            "value": value,
            "reason": "authenticated source result; no long numerical rerun",
        }
        for metric, value in baseline
    ]
    manifest = evidence["manifest"]
    sidecars = manifest["replay_input_capture"]
    trace_summary_rows = [
        {
            **_identity(new_head, method="authenticated_smoke_trace", projection="trace"),
            "availability": "available",
            "metric": metric,
            "value": value,
            "reason": "authenticated one-token replay-input-complete smoke trace",
        }
        for metric, value in (
            ("sequences", 1),
            ("positions", 1),
            ("layers", "38,39"),
            ("payload_tensor_records", manifest["records_written"]),
            ("payload_tensor_bytes", manifest["payload_bytes_written"]),
            ("sidecar_records", sidecars["record_count"]),
            ("sidecar_bytes", sidecars["total_payload_bytes"]),
            ("dropped_records", manifest["queue"]["dropped_record_count"]),
        )
    ]
    trace_capability_rows = [
        {
            **_identity(
                new_head,
                trace_sha=evidence["source_trace_sha"],
                split="source_trace_metadata",
                sequence="pilot_128_q8_contract_20260730",
                token_position="aggregate",
                evidence_grade="metadata_only_capability_audit",
                layer=source["layer"],
                projection="trace_capability",
                method="inherited_trace_capability_audit",
                precision="source_captured",
                complete_vocabulary_status="not_applicable",
                route_status="not_applicable",
            ),
            **source,
            "availability": "available",
        }
        for source in evidence["trace_capability"]
    ]
    trace_coverage_rows = []
    for entry in evidence["capture_entries"]:
        trace_coverage_rows.append({
            **_identity(
                new_head,
                layer=str(entry["layer"]),
                projection="trace_tensor",
                method="authenticated_capture_map",
                precision=str(entry["dtype"]),
                complete_vocabulary_status="not_applicable",
                route_status="captured_where_applicable",
            ),
            "availability": "captured",
            "local_graph_ordinal": entry["local_graph_ordinal"],
            "tensor_name": entry["name"],
            "operation": entry["operation"],
            "semantic_role": entry["semantic_role"],
            "dtype": entry["dtype"],
            "shape": json.dumps(entry["shape"], separators=(",", ":")),
            "byte_count": entry["byte_count"],
            "reason": "authenticated payload entry",
        })
    for role in sidecars["semantic_roles"]:
        trace_coverage_rows.append({
            **_identity(
                new_head,
                projection="trace_sidecar",
                method="authenticated_replay_input_sidecar",
                precision="raw_contract_dtype",
                complete_vocabulary_status="not_applicable",
                route_status="not_applicable",
            ),
            "availability": "captured",
            "local_graph_ordinal": "callback_invisible_sidecar",
            "tensor_name": role,
            "operation": "replay_input",
            "semantic_role": role,
            "dtype": "sidecar_contract",
            "shape": "authenticated_per_role",
            "byte_count": "included_in_5152_total",
            "reason": "authenticated callback-invisible replay input",
        })
    instrumentation = evidence["instrumentation"]
    instrumentation_rows = []
    for comparison in instrumentation["comparisons"]:
        instrumentation_rows.append({
            **_identity(
                new_head,
                method="callback_disabled_vs_enabled",
                projection="trace_instrumentation",
                evidence_grade="instrumentation_equivalence",
                complete_vocabulary_status="not_applicable",
                route_status="exact_callback_equivalence",
            ),
            "availability": "available",
            **comparison,
            "reason": "all retained/callback/direct comparisons passed exactly",
        })
    replay = evidence["replay"]
    audits = replay["boundary_audits"]
    normalized_worst = max(audits, key=lambda item: item["normalized_root_mean_square_error"])
    relative_worst = max(audits, key=lambda item: item["relative_l2_error"] or -1.0)
    absolute_worst = max(audits, key=lambda item: item["absolute_error_max"])
    replay_rows = [
        {
            **_identity(new_head, method="genuine_partial_head_replay_run07"),
            "availability": "diagnostic_only",
            "metric": metric,
            "value": value,
            "reason": "observed empirical diagnostic; not a universal bound or Gate-A result",
        }
        for metric, value in (
            ("gross_semantic_sentinels", f"{len(audits)}/{len(audits)}"),
            ("requested_output_rows", len(replay["requested_output_rows"])),
            ("vocabulary_rows", replay["arithmetic_metadata"]["vocabulary_rows"]),
            ("largest_normalized_rms_error", normalized_worst["normalized_root_mean_square_error"]),
            ("largest_normalized_rms_ordinal", normalized_worst["ordinal"]),
            ("largest_relative_l2_error", relative_worst["relative_l2_error"]),
            ("largest_relative_l2_ordinal", relative_worst["ordinal"]),
            ("worst_absolute_error", absolute_worst["absolute_error_max"]),
            ("worst_absolute_error_ordinal", absolute_worst["ordinal"]),
            ("gate_a_replay_agreement_passed", replay["gate_a_replay_agreement_passed"]),
            ("scientific_use_authorized", replay["scientific_use_authorized"]),
        )
    ]
    local_result = evidence["local_tests"]["result"]
    remote_result = evidence["remote_vjp"]["result"]
    resource_metrics = (
        ("replay_observed_wall_seconds", evidence["launch"].get("observed_wall_seconds_including_launcher_and_model_reverification"), "available"),
        ("capture_peak_working_set_bytes", manifest.get("process_peak_working_set_bytes"), "available"),
        ("capture_private_commit_bytes_end", manifest.get("process_private_commit_bytes_end"), "available"),
        ("capture_minimum_available_ram_bytes", manifest.get("minimum_observed_system_available_physical_bytes"), "available"),
        ("capture_page_faults", manifest.get("resource_deltas", {}).get("process_page_faults"), "available"),
        ("capture_observed_storage_read_operations", manifest.get("resource_deltas", {}).get("process_io_read_operations"), "available"),
        ("capture_observed_storage_read_bytes", manifest.get("resource_deltas", {}).get("process_io_read_bytes"), "available"),
        ("logical_storage_read_bytes", "", "unavailable"),
        ("trace_payload_bytes", manifest["payload_bytes_written"] + sidecars["total_payload_bytes"], "available"),
        ("checkpoint_overhead_bytes", "", "unavailable"),
        ("remote_gpu", "NVIDIA RTX PRO 6000 Blackwell Server Edition", "available"),
        ("remote_gpu_memory_mib", 97887, "available"),
        ("remote_model_sha256_pass", True, "available"),
        ("local_test_result", f"{local_result['passed']} passed, {local_result['skipped']} skipped", "available"),
        ("remote_controlled_vjp_autograd", f"{remote_result['passed']} passed", "available"),
    )
    resource_rows = []
    for metric, value, availability in resource_metrics:
        if availability == "available" and (value is None or value == ""):
            availability = "unavailable"
            value = ""
        resource_rows.append({
            **_identity(new_head, method="measured_execution_resource", projection="resource"),
            "availability": availability,
            "metric": metric,
            "value": value,
            "reason": (
                "measured execution metadata; not throughput evidence"
                if availability == "available"
                else "the execution path did not record this counter; no numeric zero is substituted"
            ),
        })
    failure_rows = []
    for index, run in enumerate(evidence["replay_runs"], start=1):
        state = run.get("state") or run.get("status") or "unknown"
        failure_rows.append({
            **_identity(new_head, run_id=f"genuine-20260802-{index:02d}", method="fail_closed_replay_progression"),
            "availability": "available",
            "metric": "run_state",
            "value": state,
            "failure_class": run.get("failure_class") or "not_applicable_completed_diagnostic",
            "exit_code": run.get("tmux_exit_code", 0 if index >= 6 else "unavailable"),
            "reason": "durable reproduction of replay development and its fail-closed boundary",
        })
    return {
        "baseline_reproduction.csv": baseline_rows,
        "trace_capability_matrix.csv": trace_capability_rows,
        "trace_coverage.csv": trace_coverage_rows,
        "instrumentation_equivalence.csv": instrumentation_rows,
        "replay_boundary_agreement.csv": replay_rows,
        "resource_usage.csv": resource_rows,
        "failure_reproductions.csv": failure_rows,
        "soundness_audit.csv": [{
            **_identity(new_head, method="soundness_boundary_audit"),
            "availability": "not_evaluated",
            "metric": metric,
            "value": "",
            "reason": "the affected scientific method was not run because Gate A blocked it",
        } for metric in ("new_method_containment_failures", "new_method_false_certificates")],
    }


def _blocked_svg(title: str) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="675" viewBox="0 0 1200 675">
  <rect width="1200" height="675" fill="#f7f7f5"/>
  <text x="70" y="95" font-family="Arial, sans-serif" font-size="34" fill="#202124">{escape(title)}</text>
  <text x="70" y="155" font-family="Arial, sans-serif" font-size="24" fill="#8a3b12">NOT EVALUATED -- GATE A BLOCKED</text>
  <foreignObject x="70" y="200" width="1060" height="180"><div xmlns="http://www.w3.org/1999/xhtml" style="font:22px Arial,sans-serif;color:#333;line-height:1.45">{escape(BLOCK_REASON)}</div></foreignObject>
  <text x="70" y="455" font-family="Arial, sans-serif" font-size="18" fill="#555">evidence grade: not_applicable_pre_gate_a_semantic_diagnostic</text>
  <text x="70" y="490" font-family="Arial, sans-serif" font-size="18" fill="#555">split: smoke; sequences: 1; positions: 1; suffix depth: 2; layers: 38-39</text>
  <text x="70" y="525" font-family="Arial, sans-serif" font-size="18" fill="#555">uncertainty scope: not entered; precision: continuous dequantized Q8 diagnostic</text>
  <text x="70" y="560" font-family="Arial, sans-serif" font-size="18" fill="#555">basis/rank: not evaluated; complete vocabulary: false; heldout opened: false</text>
</svg>
'''


def finalize(work_dir: Path) -> Path:
    work_dir = work_dir.resolve(strict=True)
    repository = work_dir.parents[1]
    new_head = _authenticate_current_head(repository, work_dir)
    if len(new_head) != 40 or any(char not in "0123456789abcdef" for char in new_head):
        raise FinalizationError("new experiment head is not a lowercase Git commit")
    if new_head == SOURCE_EXPERIMENT_HEAD:
        raise FinalizationError("a committed new experiment head is required")
    replay_path = work_dir / "runs" / "k2_replay" / "genuine-20260802-07" / "summary.json"
    evidence = _validated_evidence(work_dir)
    final_output = work_dir / "runs" / "final_report"
    if final_output.exists():
        raise FinalizationError(f"refusing to overwrite final report: {final_output}")
    output = Path(tempfile.mkdtemp(prefix=".final-report-", dir=work_dir / "runs"))
    for child in ("tables", "plots", "checkpoints", "logs", "failures"):
        (output / child).mkdir(parents=True, exist_ok=False)
    try:
        actual = _actual_rows(new_head, evidence)
        for name in REQUIRED_TABLES:
            _write_csv(output / "tables" / name, actual.get(name, [_blocked_row(new_head, name)]))
        for name, title in REQUIRED_PLOTS:
            (output / "plots" / name).write_text(_blocked_svg(title), encoding="utf-8", newline="\n")

        verdicts = {
            "two_layer_trace": "COMPLETE",
            "two_layer_replay": "PARTIAL",
            "k2_exact_activation_down_geometry": "BLOCKED",
            "projection_asymmetric_final_moe": "BLOCKED",
            "signed_directional_swiglu": "BLOCKED",
            "dynamic_adjoint_basis": "BLOCKED",
            "k2_fixed_route_certificate": "BLOCKED",
            "k2_router_stability": "BLOCKED",
            "database_scalability": "BLOCKED",
            "primary": "SCIENTIFICALLY BLOCKED",
        }
        _write_json(output / "summary.json", {
        "schema": "rankbounds-k2-final-report-v1",
        "run_id": RUN_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_parent_commit": SOURCE_PARENT_COMMIT,
        "source_experiment_head": SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": new_head,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_SHA256,
        "status": "complete_fail_closed_at_gate_a",
        "gate_a_replay_agreement_passed": False,
        "scientific_use_authorized": False,
        "heldout_opened": False,
        "containment_failures": None,
        "false_certificates": None,
        "containment_status": "not_evaluated",
        "false_certificate_status": "not_evaluated",
        "proof_bytes": None,
        "proof_ratio": None,
        "static_storage_requirement": None,
        "unavailable_reason": BLOCK_REASON,
        "verdicts": verdicts,
            "required_table_files_written": len(REQUIRED_TABLES),
            "tables_with_measured_or_authenticated_rows": len(actual),
            "not_evaluated_table_placeholders": len(REQUIRED_TABLES) - len(actual),
            "scientific_plot_files_written": 0,
            "not_evaluated_plot_notices_written": len(REQUIRED_PLOTS),
        })
        _write_json(output / "resolved_config.json", {
        "schema": "rankbounds-k2-final-report-config-v1",
        "gate_a_required": True,
        "gate_a_observed": False,
        "unavailable_values_encoded_as_null": True,
        "heldout_opened": False,
        })
        _write_json(output / "provenance.json", {
        "schema": "rankbounds-k2-final-report-provenance-v1",
        "source_parent_commit": SOURCE_PARENT_COMMIT,
        "source_experiment_head": SOURCE_EXPERIMENT_HEAD,
        "new_experiment_head": new_head,
        "model_sha256": MODEL_SHA256,
        "trace_manifest_sha256": TRACE_SHA256,
        "source_replay_summary": replay_path.relative_to(work_dir).as_posix(),
        })
        (output / "STATUS.md").write_text(
            "# Status\n\nComplete fail-closed report; scientific execution stopped at Gate A.\n",
            encoding="utf-8", newline="\n",
        )
        root_report = (work_dir / "REPORT.md").read_text(encoding="utf-8")
        if any(f"{index}. **" not in root_report for index in range(1, 26)):
            raise FinalizationError("root REPORT.md does not answer all 25 required questions")
        (output / "REPORT.md").write_text(root_report, encoding="utf-8", newline="\n")
        _write_json(output / "checkpoints" / "complete.json", {
        "status": "complete_fail_closed_at_gate_a",
        "scientific_use_authorized": False,
        "heldout_opened": False,
        })
        os.replace(output, final_output)
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return final_output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    arguments = parser.parse_args(argv)
    output = finalize(arguments.work_dir)
    print(json.dumps({"status": "pass", "output": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

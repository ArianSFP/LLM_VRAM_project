"""Freeze and evaluate the a-priori Gate-A replay agreement contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

from common import SOURCE_COMMIT, WORK_DIR, make_run_directory, run_git, sha256_file, utc_now, write_csv, write_json, write_text
from source_adapter import (
    EXPECTED_CAPTURE_MAP_SHA256,
    EXPECTED_GRAPH_SHA256,
    EXPECTED_LLAMA_CPP_COMMIT,
    EXPECTED_MODEL_SHA256,
    EXPECTED_TRACE_MANIFEST_SHA256,
    REPLAY_RUN07,
    SOURCE_DIR,
    AuthenticationError,
    audit_backend_orders,
    authenticate_trace,
    verify_instrumentation_equivalence,
)


TEMPLATE_PATH = WORK_DIR / "config" / "gate_a.json"
FROZEN_PATH = WORK_DIR / "artifacts" / "gate_a_contract_frozen.json"
ALIGNMENT_PATH = WORK_DIR / "artifacts" / "cache_forward_alignment.json"
ALIGNMENT_DIGEST_PATH = WORK_DIR / "artifacts" / "cache_forward_alignment.sha256.json"
GATE_SCHEMA = "rankbounds-gpu-exact-row-gate-a-contract-v1"
FROZEN_SCHEMA = "rankbounds-gpu-exact-row-gate-a-frozen-v1"
EXPECTED_OPERATIONS = {
    "ADD", "CONT", "DIV", "GLU", "L2_NORM", "MUL", "MUL_MAT",
    "MUL_MAT_ID", "ROPE", "SOFT_MAX", "SSM_CONV", "UNARY", "VIEW",
}


class ContractError(RuntimeError):
    """The Gate-A contract or one of its authenticated inputs is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ContractError(f"required regular JSON file is absent: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"invalid UTF-8 JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"expected JSON object: {path}")
    return value


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ContractError(f"{name} must be positive and finite")
    return result


def validate_contract(contract: Mapping[str, Any]) -> None:
    _require(contract.get("schema") == GATE_SCHEMA, "Gate-A template schema differs")
    selection = contract.get("threshold_selection")
    _require(isinstance(selection, Mapping), "threshold-selection declaration is absent")
    _require(selection.get("observed_run_used_to_select_thresholds") is False, "observed-run tuning is forbidden")
    _require(selection.get("forbidden_tuning_run") == "genuine-20260802-07", "forbidden tuning run is not pinned")
    _require(selection.get("post_failure_retuning_allowed") is False, "post-failure retuning must be disabled")
    anchors = contract.get("anchors")
    _require(isinstance(anchors, Mapping), "contract anchors are absent")
    expected_anchors = {
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": EXPECTED_TRACE_MANIFEST_SHA256,
        "graph_sha256": EXPECTED_GRAPH_SHA256,
        "capture_map_sha256": EXPECTED_CAPTURE_MAP_SHA256,
        "llama_cpp_commit": EXPECTED_LLAMA_CPP_COMMIT,
    }
    for key, expected in expected_anchors.items():
        _require(anchors.get(key) == expected, f"contract anchor differs: {key}")
    operation_thresholds = contract.get("operation_thresholds")
    _require(isinstance(operation_thresholds, Mapping), "operation thresholds are absent")
    _require(set(operation_thresholds) == EXPECTED_OPERATIONS, "operation-threshold inventory differs")
    for operation, threshold in operation_thresholds.items():
        _require(isinstance(threshold, Mapping), f"threshold for {operation} is not an object")
        _require(set(threshold) == {"normalized_rms", "relative_l2", "scaled_max"}, f"threshold metrics differ for {operation}")
        for name, value in threshold.items():
            _positive_finite(value, f"{operation}.{name}")
    alignment = contract.get("cache_forward_alignment_thresholds")
    expected_alignment = {
        "current_key", "current_value", "attention_logits",
        "attention_probabilities", "attention_pregate", "attention_gated",
        "attention_output",
    }
    _require(isinstance(alignment, Mapping) and set(alignment) == expected_alignment, "cache-forward threshold inventory differs")
    for boundary, threshold in alignment.items():
        _require(isinstance(threshold, Mapping), f"alignment threshold for {boundary} is malformed")
        for name in ("normalized_rms", "relative_l2", "scaled_max"):
            _positive_finite(threshold.get(name), f"{boundary}.{name}")
    decision = contract.get("decision")
    _require(isinstance(decision, Mapping), "decision policy is absent")
    _require(decision.get("allowed_values") == ["PASS", "FAIL", "BLOCKED"], "decision values differ")
    _require(decision.get("null_is_pass") is False, "null must not be a pass")
    required = contract.get("required_local_boundary_roles")
    _require(isinstance(required, list) and len(required) == len(set(required)) and bool(required), "required boundary roles are absent or duplicated")
    # The template must contain no observed diagnostic metrics or copied run-07
    # boundary records.  Its only run-07 string is the explicit prohibition.
    forbidden_observed_keys = (
        "boundary_audits", "largest_normalized", "observed_wall_seconds",
        "semantic_sentinel_status",
    )
    def mapping_keys(value: Any) -> set[str]:
        if isinstance(value, Mapping):
            return {str(key) for key in value} | set().union(*(mapping_keys(item) for item in value.values()))
        if isinstance(value, list):
            return set().union(*(mapping_keys(item) for item in value)) if value else set()
        return set()
    _require(not (set(forbidden_observed_keys) & mapping_keys(contract)), "contract embeds observed run diagnostics")


def freeze_contract(template_path: Path = TEMPLATE_PATH, frozen_path: Path = FROZEN_PATH) -> dict[str, Any]:
    contract = _load_json(template_path)
    validate_contract(contract)
    template_sha = sha256_file(template_path)
    payload = {
        "schema": FROZEN_SCHEMA,
        "status": "frozen_before_gate_a_evaluation",
        "frozen_utc": utc_now(),
        "template_path": str(template_path),
        "template_sha256": template_sha,
        "source_commit": SOURCE_COMMIT,
        "run07_opened_by_freeze": False,
        "thresholds_selected_from_run07": False,
        "contract": contract,
    }
    if frozen_path.exists():
        previous = _load_json(frozen_path)
        _require(previous.get("schema") == FROZEN_SCHEMA, "existing frozen contract schema differs")
        _require(previous.get("contract") == contract, "refusing to overwrite a different frozen contract")
        return {
            "status": "pass",
            "frozen_path": str(frozen_path),
            "frozen_sha256": sha256_file(frozen_path),
            "already_frozen": True,
        }
    write_json(frozen_path, payload)
    result = {
        "status": "pass",
        "frozen_path": str(frozen_path),
        "frozen_sha256": sha256_file(frozen_path),
        "already_frozen": False,
    }
    write_json(WORK_DIR / "provenance" / "gate_a_contract_freeze.json", {**result, "template_sha256": template_sha, "frozen_utc": payload["frozen_utc"]})
    return result


def load_frozen_contract(path: Path = FROZEN_PATH) -> tuple[dict[str, Any], str]:
    wrapper = _load_json(path)
    _require(wrapper.get("schema") == FROZEN_SCHEMA, "frozen contract schema differs")
    _require(wrapper.get("status") == "frozen_before_gate_a_evaluation", "frozen contract status differs")
    _require(wrapper.get("run07_opened_by_freeze") is False, "freeze opened run-07")
    _require(wrapper.get("thresholds_selected_from_run07") is False, "freeze used run-07 thresholds")
    contract = wrapper.get("contract")
    _require(isinstance(contract, dict), "frozen contract payload is absent")
    validate_contract(contract)
    return contract, sha256_file(path)


def _assert_tracked_at_source_head(path: Path) -> str:
    relative = path.relative_to(WORK_DIR.parents[1]).as_posix()
    tree = run_git("ls-tree", SOURCE_COMMIT, "--", relative)
    _require(bool(tree), f"scientific source input is not tracked at source head: {relative}")
    fields = tree.split()
    _require(len(fields) >= 3 and fields[1] == "blob", f"tracked scientific input is not a blob: {relative}")
    expected_blob = fields[2]
    actual_blob = run_git("hash-object", "--", relative)
    _require(actual_blob == expected_blob, f"scientific source input differs from source-head blob: {relative}")
    return expected_blob


def _authenticate_run07() -> tuple[dict[str, Any], dict[str, Any]]:
    paths = {
        name: REPLAY_RUN07 / name
        for name in ("summary.json", "provenance.json", "launch_provenance.json", "resolved_config.json")
    }
    blobs = {name: _assert_tracked_at_source_head(path) for name, path in paths.items()}
    summary = _load_json(paths["summary.json"])
    provenance = _load_json(paths["provenance.json"])
    launch = _load_json(paths["launch_provenance.json"])
    resolved = _load_json(paths["resolved_config.json"])
    _require(summary.get("schema") == "rankbounds-genuine-two-layer-replay-v2", "run-07 summary schema differs")
    _require(summary.get("manifest_sha256") == EXPECTED_TRACE_MANIFEST_SHA256, "run-07 trace binding differs")
    _require(summary.get("model_sha256") == EXPECTED_MODEL_SHA256, "run-07 model binding differs")
    _require(summary.get("graph_sha256") == EXPECTED_GRAPH_SHA256, "run-07 graph binding differs")
    _require(summary.get("capture_map_sha256") == EXPECTED_CAPTURE_MAP_SHA256, "run-07 capture-map binding differs")
    _require(summary.get("llama_cpp_commit") == EXPECTED_LLAMA_CPP_COMMIT, "run-07 llama.cpp binding differs")
    _require(summary.get("input_authentication_passed") is True and summary.get("model_reverified_after_replay") is True, "run-07 input/model authentication is incomplete")
    for source in (provenance, launch):
        _require(source.get("manifest_sha256") == EXPECTED_TRACE_MANIFEST_SHA256, "run-07 provenance trace binding differs")
        _require(source.get("model_sha256") == EXPECTED_MODEL_SHA256, "run-07 provenance model binding differs")
    _require(resolved.get("gate_a_threshold_selected") is False, "source run selected a Gate-A threshold")
    _require(resolved.get("complete_vocabulary") is False, "run-07 output-head scope changed")
    return summary, {
        "schema": "rankbounds-gate-a-run07-authentication-v1",
        "status": "pass",
        "source_blob_ids": blobs,
        "file_sha256": {name: sha256_file(path) for name, path in paths.items()},
        "source_labels_preserved": True,
        "source_gate_a_value": summary.get("gate_a_replay_agreement_passed"),
        "new_contract_evaluates_existing_diagnostics": True,
    }


def evaluate_boundary(record: Mapping[str, Any], threshold: Mapping[str, Any]) -> dict[str, Any]:
    metrics = {
        "normalized_rms": record.get("normalized_root_mean_square_error"),
        "relative_l2": record.get("relative_l2_error"),
        "scaled_max": record.get("max_error_over_max_one_captured_absolute_max"),
    }
    failures: list[str] = []
    for name, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            failures.append(f"{name}:unavailable_or_nonfinite")
        elif float(value) > float(threshold[name]):
            failures.append(f"{name}:{value}>{threshold[name]}")
    if record.get("semantic_sentinel_status") != "pass":
        failures.append("semantic_sentinel_not_pass")
    return {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        **metrics,
        "threshold_normalized_rms": threshold["normalized_rms"],
        "threshold_relative_l2": threshold["relative_l2"],
        "threshold_scaled_max": threshold["scaled_max"],
    }


GATE_FIELDS = [
    "schema", "run_id", "source_commit", "model_sha", "trace_sha", "split",
    "sequence", "token", "layer", "row", "selected_expert_set_order",
    "evidence_grade", "sealing_location", "block_width", "norm_encoding",
    "refinement_stage", "target_dtype", "ambiguity_status", "containment_status",
    "heldout_opened_status", "ordinal", "role", "operation", "status",
    "normalized_rms", "threshold_normalized_rms", "relative_l2",
    "threshold_relative_l2", "scaled_max", "threshold_scaled_max", "failures",
]


def evaluate_gate_a(*, run_id: str = "gate-a-20260802-01") -> dict[str, Any]:
    contract, contract_sha = load_frozen_contract()
    model_verification = _load_json(WORK_DIR / "provenance" / "model_verification.json")
    _require(model_verification.get("status") == "pass" and model_verification.get("sha256") == EXPECTED_MODEL_SHA256, "fresh model verification is absent or failed")
    trace = authenticate_trace()
    instrumentation = verify_instrumentation_equivalence(trace)
    order = audit_backend_orders(trace)
    _require(instrumentation.get("status") == "pass", "instrumentation equivalence is not pass")
    _require(order.get("status") == "pass", "local backend-order audit is not pass")
    alignment = _load_json(ALIGNMENT_PATH)
    alignment_digest = _load_json(ALIGNMENT_DIGEST_PATH)
    _require(alignment.get("schema") == "rankbounds-vjp-empirical-cache-forward-alignment-v1", "cache-forward alignment schema differs")
    _require(alignment_digest.get("sha256") == sha256_file(ALIGNMENT_PATH), "cache-forward alignment digest differs")
    _require(alignment.get("gate_a_frozen_contract_sha256") == contract_sha, "cache-forward alignment is bound to another contract")
    _require(alignment.get("status") == "pass" and alignment.get("decision") == "PASS", "cache-forward alignment did not pass")
    _require(alignment.get("cache_store_key_exact") is True and alignment.get("cache_store_value_exact") is True, "cache-store exactness failed")
    summary07, authentication07 = _authenticate_run07()
    audits = summary07.get("boundary_audits")
    _require(isinstance(audits, list) and len(audits) >= int(contract["exact_requirements"]["minimum_boundary_audits"]), "run-07 boundary audit inventory is incomplete")
    operation_thresholds = contract["operation_thresholds"]
    required_roles = set(contract["required_local_boundary_roles"])
    observed_roles = {str(item.get("role")) for item in audits if isinstance(item, Mapping)}
    _require(required_roles <= observed_roles, f"required local boundary roles are missing: {sorted(required_roles - observed_roles)}")
    route_diagnostics = summary07.get("route_diagnostics")
    _require(isinstance(route_diagnostics, list) and len(route_diagnostics) == 2, "run-07 route diagnostics are incomplete")
    order_rows = {int(item["layer"]): item for item in order["rows"]}
    for route in route_diagnostics:
        layer = int(route["layer"])
        _require(route.get("route_set_matches") is True, f"continuous selected route set differs at layer {layer}")
        _require(list(route.get("captured_route", [])) == order_rows[layer]["selected_expert_ids"], f"captured route order binding differs at layer {layer}")

    table_rows: list[dict[str, Any]] = []
    failed = 0
    selected_orders = {layer: ";".join(str(item) for item in row["selected_expert_ids"]) for layer, row in order_rows.items()}
    for record in audits:
        operation = str(record.get("operation"))
        _require(operation in operation_thresholds, f"operation has no a-priori threshold: {operation}")
        result = evaluate_boundary(record, operation_thresholds[operation])
        failed += result["status"] != "pass"
        layer_value = record.get("layer")
        selected = selected_orders.get(int(layer_value), "not_applicable") if isinstance(layer_value, int) else "not_applicable"
        table_rows.append({
            "schema": "rankbounds-gpu-exact-row-gate-a-boundary-v1",
            "run_id": run_id,
            "source_commit": SOURCE_COMMIT,
            "model_sha": EXPECTED_MODEL_SHA256,
            "trace_sha": trace.manifest_sha256,
            "split": "smoke",
            "sequence": str(trace.manifest.get("sequence_id")),
            "token": 0,
            "layer": "" if layer_value is None else layer_value,
            "row": "",
            "selected_expert_set_order": selected,
            "evidence_grade": "GRADE A — empirical_backend_diagnostic",
            "sealing_location": "not_applicable",
            "block_width": "not_applicable",
            "norm_encoding": "not_applicable",
            "refinement_stage": "gate_a_replay",
            "target_dtype": "float32",
            "ambiguity_status": "not_evaluated",
            "containment_status": "not_evaluated",
            "heldout_opened_status": "false",
            "ordinal": record.get("ordinal"),
            "role": record.get("role"),
            "operation": operation,
            **result,
            "failures": ";".join(result["failures"]),
        })
    decision = "PASS" if failed == 0 else "FAIL"
    run_dir = make_run_directory("gate_a", run_id)
    write_csv(run_dir / "tables" / "gate_a_replay.csv", GATE_FIELDS, table_rows)
    write_csv(WORK_DIR / "artifacts" / "gate_a_replay.csv", GATE_FIELDS, table_rows)
    alignment_records = alignment.get("records", [])
    if alignment_records:
        write_csv(run_dir / "tables" / "cache_forward_alignment.csv", list(alignment_records[0].keys()), alignment_records)
    write_json(run_dir / "tables" / "backend_order_audit.json", order)
    write_json(run_dir / "tables" / "instrumentation_verification.json", instrumentation)
    write_json(run_dir / "tables" / "run07_authentication.json", authentication07)
    write_json(run_dir / "resolved_config.json", {
        "schema": "rankbounds-gpu-exact-row-gate-a-resolved-config-v1",
        "run_id": run_id,
        "frozen_contract": str(FROZEN_PATH),
        "frozen_contract_sha256": contract_sha,
        "source_replay": str(REPLAY_RUN07),
        "source_replay_summary_sha256": authentication07["file_sha256"]["summary.json"],
        "cache_forward_alignment_sha256": alignment_digest["sha256"],
        "heldout_opened": False,
    })
    provenance = {
        "schema": "rankbounds-gpu-exact-row-gate-a-provenance-v1",
        "generated_utc": utc_now(),
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": trace.manifest_sha256,
        "frozen_contract_sha256": contract_sha,
        "cache_forward_alignment_sha256": alignment_digest["sha256"],
        "run07_authentication": authentication07,
        "source_result_silently_promoted": False,
        "new_decision_is_evaluation_under_new_frozen_contract": True,
        "heldout_opened": False,
    }
    summary = {
        "schema": "rankbounds-gpu-exact-row-gate-a-summary-v1",
        "run_id": run_id,
        "status": decision.lower(),
        "decision": decision,
        "gate_a_replay_agreement_passed": decision == "PASS",
        "cache_forward_alignment": "PASS",
        "trace_authentication": "PASS",
        "instrumentation_equivalence": "PASS",
        "backend_order_audit": "PASS",
        "boundary_audits": len(table_rows),
        "passing_boundary_audits": len(table_rows) - failed,
        "failing_boundary_audits": failed,
        "complete_output_head": False,
        "complete_output_head_required_by_scope": False,
        "authorized_scope": contract["scope"]["authorizes"] if decision == "PASS" else [],
        "not_authorized": contract["scope"]["does_not_authorize"],
        "target_stored_dtype": "float32",
        "heldout_opened": False,
    }
    write_json(run_dir / "provenance.json", provenance)
    write_json(run_dir / "summary.json", summary)
    write_json(WORK_DIR / "artifacts" / "gate_a_decision.json", summary)
    write_json(run_dir / "checkpoints" / "complete.json", {"decision": decision, "completed_utc": utc_now(), "frozen_contract_sha256": contract_sha})
    write_text(run_dir / "STATUS.md", (
        f"# Status\n\nGate-A replay: **{decision}**.\n\n"
        f"Boundary audits: {len(table_rows) - failed}/{len(table_rows)} passed. Cache-forward alignment: PASS. Held-out opened: false.\n"
    ))
    write_text(run_dir / "REPORT.md", (
        "# Gate-A replay agreement\n\n"
        f"Decision: **{decision}** under the frozen a-priori, operation-aware contract. "
        "The scope authorizes the authenticated local DOWN quantities only. It does not authorize the output head, the VJP, sparse-Q8 row equality, or Grade B2/C row sealing.\n"
    ))
    return summary


def write_blocked(error: BaseException, *, run_id: str) -> dict[str, Any]:
    run_dir = make_run_directory("gate_a", run_id)
    reason = f"{type(error).__name__}: {error}"
    summary = {
        "schema": "rankbounds-gpu-exact-row-gate-a-summary-v1",
        "run_id": run_id,
        "status": "blocked",
        "decision": "BLOCKED",
        "gate_a_replay_agreement_passed": False,
        "reason": reason,
        "heldout_opened": False,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "failures" / "failure.json", {
        **summary,
        "traceback": traceback.format_exc(),
        "reproduction_command": "scripts/run_gate_a.ps1",
        "source_commit": SOURCE_COMMIT,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "trace_manifest_sha256": EXPECTED_TRACE_MANIFEST_SHA256,
    })
    write_json(WORK_DIR / "artifacts" / "gate_a_decision.json", summary)
    write_text(run_dir / "STATUS.md", f"# Status\n\nGate-A replay: **BLOCKED**.\n\n{reason}\n")
    write_text(run_dir / "REPORT.md", f"# Gate-A replay agreement\n\nDecision: **BLOCKED**. {reason}\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--template", type=Path, default=TEMPLATE_PATH)
    parser.add_argument("--frozen", type=Path, default=FROZEN_PATH)
    parser.add_argument("--run-id", default="gate-a-20260802-01")
    arguments = parser.parse_args()
    if arguments.action == "freeze":
        result = freeze_contract(arguments.template, arguments.frozen)
    else:
        try:
            result = evaluate_gate_a(run_id=arguments.run_id)
        except Exception as exc:  # missing prerequisites are explicitly BLOCKED
            result = write_blocked(exc, run_id=arguments.run_id)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

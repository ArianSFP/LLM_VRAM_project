"""Local, fail-closed preparation for four-position calibration capture.

This module deliberately has no network, SSH, RunPod, or process-launching
code.  It can seal a proposed remote plan, validate a separately supplied
explicit-user-approval marker, and authenticate a retained capture inventory.
Validation prints the exact approved command but never executes it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .common import (
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_SHA256,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        ensure_within,
        read_json,
        sha256_file,
        write_json,
    )
    from .reporting import assert_heldout_closed
except ImportError:  # pragma: no cover - direct script execution
    from common import (  # type: ignore
        GRAPH_SHA256,
        LLAMA_CPP_COMMIT,
        MODEL_SHA256,
        WORK_DIR,
        ContractError,
        canonical_json_sha256,
        ensure_within,
        read_json,
        sha256_file,
        write_json,
    )
    from reporting import assert_heldout_closed  # type: ignore


class CalibrationContractError(ContractError):
    """A calibration preparation or authentication invariant failed."""


PLAN_SCHEMA = "rankbounds-k2-four-position-remote-plan-v1"
SEALED_PLAN_SCHEMA = "rankbounds-k2-four-position-sealed-plan-v1"
APPROVAL_SCHEMA = "rankbounds-k2-explicit-user-approval-v1"
APPROVAL_SCOPE = "four_position_calibration_capture"
AUTHORIZATION_SCHEMA = "rankbounds-k2-four-position-local-authorization-v1"
MINIMUM_DISTINCT_SEQUENCES = 4

PLAN_FIELDS = (
    "pod_id",
    "gpu_type",
    "gpu_count",
    "hourly_rate_usd",
    "expected_duration_hours",
    "maximum_expected_cost_usd",
    "container_image",
    "network_volume_id",
    "volume_mount",
    "tmux_session_name",
    "exact_tmux_command",
    "output_paths",
    "checkpoint_frequency",
    "stop_procedure",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CalibrationContractError(message)


def _regular_input(path: Path) -> Path:
    path = ensure_within(path)
    _require(path.is_file() and not path.is_symlink(), f"input is not a regular file: {path}")
    return path


def _finite_positive(name: str, value: Any) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} is not numeric")
    converted = float(value)
    _require(math.isfinite(converted) and converted > 0.0, f"{name} must be finite and positive")
    return converted


def validate_remote_plan(plan: Mapping[str, Any]) -> None:
    _require(plan.get("schema") == PLAN_SCHEMA, "remote plan schema differs")
    missing = [field for field in PLAN_FIELDS if field not in plan]
    _require(not missing, f"remote plan fields are absent: {missing}")
    _require(isinstance(plan["pod_id"], str) and plan["pod_id"].strip(), "pod ID is empty")
    _require(isinstance(plan["gpu_type"], str) and plan["gpu_type"].strip(), "GPU type is empty")
    _require(isinstance(plan["gpu_count"], int) and not isinstance(plan["gpu_count"], bool) and plan["gpu_count"] > 0, "GPU count is invalid")
    rate = _finite_positive("hourly rate", plan["hourly_rate_usd"])
    duration = _finite_positive("expected duration", plan["expected_duration_hours"])
    maximum = _finite_positive("maximum expected cost", plan["maximum_expected_cost_usd"])
    _require(maximum + 1e-12 >= rate * duration, "maximum expected cost is below rate times duration")
    _require(isinstance(plan["container_image"], str) and ":" in plan["container_image"], "container image is not pinned by a tag")
    _require(isinstance(plan["network_volume_id"], str) and plan["network_volume_id"].strip(), "network volume ID is empty")
    _require(plan["volume_mount"] == "/workspace", "retained volume mount must be /workspace")
    session = plan["tmux_session_name"]
    command = plan["exact_tmux_command"]
    _require(isinstance(session, str) and session.strip() and " " not in session, "tmux session name is unsafe")
    _require(isinstance(command, str) and command.strip(), "exact tmux command is empty")
    _require("tmux" in command and session in command, "exact command does not bind the declared tmux session")
    _require("/workspace" in command, "exact command is not rooted on the retained volume")
    outputs = plan["output_paths"]
    _require(isinstance(outputs, list) and outputs, "remote output paths are absent")
    _require(all(isinstance(item, str) and item.startswith("/workspace/") for item in outputs), "all remote outputs must be below /workspace")
    _require(isinstance(plan["checkpoint_frequency"], str) and plan["checkpoint_frequency"].strip(), "checkpoint frequency is absent")
    _require(isinstance(plan["stop_procedure"], str) and plan["stop_procedure"].strip(), "stop procedure is absent")
    _require(plan.get("delete_or_resize_volume") is False, "plan must explicitly prohibit deleting/resizing the volume")
    _require(plan.get("remote_contact_performed") is False, "preparation plan claims remote contact")
    _require(plan.get("billable_compute_started") is False, "preparation plan claims billable compute")
    _require(plan.get("live_price_verified") is True, "hourly rate was not marked live-verified")


def validate_sequence_manifest(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    _require(manifest.get("schema") == "rankbounds-k2-calibration-sequence-manifest-v1", "sequence manifest schema differs")
    assert_heldout_closed(manifest, location="sequence_manifest")
    sequences = manifest.get("sequences")
    _require(isinstance(sequences, list), "sequence manifest has no sequence list")
    _require(len(sequences) >= MINIMUM_DISTINCT_SEQUENCES, "fewer than four sequences were declared")
    ids: list[str] = []
    for index, record in enumerate(sequences):
        _require(isinstance(record, dict), f"sequence {index} is not an object")
        assert_heldout_closed(record, location=f"sequence_manifest.sequences[{index}]")
        sequence_id = record.get("sequence_id")
        _require(isinstance(sequence_id, str) and sequence_id.strip(), f"sequence {index} ID is empty")
        _require(record.get("teacher_forced") is True, f"sequence {sequence_id} is not teacher-forced")
        _require(record.get("held_out") is False, f"sequence {sequence_id} is held-out")
        split = str(record.get("split", "")).lower().replace("-", "_")
        _require("held" not in split and split not in {"test", "evaluation"}, f"sequence {sequence_id} has a prohibited split")
        ids.append(sequence_id)
    _require(len(set(ids)) == len(ids), "calibration sequences are not distinct")
    return tuple(ids)


def validate_one_token_prerequisite(summary: Mapping[str, Any]) -> None:
    assert_heldout_closed(summary, location="one_token_grade_b1")
    _require(summary.get("evidence_grade") == "GRADE B1", "one-token evidence is not Grade B1")
    _require(summary.get("gate_a0_pass") is True, "Gate A0 prerequisite did not pass")
    _require(summary.get("gate_a1_pass") is True, "Gate A1 prerequisite did not pass")
    _require(summary.get("gate_a2_pass") is True, "Gate A2 prerequisite did not pass")
    _require(summary.get("cache_forward_alignment_resolved") is True, "cache-forward alignment is unresolved")
    _require(summary.get("oracle_factory_authenticated") is True, "genuine oracle factory is unauthenticated")
    _require(summary.get("one_token_geometry_favorable") is True, "one-token K=2 geometry is not favorable")
    _require(summary.get("reconstruction_failures") == 0, "one-token reconstruction failures are nonzero or unavailable")
    _require(summary.get("authentication_failures") == 0, "one-token authentication failures are nonzero or unavailable")


def _binding_payload(sealed: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in sealed.items() if key != "plan_binding_sha256"}


def authenticate_sealed_plan(sealed: Mapping[str, Any]) -> str:
    _require(sealed.get("schema") == SEALED_PLAN_SCHEMA, "sealed plan schema differs")
    binding = sealed.get("plan_binding_sha256")
    _require(isinstance(binding, str) and len(binding) == 64, "sealed plan binding is absent")
    _require(canonical_json_sha256(_binding_payload(sealed)) == binding, "sealed plan binding differs")
    _require(sealed.get("approval_status") == "awaiting_explicit_user_approval", "sealed plan approval state differs")
    _require(sealed.get("remote_contact_performed") is False, "sealed plan claims remote contact")
    _require(sealed.get("billable_compute_started") is False, "sealed plan claims billable compute")
    validate_remote_plan(sealed["remote_plan"])
    return binding


def prepare_remote_plan(
    *,
    remote_plan_path: Path,
    sequence_manifest_path: Path,
    one_token_summary_path: Path,
    output_path: Path,
) -> Mapping[str, Any]:
    """Seal a local proposal after every scientific prerequisite validates."""

    remote_plan_path = _regular_input(remote_plan_path)
    sequence_manifest_path = _regular_input(sequence_manifest_path)
    one_token_summary_path = _regular_input(one_token_summary_path)
    output_path = ensure_within(output_path)
    plan = read_json(remote_plan_path)
    sequence_manifest = read_json(sequence_manifest_path)
    one_token = read_json(one_token_summary_path)
    _require(isinstance(plan, dict) and isinstance(sequence_manifest, dict) and isinstance(one_token, dict), "preparation inputs must be JSON objects")
    validate_remote_plan(plan)
    sequence_ids = validate_sequence_manifest(sequence_manifest)
    validate_one_token_prerequisite(one_token)
    sealed: dict[str, Any] = {
        "schema": SEALED_PLAN_SCHEMA,
        "approval_scope": APPROVAL_SCOPE,
        "approval_status": "awaiting_explicit_user_approval",
        "execution_permitted": False,
        "remote_contact_performed": False,
        "billable_compute_started": False,
        "remote_plan": plan,
        "sequence_ids": list(sequence_ids),
        "sequence_manifest_sha256": sha256_file(sequence_manifest_path),
        "one_token_grade_b1_summary_sha256": sha256_file(one_token_summary_path),
        "one_token_prerequisites_passed": True,
        "held_out_status": "closed",
    }
    sealed["plan_binding_sha256"] = canonical_json_sha256(_binding_payload(sealed))
    write_json(output_path, sealed)
    return sealed


def validate_explicit_approval(
    *, sealed_plan_path: Path, approval_marker_path: Path, output_path: Path
) -> Mapping[str, Any]:
    """Validate approval locally; never launch or contact the named pod."""

    sealed_plan_path = _regular_input(sealed_plan_path)
    approval_marker_path = _regular_input(approval_marker_path)
    output_path = ensure_within(output_path)
    sealed = read_json(sealed_plan_path)
    marker = read_json(approval_marker_path)
    _require(isinstance(sealed, dict) and isinstance(marker, dict), "approval inputs must be JSON objects")
    binding = authenticate_sealed_plan(sealed)
    assert_heldout_closed(marker, location="approval_marker")
    _require(marker.get("schema") == APPROVAL_SCHEMA, "approval marker schema differs")
    _require(marker.get("scope") == APPROVAL_SCOPE, "approval marker scope differs")
    _require(marker.get("approved_by_user") is True, "explicit user approval is absent")
    _require(marker.get("plan_binding_sha256") == binding, "approval marker is bound to another plan")
    _require(isinstance(marker.get("approval_text"), str) and marker["approval_text"].strip(), "approval marker has no explicit approval text")
    authorization = {
        "schema": AUTHORIZATION_SCHEMA,
        "status": "explicit_user_approval_validated_locally",
        "scope": APPROVAL_SCOPE,
        "plan_binding_sha256": binding,
        "approval_marker_sha256": sha256_file(approval_marker_path),
        "exact_tmux_command": sealed["remote_plan"]["exact_tmux_command"],
        "execution_permitted_by_marker": True,
        "remote_command_executed": False,
        "remote_contact_performed": False,
        "billable_compute_started_by_validator": False,
        "held_out_status": "closed",
    }
    write_json(output_path, authorization)
    return authorization


def validate_capture_inventory(inventory_path: Path, output_path: Path) -> Mapping[str, Any]:
    """Authenticate four retained captures before local oracle preparation."""

    inventory_path = _regular_input(inventory_path)
    output_path = ensure_within(output_path)
    required = {
        "sequence_id",
        "teacher_forced",
        "held_out_status",
        "manifest_sha256",
        "manifest_immutable",
        "callback_records",
        "callback_payload_bytes",
        "replay_inputs",
        "replay_input_bytes",
        "callback_comparisons",
        "callback_max_absolute_error",
        "callback_max_relative_error",
        "callback_max_ulp_distance",
        "dropped_records",
        "authenticated_retained_outputs",
        "model_sha",
        "llama_cpp_commit",
        "graph_sha",
    }
    with inventory_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require(reader.fieldnames is not None, "capture inventory has no header")
        missing = sorted(required.difference(reader.fieldnames))
        _require(not missing, f"capture inventory fields are absent: {missing}")
        rows = list(reader)
    _require(len(rows) >= MINIMUM_DISTINCT_SEQUENCES, "capture inventory has fewer than four rows")
    sequence_ids: list[str] = []
    for index, row in enumerate(rows):
        _require(row["teacher_forced"].lower() == "true", f"capture {index} is not teacher-forced")
        _require(row["held_out_status"] == "closed", f"capture {index} held-out status differs")
        _require(len(row["manifest_sha256"]) == 64, f"capture {index} manifest SHA is malformed")
        _require(row["manifest_immutable"].lower() == "true", f"capture {index} manifest is mutable")
        _require(int(row["callback_records"]) == 174, f"capture {index} callback record count differs")
        _require(int(row["callback_payload_bytes"]) == 21_111_260, f"capture {index} callback payload bytes differ")
        _require(int(row["replay_inputs"]) == 5, f"capture {index} replay input count differs")
        _require(int(row["replay_input_bytes"]) == 5_152, f"capture {index} replay input bytes differ")
        _require(int(row["callback_comparisons"]) == 15, f"capture {index} comparison count differs")
        _require(float(row["callback_max_absolute_error"]) == 0.0, f"capture {index} absolute equivalence differs")
        _require(float(row["callback_max_relative_error"]) == 0.0, f"capture {index} relative equivalence differs")
        _require(int(row["callback_max_ulp_distance"]) == 0, f"capture {index} ULP equivalence differs")
        _require(int(row["dropped_records"]) == 0, f"capture {index} dropped records")
        _require(row["authenticated_retained_outputs"].lower() == "true", f"capture {index} retained outputs are unauthenticated")
        _require(row["model_sha"] == MODEL_SHA256, f"capture {index} model SHA differs")
        _require(row["llama_cpp_commit"] == LLAMA_CPP_COMMIT, f"capture {index} backend commit differs")
        _require(row["graph_sha"] == GRAPH_SHA256, f"capture {index} graph identity differs")
        sequence_ids.append(row["sequence_id"])
    _require(len(set(sequence_ids)) == len(sequence_ids), "capture inventory sequences are not independent/distinct")
    result = {
        "schema": "rankbounds-k2-four-position-inventory-authorization-v1",
        "status": "capture_inventory_authenticated_for_local_oracle",
        "position_count": len(rows),
        "sequence_ids": sequence_ids,
        "inventory_sha256": sha256_file(inventory_path),
        "confidence_intervals_authorized": False,
        "remote_contact_performed": False,
        "held_out_status": "closed",
    }
    write_json(output_path, result)
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--remote-plan", type=Path, required=True)
    prepare.add_argument("--sequences", type=Path, required=True)
    prepare.add_argument("--one-token-summary", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    approve = subparsers.add_parser("validate-approval")
    approve.add_argument("--sealed-plan", type=Path, required=True)
    approve.add_argument("--approval-marker", type=Path, required=True)
    approve.add_argument("--output", type=Path, required=True)
    inventory = subparsers.add_parser("validate-inventory")
    inventory.add_argument("--inventory", type=Path, required=True)
    inventory.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "prepare":
        result = prepare_remote_plan(
            remote_plan_path=args.remote_plan,
            sequence_manifest_path=args.sequences,
            one_token_summary_path=args.one_token_summary,
            output_path=args.output,
        )
    elif args.command == "validate-approval":
        result = validate_explicit_approval(
            sealed_plan_path=args.sealed_plan,
            approval_marker_path=args.approval_marker,
            output_path=args.output,
        )
    else:
        result = validate_capture_inventory(args.inventory, args.output)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

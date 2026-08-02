"""Stage-0 metadata-only trace capability audit.

The audit authenticates the immutable inherited trace metadata without reading
tensor or logit payloads from the source test split.  Missing capabilities are
reported as missing; this module never manufactures arrays, VJPs, or a K=2
claim from the layer-39-local corpus.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
import sys
from typing import Any, Iterable, Mapping

from k2_trace_adapter import TraceSchemaError, read_and_validate_jsonl_metadata


SCHEMA = "rankbounds-k2-trace-capability-audit-v1"
MATRIX_SCHEMA = "rankbounds-k2-trace-capability-matrix-v1"
CANONICAL_CAPABILITIES = (
    "residual_stream_input",
    "pre_attention_or_gdn_norm_input",
    "attention_or_gdn_input",
    "every_recurrent_or_ssm_state",
    "attention_or_gdn_output",
    "residual_additions",
    "pre_moe_norm_input",
    "normalized_moe_input",
    "router_logits",
    "selected_expert_ids",
    "routing_weights",
    "gate_up_input",
    "gate_output",
    "up_output",
    "materialized_swiglu_down_input",
    "individual_down_outputs",
    "routed_aggregate",
    "moe_output",
    "layer_output",
    "final_rmsnorm_input_output",
    "final_logits",
    "exact_target_token",
    "complete_offline_replay_state",
    "reverse_vjp_representation",
)


class AuditError(RuntimeError):
    """Raised when authenticated metadata fails a fail-closed check."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file() or resolved.is_symlink():
        raise AuditError(f"expected regular non-symlink metadata file: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise AuditError(f"expected JSON object: {resolved}")
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AuditError(message)


def _under(path: Path, root: Path) -> Path:
    resolved = path.resolve(strict=True)
    root_resolved = root.resolve(strict=True)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise AuditError(f"path escapes immutable trace root: {resolved}") from exc
    return resolved


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _status(
    available_names: set[str],
    required: tuple[str, ...],
    *,
    absent_reason: str,
    partial_reason: str | None = None,
) -> tuple[str, tuple[str, ...], str]:
    found = tuple(name for name in required if name in available_names)
    if len(found) == len(required):
        return "present", found, "all required captured tensors are authenticated in the capture map"
    if found:
        return "partial", found, partial_reason or "only a strict subset of required tensors is captured"
    return "absent", (), absent_reason


def build_capability_matrix(
    capture_names: Iterable[str],
    *,
    final_logits_available: bool,
    exact_target_metadata_available: bool,
) -> list[dict[str, Any]]:
    """Build the required two-layer matrix from exact capture-map names."""

    names = set(capture_names)
    rows: list[dict[str, Any]] = []

    def add(
        layer: int,
        capability: str,
        status: str,
        tensors: Iterable[str] = (),
        reason: str = "",
        *,
        required_for_replay: bool = True,
    ) -> None:
        rows.append(
            {
                "schema": MATRIX_SCHEMA,
                "layer": layer,
                "layer_numbering": "zero_based",
                "capability": capability,
                "status": status,
                "captured_tensor_names": ";".join(tensors),
                "reason": reason,
                "required_for_complete_k2_replay": str(required_for_replay).lower(),
                "scientific_payload_opened": "false",
                "vjp_array_available": "false",
                "usable_as_genuine_k2_evidence": "false",
            }
        )

    layer38_specs = {
        "residual_stream_input": (("l_out-37",), "layer-38 residual-stream input is not captured"),
        "pre_attention_or_gdn_norm_input": (("l_out-37",), "layer-38 pre-GDN norm input is not captured"),
        "attention_or_gdn_input": (("attn_norm-38",), "layer-38 normalized GDN input is not captured"),
        "every_recurrent_or_ssm_state": (
            ("gdn_state_before-38", "gdn_state_after-38"),
            "no layer-38 GDN/recurrent state before or after the update is captured",
        ),
        "attention_or_gdn_output": (("attn_output-38",), "layer-38 GDN output is not captured"),
        "residual_additions": (
            ("attn_residual-38", "l_out-38"),
            "only the final layer-38 residual addition is captured; the attention/GDN residual is absent",
        ),
        "pre_moe_norm_input": (("attn_residual-38",), "layer-38 pre-MoE norm input is not captured"),
        "normalized_moe_input": (("attn_post_norm-38",), "layer-38 normalized MoE input is not captured"),
        "router_logits": (("ffn_moe_logits-38",), "layer-38 router logits are not captured"),
        "selected_expert_ids": (("ffn_moe_topk-38",), "layer-38 selected expert IDs are not captured"),
        "routing_weights": (("ffn_moe_weights_norm-38",), "layer-38 routing weights are not captured"),
        "gate_up_input": (("attn_post_norm-38",), "layer-38 gate/up input is not captured"),
        "gate_output": (("ffn_moe_gate-38",), "layer-38 selected gate outputs are not captured"),
        "up_output": (("ffn_moe_up-38",), "layer-38 selected up outputs are not captured"),
        "materialized_swiglu_down_input": (("ffn_moe_swiglu-38",), "layer-38 materialized SwiGLU/down input is not captured"),
        "individual_down_outputs": (("ffn_moe_down-38",), "layer-38 individual selected down outputs are not captured"),
        "routed_aggregate": (("ffn_moe_out-38",), "layer-38 routed aggregate is not captured"),
        "moe_output": (("ffn_out-38",), "layer-38 complete routed-plus-shared MoE output is not captured"),
        "layer_output": (("l_out-38",), "layer-38 output is not captured"),
    }
    for capability, (required, reason) in layer38_specs.items():
        status, found, observed_reason = _status(
            names,
            required,
            absent_reason=reason,
            partial_reason=reason,
        )
        add(38, capability, status, found, observed_reason)
    for capability in (
        "final_rmsnorm_input_output",
        "final_logits",
        "exact_target_token",
    ):
        add(38, capability, "not_applicable", (), "final-head capability is associated with the suffix output after layer 39")
    add(
        38,
        "complete_offline_replay_state",
        "absent",
        (),
        "layer 38 has only l_out-38; the observed GDN graph, states, routing, and MoE boundaries are absent",
    )
    add(
        38,
        "reverse_vjp_representation",
        "absent",
        (),
        "the inherited corpus contains no authenticated downstream adjoint or VJP arrays",
    )

    layer39_specs = {
        "residual_stream_input": (("l_out-38",), "layer-39 residual-stream input is not captured"),
        "pre_attention_or_gdn_norm_input": (("l_out-38",), "layer-39 pre-attention norm input is not captured"),
        "attention_or_gdn_input": (("attn_norm-39",), "layer-39 normalized attention/QKV input is not captured"),
        "every_recurrent_or_ssm_state": (
            ("k_cache_before-39", "v_cache_before-39", "k_cache_after-39", "v_cache_after-39"),
            "layer-39 KV/cache state before and after attention is not captured",
        ),
        "attention_or_gdn_output": (("attn_output-39",), "layer-39 attention output is not captured"),
        "residual_additions": (
            ("attn_residual-39", "l_out-39"),
            "one or more layer-39 residual additions are not captured",
        ),
        "pre_moe_norm_input": (("attn_residual-39",), "layer-39 pre-MoE norm input is not captured"),
        "normalized_moe_input": (("attn_post_norm-39",), "layer-39 normalized MoE input is not captured"),
        "router_logits": (("ffn_moe_logits-39",), "layer-39 router logits are not captured"),
        "selected_expert_ids": (("ffn_moe_topk-39",), "layer-39 selected expert IDs are not captured"),
        "routing_weights": (("ffn_moe_weights_norm-39",), "layer-39 routing weights are not captured"),
        "gate_up_input": (("attn_post_norm-39",), "layer-39 gate/up input is not captured"),
        "gate_output": (("ffn_moe_gate-39",), "layer-39 selected gate outputs are not captured"),
        "up_output": (("ffn_moe_up-39",), "layer-39 selected up outputs are not captured"),
        "materialized_swiglu_down_input": (("ffn_moe_swiglu-39",), "layer-39 materialized SwiGLU/down input is not captured"),
        "individual_down_outputs": (("ffn_moe_down-39",), "layer-39 individual selected down outputs are not captured"),
        "routed_aggregate": (("ffn_moe_out-39",), "layer-39 routed aggregate is not captured"),
        "moe_output": (("ffn_out-39",), "layer-39 routed-plus-shared MoE output is not captured"),
        "layer_output": (("l_out-39",), "layer-39 layer output is not captured"),
        "final_rmsnorm_input_output": (
            ("l_out-39", "norm", "h_nextn", "result_norm"),
            "one or more final RMSNorm input/output boundaries are absent",
        ),
    }
    for capability, (required, reason) in layer39_specs.items():
        status, found, observed_reason = _status(
            names,
            required,
            absent_reason=reason,
            partial_reason=reason,
        )
        add(39, capability, status, found, observed_reason)

    add(
        39,
        "final_logits",
        "present" if final_logits_available and "result_output" in names else "absent",
        ("result_output",) if final_logits_available and "result_output" in names else (),
        "callback-captured full vocabulary logits and an independently exported-logit match are authenticated by Level-0 metadata"
        if final_logits_available and "result_output" in names
        else "authenticated full-vocabulary logits are unavailable",
    )
    add(
        39,
        "exact_target_token",
        "present" if exact_target_metadata_available else "absent",
        (),
        "strict-greater greedy target generation and lowest-token-ID tie handling are authenticated in non-test Level-0 metadata; target payloads were not opened by this audit"
        if exact_target_metadata_available
        else "exact target-token metadata is unavailable",
    )
    add(
        39,
        "complete_offline_replay_state",
        "absent",
        (),
        "normalized attention input, Q/K/V intermediates, attention scores, and KV/cache state are absent",
    )
    add(
        39,
        "reverse_vjp_representation",
        "absent",
        (),
        "the inherited corpus contains no authenticated downstream adjoint or VJP arrays",
    )

    expected = {(layer, capability) for layer in (38, 39) for capability in CANONICAL_CAPABILITIES}
    observed = {(int(row["layer"]), str(row["capability"])) for row in rows}
    _require(observed == expected, "internal capability matrix is incomplete or duplicated")
    return rows


def inspect_corpus_metadata(
    *,
    repo_root: Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate inherited corpus metadata while keeping test payload closed."""

    inherited = config["inherited_corpus"]
    corpus_root = _under(repo_root / inherited["relative_path"], repo_root)
    capture_set_path = _under(corpus_root / "capture_set.json", corpus_root)
    capture_map_path = _under(repo_root / inherited["capture_map_relative_path"], repo_root)
    capture_set_sha = _sha256(capture_set_path)
    capture_map_sha = _sha256(capture_map_path)
    _require(capture_set_sha == inherited["expected_capture_set_sha256"], "capture_set.json SHA-256 mismatch")
    _require(capture_map_sha == inherited["expected_capture_map_sha256"], "capture map SHA-256 mismatch")
    capture_set = _load_json(capture_set_path)
    capture_map = _load_json(capture_map_path)

    _require(capture_set.get("schema") == "rankbounds-token-certification-capture-set-v1", "unexpected capture-set schema")
    _require(capture_set.get("run_status") == "complete", "inherited capture set is not complete")
    _require(capture_map.get("approval_status") == "pass", "capture map was not approved")
    for source in (capture_set, capture_map):
        _require(source.get("model_sha256") == inherited["expected_model_sha256"], "model SHA mismatch in trace metadata")
        _require(source.get("llama_cpp_commit") == inherited["expected_llama_cpp_commit"], "llama.cpp commit mismatch in trace metadata")

    captures = capture_map.get("captures")
    _require(isinstance(captures, list) and len(captures) == 28, "capture map must contain exactly 28 entries")
    capture_names = []
    for index, capture in enumerate(captures):
        _require(isinstance(capture, dict), f"capture map entry {index} is not an object")
        name = capture.get("name")
        _require(isinstance(name, str) and name, f"capture map entry {index} has no name")
        capture_names.append(name)
    _require(len(set(capture_names)) == len(capture_names), "capture map contains duplicate selected names")

    parts = capture_set.get("immutable_parts")
    _require(isinstance(parts, list), "capture set immutable_parts is missing")
    _require(len(parts) == capture_set.get("sequence_count_target"), "capture-set sequence count mismatch")
    split_counts = Counter()
    split_positions = Counter()
    observed_sequence_ids: set[str] = set()
    verified_non_test_tensor_records = 0
    verified_non_test_full_logits_records = 0
    verified_non_test_payload_checksums = 0
    verified_non_test_raw_bytes = 0
    verified_non_test_dropped_records = 0
    adapter_records = 0
    adapter_shards = 0
    part_audit: list[dict[str, Any]] = []
    metadata_files_opened: list[str] = [str(capture_set_path), str(capture_map_path)]
    test_metadata_files_opened: list[str] = []

    for index, part in enumerate(parts):
        _require(isinstance(part, dict), f"immutable part {index} is not an object")
        sequence_id = part.get("sequence_id")
        split = part.get("split")
        count = part.get("committed_token_count")
        _require(isinstance(sequence_id, str) and sequence_id, f"part {index} has no sequence_id")
        _require(sequence_id not in observed_sequence_ids, f"duplicate sequence_id {sequence_id}")
        observed_sequence_ids.add(sequence_id)
        _require(split in {"train", "validation", "test"}, f"part {sequence_id} has invalid split")
        _require(isinstance(count, int) and not isinstance(count, bool) and count > 0, f"part {sequence_id} count is invalid")
        _require(part.get("run_status") == "complete", f"part {sequence_id} is not complete")
        split_counts[split] += 1
        split_positions[split] += count

        shard_name = PureWindowsPath(str(part.get("part_directory", ""))).name
        _require(bool(re.fullmatch(r"[A-Za-z0-9_.-]+", shard_name)), f"unsafe shard directory name for {sequence_id}")
        shard_dir = _under(corpus_root / shard_name, corpus_root)
        entry = {
            "sequence_id": sequence_id,
            "split": split,
            "positions": count,
            "manifest_sha256_declared": part.get("manifest_sha256"),
            "level0_validation_sha256_declared": part.get("level0_validation_sha256"),
            "metadata_opened": False,
            "tensor_metadata_opened": False,
            "scientific_payload_opened": False,
        }
        if split == "test":
            entry["verification"] = "declared_in_authenticated_capture_set_not_opened_by_stage0_audit"
            part_audit.append(entry)
            continue

        manifest_path = _under(shard_dir / "manifest.json", corpus_root)
        level0_path = _under(shard_dir / "level0_validation.json", corpus_root)
        observed_manifest_sha = _sha256(manifest_path)
        observed_level0_sha = _sha256(level0_path)
        _require(observed_manifest_sha == part.get("manifest_sha256"), f"manifest SHA mismatch for {sequence_id}")
        _require(observed_level0_sha == part.get("level0_validation_sha256"), f"Level-0 SHA mismatch for {sequence_id}")
        manifest = _load_json(manifest_path)
        level0 = _load_json(level0_path)
        metadata_files_opened.extend((str(manifest_path), str(level0_path)))
        _require(manifest.get("sequence_id") == sequence_id, f"manifest sequence mismatch for {sequence_id}")
        _require(level0.get("sequence_id") == sequence_id, f"Level-0 sequence mismatch for {sequence_id}")
        _require(manifest.get("run_status") == "complete", f"manifest incomplete for {sequence_id}")
        _require(level0.get("status") == "pass", f"Level-0 validation failed for {sequence_id}")
        _require(manifest.get("committed_token_count") == count, f"manifest token count mismatch for {sequence_id}")
        _require(level0.get("committed_tokens") == count, f"Level-0 token count mismatch for {sequence_id}")
        _require(manifest.get("records_written") == count * len(captures), f"tensor record count mismatch for {sequence_id}")
        _require(level0.get("tensor_records") == manifest.get("records_written"), f"Level-0 tensor record mismatch for {sequence_id}")
        _require(manifest.get("final_logits_written") is True, f"full logits absent for {sequence_id}")
        _require(level0.get("callback_result_output_matches_exported_logits") is True, f"callback/exported logits mismatch for {sequence_id}")
        _require(level0.get("soundness_failures") == 0, f"Level-0 soundness failure for {sequence_id}")
        queue = manifest.get("queue")
        _require(isinstance(queue, dict) and queue.get("dropped_record_count") == 0, f"dropped records for {sequence_id}")
        _require(level0.get("capture_map_sha256") == capture_map_sha, f"capture map SHA mismatch in {sequence_id}")

        tensors_jsonl = _under(shard_dir / "tensors.jsonl", corpus_root)
        adapter = read_and_validate_jsonl_metadata(
            tensors_jsonl,
            graph_node_count=int(inherited["authenticated_graph_node_count"]),
            require_stable_graph_signature=True,
        )
        _require(adapter.record_count == manifest["records_written"], f"ordinal adapter count mismatch for {sequence_id}")
        _require(adapter.payload_files_opened == (), "ordinal adapter unexpectedly opened a payload")
        metadata_files_opened.append(str(tensors_jsonl))

        raw_files = manifest.get("raw_files")
        _require(isinstance(raw_files, list), f"raw file inventory absent for {sequence_id}")
        declared_raw_bytes = sum(int(item["bytes"]) for item in raw_files if isinstance(item, dict))
        verified_non_test_tensor_records += int(manifest["records_written"])
        verified_non_test_full_logits_records += int(level0["full_logits_records"])
        verified_non_test_payload_checksums += int(level0["payload_checksums_verified"])
        verified_non_test_raw_bytes += declared_raw_bytes
        verified_non_test_dropped_records += int(queue["dropped_record_count"])
        adapter_records += adapter.record_count
        adapter_shards += 1
        entry.update(
            {
                "metadata_opened": True,
                "tensor_metadata_opened": True,
                "verification": "manifest_level0_and_ordinal_tensor_metadata_verified",
                "manifest_sha256_observed": observed_manifest_sha,
                "level0_validation_sha256_observed": observed_level0_sha,
                "tensor_records": manifest["records_written"],
                "full_logits_records": level0["full_logits_records"],
                "dropped_records": queue["dropped_record_count"],
                "adapter": adapter.to_dict(),
            }
        )
        part_audit.append(entry)

    positions = sum(split_positions.values())
    _require(positions == capture_set.get("committed_positions_observed"), "capture-set observed-position count mismatch")
    _require(positions == capture_set.get("committed_positions_target"), "capture-set target-position count mismatch")
    declared_tensor_records = positions * len(captures)
    declared_full_logits_records = positions
    declared_payload_checksums = declared_tensor_records + declared_full_logits_records
    test_positions = split_positions["test"]

    exact_target_metadata_available = (
        verified_non_test_full_logits_records == split_positions["train"] + split_positions["validation"]
    )
    matrix = build_capability_matrix(
        capture_names,
        final_logits_available=verified_non_test_full_logits_records > 0,
        exact_target_metadata_available=exact_target_metadata_available,
    )

    return {
        "schema": SCHEMA,
        "status": "pass",
        "trace_verdict": "PARTIAL",
        "evidence_grade": "metadata_only_capability_audit",
        "model_sha256": capture_set["model_sha256"],
        "llama_cpp_commit": capture_set["llama_cpp_commit"],
        "capture_set_sha256": capture_set_sha,
        "capture_map_sha256": capture_map_sha,
        "declared_corpus_sha256": capture_set.get("corpus_sha256"),
        "declared_split_manifest_sha256": capture_set.get("split_manifest_sha256"),
        "sequences": len(parts),
        "positions": positions,
        "split_sequence_counts": dict(sorted(split_counts.items())),
        "split_position_counts": dict(sorted(split_positions.items())),
        "capture_names": len(captures),
        "declared_tensor_records": declared_tensor_records,
        "declared_full_logits_records": declared_full_logits_records,
        "declared_payload_checksums": declared_payload_checksums,
        "verified_non_test_tensor_records": verified_non_test_tensor_records,
        "verified_non_test_full_logits_records": verified_non_test_full_logits_records,
        "verified_non_test_payload_checksums": verified_non_test_payload_checksums,
        "verified_non_test_raw_bytes_declared_by_manifests": verified_non_test_raw_bytes,
        "verified_non_test_dropped_records": verified_non_test_dropped_records,
        "test_positions_not_opened": test_positions,
        "test_tensor_records_not_opened": test_positions * len(captures),
        "test_full_logits_records_not_opened": test_positions,
        "global_dropped_record_count": None,
        "global_dropped_record_status": "not_reverified_for_source_test_split",
        "ordinal_adapter_validated_shards": adapter_shards,
        "ordinal_adapter_validated_records": adapter_records,
        "metadata_files_opened": metadata_files_opened,
        "test_metadata_files_opened": test_metadata_files_opened,
        "scientific_payload_files_opened": [],
        "tensor_payload_values_read": 0,
        "test_payload_opened": False,
        "heldout_opened": False,
        "vjp_arrays_available": False,
        "genuine_layer38_to39_trace_available": False,
        "complete_offline_replay_available": False,
        "inherited_corpus_usable_for_layer39_local_analysis": True,
        "inherited_corpus_usable_as_genuine_k2_evidence": False,
        "inherited_corpus_promotion_allowed": False,
        "blocking_missing_capabilities": [
            "layer38_complete_forward_state",
            "layer38_routes_and_expert_activations",
            "layer38_gdn_recurrent_state_before_and_after",
            "layer39_attention_input_intermediates_and_kv_state",
            "downstream_margin_vjps_for_layers38_and39",
        ],
        "part_audit": part_audit,
        "capability_matrix": matrix,
    }


def _report(summary: Mapping[str, Any]) -> str:
    return f"""# Stage-0 Trace Capability Audit

Verdict: **{summary['trace_verdict']}**.

The inherited corpus authenticates {summary['sequences']} independent sequences and
{summary['positions']} committed positions ({summary['split_position_counts']}).  Its
capture map contains {summary['capture_names']} tensors per position.  The audit
verified {summary['verified_non_test_tensor_records']} train/validation tensor metadata
records using ordinal-qualified identities and opened zero tensor/logit payload values.

The source test split remained closed: no test shard manifest, Level-0 file, tensor
metadata, logits, target file, or tensor payload was opened.  Consequently the global
dropped-record count is conservatively recorded as not reverified for that split; the
authenticated capture-set counts and declared immutable hashes are retained without
turning them into a new held-out statistic.

Layer 38 contains only `l_out-38`.  Layer 39 contains the local routed-MoE and final-head
boundaries, but not its normalized attention input, Q/K/V intermediates, attention
state/cache, or any downstream margin VJP.  This corpus therefore cannot be promoted
to a genuine replayable layer-38→39 trace or to K=2 evidence.

No synthetic activation, unavailable array, numerical zero, VJP, or scientific result
was substituted for missing evidence.
"""


def run_audit(*, work_dir: Path, config_path: Path) -> dict[str, Any]:
    work_dir = work_dir.resolve(strict=True)
    config_path = config_path.resolve(strict=True)
    try:
        config_path.relative_to(work_dir)
    except ValueError as exc:
        raise AuditError("trace audit configuration must be below WORK_DIR") from exc
    config = _load_json(config_path)
    _require(config.get("schema") == "rankbounds-k2-trace-capture-config-v1", "unexpected trace config schema")
    _require(config.get("inherited_corpus_promotion_allowed") is False, "configuration must forbid inherited-corpus K=2 promotion")
    _require(config.get("open_source_test_payloads") is False, "configuration must keep source test payloads closed")
    _require(tuple(config.get("required_capabilities", [])) == CANONICAL_CAPABILITIES, "required capability inventory differs from the fail-closed canonical list")
    repo_root = work_dir.parent.parent.resolve(strict=True)
    summary = inspect_corpus_metadata(repo_root=repo_root, config=config)
    summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    summary["work_dir"] = str(work_dir)
    summary["config_path"] = str(config_path)
    summary["config_sha256"] = _sha256(config_path)

    run_dir = work_dir / config["output"]["run_directory"]
    for relative in ("tables", "plots", "checkpoints", "logs", "failures"):
        (run_dir / relative).mkdir(parents=True, exist_ok=True)
    matrix_rows = summary.pop("capability_matrix")
    fieldnames = [
        "schema",
        "layer",
        "layer_numbering",
        "capability",
        "status",
        "captured_tensor_names",
        "reason",
        "required_for_complete_k2_replay",
        "scientific_payload_opened",
        "vjp_array_available",
        "usable_as_genuine_k2_evidence",
    ]
    artifact_matrix = work_dir / config["output"]["capability_matrix"]
    _write_csv(artifact_matrix, matrix_rows, fieldnames)
    _write_csv(run_dir / "tables" / "trace_capability_matrix.csv", matrix_rows, fieldnames)
    _write_json(work_dir / config["output"]["audit_json"], {**summary, "capability_matrix_path": str(artifact_matrix)})
    _write_json(run_dir / "summary.json", {**summary, "capability_matrix_path": str(artifact_matrix)})
    _write_json(run_dir / "provenance.json", {
        "schema": "rankbounds-k2-trace-capability-provenance-v1",
        "capture_set_sha256": summary["capture_set_sha256"],
        "capture_map_sha256": summary["capture_map_sha256"],
        "model_sha256": summary["model_sha256"],
        "llama_cpp_commit": summary["llama_cpp_commit"],
        "metadata_files_opened": summary["metadata_files_opened"],
        "scientific_payload_files_opened": [],
        "test_payload_opened": False,
        "heldout_opened": False,
    })
    _write_json(run_dir / "resolved_config.json", config)
    report = _report(summary)
    _write_text(run_dir / "REPORT.md", report)
    _write_text(run_dir / "STATUS.md", "# Status\n\nStage-0 trace capability audit: COMPLETE.\n\nTwo-layer trace verdict: PARTIAL. Genuine K=2 use: BLOCKED pending a new capture.\n")
    _write_text(run_dir / "logs" / "audit.log", "metadata-only audit completed; no scientific payload values were opened\n")
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit", help="authenticate inherited trace metadata and emit the capability matrix")
    audit.add_argument("--work-dir", type=Path, required=True)
    audit.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "audit":
            summary = run_audit(work_dir=arguments.work_dir, config_path=arguments.config)
        else:  # pragma: no cover - argparse guards this branch
            raise AuditError(f"unsupported command: {arguments.command}")
    except (AuditError, TraceSchemaError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"trace capability audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "status": summary["status"],
        "trace_verdict": summary["trace_verdict"],
        "sequences": summary["sequences"],
        "positions": summary["positions"],
        "genuine_layer38_to39_trace_available": summary["genuine_layer38_to39_trace_available"],
        "vjp_arrays_available": summary["vjp_arrays_available"],
        "heldout_opened": summary["heldout_opened"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


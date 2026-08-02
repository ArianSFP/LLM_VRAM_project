"""Audit fresh ranktrace graph enumeration and freeze ordinal capture maps.

This tool never selects tensors by name.  An operator is selected only by a
local callback ordinal together with the full identity hash copied from the
fresh graph inventory; the resulting JSON and backend TSV retain exact
name/op/dtype/shape/stride/source identities and expected multiplicities.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from k2_trace_adapter import (
    GraphMetadataValidation,
    GraphTensorIdentity,
    REPLAY_INPUT_ATTENTION_KV_EXTENT,
    REPLAY_INPUT_ATTENTION_KV_EXTENT_DEFINITION,
    REPLAY_INPUT_CAPTURE_MAP_SCHEMA,
    REPLAY_INPUT_CONTEXT_DEFINITION,
    REPLAY_INPUT_CONTEXT_ENCODING,
    REPLAY_INPUT_PAYLOAD_BYTES_PER_TOKEN,
    REPLAY_INPUT_RECORDS_PER_TOKEN,
    REPLAY_INPUT_REQUIRED_ROLES,
    REPLAY_INPUT_REQUIREMENTS_SCHEMA,
    REPLAY_INPUT_ROPE_CONTEXT_CROSS_CHECK,
    TraceSchemaError,
    audit_captured_metadata_against_map,
    freeze_ordinal_capture_map,
    ordinal_capture_map_tsv,
    read_and_validate_graph_jsonl,
    source_identity_sha256,
    validate_ordinal_capture_map,
)


EXPECTED_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
EXPECTED_LLAMA_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
MINIMUM_SUFFIX_TENSOR_LIMIT = 4 * 1024 * 1024
EQUIVALENCE_ROLES = (
    "layer38_recurrent_state_before",
    "layer38_recurrent_state_after",
    "layer38_routed_aggregate",
    "layer39_routed_aggregate",
    "final_hidden_state",
    "final_logits",
)
CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES = REPLAY_INPUT_REQUIRED_ROLES


class EnumerationError(RuntimeError):
    pass


def _load_json(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file() or resolved.is_symlink():
        raise EnumerationError(f"expected regular non-symlink JSON file: {resolved}")
    value = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise EnumerationError(f"expected JSON object: {resolved}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _require_hash(value: str, label: str) -> str:
    value = value.lower()
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise EnumerationError(f"{label} must be a 64-digit SHA-256")
    return value


def _exact_source(
    node: GraphTensorIdentity,
    label: str,
    *,
    name: str,
    operation: str,
    dtype: str,
    shape: tuple[int, int, int, int],
    byte_strides: tuple[int, int, int, int],
    source_index: int,
):
    matches = [
        source
        for source in node.sources
        if source.name == name
        and source.operation == operation
        and source.dtype == dtype
        and source.shape == shape
        and source.byte_strides == byte_strides
    ]
    if (
        len(matches) != 1
        or source_index >= len(node.sources)
        or node.sources[source_index] != matches[0]
    ):
        raise EnumerationError(
            f"{label} must expose exactly one authenticated callback-invisible "
            f"source {name!r} at source_index={source_index}; observed {len(matches)}"
        )
    return matches[0]


def _source_mapping(source: Any) -> dict[str, Any]:
    item_bytes = {"f32": 4, "i32": 4, "i64": 8}.get(source.dtype)
    if item_bytes is None:
        raise EnumerationError(f"unsupported replay-input dtype: {source.dtype}")
    byte_count = item_bytes + sum(
        (dimension - 1) * stride
        for dimension, stride in zip(source.shape, source.byte_strides)
    )
    return {
        "name": source.name,
        "operation": source.operation,
        "dtype": source.dtype,
        "shape": list(source.shape),
        "byte_strides": list(source.byte_strides),
        "byte_count": byte_count,
    }


def write_inventory(graph_path: Path, output_dir: Path) -> dict[str, Any]:
    graph = read_and_validate_graph_jsonl(graph_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    inventory_path = output_dir / "graph_inventory.csv"
    fieldnames = [
        "local_graph_ordinal",
        "name",
        "name_multiplicity",
        "operation",
        "dtype",
        "shape",
        "byte_strides",
        "sources_identity_sha256",
        "graph_identity_sha256",
        "byte_count",
        "layer",
        "source_count",
        "source_names",
    ]
    with inventory_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in graph.inventory():
            writer.writerow(
                {
                    "local_graph_ordinal": row["local_graph_ordinal"],
                    "name": row["name"],
                    "name_multiplicity": row["name_multiplicity"],
                    "operation": row["operation"],
                    "dtype": row["dtype"],
                    "shape": json.dumps(row["shape"], separators=(",", ":")),
                    "byte_strides": json.dumps(
                        row["byte_strides"], separators=(",", ":")
                    ),
                    "sources_identity_sha256": row["sources_identity_sha256"],
                    "graph_identity_sha256": row["graph_identity_sha256"],
                    "byte_count": row["byte_count"],
                    "layer": row["layer"],
                    "source_count": len(row["source_tensors"]),
                    "source_names": json.dumps(
                        [source["name"] for source in row["source_tensors"]],
                        separators=(",", ":"),
                    ),
                }
            )
    duplicate_names = [
        {"name": name, "multiplicity": count}
        for name, count in graph.duplicate_name_multiplicities
        if count > 1
    ]
    summary = {
        "schema": "rankbounds-k2-graph-enumeration-audit-v1",
        "status": "pass",
        "graph_path": str(graph_path.resolve()),
        "graph_sha256": graph.graph_sha256,
        "graph_node_count": graph.graph_node_count,
        "unique_name_count": len(graph.duplicate_name_multiplicities),
        "duplicate_name_count": len(duplicate_names),
        "duplicate_names": duplicate_names,
        "selection_policy": "ordinal_plus_full_identity_hash",
        "name_only_selection": False,
        "payload_values_read": 0,
        "scientific_capture_launched": False,
    }
    _write_json(output_dir / "graph_summary.json", summary)
    _write_json(
        output_dir / "capture_selection_template.json",
        {
            "schema": "rankbounds-k2-capture-selection-v1",
            "graph_sha256": graph.graph_sha256,
            "instructions": [
                "Inspect graph_inventory.csv and authenticated operation/source context.",
                "For each selected operator copy local_graph_ordinal and graph_identity_sha256 exactly.",
                "Assign a lowercase semantic_role. Never select by tensor name alone.",
            ],
            "entries": [],
        },
    )
    return summary


def freeze_map(
    *,
    graph_path: Path,
    selection_path: Path,
    output_json: Path,
    output_tsv: Path,
    model_sha256: str,
    llama_cpp_commit: str,
) -> dict[str, Any]:
    model_sha256 = _require_hash(model_sha256, "model_sha256")
    if llama_cpp_commit != EXPECTED_LLAMA_COMMIT:
        raise EnumerationError(
            "capture maps may only target the pinned llama.cpp commit"
        )
    if model_sha256 != EXPECTED_MODEL_SHA256:
        raise EnumerationError("capture map model SHA differs from the authoritative GGUF")
    graph = read_and_validate_graph_jsonl(graph_path)
    selection = _load_json(selection_path)
    capture_map = freeze_ordinal_capture_map(
        graph,
        selection,
        model_sha256=model_sha256,
        llama_cpp_commit=llama_cpp_commit,
    )
    validate_ordinal_capture_map(graph, capture_map)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_json, capture_map)
    output_tsv.write_text(ordinal_capture_map_tsv(capture_map), encoding="utf-8")
    return {
        "status": "pass",
        "graph_sha256": graph.graph_sha256,
        "graph_node_count": graph.graph_node_count,
        "selected_entries": len(capture_map["entries"]),
        "duplicate_selected_names": sum(
            1
            for count in {
                entry["name"]: entry["expected_name_multiplicity"]
                for entry in capture_map["entries"]
            }.values()
            if count > 1
        ),
        "name_only_selection": False,
        "json_path": str(output_json.resolve()),
        "backend_tsv_path": str(output_tsv.resolve()),
        "scientific_capture_launched": False,
    }


def _unique_node(
    graph: GraphMetadataValidation,
    label: str,
    predicate: Any,
) -> GraphTensorIdentity:
    matches = [record for record in graph.records if predicate(record)]
    if len(matches) != 1:
        raise EnumerationError(
            f"expected exactly one {label}; observed {len(matches)}"
        )
    return matches[0]


def _source_names(node: GraphTensorIdentity) -> tuple[str, ...]:
    return tuple(source.name for source in node.sources)


def _require_sources(
    node: GraphTensorIdentity,
    required_names: tuple[str, ...],
    label: str,
) -> None:
    names = _source_names(node)
    missing = [name for name in required_names if name not in names]
    if missing:
        raise EnumerationError(
            f"{label} is missing authenticated source edge(s): {missing}; observed {names}"
        )


def _validate_empty_cache_history_nodes(
    empty_nodes: tuple[GraphTensorIdentity, ...],
) -> None:
    """Allow only the observed zero-length layer-38 recurrent-cache history paths."""

    if not empty_nodes:
        return
    if len(empty_nodes) != 10:
        raise EnumerationError(
            "expected either no empty suffix tensors or exactly the two five-node "
            f"layer-38 cache-history paths; observed {len(empty_nodes)}"
        )
    for family in ("cache_r_l38", "cache_s_l38"):
        family_nodes = tuple(
            node
            for node in empty_nodes
            if family in node.name or any(family in name for name in _source_names(node))
        )
        if len(family_nodes) != 5:
            raise EnumerationError(
                f"empty {family} history path must contain exactly five nodes; "
                f"observed {len(family_nodes)}"
            )
        operations: dict[str, int] = {}
        for node in family_nodes:
            operations[node.operation] = operations.get(node.operation, 0) + 1
        if operations != {"VIEW": 2, "SCALE": 1, "GET_ROWS": 1, "CPY": 1}:
            raise EnumerationError(
                f"empty {family} history operations differ from the authenticated "
                f"path: {operations}"
            )
        if any(node.byte_count != 0 or 0 not in node.shape for node in family_nodes):
            raise EnumerationError(f"empty {family} history path is internally inconsistent")
    covered = {
        node.local_graph_ordinal
        for family in ("cache_r_l38", "cache_s_l38")
        for node in empty_nodes
        if family in node.name or any(family in name for name in _source_names(node))
    }
    if covered != {node.local_graph_ordinal for node in empty_nodes}:
        raise EnumerationError(
            "an empty suffix tensor is not part of an authenticated layer-38 cache-history path"
        )


def freeze_complete_k2_suffix(
    *,
    graph_path: Path,
    output_json: Path,
    output_tsv: Path,
    max_tensor_bytes: int,
    model_sha256: str = EXPECTED_MODEL_SHA256,
    llama_cpp_commit: str = EXPECTED_LLAMA_COMMIT,
) -> dict[str, Any]:
    """Freeze every fresh graph node from layer-38 entrance through logits."""

    if max_tensor_bytes < MINIMUM_SUFFIX_TENSOR_LIMIT:
        raise EnumerationError(
            f"max_tensor_bytes must be at least {MINIMUM_SUFFIX_TENSOR_LIMIT}"
        )
    model_sha256 = _require_hash(model_sha256, "model_sha256")
    if model_sha256 != EXPECTED_MODEL_SHA256:
        raise EnumerationError("suffix map model SHA differs from the authoritative GGUF")
    if llama_cpp_commit != EXPECTED_LLAMA_COMMIT:
        raise EnumerationError("suffix map llama.cpp commit differs from the pinned commit")
    graph = read_and_validate_graph_jsonl(graph_path)
    hidden_shape = (2048, 1, 1, 1)

    entrance = _unique_node(
        graph,
        "layer-38 entrance l_out-37",
        lambda node: node.name == "l_out-37"
        and node.operation == "ADD"
        and node.shape == hidden_shape,
    )
    layer38_norm = _unique_node(
        graph,
        "layer-38 entrance RMSNorm",
        lambda node: node.name == "norm-38"
        and node.operation == "RMS_NORM"
        and _source_names(node) == ("l_out-37",),
    )
    if layer38_norm.local_graph_ordinal != entrance.local_graph_ordinal + 1:
        raise EnumerationError(
            "layer-38 entrance is not immediately followed by its RMSNorm"
        )

    state_before = _unique_node(
        graph,
        "layer-38 GATED_DELTA_NET state-before",
        lambda node: node.name == "state_predelta-38"
        and node.operation == "RESHAPE"
        and node.shape == (128, 128, 32, 1),
    )
    gdn = _unique_node(
        graph,
        "layer-38 GATED_DELTA_NET operator",
        lambda node: node.operation == "GATED_DELTA_NET"
        and node.layer == 38,
    )
    _require_sources(
        gdn,
        (
            "q_conv_predelta-38",
            "k_conv_predelta-38",
            "v_conv_predelta-38",
            "gate-38 (reshaped)",
            "beta_sigmoid-38",
            "state_predelta-38",
        ),
        "layer-38 GATED_DELTA_NET",
    )
    state_after = _unique_node(
        graph,
        "layer-38 GATED_DELTA_NET state-after",
        lambda node: node.name == "new_state-38"
        and node.operation == "VIEW"
        and node.shape == state_before.shape,
    )
    _require_sources(state_after, (gdn.name,), "layer-38 state-after")
    state_copy = _unique_node(
        graph,
        "layer-38 recurrent-state cache update",
        lambda node: node.operation == "CPY"
        and "copy of new_state-38" in node.name,
    )
    _require_sources(
        state_copy,
        ("new_state-38", "cache_s_l38 (view)"),
        "layer-38 recurrent-state cache update",
    )
    if not (
        state_before.local_graph_ordinal
        < gdn.local_graph_ordinal
        < state_after.local_graph_ordinal
        < state_copy.local_graph_ordinal
    ):
        raise EnumerationError("layer-38 recurrent-state path is not ordered")

    routed38 = _unique_node(
        graph,
        "layer-38 routed aggregate",
        lambda node: node.name == "ffn_moe_out-38"
        and node.operation == "ADD"
        and node.shape == hidden_shape,
    )
    if not any(name == "ffn_moe_weighted-38 (view)" for name in _source_names(routed38)):
        raise EnumerationError("layer-38 routed aggregate lacks a weighted-expert source")
    layer38_output = _unique_node(
        graph,
        "layer-38 output",
        lambda node: node.name == "l_out-38"
        and node.operation == "ADD"
        and node.shape == hidden_shape,
    )
    _require_sources(
        layer38_output,
        ("ffn_out-38", "attn_residual-38"),
        "layer-38 output",
    )

    layer39_norm = _unique_node(
        graph,
        "layer-39 entrance RMSNorm",
        lambda node: node.name == "norm-39"
        and node.operation == "RMS_NORM"
        and _source_names(node) == ("l_out-38",),
    )
    q_projection = _unique_node(
        graph,
        "layer-39 Q projection",
        lambda node: node.name == "Qcur_full-39"
        and node.operation == "MUL_MAT"
        and "attn_norm-39" in _source_names(node),
    )
    q_rope = _unique_node(
        graph,
        "layer-39 rotary Q",
        lambda node: node.name == "Qcur-39"
        and node.operation == "ROPE",
    )
    k_projection = _unique_node(
        graph,
        "layer-39 K projection",
        lambda node: node.name == "Kcur-39"
        and node.operation == "MUL_MAT"
        and "attn_norm-39" in _source_names(node),
    )
    v_projection = _unique_node(
        graph,
        "layer-39 V projection",
        lambda node: node.name == "Vcur-39"
        and node.operation == "MUL_MAT"
        and "attn_norm-39" in _source_names(node),
    )
    k_rope = _unique_node(
        graph,
        "layer-39 rotary K",
        lambda node: node.name == "Kcur-39"
        and node.operation == "ROPE",
    )
    q_rope_position = _exact_source(
        q_rope,
        "layer-39 rotary Q",
        name="leaf_70",
        operation="NONE",
        dtype="i32",
        shape=(4, 1, 1, 1),
        byte_strides=(4, 16, 16, 16),
        source_index=1,
    )
    k_rope_position = _exact_source(
        k_rope,
        "layer-39 rotary K",
        name="leaf_70",
        operation="NONE",
        dtype="i32",
        shape=(4, 1, 1, 1),
        byte_strides=(4, 16, 16, 16),
        source_index=1,
    )
    if q_rope_position != k_rope_position:
        raise EnumerationError("layer-39 Q/K ROPE inputs do not share one exact source identity")
    cache_k_update = _unique_node(
        graph,
        "layer-39 K-cache update",
        lambda node: node.operation == "SET_ROWS"
        and any(source.name == "cache_k_l39" for source in node.sources),
    )
    cache_v_update = _unique_node(
        graph,
        "layer-39 V-cache update",
        lambda node: node.operation == "SET_ROWS"
        and any(source.name.startswith("cache_v_l39") for source in node.sources),
    )
    k_cache_write_indices = _exact_source(
        cache_k_update,
        "layer-39 K-cache update",
        name="leaf_74",
        operation="NONE",
        dtype="i64",
        shape=(1, 1, 1, 1),
        byte_strides=(8, 8, 8, 8),
        source_index=1,
    )
    v_cache_write_indices = _exact_source(
        cache_v_update,
        "layer-39 V-cache update",
        name="leaf_76",
        operation="NONE",
        dtype="i64",
        shape=(512, 1, 1, 1),
        byte_strides=(8, 4096, 4096, 4096),
        source_index=1,
    )
    _require_sources(cache_k_update, ("Kcur-39 (view)",), "layer-39 K-cache update")
    if not any(name.startswith("Vcur-39") for name in _source_names(cache_v_update)):
        raise EnumerationError("layer-39 V-cache update lacks a Vcur source")
    kq = _unique_node(
        graph,
        "layer-39 attention score",
        lambda node: node.name == "kq-39" and node.operation == "MUL_MAT",
    )
    softmax = _unique_node(
        graph,
        "layer-39 attention softmax",
        lambda node: node.name == "kq_soft_max-39"
        and node.operation == "SOFT_MAX",
    )
    attention_kq_mask = _exact_source(
        softmax,
        "layer-39 attention softmax",
        name="attn_inp_kq_mask",
        operation="NONE",
        dtype="f32",
        shape=(256, 1, 1, 1),
        byte_strides=(4, 1024, 1024, 1024),
        source_index=1,
    )
    _require_sources(softmax, ("kq-39",), "layer-39 attention softmax")
    kqv = _unique_node(
        graph,
        "layer-39 attention value contraction",
        lambda node: node.name == "kqv-39" and node.operation == "MUL_MAT",
    )
    _require_sources(kqv, ("kq_soft_max-39",), "layer-39 value contraction")
    attention_output = _unique_node(
        graph,
        "layer-39 attention output",
        lambda node: node.name == "attn_output-39"
        and node.operation == "MUL_MAT"
        and node.shape == hidden_shape,
    )
    attention_residual = _unique_node(
        graph,
        "layer-39 attention residual",
        lambda node: node.name == "attn_residual-39"
        and node.operation == "ADD"
        and node.shape == hidden_shape,
    )
    _require_sources(
        attention_residual,
        ("attn_output-39", "l_out-38"),
        "layer-39 attention residual",
    )
    attention_path = (
        layer39_norm,
        q_projection,
        q_rope,
        v_projection,
        k_projection,
        k_rope,
        cache_k_update,
        cache_v_update,
        kq,
        softmax,
        kqv,
        attention_output,
        attention_residual,
    )
    if any(
        left.local_graph_ordinal >= right.local_graph_ordinal
        for left, right in zip(attention_path, attention_path[1:])
    ):
        raise EnumerationError("layer-39 attention/KV path is not ordered")

    routed39 = _unique_node(
        graph,
        "layer-39 routed aggregate",
        lambda node: node.name == "ffn_moe_out-39"
        and node.operation == "ADD"
        and node.shape == hidden_shape,
    )
    if not any(name == "ffn_moe_weighted-39 (view)" for name in _source_names(routed39)):
        raise EnumerationError("layer-39 routed aggregate lacks a weighted-expert source")
    final_hidden = _unique_node(
        graph,
        "final hidden state",
        lambda node: node.name == "l_out-39"
        and node.operation == "ADD"
        and node.shape == hidden_shape,
    )
    _require_sources(
        final_hidden,
        ("ffn_out-39", "attn_residual-39"),
        "final hidden state",
    )
    final_norm = _unique_node(
        graph,
        "final RMSNorm",
        lambda node: node.name == "norm"
        and node.operation == "RMS_NORM"
        and _source_names(node) == ("l_out-39",),
    )
    final_scaled = _unique_node(
        graph,
        "final norm scale",
        lambda node: node.name == "h_nextn"
        and node.operation == "MUL"
        and "norm" in _source_names(node),
    )
    final_row = _unique_node(
        graph,
        "final normalized hidden row",
        lambda node: node.name == "result_norm"
        and node.operation == "GET_ROWS"
        and "h_nextn" in _source_names(node),
    )
    final_logits = _unique_node(
        graph,
        "final logits",
        lambda node: node.name == "result_output"
        and node.operation == "MUL_MAT"
        and node.shape == (248320, 1, 1, 1)
        and "result_norm" in _source_names(node),
    )
    if final_logits.local_graph_ordinal != graph.graph_node_count - 1:
        raise EnumerationError("final logits is not the final enumerated graph node")
    final_path = (routed39, final_hidden, final_norm, final_scaled, final_row, final_logits)
    if any(
        left.local_graph_ordinal >= right.local_graph_ordinal
        for left, right in zip(final_path, final_path[1:])
    ):
        raise EnumerationError("layer-39 routed/final-head path is not ordered")

    suffix_span = graph.records[
        entrance.local_graph_ordinal : final_logits.local_graph_ordinal + 1
    ]
    if not suffix_span or suffix_span[0] != entrance or suffix_span[-1] != final_logits:
        raise EnumerationError("failed to construct the complete contiguous K=2 suffix")
    empty_nodes = tuple(
        node
        for node in suffix_span
        if node.byte_count == 0 or any(dimension == 0 for dimension in node.shape)
    )
    _validate_empty_cache_history_nodes(empty_nodes)
    empty_ordinals = {node.local_graph_ordinal for node in empty_nodes}
    selected = tuple(
        node for node in suffix_span if node.local_graph_ordinal not in empty_ordinals
    )
    if not selected:
        raise EnumerationError("complete K=2 suffix contains no capturable payload tensors")
    maximum = max(node.byte_count for node in selected)
    if maximum > max_tensor_bytes:
        largest = [node for node in selected if node.byte_count == maximum][0]
        raise EnumerationError(
            f"selected tensor exceeds max_tensor_bytes: ordinal={largest.local_graph_ordinal} "
            f"name={largest.name!r} bytes={maximum} limit={max_tensor_bytes}"
        )
    identity_hashes = [node.graph_identity_sha256 for node in suffix_span]
    if len(set(identity_hashes)) != len(identity_hashes):
        raise EnumerationError("selected suffix contains duplicate full identity hashes")

    role_by_ordinal = {
        state_before.local_graph_ordinal: "layer38_recurrent_state_before",
        state_after.local_graph_ordinal: "layer38_recurrent_state_after",
        routed38.local_graph_ordinal: "layer38_routed_aggregate",
        routed39.local_graph_ordinal: "layer39_routed_aggregate",
        final_hidden.local_graph_ordinal: "final_hidden_state",
        final_logits.local_graph_ordinal: "final_logits",
    }
    if set(role_by_ordinal.values()) != set(EQUIVALENCE_ROLES):
        raise EnumerationError("the six instrumentation-equivalence roles are incomplete")
    selection = {
        "schema": "rankbounds-k2-capture-selection-v1",
        "graph_sha256": graph.graph_sha256,
        "entries": [
            {
                "local_graph_ordinal": node.local_graph_ordinal,
                "graph_identity_sha256": node.graph_identity_sha256,
                "semantic_role": role_by_ordinal.get(node.local_graph_ordinal, "raw"),
            }
            for node in selected
        ],
    }
    capture_map = freeze_ordinal_capture_map(
        graph,
        selection,
        model_sha256=model_sha256,
        llama_cpp_commit=llama_cpp_commit,
    )
    capture_map["suffix_contract"] = {
        "schema": "rankbounds-k2-complete-suffix-selection-v1",
        "entrance_ordinal": entrance.local_graph_ordinal,
        "final_logits_ordinal": final_logits.local_graph_ordinal,
        "ordinal_span_node_count": len(suffix_span),
        "captured_payload_node_count": len(selected),
        "excluded_empty_node_count": len(empty_nodes),
        "ordinal_span_contiguous": True,
        "payload_selection_contiguous": not empty_nodes,
        "excluded_empty_nodes": [
            {
                "local_graph_ordinal": node.local_graph_ordinal,
                "name": node.name,
                "operation": node.operation,
                "shape": list(node.shape),
                "byte_count": node.byte_count,
                "reason": "zero_extent_cache_history_has_no_activation_payload",
            }
            for node in empty_nodes
        ],
        "max_tensor_bytes_allowed": max_tensor_bytes,
        "max_tensor_bytes_observed": maximum,
        "required_equivalence_roles": list(EQUIVALENCE_ROLES),
        "gated_delta_net": {
            "state_before_ordinal": state_before.local_graph_ordinal,
            "operator_ordinal": gdn.local_graph_ordinal,
            "state_after_ordinal": state_after.local_graph_ordinal,
            "state_copy_ordinal": state_copy.local_graph_ordinal,
        },
        "routed_aggregate_ordinals": {
            "layer38": routed38.local_graph_ordinal,
            "layer39": routed39.local_graph_ordinal,
        },
        "layer39_attention_kv_ordinals": {
            "q_projection": q_projection.local_graph_ordinal,
            "q_rope": q_rope.local_graph_ordinal,
            "k_projection": k_projection.local_graph_ordinal,
            "v_projection": v_projection.local_graph_ordinal,
            "k_rope": k_rope.local_graph_ordinal,
            "cache_k_update": cache_k_update.local_graph_ordinal,
            "cache_v_update": cache_v_update.local_graph_ordinal,
            "attention_scores": kq.local_graph_ordinal,
            "softmax": softmax.local_graph_ordinal,
            "value_contraction": kqv.local_graph_ordinal,
            "attention_output": attention_output.local_graph_ordinal,
        },
        "callback_invisible_replay_inputs": {
            "schema": REPLAY_INPUT_REQUIREMENTS_SCHEMA,
            "map_metadata_schema": REPLAY_INPUT_CAPTURE_MAP_SCHEMA,
            "required_semantic_roles": list(CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES),
            "records_per_token": REPLAY_INPUT_RECORDS_PER_TOKEN,
            "payload_bytes_per_token": REPLAY_INPUT_PAYLOAD_BYTES_PER_TOKEN,
            "capture_status": "blocked_missing_backend_payloads",
            "replay_readiness": "blocked",
            "metadata_position_or_shape_inference_allowed": False,
            "requirements": [
                {
                    "semantic_role": "rope_position_input",
                    "record_kind": "tensor_graph_input",
                    "consumer_ordinal": q_rope.local_graph_ordinal,
                    "consumer_identity_sha256": q_rope.graph_identity_sha256,
                    "verifier_consumer_ordinal": k_rope.local_graph_ordinal,
                    "verifier_consumer_identity_sha256": (
                        k_rope.graph_identity_sha256
                    ),
                    "source_index": 1,
                    "source_tensor": _source_mapping(q_rope_position),
                    "source_identity_sha256": source_identity_sha256(
                        (q_rope_position,)
                    ),
                    "expected_per_token": 1,
                    "encoding": "raw_tensor_bytes",
                    "payload_required": True,
                    "capture_status": "blocked",
                },
                {
                    "semantic_role": "k_cache_write_indices",
                    "record_kind": "tensor_graph_input",
                    "consumer_ordinal": cache_k_update.local_graph_ordinal,
                    "consumer_identity_sha256": (
                        cache_k_update.graph_identity_sha256
                    ),
                    "source_index": 1,
                    "source_tensor": _source_mapping(k_cache_write_indices),
                    "source_identity_sha256": source_identity_sha256(
                        (k_cache_write_indices,)
                    ),
                    "expected_per_token": 1,
                    "encoding": "raw_tensor_bytes",
                    "payload_required": True,
                    "capture_status": "blocked",
                },
                {
                    "semantic_role": "v_cache_write_indices",
                    "record_kind": "tensor_graph_input",
                    "consumer_ordinal": cache_v_update.local_graph_ordinal,
                    "consumer_identity_sha256": (
                        cache_v_update.graph_identity_sha256
                    ),
                    "source_index": 1,
                    "source_tensor": _source_mapping(v_cache_write_indices),
                    "source_identity_sha256": source_identity_sha256(
                        (v_cache_write_indices,)
                    ),
                    "expected_per_token": 1,
                    "encoding": "raw_tensor_bytes",
                    "payload_required": True,
                    "capture_status": "blocked",
                },
                {
                    "semantic_role": "attention_kq_mask",
                    "record_kind": "tensor_graph_input",
                    "consumer_ordinal": softmax.local_graph_ordinal,
                    "consumer_identity_sha256": softmax.graph_identity_sha256,
                    "source_index": 1,
                    "source_tensor": _source_mapping(attention_kq_mask),
                    "source_identity_sha256": source_identity_sha256(
                        (attention_kq_mask,)
                    ),
                    "expected_per_token": 1,
                    "encoding": "raw_tensor_bytes",
                    "payload_required": True,
                    "capture_status": "blocked",
                },
                {
                    "semantic_role": "context_length",
                    "record_kind": "context_scalar",
                    "source_index": None,
                    "source_tensor": None,
                    "consumer_ordinals": [
                        cache_k_update.local_graph_ordinal,
                        cache_v_update.local_graph_ordinal,
                        softmax.local_graph_ordinal,
                    ],
                    "consumer_identities_sha256": [
                        {
                            "local_graph_ordinal": cache_k_update.local_graph_ordinal,
                            "graph_identity_sha256": (
                                cache_k_update.graph_identity_sha256
                            ),
                        },
                        {
                            "local_graph_ordinal": cache_v_update.local_graph_ordinal,
                            "graph_identity_sha256": (
                                cache_v_update.graph_identity_sha256
                            ),
                        },
                        {
                            "local_graph_ordinal": softmax.local_graph_ordinal,
                            "graph_identity_sha256": softmax.graph_identity_sha256,
                        },
                    ],
                    "capture_anchor_ordinal": softmax.local_graph_ordinal,
                    "capture_anchor_identity_sha256": (
                        softmax.graph_identity_sha256
                    ),
                    "dtype": "i64",
                    "shape": [1, 1, 1, 1],
                    "byte_strides": [8, 8, 8, 8],
                    "byte_count": 8,
                    "encoding": REPLAY_INPUT_CONTEXT_ENCODING,
                    "definition": REPLAY_INPUT_CONTEXT_DEFINITION,
                    "attention_kv_extent": REPLAY_INPUT_ATTENTION_KV_EXTENT,
                    "attention_kv_extent_definition": (
                        REPLAY_INPUT_ATTENTION_KV_EXTENT_DEFINITION
                    ),
                    "expected_per_token": 1,
                    "payload_required": True,
                    "capture_status": "blocked",
                },
            ],
            "rope_context_cross_check": REPLAY_INPUT_ROPE_CONTEXT_CROSS_CHECK,
            "blocking_reason": (
                "cb_eval enumerates operation outputs, not these leaf/decode-context "
                "inputs; current absolute_position/context_length metadata must not "
                "be substituted for their exact payloads"
            ),
        },
        "scientific_capture_launched": False,
    }
    validate_ordinal_capture_map(graph, capture_map)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_json, capture_map)
    output_tsv.write_text(ordinal_capture_map_tsv(capture_map), encoding="utf-8")
    return {
        "status": "pass",
        "graph_sha256": graph.graph_sha256,
        "graph_node_count": graph.graph_node_count,
        "suffix_entrance_ordinal": entrance.local_graph_ordinal,
        "suffix_final_ordinal": final_logits.local_graph_ordinal,
        "ordinal_span_node_count": len(suffix_span),
        "captured_payload_node_count": len(selected),
        "excluded_empty_node_count": len(empty_nodes),
        "excluded_empty_ordinals": [
            node.local_graph_ordinal for node in empty_nodes
        ],
        "payload_selection_contiguous": not empty_nodes,
        "max_tensor_bytes_observed": maximum,
        "max_tensor_bytes_allowed": max_tensor_bytes,
        "equivalence_roles": list(EQUIVALENCE_ROLES),
        "callback_invisible_replay_input_roles": list(
            CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES
        ),
        "replay_readiness": "blocked_missing_backend_payloads",
        "name_only_selection": False,
        "scientific_capture_launched": False,
        "json_path": str(output_json.resolve()),
        "backend_tsv_path": str(output_tsv.resolve()),
    }


def validate_map(
    *, graph_path: Path, capture_map_path: Path, backend_tsv_path: Path | None
) -> dict[str, Any]:
    graph = read_and_validate_graph_jsonl(graph_path)
    capture_map = _load_json(capture_map_path)
    validate_ordinal_capture_map(graph, capture_map)
    expected_tsv = ordinal_capture_map_tsv(capture_map)
    if backend_tsv_path is not None:
        observed = backend_tsv_path.resolve(strict=True).read_text(encoding="utf-8")
        if observed != expected_tsv:
            raise EnumerationError("backend TSV is not the canonical serialization of the JSON map")
    return {
        "status": "pass",
        "graph_sha256": graph.graph_sha256,
        "graph_node_count": graph.graph_node_count,
        "selected_entries": len(capture_map["entries"]),
        "name_only_selection": False,
        "scientific_capture_launched": False,
    }


def audit_capture(*, tensors_jsonl: Path, capture_map_path: Path) -> dict[str, Any]:
    capture_map = _load_json(capture_map_path)
    result = audit_captured_metadata_against_map(tensors_jsonl, capture_map)
    result["capture_map_path"] = str(capture_map_path.resolve())
    result["tensors_jsonl"] = str(tensors_jsonl.resolve())
    result["scientific_use_authorized"] = False
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory = subparsers.add_parser("inventory")
    inventory.add_argument("--graph", type=Path, required=True)
    inventory.add_argument("--output-dir", type=Path, required=True)
    freeze = subparsers.add_parser("freeze-map")
    freeze.add_argument("--graph", type=Path, required=True)
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--output-json", type=Path, required=True)
    freeze.add_argument("--output-tsv", type=Path, required=True)
    freeze.add_argument("--model-sha256", default=EXPECTED_MODEL_SHA256)
    freeze.add_argument("--llama-cpp-commit", default=EXPECTED_LLAMA_COMMIT)
    freeze_suffix = subparsers.add_parser("freeze-k2-suffix")
    freeze_suffix.add_argument("--graph", type=Path, required=True)
    freeze_suffix.add_argument("--output-json", type=Path, required=True)
    freeze_suffix.add_argument("--output-tsv", type=Path, required=True)
    freeze_suffix.add_argument(
        "--max-tensor-bytes", type=int, default=8 * 1024 * 1024
    )
    freeze_suffix.add_argument("--model-sha256", default=EXPECTED_MODEL_SHA256)
    freeze_suffix.add_argument("--llama-cpp-commit", default=EXPECTED_LLAMA_COMMIT)
    validate = subparsers.add_parser("validate-map")
    validate.add_argument("--graph", type=Path, required=True)
    validate.add_argument("--capture-map", type=Path, required=True)
    validate.add_argument("--backend-tsv", type=Path)
    capture = subparsers.add_parser("audit-capture")
    capture.add_argument("--tensors-jsonl", type=Path, required=True)
    capture.add_argument("--capture-map", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "inventory":
            result = write_inventory(args.graph, args.output_dir)
        elif args.command == "freeze-map":
            result = freeze_map(
                graph_path=args.graph,
                selection_path=args.selection,
                output_json=args.output_json,
                output_tsv=args.output_tsv,
                model_sha256=args.model_sha256,
                llama_cpp_commit=args.llama_cpp_commit,
            )
        elif args.command == "freeze-k2-suffix":
            result = freeze_complete_k2_suffix(
                graph_path=args.graph,
                output_json=args.output_json,
                output_tsv=args.output_tsv,
                max_tensor_bytes=args.max_tensor_bytes,
                model_sha256=args.model_sha256,
                llama_cpp_commit=args.llama_cpp_commit,
            )
        elif args.command == "validate-map":
            result = validate_map(
                graph_path=args.graph,
                capture_map_path=args.capture_map,
                backend_tsv_path=args.backend_tsv,
            )
        else:
            result = audit_capture(
                tensors_jsonl=args.tensors_jsonl,
                capture_map_path=args.capture_map,
            )
    except (EnumerationError, TraceSchemaError, OSError, ValueError, KeyError) as exc:
        print(f"graph enumeration audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Approve exact qwen35moe graph tensors for rank-trace capture.

This is deliberately architecture- and commit-specific.  It turns a genuine
enumeration into capture maps only after every required tensor has the expected
operation, dtype, shape, layer association, and immediate data dependencies.
No name guessing is permitted during capture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .raw_capture import PINNED_LLAMA_COMMIT
from .trace_v2 import AUTHORITATIVE_MODEL_SHA256, QWEN_GEOMETRY, sha256_file


_ROLE_CONTRACTS: Mapping[str, tuple[str, str, tuple[int, ...], tuple[str, ...]]] = {
    "x_gu": (
        "attn_post_norm-{layer}",
        "MUL",
        (2048, 1, 1, 1),
        ("norm-{layer}", "blk.{layer}.post_attention_norm.weight"),
    ),
    "selected_experts": (
        "ffn_moe_topk-{layer}",
        "VIEW",
        (8, 1, 1, 1),
        ("ffn_moe_argsort-{layer}",),
    ),
    "routing_weights": (
        "ffn_moe_weights_norm-{layer}",
        "DIV",
        (8, 1, 1, 1),
        ("ffn_moe_weights-{layer} (reshaped)", "ffn_moe_weights_sum_clamped-{layer}"),
    ),
    "x_down": (
        "ffn_moe_swiglu-{layer}",
        "GLU",
        (512, 8, 1, 1),
        ("ffn_moe_gate-{layer}", "ffn_moe_up-{layer}"),
    ),
    "gate_reference": (
        "ffn_moe_gate-{layer}",
        "MUL_MAT_ID",
        (512, 8, 1, 1),
        ("blk.{layer}.ffn_gate_exps.weight", "attn_post_norm-{layer} (reshaped)", "ffn_moe_topk-{layer}"),
    ),
    "up_reference": (
        "ffn_moe_up-{layer}",
        "MUL_MAT_ID",
        (512, 8, 1, 1),
        ("blk.{layer}.ffn_up_exps.weight", "attn_post_norm-{layer} (reshaped)", "ffn_moe_topk-{layer}"),
    ),
    "swiglu_reference": (
        "ffn_moe_swiglu-{layer}",
        "GLU",
        (512, 8, 1, 1),
        ("ffn_moe_gate-{layer}", "ffn_moe_up-{layer}"),
    ),
    "down_reference": (
        "ffn_moe_down-{layer}",
        "MUL_MAT_ID",
        (2048, 8, 1, 1),
        ("blk.{layer}.ffn_down_exps.weight", "ffn_moe_swiglu-{layer}", "ffn_moe_topk-{layer}"),
    ),
    "aggregate_reference": (
        "ffn_moe_out-{layer}",
        "ADD",
        (2048, 1, 1, 1),
        (),
    ),
}

_COMPACT_ROLES = ("x_gu", "selected_experts", "routing_weights", "x_down")
_CALIBRATION_ROLES = (
    *_COMPACT_ROLES,
    "gate_reference",
    "up_reference",
    "down_reference",
    "aggregate_reference",
)


def _source_names(record: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(source.get("name", "")) for source in record["source_tensors"])


def _require_raw_file(manifest: Mapping[str, Any], directory: Path, name: str) -> None:
    declared = {
        str(entry["path"]): entry for entry in manifest.get("raw_files", ())
    }
    if name not in declared:
        raise ValueError(f"enumeration manifest does not declare {name}")
    path = directory / name
    entry = declared[name]
    if path.stat().st_size != int(entry["bytes"]):
        raise ValueError(f"enumeration byte count differs for {name}")
    if sha256_file(path) != str(entry["sha256"]).lower():
        raise ValueError(f"enumeration checksum differs for {name}")


def approve_graph(
    enumeration_directory: str | Path,
    *,
    layers: int = int(QWEN_GEOMETRY["layers"]),
) -> dict[str, Any]:
    directory = Path(enumeration_directory).resolve()
    manifest_path = directory / "manifest.json"
    graph_path = directory / "graph.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_manifest = {
        "format": "llama-ranktrace-raw-v1",
        "mode": "enumerate",
        "run_status": "complete",
        "llama_cpp_commit": PINNED_LLAMA_COMMIT,
        "observed_model_sha256": AUTHORITATIVE_MODEL_SHA256,
        "model_sha256_verified_by_tool": True,
        "strict_ask_filter": True,
        "enumeration_forces_tensor_copy": False,
    }
    for key, expected in required_manifest.items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"enumeration manifest {key!r} is {manifest.get(key)!r}, "
                f"expected {expected!r}"
            )
    if int(manifest.get("queue", {}).get("dropped_record_count", -1)) != 0:
        raise ValueError("enumeration dropped callback records")
    _require_raw_file(manifest, directory, "graph.jsonl")

    records: dict[str, Mapping[str, Any]] = {}
    duplicate_names: set[str] = set()
    with graph_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            name = str(record["name"])
            if name in records:
                duplicate_names.add(name)
            else:
                records[name] = record

    approved: dict[str, list[dict[str, Any]]] = {
        role: [] for role in _ROLE_CONTRACTS
    }
    for layer in range(layers):
        for role, (pattern, operation, shape, source_patterns) in _ROLE_CONTRACTS.items():
            name = pattern.format(layer=layer)
            if name in duplicate_names:
                raise ValueError(f"required graph tensor name is duplicated: {name}")
            try:
                record = records[name]
            except KeyError as exc:
                raise ValueError(f"required graph tensor is missing: {name}") from exc
            expected_sources = tuple(
                pattern.format(layer=layer) for pattern in source_patterns
            )
            actual_sources = _source_names(record)
            failures: list[str] = []
            if str(record.get("operation")) != operation:
                failures.append(f"operation={record.get('operation')!r}")
            if str(record.get("dtype")) != "f32" and role != "selected_experts":
                failures.append(f"dtype={record.get('dtype')!r}")
            if role == "selected_experts" and str(record.get("dtype")) != "i32":
                failures.append(f"dtype={record.get('dtype')!r}")
            if tuple(map(int, record.get("shape", ()))) != shape:
                failures.append(f"shape={record.get('shape')!r}")
            if int(record.get("layer", -1)) != layer:
                failures.append(f"layer={record.get('layer')!r}")
            if record.get("contiguous") is not True:
                failures.append("not contiguous")
            if expected_sources and actual_sources != expected_sources:
                failures.append(f"sources={actual_sources!r}")
            if role == "x_down" and record.get("operation_description") != "SWIGLU":
                failures.append(
                    f"operation_description={record.get('operation_description')!r}"
                )
            if failures:
                raise ValueError(f"{name} violates semantic contract: {failures}")
            approved[role].append(
                {
                    "name": name,
                    "role": role,
                    "layer": layer,
                    "dtype": str(record["dtype"]),
                    "shape": list(map(int, record["shape"])),
                    "operation": str(record["operation"]),
                    "byte_strides": list(map(int, record["byte_strides"])),
                    "source_tensors": list(actual_sources),
                }
            )

    # The post-normalized weights are the exact operands of the routed weighted
    # outputs.  A scaled-weight node would mean this is not the final routing
    # value and must block approval.
    scaled = [
        name for name in records if name.startswith("ffn_moe_weights_scaled-")
    ]
    if scaled:
        raise ValueError(
            "post-normalization routing weights are followed by scaling: "
            + ", ".join(sorted(scaled))
        )
    return {
        "schema": "rankbounds-qwen-capture-map-approval-v1",
        "status": "pass",
        "enumeration_directory": str(directory),
        "enumeration_manifest_sha256": sha256_file(manifest_path),
        "graph_sha256": sha256_file(graph_path),
        "records_enumerated": int(manifest["records_written"]),
        "layers": layers,
        "llama_cpp_commit": PINNED_LLAMA_COMMIT,
        "model_sha256": AUTHORITATIVE_MODEL_SHA256,
        "approved": approved,
    }


def capture_map(approval: Mapping[str, Any], roles: Iterable[str], mode: str) -> dict[str, Any]:
    ordered_roles = tuple(roles)
    captures = [
        {"name": entry["name"], "role": role}
        for layer in range(int(approval["layers"]))
        for role in ordered_roles
        for entry in approval["approved"][role]
        if int(entry["layer"]) == layer
    ]
    return {
        "schema": "rankbounds-capture-map-v1",
        "capture_mode": mode,
        "approval_status": approval["status"],
        "model_sha256": approval["model_sha256"],
        "llama_cpp_commit": approval["llama_cpp_commit"],
        "enumeration_manifest_sha256": approval["enumeration_manifest_sha256"],
        "graph_sha256": approval["graph_sha256"],
        "captures": captures,
        "semantics": {
            "routing_weight_normalization_scaling_point": (
                "top-8 values selected from 256-way F32 softmax, divided by their "
                "F32 sum after a 2^-14 lower clamp; no subsequent scale node"
            ),
            "gate_up_fusion_semantics": (
                "separate F32 MUL_MAT_ID gate and up outputs from the same "
                "attn_post_norm input and exact ffn_moe_topk expert order"
            ),
            "swiglu_materialization_semantics": (
                "F32 ggml_swiglu_split(gate, up) output materialized as "
                "ffn_moe_swiglu and used directly as each selected down input; "
                "the v2 swiglu_reference array is a byte-identical alias of the "
                "single captured x_down payload"
            ),
            "down_reduction_semantics": (
                "F32 per-expert ffn_moe_down outputs are multiplied by the "
                "post-normalized routing weights, then summed over all eight "
                "selected experts into ffn_moe_out"
            ),
        },
    }


def write_capture_maps(enumeration_directory: str | Path, output: str | Path) -> tuple[Path, Path, Path]:
    output_directory = Path(output).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    approval = approve_graph(enumeration_directory)
    approval_path = output_directory / "graph_semantic_approval.json"
    compact_path = output_directory / "capture_map_compact.json"
    calibration_path = output_directory / "capture_map_calibration_full.json"
    documents = (
        (approval_path, approval),
        (compact_path, capture_map(approval, _COMPACT_ROLES, "compact")),
        (
            calibration_path,
            capture_map(approval, _CALIBRATION_ROLES, "calibration_full"),
        ),
    )
    for path, document in documents:
        path.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return approval_path, compact_path, calibration_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enumeration", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args(argv)
    paths = write_capture_maps(arguments.enumeration, arguments.output)
    print(json.dumps({"status": "pass", "outputs": list(map(str, paths))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

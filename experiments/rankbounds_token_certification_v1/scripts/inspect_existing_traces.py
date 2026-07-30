#!/usr/bin/env python3
"""Read-only inventory of prior genuine trace manifests and declared payloads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable


EXPECTED_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)

REQUIRED_FIELDS = [
    "sequence_id",
    "prompt_domain",
    "token_position",
    "context_length",
    "exact_input_token_id",
    "exact_target_token_id",
    "target_tie_breaking_convention",
    "final_residual_state",
    "final_normalised_state",
    "full_logits",
    "router_logits",
    "selected_experts",
    "routing_weights",
    "x_gu",
    "gate_output",
    "up_output",
    "x_down",
    "down_outputs",
    "routed_aggregate",
]

NAME_TO_FIELD = {
    "l_out-39": "final_residual_state",
    "h_nextn": "final_normalised_state",
    "result_norm": "final_normalised_state",
    "result_output": "full_logits",
    "ffn_moe_logits-39": "router_logits",
    "ffn_moe_topk-39": "selected_experts",
    "ffn_moe_weights_norm-39": "routing_weights",
    "attn_post_norm-39": "x_gu",
    "ffn_moe_gate-39": "gate_output",
    "ffn_moe_up-39": "up_output",
    "ffn_moe_swiglu-39": "x_down",
    "ffn_moe_down-39": "down_outputs",
    "ffn_moe_out-39": "routed_aggregate",
}

ROLE_TO_FIELD = {
    "selected_experts": "selected_experts",
    "routing_weights": "routing_weights",
    "x_gu": "x_gu",
    "x_down": "x_down",
    "gate_reference": "gate_output",
    "up_reference": "up_output",
    "down_reference": "down_outputs",
    "aggregate_reference": "routed_aggregate",
    "final_logits": "full_logits",
}


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )


def safe_child(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError(f"declared payload path is not relative: {relative!r}")
    path = (root / relative).resolve(strict=True)
    resolved_root = root.resolve(strict=True)
    if resolved_root not in path.parents:
        raise ValueError(f"declared payload escapes manifest directory: {relative}")
    if path.is_symlink():
        raise ValueError(f"declared payload is a symlink: {path}")
    return path


def discover_manifests(root: Path) -> list[Path]:
    root = root.resolve(strict=True)
    manifests: list[Path] = []
    for current, directories, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        directories[:] = [
            name for name in directories if not (current_path / name).is_symlink()
        ]
        if "manifest.json" in files:
            path = current_path / "manifest.json"
            if not path.is_symlink():
                manifests.append(path)
    return sorted(manifests, key=lambda path: str(path).lower())


def sequence_from_shard(path: str) -> str:
    name = Path(path).name
    match = re.match(r"(.+)_\d{3}\.npz$", name)
    return match.group(1) if match else Path(name).stem


def arrays_from_manifest(manifest: dict[str, Any]) -> set[str]:
    arrays: set[str] = set()
    for shard in manifest.get("shards", []):
        arrays.update(str(name) for name in shard.get("arrays", {}))
    return arrays


def fields_from_manifest(manifest: dict[str, Any]) -> set[str]:
    fields: set[str] = set()
    arrays = arrays_from_manifest(manifest)
    for field in REQUIRED_FIELDS:
        if field in arrays:
            fields.add(field)
    # Current v2 identity arrays use these exact names.
    fields.update(
        name
        for name in (
            "sequence_id",
            "prompt_domain",
            "token_position",
            "context_length",
            "selected_experts",
            "routing_weights",
            "x_gu",
            "x_down",
        )
        if name in arrays
    )
    if "token_id" in arrays or "exact_input_token" in arrays:
        fields.add("exact_input_token_id")

    if manifest.get("sequence_id"):
        fields.add("sequence_id")
    if manifest.get("prompt_domain"):
        fields.add("prompt_domain")
    if manifest.get("committed_token_ids") is not None:
        fields.update(("token_position", "context_length", "exact_input_token_id"))
    if manifest.get("final_logits_written") is True:
        fields.add("full_logits")

    for capture in manifest.get("capture_specs", []):
        name = str(capture.get("tensor_name", capture.get("name", "")))
        role = str(capture.get("semantic_role", capture.get("role", "")))
        if name in NAME_TO_FIELD:
            fields.add(NAME_TO_FIELD[name])
        if role in ROLE_TO_FIELD:
            fields.add(ROLE_TO_FIELD[role])
        # Older full calibration traces span every layer, not only layer 39.
        if name.startswith("ffn_moe_gate-"):
            fields.add("gate_output")
        elif name.startswith("ffn_moe_up-"):
            fields.add("up_output")
        elif name.startswith("ffn_moe_down-"):
            fields.add("down_outputs")
        elif name.startswith("ffn_moe_out-"):
            fields.add("routed_aggregate")
    return fields


def declared_files(
    manifest_dir: Path, manifest: dict[str, Any]
) -> list[tuple[Path, int | None, str]]:
    result: list[tuple[Path, int | None, str]] = []
    for entry in manifest.get("raw_files", []):
        result.append(
            (
                safe_child(manifest_dir, str(entry["path"])),
                int(entry["bytes"]) if "bytes" in entry else None,
                str(entry["sha256"]).lower(),
            )
        )
    for entry in manifest.get("shards", []):
        result.append(
            (
                safe_child(manifest_dir, str(entry["path"])),
                None,
                str(entry["sha256"]).lower(),
            )
        )
    return result


def inspect_manifest(path: Path, verify_payload_hashes: bool) -> dict[str, Any]:
    errors: list[str] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "manifest_path": str(path),
            "manifest_sha256": sha256_file(path),
            "status": "invalid",
            "errors": str(exc),
        }

    trace_format = str(manifest.get("format", manifest.get("schema", "unknown")))
    model_sha = str(
        manifest.get(
            "model_sha256",
            manifest.get("observed_model_sha256", ""),
        )
    ).lower()
    if model_sha != EXPECTED_MODEL_SHA256:
        errors.append("model_sha256_mismatch")

    sequence_ids: set[str] = set()
    if manifest.get("sequence_id"):
        sequence_ids.add(str(manifest["sequence_id"]))
    for shard in manifest.get("shards", []):
        sequence_ids.add(sequence_from_shard(str(shard.get("path", ""))))

    committed_positions = 0
    if "committed_token_count" in manifest:
        committed_positions = int(manifest.get("committed_token_count", 0))
    elif manifest.get("shards"):
        layers = int(manifest.get("geometry", {}).get("layers", 40))
        rows = sum(int(shard.get("records", 0)) for shard in manifest["shards"])
        if layers <= 0 or rows % layers:
            errors.append("v2_record_count_not_divisible_by_layers")
        else:
            committed_positions = rows // layers

    payload_count = 0
    payload_bytes = 0
    payload_hashes_verified = 0
    try:
        declared = declared_files(path.parent, manifest)
    except (OSError, ValueError, KeyError) as exc:
        declared = []
        errors.append(f"declared_payload_path_error:{exc}")
    for payload_path, expected_bytes, expected_hash in declared:
        payload_count += 1
        try:
            size = payload_path.stat().st_size
            payload_bytes += size
            if expected_bytes is not None and size != expected_bytes:
                errors.append(f"payload_size_mismatch:{payload_path.name}")
            if verify_payload_hashes:
                if sha256_file(payload_path) != expected_hash:
                    errors.append(f"payload_sha256_mismatch:{payload_path.name}")
                else:
                    payload_hashes_verified += 1
        except OSError as exc:
            errors.append(f"payload_missing:{payload_path.name}:{exc}")

    arrays = sorted(arrays_from_manifest(manifest))
    fields = sorted(fields_from_manifest(manifest))
    backend_comparison = manifest.get("backend", {}).get(
        "callback_enabled_disabled_comparison", {}
    )
    callback_equivalence = str(backend_comparison.get("status", "not_recorded"))
    return {
        "manifest_path": str(path.resolve()),
        "manifest_sha256": sha256_file(path),
        "trace_format": trace_format,
        "format_version": manifest.get("format_version", ""),
        "mode": str(manifest.get("mode", "")),
        "capture_mode": str(manifest.get("capture_mode", "")),
        "run_status": str(manifest.get("run_status", "")),
        "model_sha256": model_sha,
        "model_sha256_match": model_sha == EXPECTED_MODEL_SHA256,
        "llama_cpp_commit": str(
            manifest.get(
                "llama_cpp_commit",
                manifest.get("backend", {}).get("llama_cpp_commit", ""),
            )
        ),
        "sequence_ids": sorted(sequence_ids),
        "sequence_count": len(sequence_ids),
        "committed_positions": committed_positions,
        "declared_array_names": arrays,
        "available_required_fields": fields,
        "available_required_field_count": len(set(fields) & set(REQUIRED_FIELDS)),
        "required_field_count": len(REQUIRED_FIELDS),
        "full_token_certificate_coverage": set(REQUIRED_FIELDS).issubset(fields),
        "callback_equivalence_status": callback_equivalence,
        "declared_payload_count": payload_count,
        "declared_payload_bytes": payload_bytes,
        "payload_hash_verification_requested": verify_payload_hashes,
        "payload_hashes_verified": payload_hashes_verified,
        "status": "pass" if not errors else "invalid",
        "errors": ";".join(errors),
        "source_evidence_grade": str(manifest.get("evidence_grade", "")),
        "allowed_use_in_new_experiment": (
            "smoke_or_correctness_only_not_main_128_position_corpus"
        ),
    }


def csv_scalar(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        if isinstance(value, list):
            return "|".join(str(item) for item in value)
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_scalar(row.get(field, "")) for field in fields})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def run_inspection(
    trace_roots: list[Path], output_dir: Path, verify_payload_hashes: bool
) -> dict[str, Any]:
    roots = [root.resolve(strict=True) for root in trace_roots]
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise ValueError(f"immutable inspection output already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    manifests: list[Path] = []
    for root in roots:
        manifests.extend(discover_manifests(root))
    manifests = sorted(set(manifests), key=lambda path: str(path).lower())
    rows = [
        inspect_manifest(path, verify_payload_hashes=verify_payload_hashes)
        for path in manifests
    ]

    coverage_rows: list[dict[str, Any]] = []
    for row in rows:
        available = set(row.get("available_required_fields", []))
        for field in REQUIRED_FIELDS:
            coverage_rows.append(
                {
                    "manifest_path": row["manifest_path"],
                    "manifest_sha256": row["manifest_sha256"],
                    "trace_format": row.get("trace_format", ""),
                    "sequence_count": row.get("sequence_count", 0),
                    "committed_positions": row.get("committed_positions", 0),
                    "required_field": field,
                    "available": field in available,
                    "model_sha256_match": row.get("model_sha256_match", False),
                    "allowed_use": row.get("allowed_use_in_new_experiment", ""),
                }
            )

    valid_rows = [row for row in rows if row.get("status") == "pass"]
    best = max(
        valid_rows,
        key=lambda row: (
            int(row.get("available_required_field_count", 0)),
            int(row.get("committed_positions", 0)),
        ),
        default=None,
    )
    union_fields: set[str] = set()
    for row in valid_rows:
        union_fields.update(row.get("available_required_fields", []))
    summary = {
        "schema": "rankbounds-token-certification-existing-trace-inspection-v1",
        "inspection_is_read_only": True,
        "trace_roots": [str(root) for root in roots],
        "model_sha256": EXPECTED_MODEL_SHA256,
        "payload_hash_verification_requested": verify_payload_hashes,
        "manifest_count": len(rows),
        "valid_manifest_count": len(valid_rows),
        "invalid_manifest_count": len(rows) - len(valid_rows),
        "reported_position_sum_not_deduplicated": sum(
            int(row.get("committed_positions", 0)) for row in valid_rows
        ),
        "maximum_independent_sequences_in_one_existing_trace": max(
            (int(row.get("sequence_count", 0)) for row in valid_rows),
            default=0,
        ),
        "maximum_committed_positions_in_one_existing_trace": max(
            (int(row.get("committed_positions", 0)) for row in valid_rows),
            default=0,
        ),
        "main_pilot_requirement": {
            "independent_sequences": 16,
            "committed_positions": 128,
        },
        "existing_trace_sufficient_for_main_pilot": any(
            int(row.get("sequence_count", 0)) >= 16
            and int(row.get("committed_positions", 0)) >= 128
            and bool(row.get("full_token_certificate_coverage"))
            for row in valid_rows
        ),
        "union_available_required_fields": sorted(
            union_fields & set(REQUIRED_FIELDS)
        ),
        "union_missing_required_fields": sorted(
            set(REQUIRED_FIELDS) - union_fields
        ),
        "no_single_existing_trace_has_full_required_coverage": not any(
            bool(row.get("full_token_certificate_coverage")) for row in valid_rows
        ),
        "best_existing_manifest": (
            {
                "manifest_path": best["manifest_path"],
                "manifest_sha256": best["manifest_sha256"],
                "sequence_count": best["sequence_count"],
                "committed_positions": best["committed_positions"],
                "available_required_fields": best["available_required_fields"],
                "missing_required_fields": sorted(
                    set(REQUIRED_FIELDS)
                    - set(best["available_required_fields"])
                ),
            }
            if best
            else None
        ),
        "scientific_conclusion": (
            "Existing genuine traces are admissible for smoke/correctness checks "
            "only; they do not supply one 16-sequence, 128-position trace with "
            "the full token-certification array contract."
        ),
    }

    inventory_fields = [
        "manifest_path",
        "manifest_sha256",
        "trace_format",
        "format_version",
        "mode",
        "capture_mode",
        "run_status",
        "model_sha256",
        "model_sha256_match",
        "llama_cpp_commit",
        "sequence_ids",
        "sequence_count",
        "committed_positions",
        "declared_array_names",
        "available_required_fields",
        "available_required_field_count",
        "required_field_count",
        "full_token_certificate_coverage",
        "callback_equivalence_status",
        "declared_payload_count",
        "declared_payload_bytes",
        "payload_hash_verification_requested",
        "payload_hashes_verified",
        "status",
        "errors",
        "source_evidence_grade",
        "allowed_use_in_new_experiment",
    ]
    coverage_fields = list(coverage_rows[0]) if coverage_rows else [
        "manifest_path",
        "manifest_sha256",
        "trace_format",
        "sequence_count",
        "committed_positions",
        "required_field",
        "available",
        "model_sha256_match",
        "allowed_use",
    ]
    write_csv(output_dir / "existing_trace_inventory.csv", rows, inventory_fields)
    write_csv(
        output_dir / "existing_trace_required_array_coverage.csv",
        coverage_rows,
        coverage_fields,
    )
    atomic_write_json(output_dir / "existing_trace_inventory.json", rows)
    atomic_write_json(output_dir / "existing_trace_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trace-root", type=Path, action="append", required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-payload-hashes", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = run_inspection(
            args.trace_root,
            args.output_dir,
            verify_payload_hashes=args.verify_payload_hashes,
        )
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"existing trace inspection failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

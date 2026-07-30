#!/usr/bin/env python3
"""Validate immutable llama-ranktrace output without loading the GGUF.

Only Python's standard library is used.  Payload hashes, tensor metadata,
full-vocabulary logits, callback copies of ``result_output``, and the pinned
greedy tie convention are checked before a trace can be admitted downstream.
"""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import os
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


EXPECTED_MODEL_SHA256 = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
PINNED_LLAMA_CPP_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
LEGACY_CAPTURE_MAP_SCHEMA = "rankbounds-token-certification-capture-map-v1"
Q8_CONTRACT_CAPTURE_MAP_SCHEMA = (
    "rankbounds-token-certification-capture-map-q8-contract-v1"
)
Q8_AVX2_CONTRACT_ID = (
    "llama.cpp-0e4a036-q8_0xq8_0-avx2-fma-rne-single-thread-v1"
)
VOCABULARY_SIZE = 248_320
FLOAT_BYTES = 4


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(value)
    return records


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


def safe_payload_path(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError(f"payload path must be relative: {relative!r}")
    candidate = (root / relative).resolve(strict=True)
    root_resolved = root.resolve(strict=True)
    if root_resolved not in candidate.parents:
        raise ValueError(f"payload escapes trace directory: {relative!r}")
    if candidate.is_symlink():
        raise ValueError(f"payload may not be a symlink: {candidate}")
    return candidate


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_backend_policy(manifest: dict[str, Any]) -> None:
    require(manifest.get("format") == "llama-ranktrace-raw-v1", "wrong raw format")
    require(
        manifest.get("llama_cpp_commit") == PINNED_LLAMA_CPP_COMMIT,
        "wrong llama.cpp commit",
    )
    require(
        manifest.get("model_sha256_verified_by_tool") is True,
        "backend did not verify model SHA-256",
    )
    require(
        str(manifest.get("observed_model_sha256", "")).lower()
        == EXPECTED_MODEL_SHA256,
        "wrong observed model SHA-256",
    )
    backend = manifest.get("backend", {})
    model_open = manifest.get("model_open_policy", {})
    execution = manifest.get("execution", {})
    queue = manifest.get("queue", {})
    require(backend.get("cpu_only") is True, "backend was not CPU-only")
    require(int(backend.get("n_gpu_layers", -1)) == 0, "GPU layers were enabled")
    require(model_open.get("read_only") is True, "model was not opened read-only")
    require(model_open.get("mmap") is True, "mmap was not enabled")
    require(model_open.get("mlock") is False, "mlock was enabled")
    require(int(execution.get("n_batch", -1)) == 1, "batch was not one")
    require(int(execution.get("n_ubatch", -1)) == 1, "ubatch was not one")
    require(execution.get("warmup") is False, "warm-up was enabled")
    require(int(queue.get("dropped_record_count", -1)) == 0, "records were dropped")


def validate_q8_avx2_arithmetic_contract(manifest: dict[str, Any]) -> dict[str, Any]:
    """Authenticate the separately versioned single-thread Q8 backend contract."""

    contract = manifest.get("q8_avx2_arithmetic_contract")
    require(isinstance(contract, dict), "Q8 AVX2 arithmetic contract is missing")
    floating_point = contract.get("floating_point_environment")
    require(
        isinstance(floating_point, dict),
        "Q8 AVX2 floating-point environment is missing",
    )
    execution = manifest.get("execution", {})
    require(
        contract.get("contract_id") == Q8_AVX2_CONTRACT_ID,
        "wrong Q8 AVX2 arithmetic contract ID",
    )
    require(contract.get("requested") is True, "Q8 contract was not requested")
    require(
        contract.get("status") == "enforced_and_verified",
        "Q8 contract was not enforced and verified",
    )
    require(
        contract.get("grade_c_projection_arithmetic_ready") is True,
        "Q8 projection arithmetic was not marked grade-C ready",
    )
    require(
        contract.get("single_thread_required") is True,
        "Q8 contract does not require one thread",
    )
    require(
        contract.get("single_thread_execution") is True,
        "Q8 backend did not execute single-threaded",
    )
    require(
        int(execution.get("threads", -1)) == 1,
        "Q8 backend manifest does not report one execution thread",
    )
    require(
        contract.get("source_commit") == PINNED_LLAMA_CPP_COMMIT,
        "Q8 contract source commit differs",
    )
    require(
        contract.get("cpu_repack_disabled_at_build") is True,
        "Q8 CPU repack was not disabled at build time",
    )
    require(
        contract.get("expected_graph_operation") == "MUL_MAT_ID",
        "unexpected Q8 graph operation",
    )
    require(contract.get("weight_type") == "Q8_0", "unexpected weight type")
    require(
        contract.get("dynamic_activation_type") == "Q8_0",
        "unexpected dynamic activation type",
    )
    require(
        contract.get("runtime_kernel_identifier_observed") is False,
        "runtime-kernel identifier field changed contract semantics",
    )
    require(
        floating_point.get("supported") is True,
        "floating-point control is unsupported",
    )
    require(
        floating_point.get("rounding_mode")
        == "round_to_nearest_ties_to_even",
        "floating-point rounding mode is not RN-even",
    )
    require(
        int(floating_point.get("rounding_control_bits", -1)) == 0,
        "MXCSR rounding-control bits are nonzero",
    )
    require(
        floating_point.get("flush_to_zero") is False,
        "flush-to-zero is enabled",
    )
    require(
        floating_point.get("denormals_are_zero") is False,
        "denormals-are-zero is enabled",
    )
    require(
        floating_point.get("verified_initially") is True,
        "floating-point state was not verified initially",
    )
    require(
        floating_point.get("verified_at_completion") is True,
        "floating-point state was not verified at completion",
    )
    require(
        int(floating_point.get("fe_round_after", -1)) == 0,
        "C floating-point rounding mode was not FE_TONEAREST initially",
    )
    require(
        int(floating_point.get("fe_round_final", -1)) == 0,
        "C floating-point rounding mode was not FE_TONEAREST at completion",
    )

    mxcsr_mask = 0x0000E040  # DAZ bit 6, RC bits 13:14, FTZ bit 15.
    observed_mxcsr: dict[str, str] = {}
    for field in ("mxcsr_after", "mxcsr_final"):
        text = floating_point.get(field)
        require(
            isinstance(text, str)
            and len(text) == 10
            and text[:2].lower() == "0x",
            f"invalid {field} encoding",
        )
        try:
            value = int(text[2:], 16)
        except ValueError as exc:
            raise ValueError(f"invalid {field} encoding") from exc
        require(0 <= value <= 0xFFFFFFFF, f"{field} is outside uint32")
        require(
            value & mxcsr_mask == 0,
            f"{field} violates RN-even/FTZ=0/DAZ=0",
        )
        observed_mxcsr[field] = f"0x{value:08x}"

    return {
        "contract_id": Q8_AVX2_CONTRACT_ID,
        "single_thread_execution": True,
        "cpu_repack_disabled_at_build": True,
        "floating_point_environment_verified": True,
        **observed_mxcsr,
    }


def verify_manifest_files(root: Path, manifest: dict[str, Any]) -> dict[str, str]:
    observed: dict[str, str] = {}
    for entry in manifest.get("raw_files", []):
        relative = str(entry.get("path", ""))
        path = safe_payload_path(root, relative)
        require(path.is_file(), f"raw file is not a regular file: {path}")
        require(path.stat().st_size == int(entry["bytes"]), f"size mismatch: {path}")
        digest = sha256_file(path)
        require(digest == str(entry["sha256"]).lower(), f"SHA-256 mismatch: {path}")
        observed[relative] = digest
    return observed


def payload_bytes(
    root: Path, cache: dict[Path, bytes], record: dict[str, Any]
) -> bytes:
    path = safe_payload_path(root, str(record["payload_file"]))
    if path not in cache:
        cache[path] = path.read_bytes()
    start = int(record["payload_offset"])
    length = int(record["payload_length"])
    require(start >= 0 and length >= 0, f"negative payload range in {path}")
    end = start + length
    require(end <= len(cache[path]), f"payload range exceeds {path}")
    payload = cache[path][start:end]
    require(
        sha256_bytes(payload) == str(record["payload_sha256"]).lower(),
        f"payload SHA-256 mismatch at {path}:{start}+{length}",
    )
    return payload


def floats_from_le_bytes(payload: bytes) -> array.array[float]:
    require(len(payload) % FLOAT_BYTES == 0, "F32 payload is not word-aligned")
    values = array.array("f")
    values.frombytes(payload)
    require(values.itemsize == FLOAT_BYTES, "native float is not four bytes")
    if sys.byteorder != "little":
        values.byteswap()
    return values


def greedy_summary(payload: bytes) -> dict[str, Any]:
    values = floats_from_le_bytes(payload)
    require(len(values) == VOCABULARY_SIZE, "unexpected vocabulary size")
    require(all(math.isfinite(value) for value in values), "non-finite exact logit")

    # The pinned llama.cpp CPU greedy sampler scans vocabulary order and updates
    # only on strict greater-than, so an exact tie selects the lowest token ID.
    best_id = 0
    best = float(values[0])
    for token_id in range(1, len(values)):
        value = float(values[token_id])
        if value > best:
            best = value
            best_id = token_id

    second_id = 1 if best_id == 0 else 0
    second = float(values[second_id])
    for token_id, raw_value in enumerate(values):
        if token_id == best_id:
            continue
        value = float(raw_value)
        if value > second:
            second = value
            second_id = token_id

    tie_ids = [token_id for token_id, value in enumerate(values) if value == best]
    require(tie_ids[0] == best_id, "greedy tie convention implementation error")
    return {
        "exact_target_token_id": best_id,
        "exact_target_logit_f32": best,
        "exact_runner_up_token_id": second_id,
        "exact_runner_up_logit_f32": second,
        "exact_top1_top2_margin_f64": best - second,
        "exact_top_logit_tie_count": len(tie_ids),
        "exact_top_logit_tied_token_ids": tie_ids,
        "target_tie_breaking_convention": (
            "pinned llama.cpp CPU greedy scan in vocabulary/token-ID order; "
            "replace selected index only on strict greater-than; exact ties "
            "therefore select the lowest token ID"
        ),
    }


def validate_capture(
    trace_dir: Path, capture_map_path: Path, write_outputs: bool = True
) -> dict[str, Any]:
    trace_dir = trace_dir.resolve(strict=True)
    capture_map_path = capture_map_path.resolve(strict=True)
    manifest_path = trace_dir / "manifest.json"
    manifest = read_json(manifest_path)
    capture_map = read_json(capture_map_path)

    validate_backend_policy(manifest)
    require(manifest.get("mode") == "capture", "trace is not callback capture mode")
    require(manifest.get("final_logits_written") is True, "full logits are missing")
    require(manifest.get("run_status") == "complete", "capture is not complete")
    capture_map_schema = capture_map.get("schema")
    require(
        capture_map_schema
        in (LEGACY_CAPTURE_MAP_SCHEMA, Q8_CONTRACT_CAPTURE_MAP_SCHEMA),
        "wrong capture-map schema",
    )
    require(capture_map.get("approval_status") == "pass", "capture map is unapproved")
    require(
        str(capture_map.get("model_sha256", "")).lower() == EXPECTED_MODEL_SHA256,
        "capture map has wrong model SHA",
    )
    require(
        capture_map.get("llama_cpp_commit") == PINNED_LLAMA_CPP_COMMIT,
        "capture map has wrong llama.cpp commit",
    )
    arithmetic_contract = None
    if capture_map_schema == Q8_CONTRACT_CAPTURE_MAP_SCHEMA:
        require(
            capture_map.get("backend_variant")
            == "q8_avx2_rne_single_thread_v1",
            "wrong Q8 capture-map backend variant",
        )
        required_contract = capture_map.get("required_arithmetic_contract", {})
        require(
            required_contract.get("contract_id") == Q8_AVX2_CONTRACT_ID,
            "capture map has wrong Q8 arithmetic contract ID",
        )
        require(
            required_contract.get("requested") is True
            and required_contract.get("status") == "enforced_and_verified",
            "capture map does not require the enforced Q8 contract",
        )
        arithmetic_contract = validate_q8_avx2_arithmetic_contract(manifest)

    raw_hashes = verify_manifest_files(trace_dir, manifest)
    tensor_records = read_jsonl(trace_dir / "tensors.jsonl")
    logits_records = read_jsonl(trace_dir / "final_logits.jsonl")
    committed = int(manifest.get("committed_token_count", -1))
    require(committed > 0, "capture has no committed tokens")
    require(len(logits_records) == committed, "one logits record per token is required")

    expected_by_name = {
        str(entry["name"]): entry for entry in capture_map.get("captures", [])
    }
    require(
        len(expected_by_name) == len(capture_map.get("captures", [])),
        "capture map contains duplicate names",
    )
    require("result_output" in expected_by_name, "result_output is not captured")
    require(
        len(tensor_records) == committed * len(expected_by_name),
        "capture record count does not equal tokens times capture-map entries",
    )
    require(
        int(manifest.get("records_written", -1)) == len(tensor_records),
        "manifest records_written mismatch",
    )

    cache: dict[Path, bytes] = {}
    by_position: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    role_counts: Counter[str] = Counter()
    for record in tensor_records:
        name = str(record.get("name", ""))
        require(name in expected_by_name, f"unexpected callback tensor: {name!r}")
        expected = expected_by_name[name]
        position = int(record["token_position"])
        require(name not in by_position[position], f"duplicate tensor {name} at {position}")
        require(record.get("semantic_role") == expected["role"], f"role mismatch: {name}")
        require(record.get("operation") == expected["operation"], f"op mismatch: {name}")
        require(record.get("dtype") == expected["dtype"], f"dtype mismatch: {name}")
        require(list(record.get("shape", [])) == expected["shape"], f"shape mismatch: {name}")
        require(
            int(record.get("payload_length", -1)) == int(record.get("byte_count", -2)),
            f"payload length mismatch: {name}",
        )
        payload_bytes(trace_dir, cache, record)
        by_position[position][name] = record
        role_counts[str(record["semantic_role"])] += 1

    positions = sorted(by_position)
    require(len(positions) == committed, "unexpected number of token positions")
    for position in positions:
        require(
            set(by_position[position]) == set(expected_by_name),
            f"incomplete capture-name coverage at token position {position}",
        )

    logits_by_position: dict[int, dict[str, Any]] = {}
    greedy_records: list[dict[str, Any]] = []
    for record in logits_records:
        position = int(record["token_position"])
        require(position not in logits_by_position, f"duplicate logits at {position}")
        require(record.get("dtype") == "F32", "final logits are not F32")
        require(record.get("shape") == [VOCABULARY_SIZE], "wrong logits shape")
        require(
            int(record.get("payload_length", -1)) == VOCABULARY_SIZE * FLOAT_BYTES,
            "wrong logits payload size",
        )
        payload = payload_bytes(trace_dir, cache, record)
        callback_record = by_position[position]["result_output"]
        require(
            str(callback_record["payload_sha256"]).lower()
            == str(record["payload_sha256"]).lower(),
            f"callback result_output differs from llama_get_logits at {position}",
        )
        summary = greedy_summary(payload)
        greedy_records.append(
            {
                "sequence_id": str(manifest["sequence_id"]),
                "prompt_domain": str(manifest["prompt_domain"]),
                "token_position": position,
                "context_length": int(
                    next(iter(by_position[position].values()))["context_length"]
                ),
                "exact_input_token_id": int(record["token_id"]),
                "logits_payload_sha256": str(record["payload_sha256"]).lower(),
                **summary,
            }
        )
        logits_by_position[position] = record
    require(set(logits_by_position) == set(positions), "logits/callback positions differ")

    coverage_rows = []
    for entry in capture_map["captures"]:
        name = str(entry["name"])
        coverage_rows.append(
            {
                "tensor_name": name,
                "semantic_role": str(entry["role"]),
                "semantic": str(entry["semantic"]),
                "dtype": str(entry["dtype"]),
                "shape": "x".join(str(value) for value in entry["shape"]),
                "committed_tokens": committed,
                "records_observed": sum(
                    1 for record in tensor_records if record["name"] == name
                ),
                "coverage_complete": True,
            }
        )

    result = {
        "schema": "rankbounds-token-certification-level0-validation-v1",
        "status": "pass",
        "evidence_grade": "empirical_capture_backend_certificate",
        "certification_claim": "none_level0_trace_validation_only",
        "trace_directory": str(trace_dir),
        "trace_manifest_sha256": sha256_file(manifest_path),
        "capture_map_path": str(capture_map_path),
        "capture_map_sha256": sha256_file(capture_map_path),
        "capture_map_schema": capture_map_schema,
        "backend_arithmetic_contract": arithmetic_contract,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "llama_cpp_commit": PINNED_LLAMA_CPP_COMMIT,
        "sequence_id": str(manifest["sequence_id"]),
        "prompt_domain": str(manifest["prompt_domain"]),
        "committed_tokens": committed,
        "capture_names": len(expected_by_name),
        "tensor_records": len(tensor_records),
        "full_logits_records": len(logits_records),
        "vocabulary_size": VOCABULARY_SIZE,
        "callback_result_output_matches_exported_logits": True,
        "payload_checksums_verified": len(tensor_records) + len(logits_records),
        "raw_file_checksums_verified": raw_hashes,
        "role_record_counts": dict(sorted(role_counts.items())),
        "greedy_tie_convention": greedy_records[0][
            "target_tie_breaking_convention"
        ],
        "exact_top_logit_tie_positions": sum(
            int(record["exact_top_logit_tie_count"] > 1)
            for record in greedy_records
        ),
        "soundness_failures": 0,
    }

    if write_outputs:
        atomic_write_json(trace_dir / "level0_validation.json", result)
        atomic_write_text(
            trace_dir / "greedy_targets.jsonl",
            "".join(
                json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
                for record in greedy_records
            ),
        )
        coverage_path = trace_dir / "trace_coverage.csv"
        partial = coverage_path.with_name(coverage_path.name + ".partial")
        with partial.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(coverage_rows[0]))
            writer.writeheader()
            writer.writerows(coverage_rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, coverage_path)
    return result


def ordered_f32_bits(word: bytes) -> int:
    bits = struct.unpack("<I", word)[0]
    return (0xFFFFFFFF - bits) if bits & 0x80000000 else (bits + 0x80000000)


def load_verified_logits(trace_dir: Path) -> dict[str, Any]:
    """Read and hash-check full-logit payloads without changing the trace."""

    trace_dir = trace_dir.resolve(strict=True)
    manifest_path = trace_dir / "manifest.json"
    manifest = read_json(manifest_path)
    validate_backend_policy(manifest)
    require(manifest.get("run_status") == "complete", "trace is not complete")
    require(manifest.get("final_logits_written") is True, "full logits are missing")
    require(
        manifest.get("mode") in ("capture", "disabled"),
        "trace mode cannot be compared",
    )
    raw_hashes = verify_manifest_files(trace_dir, manifest)
    records = read_jsonl(trace_dir / "final_logits.jsonl")
    committed = int(manifest.get("committed_token_count", -1))
    require(committed > 0, "trace has no committed tokens")
    require(len(records) == committed, "one logits record per token is required")

    cache: dict[Path, bytes] = {}
    payloads: list[bytes] = []
    identities: list[tuple[int, int]] = []
    for record in records:
        require(record.get("dtype") == "F32", "final logits are not F32")
        require(record.get("shape") == [VOCABULARY_SIZE], "wrong logits shape")
        require(
            int(record.get("payload_length", -1))
            == VOCABULARY_SIZE * FLOAT_BYTES,
            "wrong logits payload size",
        )
        payloads.append(payload_bytes(trace_dir, cache, record))
        identities.append((int(record["token_position"]), int(record["token_id"])))
    require(
        len(set(identities)) == len(identities),
        "duplicate token-position/token-ID logits identity",
    )
    return {
        "directory": trace_dir,
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
        "raw_hashes": raw_hashes,
        "records": records,
        "identities": identities,
        "blob": b"".join(payloads),
    }


def compare_logit_pair(
    left_dir: Path,
    right_dir: Path,
    *,
    left_label: str,
    right_label: str,
) -> dict[str, Any]:
    left = load_verified_logits(left_dir)
    right = load_verified_logits(right_dir)
    left_manifest = left["manifest"]
    right_manifest = right["manifest"]
    require(
        left_manifest.get("committed_token_ids")
        == right_manifest.get("committed_token_ids"),
        "committed token IDs differ",
    )
    require(
        left_manifest.get("sequence_id") == right_manifest.get("sequence_id"),
        "sequence IDs differ",
    )
    require(
        left_manifest.get("prompt_token_ids")
        == right_manifest.get("prompt_token_ids"),
        "prompt token IDs differ",
    )
    require(
        left_manifest.get("resume_replay_token_ids")
        == right_manifest.get("resume_replay_token_ids"),
        "resume replay token IDs differ",
    )
    require(
        int(left_manifest.get("capture_token_offset", -1))
        == int(right_manifest.get("capture_token_offset", -2)),
        "capture token offsets differ",
    )
    require(left["identities"] == right["identities"], "logits identities differ")
    left_blob = left["blob"]
    right_blob = right["blob"]
    require(len(left_blob) == len(right_blob), "logits byte lengths differ")

    equal_words = 0
    maximum_ulp = 0
    max_abs = 0.0
    max_relative = 0.0
    values = len(left_blob) // FLOAT_BYTES
    require(len(left_blob) % FLOAT_BYTES == 0, "logits are not F32-aligned")
    for offset in range(0, len(left_blob), FLOAT_BYTES):
        left_word = left_blob[offset : offset + FLOAT_BYTES]
        right_word = right_blob[offset : offset + FLOAT_BYTES]
        left_value = struct.unpack("<f", left_word)[0]
        right_value = struct.unpack("<f", right_word)[0]
        require(
            math.isfinite(left_value) and math.isfinite(right_value),
            "non-finite comparison",
        )
        if left_word == right_word:
            equal_words += 1
            continue
        difference = abs(float(left_value) - float(right_value))
        max_abs = max(max_abs, difference)
        scale = max(
            abs(float(left_value)),
            abs(float(right_value)),
            sys.float_info.min,
        )
        max_relative = max(max_relative, difference / scale)
        maximum_ulp = max(
            maximum_ulp,
            abs(ordered_f32_bits(left_word) - ordered_f32_bits(right_word)),
        )

    exact = left_blob == right_blob
    return {
        "schema": "rankbounds-token-certification-logit-pair-equivalence-v1",
        "status": "pass" if exact else "fail",
        "evidence_grade": "empirical_capture_backend_certificate",
        "analytical_universality_claim": False,
        "left_label": left_label,
        "right_label": right_label,
        "left_mode": str(left_manifest["mode"]),
        "right_mode": str(right_manifest["mode"]),
        "left_manifest_sha256": left["manifest_sha256"],
        "right_manifest_sha256": right["manifest_sha256"],
        "left_raw_file_checksums_verified": len(left["raw_hashes"]),
        "right_raw_file_checksums_verified": len(right["raw_hashes"]),
        "sequence_id": str(left_manifest["sequence_id"]),
        "committed_tokens": len(left["records"]),
        "values_compared": values,
        "committed_token_ids_match": True,
        "exact_byte_match": exact,
        "left_logits_sha256": sha256_bytes(left_blob),
        "right_logits_sha256": sha256_bytes(right_blob),
        "exact_match_fraction": equal_words / values if values else 1.0,
        "maximum_ulp": maximum_ulp,
        "max_abs_difference": max_abs,
        "max_relative_difference": max_relative,
        "empirical_backend_discrepancy_envelope": max_abs,
        "false_equivalence_claim": False,
    }


def compare_logits(disabled_dir: Path, enabled_dir: Path) -> dict[str, Any]:
    disabled_manifest = read_json(disabled_dir.resolve(strict=True) / "manifest.json")
    enabled_manifest = read_json(enabled_dir.resolve(strict=True) / "manifest.json")
    require(disabled_manifest.get("mode") == "disabled", "control is not disabled mode")
    require(enabled_manifest.get("mode") == "capture", "treatment is not capture mode")
    result = compare_logit_pair(
        disabled_dir,
        enabled_dir,
        left_label="callback_disabled",
        right_label="callback_enabled",
    )
    result.update(
        {
            "schema": "rankbounds-token-certification-callback-equivalence-v1",
            "disabled_logits_sha256": result["left_logits_sha256"],
            "enabled_logits_sha256": result["right_logits_sha256"],
        }
    )
    return result


def write_equivalence_outputs(
    result: dict[str, Any], output_json: Path, output_csv: Path
) -> None:
    atomic_write_json(output_json, result)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    partial = output_csv.with_name(output_csv.name + ".partial")
    fields = list(result)
    with partial.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(result)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, output_csv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--trace-dir", type=Path, required=True)
    validate_parser.add_argument("--capture-map", type=Path, required=True)
    validate_parser.add_argument(
        "--no-write",
        action="store_true",
        help="validate without changing any file in the trace directory",
    )

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--disabled-dir", type=Path, required=True)
    compare_parser.add_argument("--enabled-dir", type=Path, required=True)
    compare_parser.add_argument("--output-json", type=Path, required=True)
    compare_parser.add_argument("--output-csv", type=Path, required=True)

    pair_parser = subparsers.add_parser("compare-pair")
    pair_parser.add_argument("--left-dir", type=Path, required=True)
    pair_parser.add_argument("--right-dir", type=Path, required=True)
    pair_parser.add_argument("--left-label", required=True)
    pair_parser.add_argument("--right-label", required=True)
    pair_parser.add_argument("--output-json", type=Path, required=True)
    pair_parser.add_argument("--output-csv", type=Path, required=True)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            result = validate_capture(
                args.trace_dir,
                args.capture_map,
                write_outputs=not args.no_write,
            )
        elif args.command == "compare":
            result = compare_logits(args.disabled_dir, args.enabled_dir)
            write_equivalence_outputs(result, args.output_json, args.output_csv)
            require(result["status"] == "pass", "callback equivalence failed")
        else:
            result = compare_logit_pair(
                args.left_dir,
                args.right_dir,
                left_label=args.left_label,
                right_label=args.right_label,
            )
            write_equivalence_outputs(result, args.output_json, args.output_csv)
            require(result["status"] == "pass", "logit-pair equivalence failed")
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"trace validation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

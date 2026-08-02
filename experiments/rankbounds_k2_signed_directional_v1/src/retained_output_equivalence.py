"""Fail-closed three-way audit for the pinned retained-output hook.

This audit is deliberately separate from trace assembly.  It authenticates the
raw backend files and compares:

1. callback-disabled retained outputs against callback-enabled retained outputs;
2. callback-enabled retained outputs against callback-enabled ``cb_eval`` copies;
3. direct full logits and token identities across the two execution arms.

Retained outputs are evidence about instrumentation equivalence only.  They do
not provide callback-invisible graph inputs required for offline suffix replay.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


FORMAT = "llama-ranktrace-raw-v1"
MECHANISM = "retained_graph_output_v1"
VOCABULARY_ROWS = 248_320
RETAINED_ROLES = (
    "layer38_recurrent_state_before",
    "layer38_recurrent_state_after",
    "layer38_routed_aggregate",
    "layer39_routed_aggregate",
    "final_hidden_state",
    "final_logits",
)
RETAINED_ROLE_SET = frozenset(RETAINED_ROLES)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
DTYPES: Mapping[str, np.dtype[Any]] = {
    "f16": np.dtype("<f2"),
    "f32": np.dtype("<f4"),
    "f64": np.dtype("<f8"),
}


class RetainedEquivalenceError(RuntimeError):
    """A structural, identity, integrity, or finiteness check failed."""


@dataclass(frozen=True)
class ArrayRecord:
    token_position: int
    token_id: int
    semantic_role: str
    local_graph_ordinal: int
    identity: tuple[Any, ...]
    values: np.ndarray
    payload_sha256: str


@dataclass(frozen=True)
class Comparison:
    comparison: str
    semantic_role: str
    positions: int
    values: int
    dtype: str
    exact_match_fraction: float
    absolute_error_mean: float
    absolute_error_p50: float
    absolute_error_p90: float
    absolute_error_p99: float
    absolute_error_max: float
    relative_error_p50: float
    relative_error_p90: float
    relative_error_p99: float
    relative_error_max: float
    ulp_p50: int
    ulp_p90: int
    ulp_p99: int
    ulp_max: int
    finite_fraction_left: float
    finite_fraction_right: float
    exact_pass: bool


@dataclass(frozen=True)
class LoadedRun:
    root: Path
    mode: str
    manifest: dict[str, Any]
    manifest_sha256: str
    raw_files: dict[str, dict[str, Any]]
    identity_sha256: str
    retained: dict[tuple[int, str], ArrayRecord]
    callback: dict[tuple[int, str], ArrayRecord]
    direct_logits: dict[int, ArrayRecord]
    committed_token_ids: tuple[int, ...]
    greedy_token_ids: tuple[int, ...]
    controlled_test: bool


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RetainedEquivalenceError(message)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RetainedEquivalenceError(f"cannot load JSON {path}: {error}") from error
    _require(isinstance(value, dict), f"JSON root is not an object: {path}")
    return value


def _safe_raw_path(root: Path, raw_name: object) -> tuple[str, Path]:
    _require(isinstance(raw_name, str) and raw_name, "raw file path is not text")
    pure = PurePosixPath(raw_name)
    _require(not pure.is_absolute(), f"raw file path is absolute: {raw_name}")
    _require(
        all(part not in {"", ".", ".."} for part in pure.parts),
        f"raw file path is not normalized: {raw_name}",
    )
    canonical = pure.as_posix()
    return canonical, root.joinpath(*pure.parts)


def _authenticate_raw_files(
    root: Path, manifest: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    entries = manifest.get("raw_files")
    _require(isinstance(entries, list) and entries, "manifest raw_files is empty")
    result: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        context = f"raw_files[{index}]"
        _require(isinstance(entry, dict), f"{context} is not an object")
        name, path = _safe_raw_path(root, entry.get("path"))
        _require(name not in result, f"duplicate raw file entry: {name}")
        _require(path.is_file(), f"declared raw file is absent: {path}")
        expected_bytes = entry.get("bytes")
        expected_sha = entry.get("sha256")
        _require(
            isinstance(expected_bytes, int) and expected_bytes >= 0,
            f"{context}.bytes is invalid",
        )
        _require(
            isinstance(expected_sha, str)
            and SHA256_PATTERN.fullmatch(expected_sha.lower()) is not None,
            f"{context}.sha256 is invalid",
        )
        _require(path.stat().st_size == expected_bytes, f"raw file size differs: {name}")
        observed_sha = _sha256_file(path)
        _require(observed_sha == expected_sha.lower(), f"raw file SHA differs: {name}")
        result[name] = dict(entry)
    return result


def _require_no_partials(root: Path) -> None:
    partials = sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and path.name.endswith(".partial")
    )
    _require(not partials, f"uncommitted partial files remain: {partials}")


def _as_int_list(value: object, context: str) -> list[int]:
    _require(isinstance(value, list), f"{context} is not a list")
    _require(
        all(isinstance(item, int) and not isinstance(item, bool) for item in value),
        f"{context} contains a non-integer",
    )
    return list(value)


def _capture_specs(manifest: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    raw_specs = manifest.get("capture_specs")
    _require(isinstance(raw_specs, list) and raw_specs, "capture_specs is empty")
    result: dict[int, dict[str, Any]] = {}
    role_counts = {role: 0 for role in RETAINED_ROLES}
    for index, spec in enumerate(raw_specs):
        context = f"capture_specs[{index}]"
        _require(isinstance(spec, dict), f"{context} is not an object")
        ordinal = spec.get("local_graph_ordinal")
        _require(isinstance(ordinal, int) and ordinal >= 0, f"{context} ordinal invalid")
        _require(ordinal not in result, f"duplicate capture ordinal {ordinal}")
        for field in ("tensor_name", "operation", "dtype", "semantic_role"):
            _require(
                isinstance(spec.get(field), str) and spec[field],
                f"{context}.{field} is invalid",
            )
        shape = _as_int_list(spec.get("shape"), f"{context}.shape")
        strides = _as_int_list(spec.get("byte_strides"), f"{context}.byte_strides")
        _require(len(shape) == 4 and len(strides) == 4, f"{context} rank is not four")
        _require(all(item >= 0 for item in shape), f"{context} shape is negative")
        _require(all(item > 0 for item in strides), f"{context} stride is not positive")
        source_sha = spec.get("sources_identity_sha256")
        _require(
            isinstance(source_sha, str)
            and SHA256_PATTERN.fullmatch(source_sha.lower()) is not None,
            f"{context} source identity SHA invalid",
        )
        _require(spec.get("expected_per_token") == 1, f"{context} multiplicity invalid")
        role = spec["semantic_role"]
        if role in role_counts:
            role_counts[role] += 1
        result[ordinal] = dict(spec)
    _require(
        role_counts == {role: 1 for role in RETAINED_ROLES},
        f"retained role capture-map multiplicity differs: {role_counts}",
    )
    return result


def _normalized_identity(manifest: Mapping[str, Any]) -> dict[str, Any]:
    selection = manifest.get("capture_selection")
    execution = manifest.get("execution")
    arithmetic = manifest.get("q8_avx2_arithmetic_contract")
    backend = manifest.get("backend")
    _require(isinstance(selection, dict), "capture_selection is absent")
    _require(isinstance(execution, dict), "execution is absent")
    _require(isinstance(arithmetic, dict), "arithmetic contract is absent")
    _require(isinstance(backend, dict), "backend identity is absent")
    specs = _capture_specs(manifest)
    normalized_specs = []
    for ordinal, spec in sorted(specs.items()):
        normalized_specs.append(
            {
                "local_graph_ordinal": ordinal,
                "tensor_name": spec["tensor_name"],
                "operation": spec["operation"],
                "dtype": spec["dtype"],
                "shape": spec["shape"],
                "byte_strides": spec["byte_strides"],
                "sources_identity_sha256": spec["sources_identity_sha256"],
                "semantic_role": spec["semantic_role"],
                "expected_per_token": spec["expected_per_token"],
                "expected_name_multiplicity": spec["expected_name_multiplicity"],
            }
        )
    return {
        "llama_cpp_commit": manifest.get("llama_cpp_commit"),
        "llama_build_info": manifest.get("llama_build_info"),
        "llama_system_info": manifest.get("llama_system_info"),
        "model_path": manifest.get("model_path"),
        "expected_model_sha256": manifest.get("expected_model_sha256"),
        "observed_model_sha256": manifest.get("observed_model_sha256"),
        "sample_id": manifest.get("sample_id"),
        "sequence_id": manifest.get("sequence_id"),
        "prompt_domain": manifest.get("prompt_domain"),
        "prompt_token_ids": manifest.get("prompt_token_ids"),
        "resume_replay_token_ids": manifest.get("resume_replay_token_ids"),
        "capture_token_offset": manifest.get("capture_token_offset"),
        "planned_committed_token_ids": manifest.get("planned_committed_token_ids"),
        "committed_token_ids": manifest.get("committed_token_ids"),
        "capture_selection": {
            key: selection.get(key)
            for key in (
                "policy",
                "name_only_selection",
                "capture_map_sha256",
                "graph_sha256",
                "graph_node_count",
            )
        },
        "execution": {
            key: execution.get(key)
            for key in (
                "teacher_forced",
                "free_generation",
                "warmup",
                "n_batch",
                "n_ubatch",
                "n_ctx",
                "threads",
            )
        },
        "backend": {
            key: backend.get(key)
            for key in (
                "cpu_only",
                "cpu_name",
                "cpu_description",
                "gpu_backend",
                "n_gpu_layers",
                "offload_kqv",
                "op_offload",
                "flash_attention",
            )
        },
        "arithmetic_contract": {
            key: arithmetic.get(key)
            for key in (
                "contract_id",
                "status",
                "source_commit",
                "single_thread_execution",
                "cpu_repack_disabled_at_build",
                "weight_type",
                "dynamic_activation_type",
                "dot_kernel",
            )
        },
        "capture_specs": normalized_specs,
    }


def _validate_manifest(
    root: Path,
    expected_mode: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str, bool]:
    _require_no_partials(root)
    manifest_path = root / "manifest.json"
    _require(manifest_path.is_file(), f"manifest is absent: {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = _load_json(manifest_path)
    _require(manifest.get("format") == FORMAT, "raw manifest format differs")
    _require(manifest.get("mode") == expected_mode, "raw manifest mode differs")
    _require(manifest.get("run_status") == "complete", "run is not complete")
    _require(manifest.get("used_for_timing") is False, "equivalence run used for timing")
    _require(
        manifest.get("model_sha256_verified_by_tool") is True,
        "model SHA was not verified by the backend",
    )
    expected_model = manifest.get("expected_model_sha256")
    observed_model = manifest.get("observed_model_sha256")
    _require(
        isinstance(expected_model, str)
        and SHA256_PATTERN.fullmatch(expected_model.lower()) is not None,
        "expected model SHA is invalid",
    )
    _require(observed_model == expected_model, "observed model SHA differs")
    _require(manifest.get("partial_files_after_commit") == 0, "partial-file audit failed")
    expected_callback = expected_mode == "capture"
    _require(
        manifest.get("callback_enabled") is expected_callback,
        "callback_enabled differs from the execution arm",
    )
    _require(
        manifest.get("cb_eval_null") is (not expected_callback),
        "cb_eval_null differs from the execution arm",
    )
    _require(
        manifest.get("independent_internal_reference") is True,
        "independent retained reference was not declared",
    )
    _require(
        manifest.get("internal_reference_mechanism") == MECHANISM,
        "retained reference mechanism differs",
    )
    _require(manifest.get("final_logits_written") is True, "direct logits absent")

    queue = manifest.get("queue")
    retained = manifest.get("retained_output")
    _require(isinstance(queue, dict), "root writer queue metadata absent")
    _require(isinstance(retained, dict), "retained-output metadata absent")
    retained_queue = retained.get("queue")
    _require(isinstance(retained_queue, dict), "retained writer queue metadata absent")
    _require(queue.get("dropped_record_count") == 0, "root writer dropped records")
    _require(
        retained_queue.get("dropped_record_count") == 0,
        "retained writer dropped records",
    )
    for field, expected in (
        ("enabled", True),
        ("retention_applied_in_both_equivalence_arms", True),
        ("view_root_marking", True),
        ("post_graph_full_scheduler_sync", True),
        ("scheduler_segmentation", False),
        ("copy_owned_after_graph_completion", True),
    ):
        _require(retained.get(field) is expected, f"retained_output.{field} differs")
    _require(
        retained.get("semantic_roles") == list(RETAINED_ROLES),
        "retained semantic role list differs",
    )

    committed = _as_int_list(manifest.get("committed_token_ids"), "committed_token_ids")
    _require(committed, "no committed tokens")
    _require(manifest.get("committed_token_count") == len(committed), "token count differs")
    graph_count = manifest.get("capture_selection", {}).get("graph_node_count")
    _require(isinstance(graph_count, int) and graph_count > 0, "graph count invalid")
    specs = _capture_specs(manifest)
    expected_root_records = len(specs) * len(committed) if expected_callback else 0
    _require(manifest.get("records_written") == expected_root_records, "root record count differs")
    _require(
        retained.get("records_written") == len(RETAINED_ROLES) * len(committed),
        "retained record count differs",
    )
    _require(
        isinstance(retained.get("payload_bytes_written"), int)
        and retained["payload_bytes_written"] > 0,
        "retained payload byte count invalid",
    )
    for ordinal, spec in specs.items():
        is_retained = spec["semantic_role"] in RETAINED_ROLE_SET
        _require(
            spec.get("matched_count") == (len(committed) if expected_callback else 0),
            f"callback multiplicity differs at ordinal {ordinal}",
        )
        expected_retained = len(committed) if is_retained else 0
        _require(
            spec.get("retained_postgraph_count") == expected_retained,
            f"retained postgraph multiplicity differs at ordinal {ordinal}",
        )
        _require(
            spec.get("retained_copy_count") == expected_retained,
            f"retained copy multiplicity differs at ordinal {ordinal}",
        )

    raw_files = _authenticate_raw_files(root, manifest)
    required = {
        "retained_reference/tensors.jsonl",
        "retained_reference/tensors.bin",
        "final_logits.jsonl",
        "final_logits.f32",
    }
    if expected_callback:
        required.update(("tensors.jsonl", "tensors.bin"))
    _require(required <= raw_files.keys(), f"required raw files absent: {required - raw_files.keys()}")
    if not expected_callback:
        _require(
            "tensors.jsonl" not in raw_files and "tensors.bin" not in raw_files,
            "disabled arm contains cb_eval tensor files",
        )
        _require(
            not (root / "tensors.jsonl").exists() and not (root / "tensors.bin").exists(),
            "disabled arm has undeclared cb_eval tensor files",
        )
    controlled = manifest.get("data_class") == "controlled_test_fixture"
    identity_sha = _canonical_json_sha256(_normalized_identity(manifest))
    return manifest, raw_files, _sha256_bytes(manifest_bytes), controlled


def _source_identity_sha256(sources: object, context: str) -> str:
    _require(isinstance(sources, list), f"{context}.source_tensors is not a list")
    canonical = bytearray(b"ranktrace-source-identity-v1\n")
    for index, source in enumerate(sources):
        source_context = f"{context}.source_tensors[{index}]"
        _require(isinstance(source, dict), f"{source_context} is not an object")
        for field in ("name", "operation", "dtype"):
            _require(isinstance(source.get(field), str), f"{source_context}.{field} invalid")
            encoded = source[field].encode("utf-8")
            canonical.extend(str(len(encoded)).encode("ascii"))
            canonical.extend(b":")
            canonical.extend(encoded)
        shape = _as_int_list(source.get("shape"), f"{source_context}.shape")
        strides = _as_int_list(source.get("byte_strides"), f"{source_context}.byte_strides")
        _require(len(shape) == 4 and len(strides) == 4, f"{source_context} rank differs")
        canonical.extend(b"|")
        for value in shape:
            canonical.extend(f"{value},".encode("ascii"))
        canonical.extend(b"|")
        for value in strides:
            canonical.extend(f"{value},".encode("ascii"))
        canonical.extend(b"\n")
    return _sha256_bytes(bytes(canonical))


def _record_dtype(dtype_name: object, context: str) -> np.dtype[Any]:
    _require(isinstance(dtype_name, str), f"{context}.dtype is not text")
    dtype = DTYPES.get(dtype_name.lower())
    _require(dtype is not None, f"unsupported retained dtype {dtype_name!r}")
    return dtype


def _payload_array(
    payload: bytes,
    dtype: np.dtype[Any],
    shape: Sequence[int],
    strides: Sequence[int],
    context: str,
) -> np.ndarray:
    _require(len(shape) == 4 and len(strides) == 4, f"{context} rank differs")
    _require(all(value > 0 for value in shape), f"{context} has zero extent")
    required = dtype.itemsize + sum((shape[i] - 1) * strides[i] for i in range(4))
    _require(required <= len(payload), f"{context} strides exceed payload")
    try:
        result = np.ndarray(
            shape=tuple(shape), dtype=dtype, buffer=payload, strides=tuple(strides)
        ).copy()
    except (TypeError, ValueError) as error:
        raise RetainedEquivalenceError(f"cannot decode {context}: {error}") from error
    _require(bool(np.all(np.isfinite(result))), f"{context} contains non-finite values")
    return result


def _load_tensor_stream(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    index_name: str,
    binary_name: str,
    retained_only: bool,
) -> dict[tuple[int, str], ArrayRecord]:
    index_path = root.joinpath(*PurePosixPath(index_name).parts)
    binary_path = root.joinpath(*PurePosixPath(binary_name).parts)
    specs = _capture_specs(manifest)
    graph_count = manifest["capture_selection"]["graph_node_count"]
    committed = _as_int_list(manifest["committed_token_ids"], "committed_token_ids")
    capture_offset = manifest["capture_token_offset"]
    _require(isinstance(capture_offset, int) and capture_offset >= 0, "capture offset invalid")
    prompt = _as_int_list(manifest["prompt_token_ids"], "prompt_token_ids")
    replay = _as_int_list(manifest["resume_replay_token_ids"], "resume_replay_token_ids")
    selected: dict[tuple[int, str], ArrayRecord] = {}
    observed_per_ordinal = {ordinal: 0 for ordinal in specs}
    previous_end = 0
    line_count = 0
    binary_size = binary_path.stat().st_size
    with index_path.open("r", encoding="utf-8") as index_stream, binary_path.open("rb") as payload_stream:
        for line_number, line in enumerate(index_stream, 1):
            _require(line.endswith("\n"), f"{index_name}:{line_number} lacks newline")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise RetainedEquivalenceError(
                    f"invalid JSON at {index_name}:{line_number}: {error}"
                ) from error
            context = f"{index_name}:{line_number}"
            _require(isinstance(record, dict), f"{context} is not an object")
            ordinal = record.get("callback_ask_ordinal")
            _require(isinstance(ordinal, int) and ordinal >= 0, f"{context} ordinal invalid")
            local = ordinal % graph_count
            token_index = ordinal // graph_count
            _require(local in specs, f"{context} ordinal is absent from capture specs")
            _require(0 <= token_index < len(committed), f"{context} token ordinal invalid")
            spec = specs[local]
            role = record.get("semantic_role")
            _require(role == spec["semantic_role"], f"{context} semantic role differs")
            if retained_only:
                _require(role in RETAINED_ROLE_SET, f"{context} is not a retained role")
            for record_field, spec_field in (
                ("name", "tensor_name"),
                ("operation", "operation"),
                ("dtype", "dtype"),
                ("shape", "shape"),
                ("byte_strides", "byte_strides"),
            ):
                _require(
                    record.get(record_field) == spec[spec_field],
                    f"{context}.{record_field} differs from frozen identity",
                )
            _require(
                _source_identity_sha256(record.get("source_tensors"), context)
                == spec["sources_identity_sha256"].lower(),
                f"{context} source identity differs",
            )
            expected_position = capture_offset + token_index
            expected_absolute = len(prompt) + len(replay) + token_index
            for field, expected in (
                ("sample_id", manifest["sample_id"]),
                ("sequence_id", manifest["sequence_id"]),
                ("prompt_domain", manifest["prompt_domain"]),
                ("token_position", expected_position),
                ("absolute_position", expected_absolute),
                ("context_length", expected_absolute + 1),
                ("token_id", committed[token_index]),
            ):
                _require(record.get(field) == expected, f"{context}.{field} differs")
            offset = record.get("payload_offset")
            length = record.get("payload_length")
            payload_sha = record.get("payload_sha256")
            _require(record.get("payload_file") == "tensors.bin", f"{context} payload file differs")
            _require(isinstance(offset, int) and offset == previous_end, f"{context} offset is not contiguous")
            _require(isinstance(length, int) and length > 0, f"{context} length invalid")
            _require(record.get("byte_count") == length, f"{context} byte count differs")
            _require(offset + length <= binary_size, f"{context} exceeds payload file")
            _require(
                isinstance(payload_sha, str)
                and SHA256_PATTERN.fullmatch(payload_sha.lower()) is not None,
                f"{context} payload SHA invalid",
            )
            payload_stream.seek(offset)
            payload = payload_stream.read(length)
            _require(len(payload) == length, f"{context} payload is truncated")
            _require(_sha256_bytes(payload) == payload_sha.lower(), f"{context} payload SHA differs")
            previous_end = offset + length
            observed_per_ordinal[local] += 1
            line_count += 1
            if role in RETAINED_ROLE_SET:
                dtype = _record_dtype(record["dtype"], context)
                shape = _as_int_list(record["shape"], f"{context}.shape")
                strides = _as_int_list(record["byte_strides"], f"{context}.byte_strides")
                values = _payload_array(payload, dtype, shape, strides, context)
                key = (expected_position, role)
                _require(key not in selected, f"duplicate retained boundary {key}")
                identity = (
                    local,
                    record["name"],
                    record["operation"],
                    record["dtype"],
                    tuple(shape),
                    tuple(strides),
                    spec["sources_identity_sha256"],
                    record["token_id"],
                    record["absolute_position"],
                    record["context_length"],
                )
                selected[key] = ArrayRecord(
                    token_position=expected_position,
                    token_id=record["token_id"],
                    semantic_role=role,
                    local_graph_ordinal=local,
                    identity=identity,
                    values=values,
                    payload_sha256=payload_sha.lower(),
                )
    _require(previous_end == binary_size, f"unindexed bytes remain in {binary_name}")
    expected_total = (
        len(RETAINED_ROLES) * len(committed)
        if retained_only
        else len(specs) * len(committed)
    )
    _require(line_count == expected_total, f"{index_name} record count differs")
    for ordinal, spec in specs.items():
        expected = len(committed) if (not retained_only or spec["semantic_role"] in RETAINED_ROLE_SET) else 0
        _require(
            observed_per_ordinal[ordinal] == expected,
            f"{index_name} multiplicity differs at ordinal {ordinal}",
        )
    expected_keys = {
        (capture_offset + token_index, role)
        for token_index in range(len(committed))
        for role in RETAINED_ROLES
    }
    _require(selected.keys() == expected_keys, f"{index_name} retained boundary set differs")
    return selected


def _load_direct_logits(
    root: Path, manifest: Mapping[str, Any]
) -> tuple[dict[int, ArrayRecord], tuple[int, ...]]:
    index_path = root / "final_logits.jsonl"
    binary_path = root / "final_logits.f32"
    committed = _as_int_list(manifest["committed_token_ids"], "committed_token_ids")
    capture_offset = manifest["capture_token_offset"]
    prompt = _as_int_list(manifest["prompt_token_ids"], "prompt_token_ids")
    replay = _as_int_list(manifest["resume_replay_token_ids"], "resume_replay_token_ids")
    declared_hashes = manifest.get("final_logits_raw_f32_sha256")
    _require(isinstance(declared_hashes, list), "direct-logit SHA list absent")
    result: dict[int, ArrayRecord] = {}
    greedy: list[int] = []
    previous_end = 0
    with index_path.open("r", encoding="utf-8") as index_stream, binary_path.open("rb") as payload_stream:
        lines = list(index_stream)
        _require(len(lines) == len(committed), "direct-logit record count differs")
        _require(len(declared_hashes) == len(committed), "direct-logit SHA count differs")
        for token_index, line in enumerate(lines):
            context = f"final_logits.jsonl:{token_index + 1}"
            _require(line.endswith("\n"), f"{context} lacks newline")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise RetainedEquivalenceError(f"invalid {context}: {error}") from error
            expected_position = capture_offset + token_index
            expected_absolute = len(prompt) + len(replay) + token_index
            for field, expected in (
                ("sample_id", manifest["sample_id"]),
                ("sequence_id", manifest["sequence_id"]),
                ("token_position", expected_position),
                ("absolute_position", expected_absolute),
                ("token_id", committed[token_index]),
                ("dtype", "F32"),
                ("shape", [VOCABULARY_ROWS]),
                ("byte_strides", [4]),
                ("payload_file", "final_logits.f32"),
            ):
                _require(record.get(field) == expected, f"{context}.{field} differs")
            offset = record.get("payload_offset")
            length = record.get("payload_length")
            payload_sha = record.get("payload_sha256")
            _require(offset == previous_end, f"{context} offset is not contiguous")
            _require(length == VOCABULARY_ROWS * 4, f"{context} length differs")
            _require(
                isinstance(payload_sha, str)
                and payload_sha.lower() == declared_hashes[token_index],
                f"{context} SHA differs from manifest",
            )
            payload_stream.seek(offset)
            payload = payload_stream.read(length)
            _require(len(payload) == length, f"{context} payload is truncated")
            _require(_sha256_bytes(payload) == payload_sha.lower(), f"{context} payload SHA differs")
            values = np.frombuffer(payload, dtype="<f4").copy()
            _require(bool(np.all(np.isfinite(values))), f"{context} contains non-finite logits")
            result[expected_position] = ArrayRecord(
                token_position=expected_position,
                token_id=committed[token_index],
                semantic_role="final_logits",
                local_graph_ordinal=-1,
                identity=(record["token_id"], record["absolute_position"]),
                values=values,
                payload_sha256=payload_sha.lower(),
            )
            greedy.append(int(np.argmax(values)))
            previous_end = offset + length
    _require(previous_end == binary_path.stat().st_size, "unindexed direct-logit bytes remain")
    return result, tuple(greedy)


def load_run(root: Path, expected_mode: str) -> LoadedRun:
    root = root.resolve()
    manifest, raw_files, manifest_sha, controlled = _validate_manifest(root, expected_mode)
    retained = _load_tensor_stream(
        root,
        manifest,
        index_name="retained_reference/tensors.jsonl",
        binary_name="retained_reference/tensors.bin",
        retained_only=True,
    )
    callback: dict[tuple[int, str], ArrayRecord] = {}
    if expected_mode == "capture":
        callback = _load_tensor_stream(
            root,
            manifest,
            index_name="tensors.jsonl",
            binary_name="tensors.bin",
            retained_only=False,
        )
    direct_logits, greedy = _load_direct_logits(root, manifest)
    identity_sha = _canonical_json_sha256(_normalized_identity(manifest))
    return LoadedRun(
        root=root,
        mode=expected_mode,
        manifest=manifest,
        manifest_sha256=manifest_sha,
        raw_files=raw_files,
        identity_sha256=identity_sha,
        retained=retained,
        callback=callback,
        direct_logits=direct_logits,
        committed_token_ids=tuple(manifest["committed_token_ids"]),
        greedy_token_ids=greedy,
        controlled_test=controlled,
    )


def _ordered_float_bits(values: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(values)
    if contiguous.dtype == np.dtype("<f2"):
        unsigned = contiguous.view(np.uint16)
        sign = np.uint16(1 << 15)
    elif contiguous.dtype == np.dtype("<f4"):
        unsigned = contiguous.view(np.uint32)
        sign = np.uint32(1 << 31)
    elif contiguous.dtype == np.dtype("<f8"):
        unsigned = contiguous.view(np.uint64)
        sign = np.uint64(1 << 63)
    else:
        raise RetainedEquivalenceError(f"ULP unsupported dtype: {contiguous.dtype}")
    return np.where((unsigned & sign) != 0, ~unsigned, unsigned | sign)


def _quantile_int(values: np.ndarray, probability: float) -> int:
    if values.size == 0:
        return 0
    ordered = np.sort(values.reshape(-1))
    index = int(math.ceil(probability * ordered.size) - 1)
    return int(ordered[max(0, min(index, ordered.size - 1))])


def _comparison(
    name: str,
    role: str,
    left_records: Sequence[ArrayRecord],
    right_records: Sequence[ArrayRecord],
    *,
    require_identity: bool,
) -> Comparison:
    _require(len(left_records) == len(right_records) and left_records, f"{name}/{role} records differ")
    left_arrays: list[np.ndarray] = []
    right_arrays: list[np.ndarray] = []
    for left, right in zip(left_records, right_records, strict=True):
        _require(left.token_position == right.token_position, f"{name}/{role} position differs")
        _require(left.token_id == right.token_id, f"{name}/{role} token differs")
        if require_identity:
            _require(left.identity == right.identity, f"{name}/{role} tensor identity differs")
        left_value = np.asarray(left.values)
        right_value = np.asarray(right.values)
        _require(left_value.dtype == right_value.dtype, f"{name}/{role} dtype differs")
        _require(left_value.size == right_value.size, f"{name}/{role} value count differs")
        if require_identity:
            _require(left_value.shape == right_value.shape, f"{name}/{role} shape differs")
        left_arrays.append(left_value.reshape(-1))
        right_arrays.append(right_value.reshape(-1))
    left = np.concatenate(left_arrays)
    right = np.concatenate(right_arrays)
    finite_left = np.isfinite(left)
    finite_right = np.isfinite(right)
    _require(bool(np.all(finite_left) and np.all(finite_right)), f"{name}/{role} is non-finite")
    raw_left = np.ascontiguousarray(left).view(np.uint8).reshape(left.size, left.dtype.itemsize)
    raw_right = np.ascontiguousarray(right).view(np.uint8).reshape(right.size, right.dtype.itemsize)
    exact = np.all(raw_left == raw_right, axis=1)
    left64 = left.astype(np.float64)
    right64 = right.astype(np.float64)
    absolute = np.abs(left64 - right64)
    relative = absolute / np.maximum(np.abs(left64), np.finfo(np.float64).tiny)
    ordered_left = _ordered_float_bits(left).reshape(-1)
    ordered_right = _ordered_float_bits(right).reshape(-1)
    if ordered_left.dtype == np.uint64:
        ulps = np.fromiter(
            (abs(int(a) - int(b)) for a, b in zip(ordered_left, ordered_right, strict=True)),
            dtype=object,
            count=ordered_left.size,
        )
    else:
        ulps = np.where(
            ordered_left >= ordered_right,
            ordered_left - ordered_right,
            ordered_right - ordered_left,
        ).astype(np.uint64)
    return Comparison(
        comparison=name,
        semantic_role=role,
        positions=len(left_records),
        values=int(left.size),
        dtype=left.dtype.str,
        exact_match_fraction=float(np.mean(exact)),
        absolute_error_mean=float(np.mean(absolute)),
        absolute_error_p50=float(np.quantile(absolute, 0.50)),
        absolute_error_p90=float(np.quantile(absolute, 0.90)),
        absolute_error_p99=float(np.quantile(absolute, 0.99)),
        absolute_error_max=float(np.max(absolute)),
        relative_error_p50=float(np.quantile(relative, 0.50)),
        relative_error_p90=float(np.quantile(relative, 0.90)),
        relative_error_p99=float(np.quantile(relative, 0.99)),
        relative_error_max=float(np.max(relative)),
        ulp_p50=_quantile_int(ulps, 0.50),
        ulp_p90=_quantile_int(ulps, 0.90),
        ulp_p99=_quantile_int(ulps, 0.99),
        ulp_max=int(max(ulps.reshape(-1))),
        finite_fraction_left=float(np.mean(finite_left)),
        finite_fraction_right=float(np.mean(finite_right)),
        exact_pass=bool(np.all(exact)),
    )


def compare_runs(disabled: LoadedRun, enabled: LoadedRun) -> dict[str, Any]:
    _require(disabled.mode == "disabled" and enabled.mode == "capture", "arm modes differ")
    _require(disabled.identity_sha256 == enabled.identity_sha256, "input/map/model/build identity differs")
    _require(disabled.committed_token_ids == enabled.committed_token_ids, "committed tokens differ")
    positions = sorted(position for position, role in disabled.retained if role == RETAINED_ROLES[0])
    comparisons: list[Comparison] = []
    for role in RETAINED_ROLES:
        disabled_records = [disabled.retained[(position, role)] for position in positions]
        enabled_retained = [enabled.retained[(position, role)] for position in positions]
        enabled_callback = [enabled.callback[(position, role)] for position in positions]
        comparisons.append(
            _comparison(
                "disabled_retained_vs_enabled_retained",
                role,
                disabled_records,
                enabled_retained,
                require_identity=True,
            )
        )
        comparisons.append(
            _comparison(
                "enabled_retained_vs_enabled_cb_eval",
                role,
                enabled_retained,
                enabled_callback,
                require_identity=True,
            )
        )
    disabled_direct = [disabled.direct_logits[position] for position in positions]
    enabled_direct = [enabled.direct_logits[position] for position in positions]
    disabled_retained_logits = [
        disabled.retained[(position, "final_logits")] for position in positions
    ]
    enabled_retained_logits = [
        enabled.retained[(position, "final_logits")] for position in positions
    ]
    comparisons.extend(
        (
            _comparison(
                "disabled_direct_vs_enabled_direct",
                "final_logits",
                disabled_direct,
                enabled_direct,
                require_identity=False,
            ),
            _comparison(
                "disabled_direct_vs_disabled_retained",
                "final_logits",
                disabled_direct,
                disabled_retained_logits,
                require_identity=False,
            ),
            _comparison(
                "enabled_direct_vs_enabled_retained",
                "final_logits",
                enabled_direct,
                enabled_retained_logits,
                require_identity=False,
            ),
        )
    )
    committed_match = disabled.committed_token_ids == enabled.committed_token_ids
    greedy_match = disabled.greedy_token_ids == enabled.greedy_token_ids
    all_exact = all(item.exact_pass for item in comparisons)
    controlled = disabled.controlled_test or enabled.controlled_test
    scientific_authorized = all_exact and committed_match and greedy_match and not controlled
    return {
        "schema": "rankbounds-retained-output-equivalence-v1",
        "status": "pass" if all_exact and committed_match and greedy_match else "failed",
        "evidence_grade": "instrumentation_equivalence",
        "scientific_use_authorized": scientific_authorized,
        "controlled_test": controlled,
        "internal_reference_mechanism": MECHANISM,
        "replay_input_capture_status": "blocked_callback_invisible_inputs_not_supplied_by_retention",
        "input_identity_sha256": disabled.identity_sha256,
        "callback_disabled_manifest_sha256": disabled.manifest_sha256,
        "callback_enabled_manifest_sha256": enabled.manifest_sha256,
        "callback_disabled_committed_token_ids": list(disabled.committed_token_ids),
        "callback_enabled_committed_token_ids": list(enabled.committed_token_ids),
        "callback_disabled_greedy_token_ids": list(disabled.greedy_token_ids),
        "callback_enabled_greedy_token_ids": list(enabled.greedy_token_ids),
        "committed_token_ids_match": committed_match,
        "greedy_token_ids_match": greedy_match,
        "full_logits_compared": True,
        "retained_roles": list(RETAINED_ROLES),
        "comparison_count": len(comparisons),
        "comparisons": [asdict(item) for item in comparisons],
    }


def _write_outputs(output_directory: Path, result: Mapping[str, Any]) -> None:
    output_directory.mkdir(parents=True, exist_ok=False)
    json_path = output_directory / "retained_output_equivalence.json"
    csv_path = output_directory / "retained_output_equivalence.csv"
    markdown_path = output_directory / "RETAINED_OUTPUT_EQUIVALENCE.md"
    json_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    comparisons = result["comparisons"]
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    rows = [
        "# Retained-output instrumentation equivalence",
        "",
        f"- Status: **{result['status']}**",
        f"- Scientific use authorized: **{str(result['scientific_use_authorized']).lower()}**",
        f"- Committed tokens match: {str(result['committed_token_ids_match']).lower()}",
        f"- Greedy tokens match: {str(result['greedy_token_ids_match']).lower()}",
        f"- Comparisons: {result['comparison_count']}",
        "- Replay input capture: blocked; retention does not supply callback-invisible inputs.",
        "",
        "| Comparison | Role | Exact fraction | Abs max | Rel max | ULP max | Pass |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for item in comparisons:
        rows.append(
            f"| {item['comparison']} | {item['semantic_role']} | "
            f"{item['exact_match_fraction']:.9f} | {item['absolute_error_max']:.9g} | "
            f"{item['relative_error_max']:.9g} | {item['ulp_max']} | "
            f"{str(item['exact_pass']).lower()} |"
        )
    markdown_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def run_audit(
    callback_disabled: Path,
    callback_enabled: Path,
    output_directory: Path,
    *,
    allow_controlled_test: bool = False,
) -> dict[str, Any]:
    disabled = load_run(callback_disabled, "disabled")
    enabled = load_run(callback_enabled, "capture")
    if disabled.controlled_test or enabled.controlled_test:
        _require(allow_controlled_test, "controlled fixtures require explicit authorization")
    result = compare_runs(disabled, enabled)
    _write_outputs(output_directory, result)
    return result


def _write_failure(output_directory: Path, error: BaseException) -> None:
    try:
        output_directory.mkdir(parents=True, exist_ok=False)
        (output_directory / "retained_output_equivalence_failure.json").write_text(
            json.dumps(
                {
                    "schema": "rankbounds-retained-output-equivalence-failure-v1",
                    "status": "failed",
                    "scientific_use_authorized": False,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--callback-disabled", required=True, type=Path)
    parser.add_argument("--callback-enabled", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--allow-controlled-test", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        result = run_audit(
            arguments.callback_disabled,
            arguments.callback_enabled,
            arguments.output_directory,
            allow_controlled_test=arguments.allow_controlled_test,
        )
    except Exception as error:
        _write_failure(arguments.output_directory, error)
        print(f"retained-output equivalence: ERROR: {error}", file=sys.stderr)
        return 1
    print(
        "retained-output equivalence: "
        f"{result['status']}; scientific_use_authorized="
        f"{str(result['scientific_use_authorized']).lower()}"
    )
    return 0 if result["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Authenticate and assemble ``llama-ranktrace-raw-v1`` captures.

The C++ callback tool intentionally writes a simple JSONL + binary
intermediate.  This module is the semantic boundary: it verifies every payload,
normalizes GGML's dimension-0-fastest layout into the v2 array contract, and
refuses scientific assembly until callback equivalence is explicitly passing.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .trace_v2 import (
    AUTHORITATIVE_MODEL_SHA256,
    QWEN_GEOMETRY,
    TraceWriter,
    sha256_file,
)


RAW_FORMAT = "llama-ranktrace-raw-v1"
PINNED_LLAMA_COMMIT = "0e4a0362239713ea95a6864a17a8de4b0ad90d62"

_GGML_DTYPES = {
    "f32": np.dtype("<f4"),
    "f16": np.dtype("<f2"),
    "i32": np.dtype("<i4"),
    "i16": np.dtype("<i2"),
    "i8": np.dtype("i1"),
    "u8": np.dtype("u1"),
    "f64": np.dtype("<f8"),
}

_COMPACT_ROLES = (
    "x_gu",
    "selected_experts",
    "routing_weights",
    "x_down",
)
_CALIBRATION_ROLES = (
    "gate_reference",
    "up_reference",
    "swiglu_reference",
    "down_reference",
    "aggregate_reference",
)


@dataclass(frozen=True, slots=True)
class AssemblyContract:
    """Semantics confirmed after graph enumeration and source inspection."""

    callback_comparison: Mapping[str, object]
    routing_weight_normalization_scaling_point: str
    gate_up_fusion_semantics: str
    swiglu_materialization_semantics: str
    down_reduction_semantics: str
    target_output_dtype: str
    build_flags: tuple[str, ...]

    def validate(self, *, scientific: bool) -> None:
        fields = (
            self.routing_weight_normalization_scaling_point,
            self.gate_up_fusion_semantics,
            self.swiglu_materialization_semantics,
            self.down_reduction_semantics,
        )
        if any(not value.strip() for value in fields):
            raise ValueError("assembly semantics must be explicit and nonempty")
        if np.dtype(self.target_output_dtype) not in (
            np.dtype(np.float16),
            np.dtype(np.float32),
        ):
            raise ValueError("target output dtype must be float16 or float32")
        comparison = dict(self.callback_comparison)
        if scientific and comparison.get("status") != "pass":
            raise ValueError(
                "scientific v2 assembly requires passing callback equivalence"
            )
        if int(comparison.get("dropped_records", 0)) != 0:
            raise ValueError("callback comparison reports dropped records")


@dataclass(frozen=True, slots=True)
class RawTensorRecord:
    metadata: Mapping[str, object]
    payload: bytes

    @property
    def semantic_role(self) -> str:
        return str(self.metadata["semantic_role"])

    @property
    def token_position(self) -> int:
        return int(self.metadata["token_position"])

    @property
    def layer(self) -> int | None:
        value = self.metadata.get("layer")
        return None if value is None else int(value)


@dataclass(frozen=True, slots=True)
class RawCapture:
    directory: Path
    manifest: Mapping[str, object]
    records: tuple[RawTensorRecord, ...]
    manifest_sha256: str
    metadata_sha256: str
    payload_sha256: str


def _validate_file_declaration(
    manifest: Mapping[str, object],
    name: str,
    path: Path,
) -> None:
    declarations = manifest.get("output_files")
    entry: object | None = None
    if isinstance(declarations, Mapping):
        entry = declarations.get(name)
    elif declarations is not None:
        raise ValueError("raw output_files declaration is not a mapping")
    if entry is None:
        raw_files = manifest.get("raw_files")
        if not isinstance(raw_files, list):
            raise ValueError(f"raw manifest misses output file declaration {name}")
        matches = [
            item
            for item in raw_files
            if isinstance(item, Mapping) and item.get("path") == name
        ]
        if len(matches) != 1:
            raise ValueError(f"raw manifest misses unique declaration for {name}")
        entry = matches[0]
    if not isinstance(entry, Mapping):
        raise ValueError(f"invalid raw output declaration for {name}")
    actual_bytes = path.stat().st_size
    actual_hash = sha256_file(path)
    if int(entry.get("bytes", -1)) != actual_bytes:
        raise ValueError(f"raw output byte-size mismatch for {name}")
    if str(entry.get("sha256", "")).lower() != actual_hash:
        raise ValueError(f"raw output checksum mismatch for {name}")


def load_raw_capture(
    directory: str | Path,
    *,
    require_tool_hash_verification: bool,
    expected_model_sha256: str = AUTHORITATIVE_MODEL_SHA256,
) -> RawCapture:
    root = Path(directory).resolve()
    manifest_path = root / "manifest.json"
    metadata_path = root / "tensors.jsonl"
    payload_path = root / "tensors.bin"
    for path in (manifest_path, metadata_path, payload_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != RAW_FORMAT or manifest.get("mode") != "capture":
        raise ValueError("raw capture manifest has wrong format or mode")
    if manifest.get("scientific_trace_format") is not False:
        raise ValueError("raw intermediate must not claim scientific v2 status")
    if str(manifest.get("llama_cpp_commit")) != PINNED_LLAMA_COMMIT:
        raise ValueError("raw capture uses the wrong llama.cpp commit")
    expected = expected_model_sha256.lower()
    observed = manifest.get("observed_model_sha256")
    if str(manifest.get("expected_model_sha256", "")).lower() != expected:
        raise ValueError("raw capture expected the wrong model SHA-256")
    if observed is not None and str(observed).lower() != expected:
        raise ValueError("raw capture observed the wrong model SHA-256")
    if require_tool_hash_verification and (
        observed is None
        or manifest.get("model_sha256_verified_by_tool") is not True
    ):
        raise ValueError("raw capture did not verify the model SHA itself")
    policy = manifest.get("model_open_policy", {})
    if not isinstance(policy, Mapping) or policy != {
        "read_only": True,
        "mmap": True,
        "mlock": False,
    }:
        raise ValueError("raw capture model-open policy is unsafe")
    execution = manifest.get("execution", {})
    if (
        not isinstance(execution, Mapping)
        or execution.get("teacher_forced") is not True
        or execution.get("free_generation") is not False
        or execution.get("warmup") is not False
        or int(execution.get("n_batch", 0)) != 1
        or int(execution.get("n_ubatch", 0)) != 1
    ):
        raise ValueError("raw capture execution policy is not teacher-forced b1")
    queue = manifest.get("queue", {})
    if not isinstance(queue, Mapping) or int(
        queue.get("dropped_record_count", -1)
    ) != 0:
        raise ValueError("raw capture dropped records")

    _validate_file_declaration(manifest, "tensors.jsonl", metadata_path)
    _validate_file_declaration(manifest, "tensors.bin", payload_path)
    binary_size = payload_path.stat().st_size
    records: list[RawTensorRecord] = []
    seen_payloads: set[tuple[int, int]] = set()
    with payload_path.open("rb") as binary:
        with metadata_path.open("r", encoding="utf-8") as metadata:
            for line_number, line in enumerate(metadata, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid raw tensor JSON on line {line_number}"
                    ) from exc
                offset = int(entry.get("payload_offset", -1))
                length = int(entry.get("payload_length", -1))
                if offset < 0 or length < 0 or offset + length > binary_size:
                    raise ValueError(
                        f"raw payload bounds invalid on line {line_number}"
                    )
                interval = (offset, length)
                if interval in seen_payloads:
                    raise ValueError(f"duplicate raw payload on line {line_number}")
                seen_payloads.add(interval)
                binary.seek(offset)
                payload = binary.read(length)
                actual = hashlib.sha256(payload).hexdigest()
                if actual != str(entry.get("payload_sha256", "")).lower():
                    raise ValueError(
                        f"raw payload checksum mismatch on line {line_number}"
                    )
                records.append(RawTensorRecord(entry, payload))
    if len(records) != int(manifest.get("records_written", -1)):
        raise ValueError("raw record count differs from manifest")
    if sum(len(record.payload) for record in records) != int(
        manifest.get("payload_bytes_written", -1)
    ):
        raise ValueError("raw payload byte count differs from manifest")
    return RawCapture(
        directory=root,
        manifest=manifest,
        records=tuple(records),
        manifest_sha256=sha256_file(manifest_path),
        metadata_sha256=sha256_file(metadata_path),
        payload_sha256=sha256_file(payload_path),
    )


def _raw_array(record: RawTensorRecord) -> np.ndarray:
    dtype_name = str(record.metadata.get("dtype", "")).lower()
    try:
        dtype = _GGML_DTYPES[dtype_name]
    except KeyError as exc:
        raise ValueError(f"unsupported captured GGML dtype {dtype_name!r}") from exc
    raw_shape = tuple(int(value) for value in record.metadata["shape"])
    raw_strides = tuple(int(value) for value in record.metadata["byte_strides"])
    if len(raw_shape) != 4 or len(raw_strides) != 4:
        raise ValueError("raw tensor must declare four GGML dimensions/strides")
    if any(value <= 0 for value in raw_shape):
        raise ValueError("raw tensor shape must be positive")
    required = sum(
        (raw_shape[index] - 1) * raw_strides[index] for index in range(4)
    ) + dtype.itemsize
    if required > len(record.payload):
        raise ValueError("raw payload is too short for declared strided tensor")
    view = np.ndarray(
        shape=raw_shape,
        dtype=dtype,
        buffer=record.payload,
        strides=raw_strides,
    )
    squeezed = np.squeeze(view)
    return np.asarray(squeezed)


def semantic_array(
    record: RawTensorRecord,
    *,
    geometry: Mapping[str, int],
) -> np.ndarray:
    role = record.semantic_role
    raw = _raw_array(record)
    active = int(geometry["experts_per_token"])
    hidden = int(geometry["hidden_size"])
    expert = int(geometry["expert_size"])
    vectors = {
        "x_gu": hidden,
        "selected_experts": active,
        "routing_weights": active,
        "aggregate_reference": hidden,
    }
    matrices = {
        "x_down": (active, expert),
        "gate_reference": (active, expert),
        "up_reference": (active, expert),
        "swiglu_reference": (active, expert),
        "down_reference": (active, hidden),
    }
    if role == "final_logits":
        if raw.ndim != 1:
            raise ValueError("final logits must contain one committed-token vector")
        return np.ascontiguousarray(raw)
    if role in vectors:
        if raw.shape != (vectors[role],):
            raise ValueError(
                f"{role} raw shape {raw.shape}, expected {(vectors[role],)}"
            )
        return np.ascontiguousarray(raw)
    if role in matrices:
        semantic_shape = matrices[role]
        # GGML stores ne[0] (projection output width) fastest, while v2 uses
        # selected expert as the first semantic axis.
        if raw.shape != (semantic_shape[1], semantic_shape[0]):
            raise ValueError(
                f"{role} raw shape {raw.shape}, expected "
                f"{(semantic_shape[1], semantic_shape[0])}"
            )
        return np.ascontiguousarray(raw.T)
    raise ValueError(f"record role {role!r} is not a v2 semantic tensor")


def _string_array(values: Iterable[str]) -> np.ndarray:
    materialized = tuple(map(str, values))
    width = max(1, *(len(value) for value in materialized))
    return np.asarray(materialized, dtype=f"<U{width}")


def assemble_raw_capture(
    raw: RawCapture,
    output_directory: str | Path,
    *,
    capture_mode: str,
    contract: AssemblyContract,
    geometry: Mapping[str, int] = QWEN_GEOMETRY,
    scientific: bool,
) -> Path:
    contract.validate(scientific=scientific)
    if capture_mode not in {"compact", "calibration_full"}:
        raise ValueError("capture_mode must be compact or calibration_full")
    required_roles = set(_COMPACT_ROLES)
    if capture_mode == "calibration_full":
        required_roles.update(_CALIBRATION_ROLES)
    captured_roles = set(required_roles)
    if capture_mode == "calibration_full":
        # x_down and swiglu_reference name the same backend tensor.  The strict
        # callback maps one exact tensor name to one payload/role, so capture it
        # once as x_down and create a byte-identical v2 alias below.
        captured_roles.remove("swiglu_reference")
    records_by_key: dict[tuple[int, int], dict[str, RawTensorRecord]] = {}
    graph_names: dict[str, set[str]] = {}
    operations: dict[str, set[str]] = {}
    for record in raw.records:
        role = record.semantic_role
        if role not in captured_roles and role != "final_logits":
            continue
        layer = record.layer
        if role == "final_logits":
            continue
        if layer is None:
            raise ValueError(f"semantic role {role} lacks layer association")
        key = (record.token_position, layer)
        group = records_by_key.setdefault(key, {})
        if role in group:
            raise ValueError(f"duplicate semantic role {role} for {key}")
        group[role] = record
        graph_names.setdefault(role, set()).add(str(record.metadata["name"]))
        operations.setdefault(role, set()).add(
            str(record.metadata.get("operation", ""))
        )
    if not records_by_key:
        raise ValueError("raw capture contains no semantic layer records")
    expected_layers = set(range(int(geometry["layers"])))
    token_positions = sorted({token for token, _ in records_by_key})
    for token in token_positions:
        layers = {layer for position, layer in records_by_key if position == token}
        if layers != expected_layers:
            raise ValueError(
                f"committed token {token} layer coverage differs: "
                f"missing={sorted(expected_layers - layers)}"
            )
    for key, roles in records_by_key.items():
        missing = captured_roles - roles.keys()
        if missing:
            raise ValueError(f"semantic record {key} misses {sorted(missing)}")
    if capture_mode == "calibration_full":
        graph_names["swiglu_reference"] = set(graph_names["x_down"])
        operations["swiglu_reference"] = set(operations["x_down"])

    ordered_keys = sorted(records_by_key)
    converted: dict[str, list[np.ndarray]] = {
        role: [] for role in sorted(required_roles)
    }
    sample_ids: list[str] = []
    sequence_ids: list[str] = []
    prompt_domains: list[str] = []
    context_lengths: list[int] = []
    layers: list[int] = []
    positions: list[int] = []
    for token, layer in ordered_keys:
        roles = records_by_key[(token, layer)]
        first = next(iter(roles.values())).metadata
        sample_ids.append(str(first["sample_id"]))
        sequence_ids.append(str(first["sequence_id"]))
        prompt_domains.append(str(first["prompt_domain"]))
        context_lengths.append(int(first["context_length"]))
        positions.append(token)
        layers.append(layer)
        for role in converted:
            source_role = "x_down" if role == "swiglu_reference" else role
            converted[role].append(
                semantic_array(roles[source_role], geometry=geometry)
            )
    arrays: dict[str, np.ndarray] = {
        "sample_id": _string_array(sample_ids),
        "sequence_id": _string_array(sequence_ids),
        "token_position": np.asarray(positions, dtype=np.int64),
        "prompt_domain": _string_array(prompt_domains),
        "context_length": np.asarray(context_lengths, dtype=np.int64),
        "layer": np.asarray(layers, dtype=np.int16),
    }
    arrays.update(
        {
            role: np.stack(values, axis=0)
            for role, values in converted.items()
        }
    )
    if capture_mode == "calibration_full":
        checksums = tuple(
            map(str, raw.manifest.get("final_logits_raw_f32_sha256", ()))
        )
        committed = tuple(
            map(int, raw.manifest.get("committed_token_ids", ()))
        )
        if len(checksums) != len(committed):
            raise ValueError("raw final checksum count differs from committed tokens")
        if len(checksums) != len(token_positions):
            raise ValueError("raw final checksum count differs from token positions")
        checksum_by_position = {
            token_positions[index]: checksum
            for index, checksum in enumerate(checksums)
        }
        arrays["final_output_checksum"] = _string_array(
            checksum_by_position[position] for position in positions
        )

    raw_dtypes = {
        role: arrays[role].dtype.str for role in required_roles
    }
    raw_strides = {
        role: list(np.ascontiguousarray(arrays[role][0]).strides)
        for role in required_roles
    }
    dimensions = {
        role: list(arrays[role].shape[1:]) for role in required_roles
    }
    backend = {
        "llama_cpp_commit": str(raw.manifest["llama_cpp_commit"]),
        "build_flags": list(contract.build_flags),
        "cpu_backend": dict(raw.manifest.get("backend", {})).get(
            "cpu_description", "ggml-cpu"
        ),
        "gpu_backend": "disabled",
        "kernel_or_operation_identifiers": {
            role: sorted(values) for role, values in operations.items()
        },
        "graph_tensor_names": {
            role: sorted(values) for role, values in graph_names.items()
        },
        "callback_enabled_disabled_comparison": dict(
            contract.callback_comparison
        ),
        "used_for_timing": False,
        "raw_capture_manifest_sha256": raw.manifest_sha256,
        "raw_capture_metadata_sha256": raw.metadata_sha256,
        "raw_capture_payload_sha256": raw.payload_sha256,
    }
    semantics = {
        "target_output_dtype": np.dtype(
            contract.target_output_dtype
        ).name,
        "raw_array_dtypes": raw_dtypes,
        "raw_array_byte_strides": raw_strides,
        "dimensions": dimensions,
        "routing_weight_normalization_scaling_point": (
            contract.routing_weight_normalization_scaling_point
        ),
        "gate_up_fusion_semantics": contract.gate_up_fusion_semantics,
        "swiglu_materialization_semantics": (
            contract.swiglu_materialization_semantics
        ),
        "down_reduction_semantics": contract.down_reduction_semantics,
    }
    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    writer = TraceWriter(
        manifest_path,
        capture_mode=capture_mode,
        model_sha256=AUTHORITATIVE_MODEL_SHA256,
        model_path=str(raw.manifest["model_path"]),
        geometry=geometry,
        backend=backend,
        semantics=semantics,
    )
    sequence = str(raw.manifest["sequence_id"])
    writer.add_shard(f"{sequence}.npz", arrays)
    return writer.finalize()

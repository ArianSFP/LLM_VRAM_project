"""Fail-closed assembler for authenticated ``llama-ranktrace-raw-v1`` captures.

The Linux trace backend writes physical GGML tensor spans.  A span is not
necessarily a packed logical array: views can contain padding between axes.
This module authenticates the externally anchored manifest, every declared
raw file, every JSONL payload slice, and the tensor layout before exposing a
read-only NumPy array.  It never invents callback-invisible graph inputs.

The manifest SHA-256 is deliberately mandatory.  A checksum stored only in
the directory it purports to authenticate would not be a trust anchor.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import stat
from types import MappingProxyType
from typing import Any, Final, Mapping, Sequence

import numpy as np

from k2_trace_adapter import (
    GraphTensorIdentity,
    SourceIdentity,
    TensorMetadataRecord,
    TraceSchemaError,
    parse_tensor_metadata,
    source_identity_sha256,
    validate_tensor_metadata_records,
)


RAW_FORMAT: Final[str] = "llama-ranktrace-raw-v1"
REPLAY_INPUT_RECORD_SCHEMA: Final[str] = "rankbounds-k2-replay-input-record-v1"
REPLAY_INPUT_BYTES_PER_TOKEN: Final[int] = 5152
EXPECTED_MODEL_SHA256: Final[str] = (
    "d1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59"
)
EXPECTED_LLAMA_CPP_COMMIT: Final[str] = (
    "0e4a0362239713ea95a6864a17a8de4b0ad90d62"
)

# These values are inputs to layer-39 operations but are not callback outputs
# in the authenticated graph.  Metadata such as ``absolute_position`` is not a
# substitute for their exact payloads.
CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES: Final[tuple[str, ...]] = (
    "rope_position_input",
    "k_cache_write_indices",
    "v_cache_write_indices",
    "attention_kq_mask",
    "context_length",
)

_CONTEXT_LENGTH_DEFINITION: Final[str] = (
    "one_past_text_rope_position_for_single_sequence_teacher_forced_batch1"
)
_ATTENTION_KV_EXTENT: Final[int] = 256
_ATTENTION_KV_EXTENT_DEFINITION: Final[str] = (
    "allocated_attention_mask_and_kv_cache_extent_not_logical_context_length"
)

_REPLAY_INPUT_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "sample_id",
        "sequence_id",
        "prompt_domain",
        "token_position",
        "absolute_position",
        "context_length",
        "attention_kv_extent",
        "token_id",
        "semantic_role",
        "record_kind",
        "consumer_ordinals",
        "consumer_identities_sha256",
        "source_index",
        "source_name",
        "source_operation",
        "source_dtype",
        "source_shape",
        "source_byte_strides",
        "source_byte_count",
        "source_identity_sha256",
        "encoding",
        "definition",
        "expected_per_token",
        "payload_file",
        "payload_offset",
        "payload_length",
        "payload_sha256",
        "graph_sha256",
        "capture_map_sha256",
    }
)

_REPLAY_INPUT_CAPTURE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "records_per_token",
        "record_count",
        "payload_bytes_per_token",
        "total_payload_bytes",
        "semantic_roles",
        "jsonl_file",
        "jsonl_sha256",
        "jsonl_byte_count",
        "payload_file",
        "payload_sha256",
        "payload_byte_count",
        "context_encoding",
        "context_definition",
        "attention_kv_extent",
        "attention_kv_extent_definition",
        "rope_verifier_equality",
    }
)

_REPLAY_ROLE_LAYOUTS: Final[Mapping[str, tuple[str, tuple[int, int, int, int], tuple[int, int, int, int], int]]] = MappingProxyType(
    {
        "rope_position_input": ("i32", (4, 1, 1, 1), (4, 16, 16, 16), 16),
        "k_cache_write_indices": ("i64", (1, 1, 1, 1), (8, 8, 8, 8), 8),
        "v_cache_write_indices": ("i64", (512, 1, 1, 1), (8, 4096, 4096, 4096), 4096),
        "attention_kq_mask": ("f32", (256, 1, 1, 1), (4, 1024, 1024, 1024), 1024),
        "context_length": ("i64", (1, 1, 1, 1), (8, 8, 8, 8), 8),
    }
)

_REPLAY_CONSUMER_SIGNATURES: Final[Mapping[str, tuple[tuple[str, str], ...]]] = MappingProxyType(
    {
        "rope_position_input": (("Qcur-39", "ROPE"), ("Kcur-39", "ROPE")),
        "k_cache_write_indices": (("cache_k_l39 (view)", "SET_ROWS"),),
        "v_cache_write_indices": (("cache_v_l39 (reshaped) (view)", "SET_ROWS"),),
        "attention_kq_mask": (("kq_soft_max-39", "SOFT_MAX"),),
        "context_length": (
            ("cache_k_l39 (view)", "SET_ROWS"),
            ("cache_v_l39 (reshaped) (view)", "SET_ROWS"),
            ("kq_soft_max-39", "SOFT_MAX"),
        ),
    }
)

_REPLAY_SOURCE_NAMES: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {
        "rope_position_input": ("leaf_70", "NONE"),
        "k_cache_write_indices": ("leaf_74", "NONE"),
        "v_cache_write_indices": ("leaf_76", "NONE"),
        "attention_kq_mask": ("attn_inp_kq_mask", "NONE"),
        "context_length": ("ranktrace_context_length", "BACKEND_SCALAR"),
    }
)

_DTYPES: Final[Mapping[str, np.dtype[Any]]] = MappingProxyType(
    {
        "f16": np.dtype("<f2"),
        "f32": np.dtype("<f4"),
        "f64": np.dtype("<f8"),
        "i8": np.dtype("i1"),
        "i16": np.dtype("<i2"),
        "i32": np.dtype("<i4"),
        "i64": np.dtype("<i8"),
        "u8": np.dtype("u1"),
        "u16": np.dtype("<u2"),
        "u32": np.dtype("<u4"),
        "u64": np.dtype("<u8"),
    }
)

_MAX_MANIFEST_BYTES: Final[int] = 16 * 1024 * 1024
_MAX_METADATA_BYTES: Final[int] = 1024 * 1024 * 1024
_MAX_JSONL_LINE_BYTES: Final[int] = 32 * 1024 * 1024
_MAX_RECORDS: Final[int] = 2_000_000
_HASH_CHUNK_BYTES: Final[int] = 1024 * 1024


class RawCaptureAssemblyError(ValueError):
    """Raised whenever a raw capture cannot be authenticated unambiguously."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RawCaptureAssemblyError(message)


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
        f"{field} must be an integer >= {minimum}",
    )
    return int(value)


def _nonempty_text(value: Any, field: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{field} must be a non-empty string")
    return str(value)


def _sha256_text(value: Any, field: str) -> str:
    text = _nonempty_text(value, field).lower()
    _require(
        len(text) == 64 and all(character in "0123456789abcdef" for character in text),
        f"{field} must be a 64-character hexadecimal SHA-256",
    )
    return text


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while True:
            chunk = stream.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_link_or_reparse(path: Path) -> bool:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise RawCaptureAssemblyError(f"cannot stat capture path {path}: {exc}") from exc
    if stat.S_ISLNK(metadata.st_mode):
        return True
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(reparse_flag and getattr(metadata, "st_file_attributes", 0) & reparse_flag)


def _capture_root(directory: Path) -> Path:
    unresolved = Path(directory)
    _require(not _is_link_or_reparse(unresolved), f"capture root must not be a symlink/reparse point: {unresolved}")
    try:
        root = unresolved.resolve(strict=True)
    except OSError as exc:
        raise RawCaptureAssemblyError(f"capture root is unavailable: {unresolved}") from exc
    _require(root.is_dir(), f"capture root is not a directory: {root}")
    return root


def _regular_child(root: Path, relative_name: str) -> Path:
    relative = Path(relative_name)
    _require(
        bool(relative.parts)
        and not relative.is_absolute()
        and not relative.drive
        and all(part not in {"", ".", ".."} for part in relative.parts),
        f"capture path escapes or is not canonical: {relative_name!r}",
    )
    current = root
    for part in relative.parts:
        current = current / part
        _require(current.exists(), f"declared capture file is missing: {relative_name}")
        _require(
            not _is_link_or_reparse(current),
            f"capture path contains a symlink/reparse point: {relative_name}",
        )
    try:
        resolved = current.resolve(strict=True)
    except OSError as exc:
        raise RawCaptureAssemblyError(f"cannot resolve capture file {relative_name}: {exc}") from exc
    _require(root in resolved.parents, f"capture file escaped its directory: {relative_name}")
    _require(resolved.is_file(), f"capture path is not a regular file: {relative_name}")
    return resolved


def _strict_pairs(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RawCaptureAssemblyError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise RawCaptureAssemblyError(f"non-standard JSON numeric constant is forbidden: {value}")


def _strict_json(raw: bytes, context: str) -> Any:
    try:
        text = raw.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_strict_pairs,
            parse_constant=_reject_json_constant,
        )
    except RawCaptureAssemblyError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RawCaptureAssemblyError(f"invalid {context}: {exc}") from exc


def _read_manifest(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    _require(0 < size <= _MAX_MANIFEST_BYTES, "manifest size is outside the accepted bound")
    value = _strict_json(path.read_bytes(), "manifest JSON")
    _require(isinstance(value, dict), "manifest must be a JSON object")
    return value


def _read_jsonl(path: Path, *, label: str = "tensors.jsonl") -> list[dict[str, Any]]:
    size = path.stat().st_size
    _require(0 < size <= _MAX_METADATA_BYTES, f"{label} size is outside the accepted bound")
    records: list[dict[str, Any]] = []
    with path.open("rb", buffering=0) as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            _require(len(raw_line) <= _MAX_JSONL_LINE_BYTES, f"{label} line {line_number} is too large")
            _require(bool(raw_line.strip()), f"blank {label} line {line_number}")
            value = _strict_json(raw_line, f"{label} line {line_number}")
            _require(isinstance(value, dict), f"{label} line {line_number} must be an object")
            records.append(value)
            _require(len(records) <= _MAX_RECORDS, f"{label} has too many records")
    _require(bool(records), f"{label} contains no records")
    return records


def _dtype(dtype_name: str) -> np.dtype[Any]:
    try:
        return _DTYPES[dtype_name]
    except KeyError as exc:
        raise RawCaptureAssemblyError(
            f"unsupported raw tensor dtype {dtype_name!r}; no implicit quantized/BF16 decoder is allowed"
        ) from exc


@dataclass(frozen=True)
class _Layout:
    dtype: np.dtype[Any]
    shape: tuple[int, int, int, int]
    byte_strides: tuple[int, int, int, int]
    span_bytes: int


def _validated_layout(item: TensorMetadataRecord) -> _Layout:
    dtype = _dtype(item.identity.dtype)
    shape = item.identity.shape
    strides = item.identity.byte_strides
    _require(all(dimension > 0 for dimension in shape), f"empty tensor payload is unsupported for {item.semantic_role}")
    _require(all(stride > 0 for stride in strides), f"non-positive byte stride for {item.semantic_role}")
    _require(
        all(stride % dtype.itemsize == 0 for stride in strides),
        f"byte stride is not element-aligned for {item.semantic_role}",
    )

    # Prove that the affine address sets of active axes cannot alias.  This
    # accepts packed, permuted, and padded layouts, while conservatively
    # rejecting exotic layouts not covered by this sufficient proof.
    extent = dtype.itemsize
    active_axes = sorted(
        (axis for axis, dimension in enumerate(shape) if dimension > 1),
        key=lambda axis: (strides[axis], axis),
    )
    for axis in active_axes:
        stride = strides[axis]
        _require(
            stride >= extent,
            f"unsupported overlapping/non-affine byte-stride layout for {item.semantic_role}",
        )
        extent += (shape[axis] - 1) * stride

    span = dtype.itemsize + sum(
        (dimension - 1) * stride for dimension, stride in zip(shape, strides)
    )
    _require(span == extent, f"internal stride-span proof disagrees for {item.semantic_role}")
    _require(
        item.byte_count == span and item.payload_length == span,
        f"payload length does not equal the authenticated strided span for {item.semantic_role}",
    )
    return _Layout(dtype=dtype, shape=shape, byte_strides=strides, span_bytes=span)


def _sha256_slice(path: Path, offset: int, length: int) -> str:
    digest = hashlib.sha256()
    remaining = length
    with path.open("rb", buffering=0) as stream:
        stream.seek(offset)
        while remaining:
            chunk = stream.read(min(remaining, _HASH_CHUNK_BYTES))
            if not chunk:
                raise RawCaptureAssemblyError(f"short payload read from {path.name}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class CapturedArray:
    """Authenticated tensor descriptor with stride-aware, read-only loading."""

    metadata: TensorMetadataRecord
    sample_id: str
    prompt_domain: str
    absolute_position: int
    context_length: int
    token_id: int
    payload_path: Path
    dtype: np.dtype[Any]
    shape: tuple[int, int, int, int]
    byte_strides: tuple[int, int, int, int]
    axis_order: tuple[str, str, str, str] = ("ggml_ne0", "ggml_ne1", "ggml_ne2", "ggml_ne3")

    @property
    def token_position(self) -> int:
        return self.metadata.identity.token_position

    @property
    def local_graph_ordinal(self) -> int:
        return self.metadata.identity.local_graph_ordinal

    @property
    def semantic_role(self) -> str:
        return self.metadata.semantic_role

    def load(self) -> np.ndarray:
        """Re-authenticate this slice and materialize its logical GGML array."""

        path = self.payload_path
        _require(path.exists(), f"authenticated tensor payload disappeared: {path}")
        _require(not _is_link_or_reparse(path), f"tensor payload became a symlink/reparse point: {path}")
        metadata = self.metadata
        _require(
            metadata.payload_offset + metadata.payload_length <= path.stat().st_size,
            f"tensor payload became out of bounds for {self.semantic_role}",
        )
        with path.open("rb", buffering=0) as stream:
            stream.seek(metadata.payload_offset)
            payload = stream.read(metadata.payload_length)
        _require(len(payload) == metadata.payload_length, f"short tensor payload for {self.semantic_role}")
        _require(
            hashlib.sha256(payload).hexdigest() == metadata.payload_sha256,
            f"tensor payload SHA-256 changed for {self.semantic_role}",
        )
        try:
            physical = np.ndarray(
                shape=self.shape,
                dtype=self.dtype,
                buffer=payload,
                strides=self.byte_strides,
            )
        except (TypeError, ValueError) as exc:
            raise RawCaptureAssemblyError(f"cannot decode strided payload for {self.semantic_role}: {exc}") from exc
        values = np.array(physical, copy=True, order="C")
        if np.issubdtype(values.dtype, np.floating):
            _require(np.all(np.isfinite(values)), f"non-finite tensor payload for {self.semantic_role}")
        values.setflags(write=False)
        return values


@dataclass(frozen=True)
class CapturedReplayInput:
    """One authenticated callback-invisible replay input."""

    token_position: int
    absolute_position: int
    sequence_id: str
    semantic_role: str
    record_kind: str
    consumer_identities: tuple[tuple[int, str], ...]
    source_index: int | None
    source_identity: SourceIdentity | None
    source_identity_sha256: str | None
    encoding: str
    definition: str | None
    payload_path: Path
    payload_offset: int
    payload_length: int
    payload_sha256: str
    dtype: np.dtype[Any]
    shape: tuple[int, int, int, int]
    byte_strides: tuple[int, int, int, int]

    def load(self) -> np.ndarray:
        """Re-authenticate and decode the packed exact replay-input payload."""

        path = self.payload_path
        _require(path.exists(), f"authenticated replay-input payload disappeared: {path}")
        _require(
            not _is_link_or_reparse(path),
            f"replay-input payload became a symlink/reparse point: {path}",
        )
        _require(
            self.payload_offset + self.payload_length <= path.stat().st_size,
            f"replay-input payload became out of bounds for {self.semantic_role}",
        )
        with path.open("rb", buffering=0) as stream:
            stream.seek(self.payload_offset)
            payload = stream.read(self.payload_length)
        _require(
            len(payload) == self.payload_length,
            f"short replay-input payload for {self.semantic_role}",
        )
        _require(
            hashlib.sha256(payload).hexdigest() == self.payload_sha256,
            f"replay-input payload SHA-256 changed for {self.semantic_role}",
        )
        try:
            physical = np.ndarray(
                shape=self.shape,
                dtype=self.dtype,
                buffer=payload,
                strides=self.byte_strides,
            )
        except (TypeError, ValueError) as exc:
            raise RawCaptureAssemblyError(
                f"cannot decode replay-input payload for {self.semantic_role}: {exc}"
            ) from exc
        values = np.array(physical, copy=True, order="C")
        if self.semantic_role == "attention_kq_mask":
            _require(
                not np.any(np.isnan(values)) and not np.any(values == np.inf),
                "attention KQ mask contains NaN or +inf",
            )
        elif np.issubdtype(values.dtype, np.floating):
            _require(
                np.all(np.isfinite(values)),
                f"non-finite replay-input payload for {self.semantic_role}",
            )
        values.setflags(write=False)
        return values

    def load_context_length(self) -> int:
        _require(
            self.semantic_role == "context_length",
            "context-length scalar requested from a different replay-input role",
        )
        values = self.load()
        _require(values.dtype == np.dtype("<i8") and values.size == 1, "context length is not exact i64-LE")
        return int(values.reshape(-1)[0])


@dataclass(frozen=True)
class AssembledRawCapture:
    """Authenticated callback arrays plus an explicit replay-readiness gate."""

    root: Path
    manifest_sha256: str
    manifest: Mapping[str, Any]
    raw_file_sha256: Mapping[str, str]
    tensors: tuple[CapturedArray, ...]
    replay_inputs: tuple[CapturedReplayInput, ...]
    missing_replay_inputs: tuple[str, ...]
    replay_readiness: str
    replay_block_reason: str

    @property
    def token_positions(self) -> tuple[int, ...]:
        return tuple(sorted({tensor.token_position for tensor in self.tensors}))

    @property
    def arrays_by_ordinal(self) -> Mapping[tuple[int, int], CapturedArray]:
        return MappingProxyType(
            {(tensor.token_position, tensor.local_graph_ordinal): tensor for tensor in self.tensors}
        )

    @property
    def arrays_by_semantic_role(self) -> Mapping[tuple[int, str], tuple[CapturedArray, ...]]:
        grouped: dict[tuple[int, str], list[CapturedArray]] = {}
        for tensor in self.tensors:
            grouped.setdefault((tensor.token_position, tensor.semantic_role), []).append(tensor)
        return MappingProxyType({key: tuple(value) for key, value in grouped.items()})

    @property
    def replay_inputs_by_role(self) -> Mapping[tuple[int, str], CapturedReplayInput]:
        return MappingProxyType(
            {
                (item.token_position, item.semantic_role): item
                for item in self.replay_inputs
            }
        )

    def require_ordinal(self, token_position: int, local_graph_ordinal: int) -> CapturedArray:
        try:
            return self.arrays_by_ordinal[(token_position, local_graph_ordinal)]
        except KeyError as exc:
            raise RawCaptureAssemblyError(
                f"captured tensor is missing at token {token_position}, ordinal {local_graph_ordinal}"
            ) from exc

    def require_role(self, token_position: int, semantic_role: str) -> CapturedArray:
        matches = self.arrays_by_semantic_role.get((token_position, semantic_role), ())
        _require(
            len(matches) == 1,
            f"semantic role {semantic_role!r} at token {token_position} is missing or ambiguous: {len(matches)} matches",
        )
        return matches[0]

    def load_ordinal(self, token_position: int, local_graph_ordinal: int) -> np.ndarray:
        return self.require_ordinal(token_position, local_graph_ordinal).load()

    def load_role(self, token_position: int, semantic_role: str) -> np.ndarray:
        return self.require_role(token_position, semantic_role).load()

    def require_replay_input(
        self, token_position: int, semantic_role: str
    ) -> CapturedReplayInput:
        try:
            return self.replay_inputs_by_role[(token_position, semantic_role)]
        except KeyError as exc:
            raise RawCaptureAssemblyError(
                f"authenticated replay input {semantic_role!r} is missing at token {token_position}"
            ) from exc

    def load_replay_input(self, token_position: int, semantic_role: str) -> np.ndarray:
        return self.require_replay_input(token_position, semantic_role).load()


def _authenticate_raw_files(root: Path, manifest: Mapping[str, Any]) -> tuple[dict[str, Path], dict[str, str]]:
    raw_files = manifest.get("raw_files")
    _require(isinstance(raw_files, list) and bool(raw_files), "manifest.raw_files must be a non-empty array")
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    resolved_paths: set[Path] = set()
    for index, entry in enumerate(raw_files):
        _require(isinstance(entry, Mapping), f"manifest.raw_files[{index}] must be an object")
        name = _nonempty_text(entry.get("path"), f"manifest.raw_files[{index}].path")
        _require(name != "manifest.json", "manifest.json must not authenticate itself as a raw file")
        _require(name not in paths, f"duplicate raw file declaration: {name}")
        path = _regular_child(root, name)
        _require(path not in resolved_paths, f"raw file aliases another declared path: {name}")
        resolved_paths.add(path)
        expected_bytes = _integer(entry.get("bytes"), f"manifest.raw_files[{index}].bytes")
        _require(path.stat().st_size == expected_bytes, f"raw file byte count differs: {name}")
        expected_sha = _sha256_text(entry.get("sha256"), f"manifest.raw_files[{index}].sha256")
        observed_sha = _sha256_file(path)
        _require(observed_sha == expected_sha, f"raw file SHA-256 differs: {name}")
        paths[name] = path
        hashes[name] = observed_sha
    _require("tensors.jsonl" in paths, "manifest does not declare tensors.jsonl")
    _require("tensors.bin" in paths, "manifest does not declare tensors.bin")
    return paths, hashes


def _manifest_contract(
    manifest: Mapping[str, Any],
    *,
    expected_model_sha256: str,
    expected_llama_cpp_commit: str,
    expected_capture_map_sha256: str | None,
    expected_graph_sha256: str | None,
) -> tuple[int, int, tuple[int, ...], dict[int, Mapping[str, Any]]]:
    _require(manifest.get("format") == RAW_FORMAT, "unexpected raw capture format")
    _require(manifest.get("mode") == "capture", "raw assembler accepts capture mode only")
    _require(manifest.get("run_status") == "complete", "capture run is not complete")
    _require(manifest.get("scientific_trace_format") is False, "raw input must not claim assembled scientific status")
    _require(manifest.get("used_for_timing") is False, "callback capture must not be used for timing")
    _require(manifest.get("model_sha256_verified_by_tool") is True, "backend did not verify the model SHA-256")
    expected_model = _sha256_text(manifest.get("expected_model_sha256"), "manifest.expected_model_sha256")
    observed_model = _sha256_text(manifest.get("observed_model_sha256"), "manifest.observed_model_sha256")
    _require(expected_model == expected_model_sha256, "capture expected-model SHA-256 differs from the authoritative model")
    _require(observed_model == expected_model_sha256, "capture observed-model SHA-256 differs from the authoritative model")
    _require(manifest.get("llama_cpp_commit") == expected_llama_cpp_commit, "capture llama.cpp commit differs from the pinned backend")

    model_policy = manifest.get("model_open_policy")
    _require(isinstance(model_policy, Mapping), "manifest.model_open_policy must be an object")
    _require(
        model_policy.get("read_only") is True
        and model_policy.get("mmap") is True
        and model_policy.get("mlock") is False,
        "capture model-open policy violates the low-memory read-only contract",
    )
    execution = manifest.get("execution")
    _require(isinstance(execution, Mapping), "manifest.execution must be an object")
    _require(
        execution.get("teacher_forced") is True
        and execution.get("free_generation") is False
        and execution.get("warmup") is False
        and execution.get("n_batch") == 1
        and execution.get("n_ubatch") == 1,
        "capture execution is not teacher-forced batch=ubatch=1",
    )
    _require(manifest.get("strict_ask_filter") is True, "capture did not use the strict ask filter")
    _require(manifest.get("ordinal_qualified_capture") is True, "capture is not ordinal-qualified")
    _require(
        manifest.get("capture_copy_owned_before_callback_return") is True,
        "callback payload ownership was not established before callback return",
    )
    queue = manifest.get("queue")
    _require(isinstance(queue, Mapping), "manifest.queue must be an object")
    _require(queue.get("dropped_record_count") == 0, "capture dropped one or more records")

    selection = manifest.get("capture_selection")
    _require(isinstance(selection, Mapping), "manifest.capture_selection must be an object")
    _require(
        selection.get("policy") == "ordinal_name_op_dtype_shape_strides_sources"
        and selection.get("name_only_selection") is False,
        "capture selection is not full-identity ordinal selection",
    )
    capture_map_sha = _sha256_text(selection.get("capture_map_sha256"), "capture_selection.capture_map_sha256")
    graph_sha = _sha256_text(selection.get("graph_sha256"), "capture_selection.graph_sha256")
    if expected_capture_map_sha256 is not None:
        _require(capture_map_sha == _sha256_text(expected_capture_map_sha256, "expected_capture_map_sha256"), "capture-map SHA-256 differs from the external expectation")
    if expected_graph_sha256 is not None:
        _require(graph_sha == _sha256_text(expected_graph_sha256, "expected_graph_sha256"), "graph SHA-256 differs from the external expectation")
    graph_node_count = _integer(selection.get("graph_node_count"), "capture_selection.graph_node_count", minimum=1)

    capture_offset = _integer(manifest.get("capture_token_offset"), "manifest.capture_token_offset")
    committed = manifest.get("committed_token_ids")
    planned = manifest.get("planned_committed_token_ids")
    _require(isinstance(committed, list) and bool(committed), "manifest.committed_token_ids must be non-empty")
    _require(isinstance(planned, list), "manifest.planned_committed_token_ids must be an array")
    committed_ids = tuple(_integer(value, f"committed_token_ids[{index}]") for index, value in enumerate(committed))
    planned_ids = tuple(_integer(value, f"planned_committed_token_ids[{index}]") for index, value in enumerate(planned))
    _require(committed_ids == planned_ids, "complete capture committed token IDs differ from the plan")
    _require(manifest.get("committed_token_count") == len(committed_ids), "committed_token_count is inconsistent")

    raw_specs = manifest.get("capture_specs")
    _require(isinstance(raw_specs, list) and bool(raw_specs), "manifest.capture_specs must be a non-empty array")
    specs: dict[int, Mapping[str, Any]] = {}
    for index, spec in enumerate(raw_specs):
        _require(isinstance(spec, Mapping), f"capture_specs[{index}] must be an object")
        ordinal = _integer(spec.get("local_graph_ordinal"), f"capture_specs[{index}].local_graph_ordinal")
        _require(ordinal < graph_node_count, f"capture spec ordinal is outside the graph: {ordinal}")
        _require(ordinal not in specs, f"duplicate capture spec ordinal: {ordinal}")
        _require(spec.get("expected_per_token") == 1, f"capture spec {ordinal} expected_per_token must equal one")
        _require(
            spec.get("matched_count") == len(committed_ids),
            f"capture spec {ordinal} matched_count is inconsistent",
        )
        specs[ordinal] = spec
    return graph_node_count, capture_offset, committed_ids, specs


def _source_identities(mapping: Mapping[str, Any]) -> tuple[SourceIdentity, ...]:
    values = mapping.get("source_tensors")
    _require(isinstance(values, list), "source_tensors must be an array")
    try:
        return tuple(
            SourceIdentity.from_mapping(value, f"source_tensors[{index}]")
            for index, value in enumerate(values)
        )
    except TraceSchemaError as exc:
        raise RawCaptureAssemblyError(str(exc)) from exc


def _validate_record_against_spec(
    item: TensorMetadataRecord,
    mapping: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> None:
    identity = item.identity
    comparisons = {
        "name": (identity.name, spec.get("tensor_name")),
        "operation": (identity.operation, spec.get("operation")),
        "dtype": (identity.dtype, spec.get("dtype")),
        "shape": (list(identity.shape), spec.get("shape")),
        "byte_strides": (list(identity.byte_strides), spec.get("byte_strides")),
        "semantic_role": (item.semantic_role, spec.get("semantic_role")),
    }
    for field, (observed, expected) in comparisons.items():
        _require(
            observed == expected,
            f"tensor {field} differs from capture spec at token {identity.token_position}, ordinal {identity.local_graph_ordinal}",
        )
    sources = _source_identities(mapping)
    observed_source_sha = source_identity_sha256(sources)
    expected_source_sha = _sha256_text(spec.get("sources_identity_sha256"), "capture spec sources_identity_sha256")
    _require(
        observed_source_sha == expected_source_sha,
        f"tensor source identity differs from capture spec at token {identity.token_position}, ordinal {identity.local_graph_ordinal}",
    )


def _captured_graph_identity(tensor: CapturedArray) -> GraphTensorIdentity:
    identity = tensor.metadata.identity
    return GraphTensorIdentity(
        local_graph_ordinal=identity.local_graph_ordinal,
        name=identity.name,
        operation=identity.operation,
        dtype=identity.dtype,
        shape=identity.shape,
        byte_strides=identity.byte_strides,
        sources=identity.sources,
        byte_count=tensor.metadata.byte_count,
        layer=tensor.metadata.layer,
    )


def _replay_consumers(
    tensors: Sequence[CapturedArray], semantic_role: str, token_position: int
) -> tuple[tuple[CapturedArray, GraphTensorIdentity], ...]:
    result: list[tuple[CapturedArray, GraphTensorIdentity]] = []
    for name, operation in _REPLAY_CONSUMER_SIGNATURES[semantic_role]:
        matches = [
            tensor
            for tensor in tensors
            if tensor.token_position == token_position
            and tensor.metadata.identity.name == name
            and tensor.metadata.identity.operation == operation
        ]
        _require(
            len(matches) == 1,
            f"replay-input consumer {name!r}/{operation} at token {token_position} "
            f"is missing or ambiguous: {len(matches)}",
        )
        result.append((matches[0], _captured_graph_identity(matches[0])))
    return tuple(result)


def _authenticate_replay_inputs(
    *,
    root: Path,
    manifest: Mapping[str, Any],
    files: Mapping[str, Path],
    file_hashes: Mapping[str, str],
    tensors: Sequence[CapturedArray],
    expected_positions: tuple[int, ...],
    committed_ids: tuple[int, ...],
    sample_id: str,
    sequence_id: str,
    prompt_domain: str,
    graph_sha256: str,
    capture_map_sha256: str,
) -> tuple[CapturedReplayInput, ...]:
    sidecar_names = {"replay_inputs.jsonl", "replay_inputs.bin"}
    declared_sidecars = sidecar_names.intersection(files)
    contract = manifest.get("replay_input_capture")
    if contract is None and not declared_sidecars:
        return ()
    _require(
        isinstance(contract, Mapping),
        "manifest.replay_input_capture is required when replay-input sidecars are declared",
    )
    _require(
        declared_sidecars == sidecar_names,
        "replay-input JSONL and binary sidecars must both be manifest-authenticated",
    )
    _require(
        set(contract) == _REPLAY_INPUT_CAPTURE_KEYS,
        "manifest.replay_input_capture keys differ from the accepted exact schema",
    )
    _require(
        contract.get("schema") == "rankbounds-k2-replay-input-capture-v1",
        "unexpected replay-input capture schema",
    )
    _require(contract.get("records_per_token") == 5, "replay-input records_per_token must equal five")
    _require(
        contract.get("record_count") == 5 * len(expected_positions),
        "replay-input record_count is inconsistent",
    )
    _require(
        contract.get("payload_bytes_per_token") == REPLAY_INPUT_BYTES_PER_TOKEN,
        "replay-input payload_bytes_per_token must equal 5152",
    )
    expected_total_bytes = REPLAY_INPUT_BYTES_PER_TOKEN * len(expected_positions)
    _require(
        contract.get("total_payload_bytes") == expected_total_bytes,
        "replay-input total_payload_bytes is inconsistent",
    )
    _require(
        contract.get("semantic_roles") == list(CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES),
        "replay-input semantic roles/order differ from the exact five-role contract",
    )
    _require(
        contract.get("jsonl_file") == "replay_inputs.jsonl"
        and contract.get("payload_file") == "replay_inputs.bin",
        "replay-input contract names unexpected sidecar files",
    )
    jsonl_path = files["replay_inputs.jsonl"]
    payload_path = files["replay_inputs.bin"]
    _require(
        contract.get("jsonl_sha256") == file_hashes["replay_inputs.jsonl"]
        and contract.get("jsonl_byte_count") == jsonl_path.stat().st_size,
        "replay-input JSONL hash/byte count differs from authenticated raw_files",
    )
    _require(
        contract.get("payload_sha256") == file_hashes["replay_inputs.bin"]
        and contract.get("payload_byte_count") == payload_path.stat().st_size,
        "replay-input binary hash/byte count differs from authenticated raw_files",
    )
    _require(
        payload_path.stat().st_size == expected_total_bytes,
        "replay_inputs.bin byte count is not exactly 5152 per token",
    )
    _require(
        contract.get("context_encoding") == "little_endian_i64"
        and contract.get("context_definition") == _CONTEXT_LENGTH_DEFINITION,
        "replay-input context scalar representation differs from the accepted contract",
    )
    _require(
        contract.get("attention_kv_extent") == _ATTENTION_KV_EXTENT
        and contract.get("attention_kv_extent_definition")
        == _ATTENTION_KV_EXTENT_DEFINITION,
        "replay-input attention KV extent is missing or inconsistent",
    )
    _require(
        contract.get("rope_verifier_equality") is True,
        "replay-input backend did not establish Q/K ROPE verifier equality",
    )

    mappings = _read_jsonl(jsonl_path, label="replay_inputs.jsonl")
    _require(
        len(mappings) == 5 * len(expected_positions),
        "replay_inputs.jsonl does not contain exactly five records per token",
    )
    expected_order = [
        (position, role)
        for position in expected_positions
        for role in CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES
    ]
    observed_order = [
        (mapping.get("token_position"), mapping.get("semantic_role"))
        for mapping in mappings
    ]
    _require(
        observed_order == expected_order,
        "replay-input records are not in exact token/five-role order",
    )

    token_context: dict[int, CapturedArray] = {}
    for position in expected_positions:
        matches = [tensor for tensor in tensors if tensor.token_position == position]
        _require(bool(matches), f"callback capture has no tensor context for token {position}")
        token_context[position] = matches[0]

    consumers_by_token_and_role = {
        (position, role): _replay_consumers(tensors, role, position)
        for position in expected_positions
        for role in CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES
    }
    replay_inputs: list[CapturedReplayInput] = []
    spans: list[tuple[int, int, int, str]] = []
    payload_size = payload_path.stat().st_size
    for record_index, mapping in enumerate(mappings):
        _require(
            set(mapping) == _REPLAY_INPUT_RECORD_KEYS,
            f"replay-input record {record_index} keys differ from the accepted exact schema",
        )
        role = _nonempty_text(mapping.get("semantic_role"), f"replay-input record {record_index} semantic_role")
        position = _integer(mapping.get("token_position"), f"replay-input record {record_index} token_position")
        context = token_context[position]
        token_index = position - expected_positions[0]
        _require(mapping.get("schema") == REPLAY_INPUT_RECORD_SCHEMA, f"replay-input record {record_index} schema differs")
        _require(mapping.get("sample_id") == sample_id, f"replay-input sample_id differs at record {record_index}")
        _require(mapping.get("sequence_id") == sequence_id, f"replay-input sequence_id differs at record {record_index}")
        _require(mapping.get("prompt_domain") == prompt_domain, f"replay-input prompt_domain differs at record {record_index}")
        _require(mapping.get("token_id") == committed_ids[token_index], f"replay-input token_id differs at record {record_index}")
        _require(mapping.get("absolute_position") == context.absolute_position, f"replay-input absolute_position differs at record {record_index}")
        _require(mapping.get("context_length") == context.context_length, f"replay-input context_length metadata differs at record {record_index}")
        _require(mapping.get("attention_kv_extent") == _ATTENTION_KV_EXTENT, f"replay-input attention_kv_extent differs at record {record_index}")
        _require(mapping.get("expected_per_token") == 1, f"replay-input expected_per_token differs at record {record_index}")
        _require(mapping.get("graph_sha256") == graph_sha256, f"replay-input graph SHA-256 differs at record {record_index}")
        _require(mapping.get("capture_map_sha256") == capture_map_sha256, f"replay-input capture-map SHA-256 differs at record {record_index}")

        dtype_name, shape, strides, byte_count = _REPLAY_ROLE_LAYOUTS[role]
        record_kind = "context_scalar" if role == "context_length" else "tensor_graph_input"
        encoding = "little_endian_i64" if role == "context_length" else "raw_tensor_bytes"
        definition = _CONTEXT_LENGTH_DEFINITION if role == "context_length" else None
        _require(mapping.get("record_kind") == record_kind, f"replay-input record_kind differs for {role}")
        _require(mapping.get("encoding") == encoding, f"replay-input encoding differs for {role}")
        _require(mapping.get("definition") == definition, f"replay-input definition differs for {role}")
        _require(mapping.get("source_dtype") == dtype_name, f"replay-input source dtype differs for {role}")
        _require(mapping.get("source_shape") == list(shape), f"replay-input source shape differs for {role}")
        _require(mapping.get("source_byte_strides") == list(strides), f"replay-input source strides differ for {role}")
        _require(mapping.get("source_byte_count") == byte_count, f"replay-input source byte count differs for {role}")

        consumer_pairs = consumers_by_token_and_role[(position, role)]
        expected_ordinals = [identity.local_graph_ordinal for _, identity in consumer_pairs]
        _require(mapping.get("consumer_ordinals") == expected_ordinals, f"replay-input consumer ordinals differ for {role}")
        expected_consumer_hashes = [
            {
                "local_graph_ordinal": identity.local_graph_ordinal,
                "graph_identity_sha256": identity.graph_identity_sha256,
            }
            for _, identity in consumer_pairs
        ]
        _require(
            mapping.get("consumer_identities_sha256") == expected_consumer_hashes,
            f"replay-input consumer full identity differs for {role}",
        )

        source_identity: SourceIdentity | None
        declared_source_sha = mapping.get("source_identity_sha256")
        expected_source_name, expected_source_operation = _REPLAY_SOURCE_NAMES[role]
        _require(mapping.get("source_name") == expected_source_name, f"replay-input source name differs for {role}")
        _require(mapping.get("source_operation") == expected_source_operation, f"replay-input source operation differs for {role}")
        if role == "context_length":
            _require(mapping.get("source_index") is None, "context length must not invent a graph source index")
            _require(declared_source_sha is None, "context length must not invent a graph source identity")
            source_identity = None
        else:
            _require(mapping.get("source_index") == 1, f"replay-input source index differs for {role}")
            source_mapping = {
                "name": mapping.get("source_name"),
                "operation": mapping.get("source_operation"),
                "dtype": mapping.get("source_dtype"),
                "shape": mapping.get("source_shape"),
                "byte_strides": mapping.get("source_byte_strides"),
            }
            try:
                source_identity = SourceIdentity.from_mapping(source_mapping, f"replay-input {role} source")
            except TraceSchemaError as exc:
                raise RawCaptureAssemblyError(str(exc)) from exc
            expected_source_sha = source_identity_sha256((source_identity,))
            _require(declared_source_sha == expected_source_sha, f"replay-input source identity SHA-256 differs for {role}")
            if role == "rope_position_input":
                _require(len(consumer_pairs) == 2, "ROPE replay input lacks Q/K verifier consumers")
                _require(
                    len(consumer_pairs[0][0].metadata.identity.sources) > 1
                    and len(consumer_pairs[1][0].metadata.identity.sources) > 1
                    and consumer_pairs[0][0].metadata.identity.sources[1]
                    == consumer_pairs[1][0].metadata.identity.sources[1],
                    "Q/K ROPE verifier source identities differ",
                )
            for consumer, _ in consumer_pairs:
                sources = consumer.metadata.identity.sources
                _require(len(sources) > 1 and sources[1] == source_identity, f"replay-input source identity does not match consumer index 1 for {role}")

        _require(mapping.get("payload_file") == "replay_inputs.bin", f"replay-input payload file differs for {role}")
        offset = _integer(mapping.get("payload_offset"), f"replay-input {role} payload_offset")
        length = _integer(mapping.get("payload_length"), f"replay-input {role} payload_length", minimum=1)
        _require(length == byte_count, f"replay-input payload length differs for {role}")
        end = offset + length
        _require(end <= payload_size, f"replay-input payload is out of bounds for {role}")
        payload_sha = _sha256_text(mapping.get("payload_sha256"), f"replay-input {role} payload_sha256")
        _require(_sha256_slice(payload_path, offset, length) == payload_sha, f"replay-input payload SHA-256 differs for {role}")
        spans.append((offset, end, position, role))
        item = CapturedReplayInput(
            token_position=position,
            absolute_position=context.absolute_position,
            sequence_id=sequence_id,
            semantic_role=role,
            record_kind=record_kind,
            consumer_identities=tuple(
                (identity.local_graph_ordinal, identity.graph_identity_sha256)
                for _, identity in consumer_pairs
            ),
            source_index=mapping.get("source_index"),
            source_identity=source_identity,
            source_identity_sha256=declared_source_sha,
            encoding=encoding,
            definition=definition,
            payload_path=payload_path,
            payload_offset=offset,
            payload_length=length,
            payload_sha256=payload_sha,
            dtype=_dtype(dtype_name),
            shape=shape,
            byte_strides=strides,
        )
        item.load()
        replay_inputs.append(item)

    spans.sort()
    _require(spans[0][0] == 0, "replay_inputs.bin begins with unauthenticated bytes")
    for previous, current in zip(spans, spans[1:]):
        _require(current[0] >= previous[1], f"overlapping replay-input payload spans: {previous[:2]} and {current[:2]}")
        _require(current[0] == previous[1], f"replay_inputs.bin contains unauthenticated gap between offsets {previous[1]} and {current[0]}")
    _require(spans[-1][1] == payload_size, "replay_inputs.bin ends with unauthenticated bytes")

    by_key = {(item.token_position, item.semantic_role): item for item in replay_inputs}
    _require(len(by_key) == len(replay_inputs), "duplicate replay-input token/role record")
    for position in expected_positions:
        rope = by_key[(position, "rope_position_input")].load().reshape(-1)
        context_item = by_key[(position, "context_length")]
        exact_context = context_item.load_context_length()
        absolute_position = token_context[position].absolute_position
        _require(
            np.array_equal(
                rope.astype(np.int64),
                np.asarray([absolute_position, absolute_position, absolute_position, 0], dtype=np.int64),
            ),
            "ROPE position verifier cross-check failed",
        )
        _require(
            exact_context == token_context[position].context_length
            and exact_context == absolute_position + 1,
            "exact i64 context-length payload cross-check failed",
        )
        _require(
            0 < exact_context <= _ATTENTION_KV_EXTENT,
            "logical context length is inconsistent with allocated attention KV extent",
        )
        mask = by_key[(position, "attention_kq_mask")].load()
        _require(mask.size == _ATTENTION_KV_EXTENT, "attention mask dimension differs from allocated KV extent")
    return tuple(replay_inputs)


def assemble_raw_capture(
    directory: Path,
    *,
    expected_manifest_sha256: str,
    expected_model_sha256: str = EXPECTED_MODEL_SHA256,
    expected_llama_cpp_commit: str = EXPECTED_LLAMA_CPP_COMMIT,
    expected_capture_map_sha256: str | None = None,
    expected_graph_sha256: str | None = None,
) -> AssembledRawCapture:
    """Authenticate a raw callback capture and expose lazy read-only arrays.

    Callback-invisible inputs are intentionally reported as blockers even
    though the raw metadata records an absolute position and context length.
    Those metadata values authenticate the capture context; they are not a
    lossless record of ROPE/SET_ROWS/mask input tensors.
    """

    expected_manifest_sha256 = _sha256_text(expected_manifest_sha256, "expected_manifest_sha256")
    expected_model_sha256 = _sha256_text(expected_model_sha256, "expected_model_sha256")
    expected_llama_cpp_commit = _nonempty_text(expected_llama_cpp_commit, "expected_llama_cpp_commit")
    root = _capture_root(Path(directory))
    manifest_path = _regular_child(root, "manifest.json")
    manifest_sha = _sha256_file(manifest_path)
    _require(manifest_sha == expected_manifest_sha256, "manifest SHA-256 differs from the external trust anchor")
    manifest = _read_manifest(manifest_path)
    graph_node_count, capture_offset, committed_ids, specs = _manifest_contract(
        manifest,
        expected_model_sha256=expected_model_sha256,
        expected_llama_cpp_commit=expected_llama_cpp_commit,
        expected_capture_map_sha256=expected_capture_map_sha256,
        expected_graph_sha256=expected_graph_sha256,
    )
    files, file_hashes = _authenticate_raw_files(root, manifest)
    mappings = _read_jsonl(files["tensors.jsonl"])
    try:
        validation = validate_tensor_metadata_records(
            mappings,
            graph_node_count=graph_node_count,
            require_stable_graph_signature=True,
        )
        parsed = [
            parse_tensor_metadata(mapping, graph_node_count=graph_node_count)
            for mapping in mappings
        ]
    except TraceSchemaError as exc:
        raise RawCaptureAssemblyError(str(exc)) from exc

    _require(manifest.get("records_written") == validation.record_count, "manifest.records_written differs from tensors.jsonl")
    expected_positions = tuple(range(capture_offset, capture_offset + len(committed_ids)))
    _require(validation.token_positions == expected_positions, "captured token positions are not the exact committed range")
    _require(all(item.payload_file == "tensors.bin" for item in parsed), "raw-v1 tensor records must reference tensors.bin")

    sample_id = _nonempty_text(manifest.get("sample_id"), "manifest.sample_id")
    sequence_id = _nonempty_text(manifest.get("sequence_id"), "manifest.sequence_id")
    prompt_domain = _nonempty_text(manifest.get("prompt_domain"), "manifest.prompt_domain")
    prompt_ids = manifest.get("prompt_token_ids")
    replay_ids = manifest.get("resume_replay_token_ids")
    _require(isinstance(prompt_ids, list), "manifest.prompt_token_ids must be an array")
    _require(isinstance(replay_ids, list), "manifest.resume_replay_token_ids must be an array")
    for index, value in enumerate(prompt_ids):
        _integer(value, f"prompt_token_ids[{index}]")
    for index, value in enumerate(replay_ids):
        _integer(value, f"resume_replay_token_ids[{index}]")

    spans: list[tuple[int, int, int, int]] = []
    tensors: list[CapturedArray] = []
    observed_keys: set[tuple[int, int]] = set()
    tensor_bin = files["tensors.bin"]
    tensor_bin_size = tensor_bin.stat().st_size
    for record_index, (mapping, item) in enumerate(zip(mappings, parsed)):
        identity = item.identity
        ordinal = identity.local_graph_ordinal
        spec = specs.get(ordinal)
        _require(spec is not None, f"captured ordinal is absent from capture specs: {ordinal}")
        _validate_record_against_spec(item, mapping, spec)
        token_index = identity.token_position - capture_offset
        _require(
            identity.callback_ask_ordinal == token_index * graph_node_count + ordinal,
            f"callback ordinal is inconsistent with token order at record {record_index}",
        )
        key = (identity.token_position, ordinal)
        _require(key not in observed_keys, f"duplicate local ordinal at token {key[0]}: {key[1]}")
        observed_keys.add(key)

        _require(mapping.get("sample_id") == sample_id, f"sample_id differs at record {record_index}")
        _require(item.sequence_id == sequence_id, f"sequence_id differs at record {record_index}")
        _require(mapping.get("prompt_domain") == prompt_domain, f"prompt_domain differs at record {record_index}")
        token_id = _integer(mapping.get("token_id"), f"record[{record_index}].token_id")
        _require(token_id == committed_ids[token_index], f"token_id differs at record {record_index}")
        absolute_position = _integer(mapping.get("absolute_position"), f"record[{record_index}].absolute_position")
        context_length = _integer(mapping.get("context_length"), f"record[{record_index}].context_length", minimum=1)
        expected_absolute = len(prompt_ids) + len(replay_ids) + token_index
        _require(absolute_position == expected_absolute, f"absolute_position differs at record {record_index}")
        _require(context_length == absolute_position + 1, f"context_length differs at record {record_index}")

        layout = _validated_layout(item)
        start = item.payload_offset
        end = start + item.payload_length
        _require(end <= tensor_bin_size, f"tensor payload is out of bounds at record {record_index}")
        spans.append((start, end, identity.token_position, ordinal))
        observed_payload_sha = _sha256_slice(tensor_bin, start, item.payload_length)
        _require(
            observed_payload_sha == item.payload_sha256,
            f"tensor payload SHA-256 differs at token {identity.token_position}, ordinal {ordinal}",
        )
        tensors.append(
            CapturedArray(
                metadata=item,
                sample_id=sample_id,
                prompt_domain=prompt_domain,
                absolute_position=absolute_position,
                context_length=context_length,
                token_id=token_id,
                payload_path=tensor_bin,
                dtype=layout.dtype,
                shape=layout.shape,
                byte_strides=layout.byte_strides,
            )
        )

    spans.sort()
    _require(spans[0][0] == 0, "tensors.bin begins with unauthenticated bytes")
    for previous, current in zip(spans, spans[1:]):
        _require(
            current[0] >= previous[1],
            f"overlapping tensor payload spans across records: {previous[:2]} and {current[:2]}",
        )
        _require(
            current[0] == previous[1],
            f"tensors.bin contains unauthenticated gap between offsets {previous[1]} and {current[0]}",
        )
    _require(spans[-1][1] == tensor_bin_size, "tensors.bin ends with unauthenticated bytes")
    total_payload = sum(end - start for start, end, _, _ in spans)
    _require(manifest.get("payload_bytes_written") == total_payload, "manifest.payload_bytes_written is inconsistent")
    _require(total_payload == tensor_bin_size, "authenticated payload spans do not exactly cover tensors.bin")

    for token_position in expected_positions:
        for ordinal in specs:
            _require(
                (token_position, ordinal) in observed_keys,
                f"capture spec is missing at token {token_position}, ordinal {ordinal}",
            )

    selection = manifest["capture_selection"]
    replay_inputs = _authenticate_replay_inputs(
        root=root,
        manifest=manifest,
        files=files,
        file_hashes=file_hashes,
        tensors=tensors,
        expected_positions=expected_positions,
        committed_ids=committed_ids,
        sample_id=sample_id,
        sequence_id=sequence_id,
        prompt_domain=prompt_domain,
        graph_sha256=_sha256_text(selection.get("graph_sha256"), "capture_selection.graph_sha256"),
        capture_map_sha256=_sha256_text(
            selection.get("capture_map_sha256"),
            "capture_selection.capture_map_sha256",
        ),
    )
    ready = len(replay_inputs) == len(expected_positions) * len(
        CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES
    )
    missing_replay_inputs = () if ready else CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES
    manifest_view = MappingProxyType(dict(manifest))
    return AssembledRawCapture(
        root=root,
        manifest_sha256=manifest_sha,
        manifest=manifest_view,
        raw_file_sha256=MappingProxyType(dict(file_hashes)),
        tensors=tuple(tensors),
        replay_inputs=replay_inputs,
        missing_replay_inputs=missing_replay_inputs,
        replay_readiness="ready" if ready else "blocked",
        replay_block_reason="" if ready else (
            "callback-invisible ROPE position, SET_ROWS indices, attention mask, "
            "and context-length payloads are not recorded by the authenticated raw-v1 backend"
        ),
    )


__all__ = [
    "AssembledRawCapture",
    "CALLBACK_INVISIBLE_REPLAY_INPUT_ROLES",
    "CapturedArray",
    "CapturedReplayInput",
    "EXPECTED_LLAMA_CPP_COMMIT",
    "EXPECTED_MODEL_SHA256",
    "RawCaptureAssemblyError",
    "REPLAY_INPUT_BYTES_PER_TOKEN",
    "REPLAY_INPUT_RECORD_SCHEMA",
    "assemble_raw_capture",
]
